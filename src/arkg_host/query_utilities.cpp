#include "query_utilities.h"
#include <mpi.h>
#include <omp.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string_view>
#include <utility>

struct query_request {
    vector<float> embedding;
    size_t top_k;
    bool collect_timing;
};

namespace {
using query_clock = chrono::steady_clock;

double elapsed_seconds(query_clock::time_point start) {
    return chrono::duration<double>(query_clock::now() - start).count();
}

struct query_http_timing {
    double slot_wait_seconds = 0;
    double retrieval_seconds = 0;
};

constexpr int subgraph_paths_size_tag = 10;
constexpr int subgraph_paths_data_tag = 20;
constexpr int query_results_size_tag = 30;
constexpr int query_results_data_tag = 40;
constexpr size_t embedding_dimension = 384;

size_t parse_top_k(const nlohmann::json& body) {
    const auto value = body.find("top_k");
    if (value == body.end()) return 1;

    if (!value->is_number_integer() ||
        (!value->is_number_unsigned() && value->get<int64_t>() <= 0)) {
        throw invalid_argument("top_k must be a positive integer");
    }
    const auto top_k = value->get<uint64_t>();
    if (top_k == 0 || top_k > numeric_limits<size_t>::max()) {
        throw invalid_argument("top_k must be a positive integer that fits size_t");
    }
    return static_cast<size_t>(top_k);
}

void validate_query_embedding(const vector<float>& embedding) {
    if (embedding.size() != embedding_dimension) {
        throw invalid_argument("embedding must contain exactly " +
                               to_string(embedding_dimension) + " floats");
    }

    double norm_squared = 0.0;
    for (const float value : embedding) {
        if (!isfinite(value)) {
            throw invalid_argument("embedding values must be finite");
        }
        norm_squared += static_cast<double>(value) * value;
    }
    if (norm_squared == 0.0) {
        throw invalid_argument("embedding must have a nonzero norm");
    }
}

query_request parse_query_request(const string& body) {
    const auto json = nlohmann::json::parse(body);
    query_request request{json.at("embedding").get<vector<float>>(), parse_top_k(json),
                          json.value("timing", false)};
    validate_query_embedding(request.embedding);
    return request;
}

string submit_query(query_inbox& inbox, string query_body, query_http_timing* timing = nullptr) {
    const auto wait_start = timing ? query_clock::now() : query_clock::time_point{};
    unique_lock lock(inbox.sync_mutex);
    inbox.request_slot_ready.wait(lock, [&] { return !inbox.request_in_progress; });
    if (timing) timing->slot_wait_seconds = elapsed_seconds(wait_start);

    const auto retrieval_start = timing ? query_clock::now() : query_clock::time_point{};

    inbox.request = move(query_body);
    inbox.request_waiting = true;
    inbox.request_in_progress = true;
    inbox.query_ready.notify_one();

    inbox.response_ready.wait(lock, [&] { return inbox.response_available; });
    if (timing) timing->retrieval_seconds = elapsed_seconds(retrieval_start);
    auto body = move(inbox.response);
    inbox.response_available = false;
    inbox.request_in_progress = false;
    lock.unlock();
    inbox.request_slot_ready.notify_one();
    return body;
}

void send_query_error(httplib::Response& response, int status, const string& message) {
    response.status = status;
    response.set_content(nlohmann::json{{"error", message}}.dump(), "application/json");
}

struct embedding_timeout : runtime_error {
    using runtime_error::runtime_error;
};

vector<float> embed_query_text(const string& text, const query_embedding_config& config) {
    httplib::Client client(config.server_url);
    client.set_connection_timeout(5, 0);
    client.set_read_timeout(30, 0);
    client.set_max_timeout(30'000);

    const nlohmann::json body{
        {"model", config.model}, {"input", text}, {"encoding_format", "float"},
    };
    const auto response = client.Post("/v1/embeddings", body.dump(), "application/json");
    if (!response) {
        const auto error = response.error();
        if (error == httplib::Error::ConnectionTimeout || error == httplib::Error::Timeout) {
            throw embedding_timeout("Embedding request timed out");
        }
        throw runtime_error("Embedding request failed: " + httplib::to_string(error));
    }
    if (response->status == 504) throw embedding_timeout("Embedding server timed out");
    if (response->status != 200) {
        throw runtime_error("Embedding server returned HTTP " + to_string(response->status));
    }

    const auto result = nlohmann::json::parse(response->body);
    const auto& rows = result.at("data");
    if (!rows.is_array() || rows.size() != 1) {
        throw runtime_error("Embedding server must return exactly one embedding");
    }
    auto embedding = rows.at(0).at("embedding").get<vector<float>>();
    validate_query_embedding(embedding);
    return embedding;
}

void register_query_endpoints(httplib::Server& server, query_inbox& inbox,
                              const query_embedding_config& embedding_config) {
    server.Post("/query", [&inbox](const httplib::Request& request,
                                    httplib::Response& response) {
        try {
            // Reject malformed requests before any rank enters a collective operation.
            parse_query_request(request.body);

            response.set_content(submit_query(inbox, request.body), "application/json");
        } catch (const exception& error) {
            send_query_error(response, 400, error.what());
        }
    });

    server.Post("/query/text", [&inbox, embedding_config](const httplib::Request& request,
                                                          httplib::Response& response) {
        string text;
        size_t top_k;
        bool collect_timing;
        try {
            const auto body = nlohmann::json::parse(request.body);
            text = body.at("text").get<string>();
            if (text.find_first_not_of(" \t\r\n\f\v") == string::npos) {
                throw invalid_argument("text must not be blank");
            }
            top_k = parse_top_k(body);
            collect_timing = body.value("timing", false);
        } catch (const exception& error) {
            send_query_error(response, 400, error.what());
            return;
        }

        if (embedding_config.server_url.empty()) {
            send_query_error(response, 503, "No query embedding server is configured");
            return;
        }

        // Only claim the MPI query slot once the embedding is ready.
        vector<float> embedding;
        const auto embedding_start = collect_timing ? query_clock::now() : query_clock::time_point{};
        try {
            embedding = embed_query_text(text, embedding_config);
        } catch (const embedding_timeout& error) {
            send_query_error(response, 504, error.what());
            return;
        } catch (const exception& error) {
            send_query_error(response, 502, error.what());
            return;
        }

        const double embedding_seconds = collect_timing ? elapsed_seconds(embedding_start) : 0;
        const nlohmann::json body{
            {"embedding", move(embedding)}, {"top_k", top_k}, {"timing", collect_timing},
        };
        query_http_timing timing;
        response.set_content(submit_query(inbox, body.dump(), collect_timing ? &timing : nullptr),
                             "application/json");
        if (collect_timing) {
            response.set_header("Server-Timing",
                "embedding;dur=" + to_string(1000 * embedding_seconds) +
                ", slot_wait;dur=" + to_string(1000 * timing.slot_wait_seconds) +
                ", retrieval;dur=" + to_string(1000 * timing.retrieval_seconds));
        }
    });
}

string wait_for_query(query_inbox& inbox) {
    unique_lock lock(inbox.sync_mutex);
    inbox.query_ready.wait(lock, [&] { return inbox.request_waiting; });
    inbox.request_waiting = false;
    return inbox.request;
}

void finish_query(query_inbox& inbox, string response) {
    {
        lock_guard lock(inbox.sync_mutex);
        inbox.response = move(response);
        inbox.response_available = true;
    }
    inbox.response_ready.notify_one();
}

string broadcast_query(int rank, query_inbox* inbox) {
    string body;
    if (rank == 0) body = wait_for_query(*inbox);

    uint64_t byte_count = body.size();
    MPI_Bcast(&byte_count, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    if (byte_count > static_cast<uint64_t>(numeric_limits<int>::max())) {
        throw length_error("Query request is too large for MPI");
    }

    if (rank != 0) {
        body.resize(static_cast<size_t>(byte_count));
    }
    MPI_Bcast(body.data(), static_cast<int>(byte_count), MPI_CHAR, 0, MPI_COMM_WORLD);
    return body;
}

void publish_query(local_query_gate& gate, shared_ptr<const query_request> request) {
    {
        lock_guard lock(gate.sync_mutex);
        gate.request = move(request);
        gate.completed_workers = 0;
        ++gate.generation;
    }
    gate.query_ready.notify_all();
}

pair<shared_ptr<const query_request>, size_t>
wait_for_worker_query(local_query_gate& gate, size_t last_generation) {
    unique_lock lock(gate.sync_mutex);
    gate.query_ready.wait(lock, [&] {
        return gate.generation != last_generation;
    });
    return {gate.request, gate.generation};
}

void publish_worker_results(local_query_gate& gate, size_t worker_id,
                            nlohmann::json results, size_t generation,
                            size_t& last_generation) {
    {
        lock_guard lock(gate.sync_mutex);
        gate.worker_results[worker_id] = move(results);
        ++gate.completed_workers;
        last_generation = generation;
    }
    gate.workers_finished.notify_one();
}

vector<nlohmann::json> wait_for_local_results(local_query_gate& gate) {
    unique_lock lock(gate.sync_mutex);
    gate.workers_finished.wait(lock, [&] {
        return gate.completed_workers == gate.worker_results.size();
    });
    vector<nlohmann::json> results(gate.worker_results.size());
    results.swap(gate.worker_results);
    return results;
}

struct scored_node {
    float similarity;
    size_t node;
};

struct lower_similarity {
    bool operator()(const scored_node& left, const scored_node& right) const {
        return left.similarity > right.similarity;
    }
};

nlohmann::json query_subgraph(const graph& subgraph, const string& subgraph_path,
                              const query_request& request, int rank) {
    const size_t node_count = subgraph.offsets.size() - 1;
    priority_queue<scored_node, vector<scored_node>, lower_similarity> best;

    double query_norm_squared = 0.0;
    for (const float value : request.embedding) {
        query_norm_squared += static_cast<double>(value) * value;
    }
    const double query_norm = sqrt(query_norm_squared);

    for (size_t node = 0; node < node_count; ++node) {
        const float* embedding = subgraph.embeddings.data() + node * embedding_dimension;
        double dot_product = 0.0;
        double node_norm_squared = 0.0;
        for (size_t dimension = 0; dimension < embedding_dimension; ++dimension) {
            dot_product += static_cast<double>(request.embedding[dimension]) * embedding[dimension];
            node_norm_squared += static_cast<double>(embedding[dimension]) * embedding[dimension];
        }
        if (node_norm_squared == 0.0) continue;

        const float similarity = static_cast<float>(
            dot_product / (query_norm * sqrt(node_norm_squared)));
        if (!isfinite(similarity)) continue;

        if (best.size() < request.top_k) {
            best.push({similarity, node});
        } else if (similarity > best.top().similarity) {
            best.pop();
            best.push({similarity, node});
        }
    }

    vector<scored_node> ordered;
    ordered.reserve(best.size());
    while (!best.empty()) {
        ordered.push_back(best.top());
        best.pop();
    }
    sort(ordered.begin(), ordered.end(), [](const scored_node& left,
                                             const scored_node& right) {
        return left.similarity > right.similarity;
    });

    nlohmann::json matches = nlohmann::json::array();
    for (const auto [similarity, node] : ordered) {
        const size_t doc_index = subgraph.doc_indices[node];
        matches.push_back({
            {"node", node},
            {"similarity", similarity},
            {"doc_path", subgraph.doc_paths[doc_index]},
            {"byte_offset", subgraph.chunk_byte_offsets[node]},
            {"byte_length", subgraph.chunk_byte_lengths[node]},
        });
    }

    return {
        {"rank", rank},
        {"subgraph_path", subgraph_path},
        {"matches", move(matches)},
    };
}

}

void run_graph_worker(size_t worker_id, int rank, span<const string> subgraph_paths,
                      vector<graph>& subgraphs, local_query_gate& gate) {
    size_t last_generation = 0;
    while (true) {
        const auto [request, generation] = wait_for_worker_query(gate, last_generation);

        nlohmann::json results = nlohmann::json::array();
        try {
            for (size_t i = 0; i < subgraphs.size(); ++i) {
                const auto start = request->collect_timing ? query_clock::now() : query_clock::time_point{};
                auto result = query_subgraph(subgraphs[i], subgraph_paths[i], *request, rank);
                if (request->collect_timing) result["search_and_pack_seconds"] = elapsed_seconds(start);
                results.push_back(move(result));
            }
        } catch (const exception& error) {
            results.push_back({{"rank", rank}, {"error", error.what()}});
        }

        publish_worker_results(gate, worker_id, move(results), generation, last_generation);
    }
}

namespace {
nlohmann::json flatten_worker_results(vector<nlohmann::json> worker_results) {
    nlohmann::json results = nlohmann::json::array();
    for (auto& worker : worker_results) {
        for (auto& result : worker) {
            results.push_back(move(result));
        }
    }
    return results;
}

void send_results_to_master(const nlohmann::json& results) {
    const string bytes = results.dump();
    if (bytes.size() > static_cast<size_t>(numeric_limits<int>::max())) {
        throw length_error("Query result is too large for MPI");
    }
    const int byte_count = static_cast<int>(bytes.size());
    MPI_Send(&byte_count, 1, MPI_INT, 0, query_results_size_tag, MPI_COMM_WORLD);
    MPI_Send(bytes.data(), byte_count, MPI_CHAR, 0, query_results_data_tag, MPI_COMM_WORLD);
}

void collect_rank_results(int world_size, nlohmann::json& results) {
    for (int rank = 1; rank < world_size; ++rank) {
        int byte_count;
        MPI_Recv(&byte_count, 1, MPI_INT, rank, query_results_size_tag,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (byte_count < 0) {
            throw runtime_error("Received an invalid query result size");
        }

        string bytes(static_cast<size_t>(byte_count), '\0');
        MPI_Recv(bytes.data(), byte_count, MPI_CHAR, rank, query_results_data_tag,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        auto remote = nlohmann::json::parse(bytes);
        for (auto& result : remote) {
            results.push_back(move(result));
        }
    }
}

}

void run_query_coordinator(int rank, const string& source_host_url,
                           local_query_gate& gate, query_inbox* inbox) {
    int world_size;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    while (true) {
        const string body = broadcast_query(rank, inbox);
        auto request = make_shared<const query_request>(parse_query_request(body));
        const bool collect_timing = rank == 0 && request->collect_timing;
        const auto local_start = collect_timing ? query_clock::now() : query_clock::time_point{};
        publish_query(gate, move(request));

        auto results = flatten_worker_results(wait_for_local_results(gate));
        if (rank == 0) {
            const auto collection_start = collect_timing ? query_clock::now() : query_clock::time_point{};
            collect_rank_results(world_size, results);
            const double collection_seconds = collect_timing ? elapsed_seconds(collection_start) : 0;
            nlohmann::json response{
                {"source_host_url", source_host_url},
                {"results", move(results)},
            };
            if (collect_timing) {
                response["coordinator_timing_seconds"] = {
                    {"local_query", chrono::duration<double>(collection_start - local_start).count()},
                    {"collect_rank_results", collection_seconds},
                };
            }
            finish_query(*inbox, response.dump());
        } else {
            send_results_to_master(results);
        }
    }
}

namespace {
string get_graph_file(httplib::Client& client, const string& subgraph_path,
                      const string& filename) {
    const string path = (filesystem::path(subgraph_path) / filename).generic_string();
    auto response = client.Get(
        httplib::append_query_params("/get_file", {{"path", path}}));
    if (!response) {
        throw runtime_error("Failed to read graph file " + path + ": " +
                            httplib::to_string(response.error()));
    }
    if (response->status != 200) {
        throw runtime_error("Graph file " + path + " returned HTTP " +
                            to_string(response->status) + ": " + response->body);
    }
    return move(response->body);
}

vector<size_t> decode_indices(const string& bytes, string_view filename) {
    constexpr size_t width = sizeof(uint64_t);
    if (bytes.size() % width != 0) {
        throw runtime_error(string(filename) + " has an invalid byte length");
    }

    vector<size_t> values(bytes.size() / width);
    for (size_t i = 0; i < values.size(); ++i) {
        uint64_t value = 0;
        for (size_t byte = 0; byte < width; ++byte) {
            value |= static_cast<uint64_t>(
                         static_cast<unsigned char>(bytes[i * width + byte]))
                     << (byte * 8);
        }
        if (value > numeric_limits<size_t>::max()) {
            throw overflow_error(string(filename) + " contains an index that does not fit size_t");
        }
        values[i] = static_cast<size_t>(value);
    }
    return values;
}

vector<float> decode_embeddings(const string& bytes) {
    constexpr size_t width = sizeof(uint32_t);
    if (bytes.size() % width != 0) {
        throw runtime_error("embeddings.bin has an invalid byte length");
    }

    vector<float> embeddings(bytes.size() / width);
    for (size_t i = 0; i < embeddings.size(); ++i) {
        uint32_t bits = 0;
        for (size_t byte = 0; byte < width; ++byte) {
            bits |= static_cast<uint32_t>(
                        static_cast<unsigned char>(bytes[i * width + byte]))
                    << (byte * 8);
        }
        embeddings[i] = bit_cast<float>(bits);
    }
    return embeddings;
}

void validate_graph(const graph& subgraph) {
    if (subgraph.offsets.empty() || subgraph.offsets.front() != 0 ||
        !is_sorted(subgraph.offsets.begin(), subgraph.offsets.end()) ||
        subgraph.offsets.back() != subgraph.neighbors.size()) {
        throw runtime_error("Subgraph CSR arrays are inconsistent");
    }

    const size_t node_count = subgraph.offsets.size() - 1;
    if (node_count > numeric_limits<size_t>::max() / embedding_dimension ||
        subgraph.embeddings.size() != node_count * embedding_dimension ||
        subgraph.doc_indices.size() != node_count ||
        subgraph.chunk_byte_offsets.size() != node_count ||
        subgraph.chunk_byte_lengths.size() != node_count) {
        throw runtime_error("Subgraph node arrays are inconsistent");
    }

    for (const size_t neighbor : subgraph.neighbors) {
        if (neighbor >= node_count) {
            throw runtime_error("Subgraph contains an invalid neighbor index");
        }
    }
    for (const size_t doc_index : subgraph.doc_indices) {
        if (doc_index >= subgraph.doc_paths.size()) {
            throw runtime_error("Subgraph contains an invalid document index");
        }
    }
}
}

void populate_subgraph_paths(httplib::Client& client, const string& build_id,
                             vector<string>& subgraph_paths, string* embedding_model) {
    if (build_id.empty() || build_id == "." || build_id == ".." ||
        build_id.find_first_of("/\\") != string::npos) {
        throw invalid_argument("Build ID must be a single directory name");
    }

    const auto manifest = nlohmann::json::parse(get_graph_file(client, build_id, "manifest.json"));
    if (embedding_model) {
        *embedding_model = manifest.at("embedding_model").get<string>();
        if (embedding_model->empty()) throw runtime_error("Graph manifest has no embedding model");
    }
    const auto& shards = manifest.at("shards");
    if (!shards.is_array()) throw runtime_error("Graph manifest shards must be an array");

    subgraph_paths.clear();
    subgraph_paths.reserve(shards.size());
    for (const auto& shard : shards) {
        subgraph_paths.push_back(
            (filesystem::path(build_id) / shard.at("path").get<string>()).generic_string());
    }
}

void calc_rank_subgraph_indices(size_t world_size, size_t num_subgraphs,
                                vector<size_t>& rank_subgraph_indices) {
    if (world_size == 0) {
        throw invalid_argument("The number of ranks must be greater than zero");
    }

    rank_subgraph_indices.resize(world_size + 1);

    const size_t subgraphs_per_rank = num_subgraphs / world_size;
    const size_t ranks_with_extra_subgraph = num_subgraphs % world_size;

    size_t next_subgraph = 0;
    for (size_t rank = 0; rank < world_size; ++rank) {
        rank_subgraph_indices[rank] = next_subgraph;
        next_subgraph += subgraphs_per_rank;
        if (rank < ranks_with_extra_subgraph) {
            ++next_subgraph;
        }
    }
    rank_subgraph_indices[world_size] = next_subgraph;
}

void distribute_subgraph_paths_to_ranks(const vector<string>& global_subgraph_paths,
                                        const vector<size_t>& rank_subgraph_indices,
                                        vector<string>& local_subgraph_paths, int my_rank) {
    int world_size;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    if (my_rank < 0 || my_rank >= world_size) {
        throw invalid_argument("The distributing rank is outside MPI_COMM_WORLD");
    }

    if (rank_subgraph_indices.size() != static_cast<size_t>(world_size) + 1 ||
        rank_subgraph_indices.front() != 0 ||
        rank_subgraph_indices.back() != global_subgraph_paths.size() ||
        !is_sorted(rank_subgraph_indices.begin(), rank_subgraph_indices.end())) {
        throw invalid_argument("Subgraph rank indices are invalid");
    }

    for (int rank = 0; rank < world_size; ++rank) {
        const size_t start = rank_subgraph_indices[rank];
        const size_t end = rank_subgraph_indices[rank + 1];
        const vector<string> paths(global_subgraph_paths.begin() + start,
                                   global_subgraph_paths.begin() + end);

        if (rank == my_rank) {
            local_subgraph_paths = paths;
            continue;
        }

        const string wire_paths = nlohmann::json(paths).dump();
        if (wire_paths.size() > static_cast<size_t>(numeric_limits<int>::max())) {
            throw length_error("Subgraph path message is too large for MPI");
        }
        const int byte_count = static_cast<int>(wire_paths.size());
        MPI_Send(&byte_count, 1, MPI_INT, rank, subgraph_paths_size_tag, MPI_COMM_WORLD);
        MPI_Send(wire_paths.data(), byte_count, MPI_CHAR, rank,
                 subgraph_paths_data_tag, MPI_COMM_WORLD);
    }
}

void receive_subgraph_paths_from_master(vector<string>& local_subgraph_paths, int master_rank) {
    int world_size;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    int my_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);

    if (master_rank < 0 || master_rank >= world_size) {
        throw invalid_argument("The master rank is outside MPI_COMM_WORLD");
    }
    if (my_rank == master_rank) {
        throw invalid_argument("The master rank cannot receive from itself");
    }

    int byte_count;
    MPI_Recv(&byte_count, 1, MPI_INT, master_rank, subgraph_paths_size_tag,
             MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    if (byte_count < 0) {
        throw runtime_error("Received an invalid subgraph path message size");
    }

    string wire_paths(static_cast<size_t>(byte_count), '\0');
    MPI_Recv(wire_paths.data(), byte_count, MPI_CHAR, master_rank,
             subgraph_paths_data_tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    local_subgraph_paths = nlohmann::json::parse(wire_paths).get<vector<string>>();
}

void calc_thread_subgraph_indices(size_t thread_count, size_t num_subgraphs,
                                  vector<size_t>& thread_subgraph_indices) {
    if (thread_count == 0) {
        throw invalid_argument("The number of threads must be greater than zero");
    }

    thread_subgraph_indices.resize(thread_count + 1);

    const size_t subgraphs_per_thread = num_subgraphs / thread_count;
    const size_t threads_with_extra_subgraph = num_subgraphs % thread_count;

    size_t next_subgraph = 0;
    for (size_t thread = 0; thread < thread_count; ++thread) {
        thread_subgraph_indices[thread] = next_subgraph;
        next_subgraph += subgraphs_per_thread;
        if (thread < threads_with_extra_subgraph) {
            ++next_subgraph;
        }
    }
    thread_subgraph_indices[thread_count] = next_subgraph;
}

void extract_view_of_local_subgraph_paths(const vector<string>& local_subgraph_paths,
                                          const vector<size_t>& thread_subgraph_indices,
                                          int thread_id,
                                          span<const string>& thread_subgraph_paths) {
    if (thread_id < 0 ||
        static_cast<size_t>(thread_id) + 1 >= thread_subgraph_indices.size()) {
        throw out_of_range("The thread ID has no assigned subgraph range");
    }

    const size_t start = thread_subgraph_indices[thread_id];
    const size_t end = thread_subgraph_indices[thread_id + 1];
    if (start > end || end > local_subgraph_paths.size()) {
        throw invalid_argument("Thread subgraph indices are invalid");
    }

    thread_subgraph_paths = span<const string>(local_subgraph_paths).subspan(start, end - start);
}

void readin_local_subgraphs(span<const string> thread_subgraph_paths,
                            vector<graph>& local_subgraphs,
                            httplib::Client& graph_file_client) {
    local_subgraphs.clear();
    local_subgraphs.reserve(thread_subgraph_paths.size());

    for (const string& subgraph_path : thread_subgraph_paths) {
        const auto load_indices = [&](const string& filename) {
            return decode_indices(get_graph_file(graph_file_client, subgraph_path, filename),
                                  filename);
        };

        graph subgraph;
        subgraph.offsets = load_indices("offsets.bin");
        subgraph.neighbors = load_indices("neighbors.bin");
        subgraph.embeddings = decode_embeddings(
            get_graph_file(graph_file_client, subgraph_path, "embeddings.bin"));
        subgraph.doc_indices = load_indices("doc_indices.bin");
        subgraph.chunk_byte_offsets = load_indices("chunk_byte_offsets.bin");
        subgraph.chunk_byte_lengths = load_indices("chunk_byte_lengths.bin");
        subgraph.doc_paths = nlohmann::json::parse(
            get_graph_file(graph_file_client, subgraph_path, "doc_paths.json"))
                                 .get<vector<string>>();

        validate_graph(subgraph);
        local_subgraphs.push_back(move(subgraph));
    }
}

void load_thread_subgraphs(int thread_id, int rank, const string& graph_host_url,
                           const vector<string>& local_subgraph_paths,
                           const vector<size_t>& thread_subgraph_indices,
                           span<const string>& thread_subgraph_paths,
                           vector<graph>& local_subgraphs,
                           bool& startup_failed) {
    if (thread_id == 0) return;

    const int worker_id = thread_id - 1;
    try {
        extract_view_of_local_subgraph_paths(local_subgraph_paths, thread_subgraph_indices,
                                             worker_id, thread_subgraph_paths);
        httplib::Client graph_file_client(graph_host_url.c_str());
        readin_local_subgraphs(thread_subgraph_paths, local_subgraphs, graph_file_client);
    } catch (const exception& error) {
        #pragma omp critical(arkg_startup_error)
        {
            if (!startup_failed) {
                std::fprintf(stderr, "Rank %d: failed to load subgraphs: %s\n", rank, error.what());
                startup_failed = true;
            }
        }
    }
}

void sync_startup_status_and_setup_query_endpoint(
    int rank, int query_port, httplib::Server& server, query_inbox& inbox,
    const query_embedding_config& embedding_config, bool& startup_failed) {
    // have only thread 0 (communicators) of each rank participate in checking wether startup failed
    if (omp_get_thread_num() == 0) {
        // check if any rank failed to start up
        int local_failure = startup_failed ? 1 : 0;
        int any_failure = 0;
        MPI_Allreduce(&local_failure, &any_failure, 1, MPI_INT, MPI_MAX,
                      MPI_COMM_WORLD);
        startup_failed = any_failure != 0;

        if (!startup_failed && rank == 0) {
            register_query_endpoints(server, inbox, embedding_config);
            if (!server.bind_to_port("127.0.0.1", query_port)) {
                startup_failed = true;
                std::fprintf(stderr, "Failed to bind the query server to port %d\n", query_port);
            }
        }

        // check if registering the query endpoint failed on rank 0
        local_failure = startup_failed ? 1 : 0;
        MPI_Bcast(&local_failure, 1, MPI_INT, 0, MPI_COMM_WORLD);
        startup_failed = local_failure != 0;
    }
}
