#pragma once
#include <httplib.h>
#include <nlohmann/json.hpp>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <span>
#include <vector>
#include <string>
using namespace std;

struct graph {
    vector<size_t> neighbors;
    vector<size_t> offsets;
    vector<float> embeddings;
    vector<size_t> doc_indices;
    vector<size_t> chunk_byte_offsets;
    vector<size_t> chunk_byte_lengths;
    vector<string> doc_paths;
};

void populate_subgraph_paths(httplib::Client& client, const string& build_id,
                             vector<string>& subgraph_paths, string* embedding_model);

void calc_rank_subgraph_indices(size_t world_size, size_t num_subgraphs, vector<size_t>& rank_subgraph_indices);

void distribute_subgraph_paths_to_ranks(const vector<string>& global_subgraph_paths,
                                        const vector<size_t>& rank_subgraph_indices,
                                        vector<string>& local_subgraph_paths, int my_rank);

void receive_subgraph_paths_from_master(vector<string>& local_subgraph_paths, int master_rank);

void calc_thread_subgraph_indices(size_t thread_count, size_t num_subgraphs, vector<size_t>& thread_subgraph_indices);

void extract_view_of_local_subgraph_paths(const vector<string>& local_subgraph_paths, const vector<size_t>& thread_subgraph_indices,
                                          int thread_id, span<const string>& thread_subgraph_paths);

void readin_local_subgraphs(span<const string> thread_subgraph_paths,
                            vector<graph>& local_subgraphs,
                            httplib::Client& graph_file_client);

void load_thread_subgraphs(int thread_id, const string& graph_host_url,
                           const vector<string>& local_subgraph_paths,
                           const vector<size_t>& thread_subgraph_indices,
                           span<const string>& thread_subgraph_paths,
                           vector<graph>& local_subgraphs,
                           bool& startup_failed, string& startup_error);

struct query_inbox {
    mutex sync_mutex;
    condition_variable query_ready;
    condition_variable response_ready;
    condition_variable request_slot_ready;
    string request;
    string response;
    bool request_waiting = false;
    bool request_in_progress = false;
    bool response_available = false;
};

struct query_request;

struct query_embedding_config {
    string server_url;
    string model;
};

struct local_query_gate {
    mutex sync_mutex;
    condition_variable query_ready;
    condition_variable workers_finished;
    shared_ptr<const query_request> request;
    size_t generation = 0;
    size_t completed_workers = 0;
    vector<nlohmann::json> worker_results;
};

// Every thread in the host's OpenMP team must call this function.
void sync_startup_status_and_setup_query_endpoint(
    int rank, int query_port, httplib::Server& server, query_inbox& inbox,
    const query_embedding_config& embedding_config, bool& startup_failed, string& startup_error);

void run_query_coordinator(int rank, const string& source_host_url,
                           local_query_gate& gate, query_inbox* inbox);

void run_graph_worker(size_t worker_id, int rank, span<const string> subgraph_paths,
                      vector<graph>& subgraphs, local_query_gate& gate);
