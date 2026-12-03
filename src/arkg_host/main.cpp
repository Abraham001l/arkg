#include "query_utilities.h"
#include <mpi.h>
#include <omp.h>
#include <httplib.h>
#include <charconv>
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <thread>

int main(int argc, char** argv) {
    // initial MPI setup
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) {
        std::fprintf(stderr, "MPI_THREAD_FUNNELED is unavailable\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }

    int world_size;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    if (argc != 5 && argc != 6) {
        if (rank == 0) {
            std::fprintf(stderr,
                         "Usage: %s <graph_host_url> <source_host_url> <query_port> <build_id>"
                         " [embedding_server_url]\n",
                         argv[0]);
        }
        MPI_Finalize();
        return 1;
    }
    string graph_host_url = argv[1];
    string source_host_url = argv[2];

    int query_port;
    const string_view port_value(argv[3]);
    const auto [port_end, port_error] = from_chars(
        port_value.data(), port_value.data() + port_value.size(), query_port);
    if (port_error != errc{} || port_end != port_value.data() + port_value.size() ||
        query_port < 1 || query_port > 65535) {
        if (rank == 0) {
            std::fprintf(stderr, "query_port must be an integer between 1 and 65535\n");
        }
        MPI_Finalize();
        return 1;
    }

    const string build_id = argv[4];
    query_embedding_config embedding_config;
    vector<string> global_subgraph_paths;
    int manifest_loaded = 1;
    if (rank == 0) {
        try {
            if (argc == 6) embedding_config.server_url = argv[5];
            httplib::Client graph_file_client(graph_host_url.c_str());
            string* model = embedding_config.server_url.empty() ? nullptr : &embedding_config.model;
            populate_subgraph_paths(graph_file_client, build_id, global_subgraph_paths, model);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "Failed to load build '%s': %s\n", build_id.c_str(), error.what());
            manifest_loaded = 0;
        }
    }

    // All ranks must know whether to proceed before they wait for shard paths.
    MPI_Bcast(&manifest_loaded, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!manifest_loaded) {
        MPI_Finalize();
        return 1;
    }

    vector<string> local_subgraph_paths;
    // distribute and receive subgraph paths to/from ranks
    if (rank == 0) {
        vector<size_t> rank_subgraph_indices;
        calc_rank_subgraph_indices(world_size, global_subgraph_paths.size(),
                                   rank_subgraph_indices);
        // distribute the subgraph paths to each rank
        distribute_subgraph_paths_to_ranks(global_subgraph_paths, rank_subgraph_indices,
                                            local_subgraph_paths, rank);
    } else {
        // receive subgraph paths from the master rank
        receive_subgraph_paths_from_master(local_subgraph_paths, 0);
    }

    const int requested_worker_count = static_cast<int>(local_subgraph_paths.size());
    const int requested_team_size = requested_worker_count + 1;

    vector<size_t> thread_subgraph_indices;
    local_query_gate gate;
    query_inbox inbox;
    httplib::Server server;
    thread server_thread;
    string startup_error;
    int worker_count = 0;
    bool startup_failed = false;

    omp_set_dynamic(0);
    #pragma omp parallel num_threads(requested_team_size) shared(worker_count, startup_failed, startup_error)
    {
        const int thread_id = omp_get_thread_num();

        // Divide the subgraphs among the workers OpenMP actually created.
        #pragma omp single
        {
            worker_count = omp_get_num_threads() - 1;
            if (worker_count == 0) {
                startup_failed = true;
                startup_error = "OpenMP did not create any graph worker thread";
            } else if (worker_count > 0) {
                calc_thread_subgraph_indices(worker_count, local_subgraph_paths.size(),
                                             thread_subgraph_indices);
                gate.worker_results.resize(static_cast<size_t>(worker_count));
            }
        }

        // have each thread load in their assigned subgraphs
        vector<graph> local_subgraphs;
        span<const string> thread_subgraph_paths;
        load_thread_subgraphs(thread_id, graph_host_url, local_subgraph_paths,
                              thread_subgraph_indices, thread_subgraph_paths,
                              local_subgraphs, startup_failed, startup_error);

        #pragma omp barrier
        sync_startup_status_and_setup_query_endpoint(
            rank, query_port, server, inbox, embedding_config, startup_failed, startup_error);
        #pragma omp barrier

        if (!startup_failed) {
            if (thread_id == 0) {
                if (rank == 0) server_thread = thread([&server] { server.listen_after_bind(); });
                run_query_coordinator(rank, source_host_url, gate,
                                      rank == 0 ? &inbox : nullptr);
            } else {
                run_graph_worker(static_cast<size_t>(thread_id - 1), rank,
                                 thread_subgraph_paths, local_subgraphs, gate);
            }
        }
    }

    // stopping rank 0 tread 0 query server if it was started
    if (server_thread.joinable()) {
        server.stop();
        server_thread.join();
    }
    if (startup_failed) {
        if (startup_error.empty()) {
            startup_error = "A different rank failed while starting the query host";
        }
        throw runtime_error(startup_error);
    }

    MPI_Finalize();
    return 0;
}
