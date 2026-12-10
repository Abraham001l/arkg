#include "query_utilities.h"
#include "startup_utilities.h"
#include <mpi.h>
#include <omp.h>
#include <httplib.h>
#include <cstdio>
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

    host_options options{};
    if (!parse_host_options(argc, argv, rank, options)) {
        MPI_Finalize();
        return 1;
    }

    vector<string> global_subgraph_paths;
    int manifest_loaded = 1;
    if (rank == 0) manifest_loaded = load_build_manifest(options, global_subgraph_paths);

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
    bool startup_failed = false;

    omp_set_dynamic(0);
    #pragma omp parallel num_threads(requested_team_size)
    {
        const int thread_id = omp_get_thread_num();

        // Divide the subgraphs among the workers OpenMP actually created.
        #pragma omp single
        {
            const int worker_count = omp_get_num_threads() - 1;
            if (worker_count > 0) {
                calc_thread_subgraph_indices(worker_count, local_subgraph_paths.size(),
                                             thread_subgraph_indices);
                gate.worker_results.resize(static_cast<size_t>(worker_count));
            } else {
                std::fprintf(stderr, "Rank %d: no OpenMP workers available to load subgraphs\n", rank);
                startup_failed = true;
            }
        }

        // have each thread load in their assigned subgraphs
        vector<graph> local_subgraphs;
        span<const string> thread_subgraph_paths;
        load_thread_subgraphs(thread_id, rank, options.graph_host_url, local_subgraph_paths,
                              thread_subgraph_indices, thread_subgraph_paths,
                              local_subgraphs, startup_failed);

        #pragma omp barrier
        sync_startup_status_and_setup_query_endpoint(
            rank, options.query_port, server, inbox, options.embedding, startup_failed);
        #pragma omp barrier

        if (!startup_failed) {
            if (thread_id == 0) {
                if (rank == 0) server_thread = thread([&server] { server.listen_after_bind(); });
                run_query_coordinator(rank, options.source_host_url, gate,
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
    MPI_Finalize();
    return startup_failed ? 1 : 0;
}
