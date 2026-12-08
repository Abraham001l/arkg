#include <cstdio>
#include <cstdlib>
#include <mpi.h>
#include "build_timing.h"
#include "doc_utilities.h"
#include "embedding_utilities.h"
#include "graph_utilities.h"
#include <omp.h>
#include <httplib.h>
using namespace std;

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

    if (argc != 3) {
        if (rank == 0) {
            std::fprintf(stderr, "Usage: %s <source_host_url> <graph_host_url>\n", argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    const auto build_start = build_clock::now();
    build_timing timing;
    docs_container local_docs{};
    if (rank == 0) {
        httplib::Client client(argv[1]);
        docs_container global_docs{};

        vector<string> doc_paths;
        const auto discovery_start = build_clock::now();
        crawl_dir(client, doc_paths);
        timing.discovery_seconds = elapsed_seconds(discovery_start);

        const auto loading_start = build_clock::now();
        populate_docs_container(client, global_docs, doc_paths);
        timing.loading_seconds = elapsed_seconds(loading_start);

        const auto distribution_start = build_clock::now();
        calc_offsets(global_docs, world_size);
        distribute_docs_to_ranks(global_docs, local_docs, world_size, rank);
        timing.distribution_seconds = elapsed_seconds(distribution_start);
    } else {
        const auto receive_start = build_clock::now();
        receive_docs_from_master(local_docs, 0);
        timing.wait_and_receive_seconds = elapsed_seconds(receive_start);
    }

    const int thread_count = omp_get_num_procs();

    // global trackers
    vector<float> embeddings;
    vector<size_t> chunk_sizes;
    vector<size_t> doc_indices;
    vector<size_t> chunk_byte_offsets;
    vector<size_t> chunk_byte_lengths;

    // starting the parallel chunking and embedding process
    omp_set_dynamic(0);
    const auto parallel_start = build_clock::now();
    #pragma omp parallel num_threads(thread_count)
    {
        #pragma omp single
        {
            const int team_size = omp_get_num_threads();
            calc_offsets(local_docs, team_size);
            chunk_sizes.resize(team_size);
            timing.workers.resize(team_size);
        }

        const int thread_id = omp_get_thread_num();

        vector<string_view> chunks;
        vector<size_t> local_doc_indices;
        vector<size_t> local_chunk_byte_offsets;
        vector<size_t> local_chunk_byte_lengths;
        auto& worker_timing = timing.workers[thread_id];
        const auto chunking_start = build_clock::now();
        chunk_memory(local_docs, thread_id, chunks, local_doc_indices,
                     local_chunk_byte_offsets, local_chunk_byte_lengths);
        worker_timing.chunking_seconds = elapsed_seconds(chunking_start);
        worker_timing.chunk_count = chunks.size();
        chunk_sizes[thread_id] = chunks.size();

        // Allocate the shared embeddings and chunk metadata after all counts are ready.
        #pragma omp barrier
        #pragma omp single
        {
            resize_embeddings(embeddings, chunk_sizes, 384);
            resize_doc_indices(doc_indices, chunk_sizes);
            resize_chunk_byte_offsets(chunk_byte_offsets, chunk_sizes);
            resize_chunk_byte_lengths(chunk_byte_lengths, chunk_sizes);
        }
        #pragma omp barrier

        // Copy each thread's metadata into the same chunk order as its embeddings.
        copy_local_doc_indices_to_global(doc_indices, local_doc_indices, chunk_sizes, thread_id);
        copy_local_chunk_byte_offsets_to_global(chunk_byte_offsets, local_chunk_byte_offsets,
                                                chunk_sizes, thread_id);
        copy_local_chunk_byte_lengths_to_global(chunk_byte_lengths, local_chunk_byte_lengths,
                                                chunk_sizes, thread_id);

        // getting the thread-specific span of embeddings
        span<float> thread_embeddings;
        create_thread_embeddings_span(embeddings, chunk_sizes, 384, thread_id, thread_embeddings);

        // embedding the chunks
        const auto embedding_start = build_clock::now();
        embed_chunks(chunks, thread_embeddings);
        worker_timing.embedding_request_seconds = elapsed_seconds(embedding_start);
    }
    timing.parallel_region_seconds = elapsed_seconds(parallel_start);

    // building adjacency matrix from embeddings
    constexpr float threshold = 0.8f;
    matrix_rep_adjacency adj;
    const auto adjacency_start = build_clock::now();
    build_adjacency(adj, embeddings, threshold);
    timing.adjacency_seconds = elapsed_seconds(adjacency_start);

    // building CSR graph from adjacency matrix
    csr_graph csr;
    const auto csr_start = build_clock::now();
    build_csr(csr, adj);
    timing.csr_seconds = elapsed_seconds(csr_start);

    // saving the graph to the file host
    try {
        const auto save_start = build_clock::now();
        const string build_id = save_graph(csr, embeddings, local_docs, doc_indices,
                                          chunk_byte_offsets, chunk_byte_lengths, argv[2], threshold);
        const auto saved_at = build_clock::now();
        timing.save_seconds = chrono::duration<double>(saved_at - save_start).count();
        timing.elapsed_seconds = chrono::duration<double>(saved_at - build_start).count();
        timing.document_count = local_docs.doc_sizes.size();
        timing.document_bytes = local_docs.doc_mem.size();
        timing.chunk_count = doc_indices.size();
        timing.neighbor_count = csr.neighbors.size();

        if (rank == 0) printf("Saved graph build %s\n", build_id.c_str());
        write_build_report(build_id, threshold, timing, rank, world_size);
    } catch (const std::exception& error) {
        fprintf(stderr, "Rank %d: %s\n", rank, error.what());
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }

    // Enable the CSR dump when inspecting a small graph.
    if (std::getenv("ARKG_PRINT_CSR")) {
        for (size_t i = 0; i < csr.offsets.size() - 1; ++i) {
            printf("Node %zu: ", i);
            for (size_t j = csr.offsets[i]; j < csr.offsets[i + 1]; ++j) {
                printf("%zu ", csr.neighbors[j]);
            }
            printf("\n");
        }
    }

    MPI_Finalize();
}
