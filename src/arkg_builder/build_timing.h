#pragma once

#include <chrono>
#include <cstddef>
#include <string>
#include <vector>

using build_clock = std::chrono::steady_clock;

inline double elapsed_seconds(build_clock::time_point start) {
    return std::chrono::duration<double>(build_clock::now() - start).count();
}

struct build_worker_timing {
    std::size_t chunk_count = 0;
    double chunking_seconds = 0;
    double embedding_request_seconds = 0;
};

struct build_timing {
    double elapsed_seconds = 0;
    double discovery_seconds = 0;
    double loading_seconds = 0;
    double distribution_seconds = 0;
    double wait_and_receive_seconds = 0;
    double parallel_region_seconds = 0;
    double adjacency_seconds = 0;
    double csr_seconds = 0;
    double save_seconds = 0;
    std::size_t document_count = 0;
    std::size_t document_bytes = 0;
    std::size_t chunk_count = 0;
    std::size_t neighbor_count = 0;
    std::vector<build_worker_timing> workers;
};

void write_build_report(const std::string& build_id, float threshold, const build_timing& timing,
                        int rank, int world_size);
