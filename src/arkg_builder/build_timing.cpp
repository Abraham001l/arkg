#include "build_timing.h"

#include <mpi.h>
#include <nlohmann/json.hpp>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <utility>

namespace {

using nlohmann::json;

json rank_report(const build_timing& timing, int rank) {
    json stages = {
        {"parallel_region", timing.parallel_region_seconds},
        {"adjacency", timing.adjacency_seconds},
        {"csr", timing.csr_seconds},
        {"save_graph", timing.save_seconds},
    };
    if (rank == 0) {
        stages["discover_documents"] = timing.discovery_seconds;
        stages["load_documents"] = timing.loading_seconds;
        stages["distribute_documents"] = timing.distribution_seconds;
    } else {
        stages["wait_and_receive_documents"] = timing.wait_and_receive_seconds;
    }

    json workers = json::array();
    for (std::size_t thread_id = 0; thread_id < timing.workers.size(); ++thread_id) {
        const auto& worker = timing.workers[thread_id];
        workers.push_back({
            {"thread_id", thread_id},
            {"chunk_count", worker.chunk_count},
            {"chunking_seconds", worker.chunking_seconds},
            {"embedding_request_seconds", worker.embedding_request_seconds},
        });
    }

    return {
        {"rank", rank},
        {"elapsed_seconds", timing.elapsed_seconds},
        {"document_count", timing.document_count},
        {"document_bytes", timing.document_bytes},
        {"chunk_count", timing.chunk_count},
        {"neighbor_count", timing.neighbor_count},
        {"thread_count", timing.workers.size()},
        {"stages_seconds", std::move(stages)},
        {"workers", std::move(workers)},
    };
}

json gather_rank_reports(const std::string& local_report, int rank, int world_size) {
    const int local_size = static_cast<int>(local_report.size());
    std::vector<int> sizes(rank == 0 ? world_size : 0);
    MPI_Gather(&local_size, 1, MPI_INT, sizes.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<int> offsets(sizes.size());
    std::exclusive_scan(sizes.begin(), sizes.end(), offsets.begin(), 0);
    std::string gathered(std::accumulate(sizes.begin(), sizes.end(), 0), '\0');
    MPI_Gatherv(local_report.data(), local_size, MPI_CHAR, gathered.data(), sizes.data(),
                offsets.data(), MPI_CHAR, 0, MPI_COMM_WORLD);

    json reports = json::array();
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        const auto start = gathered.begin() + offsets[i];
        reports.push_back(json::parse(start, start + sizes[i]));
    }
    return reports;
}

} // namespace

void write_build_report(const std::string& build_id, float threshold, const build_timing& timing,
                        int rank, int world_size) {
    auto ranks = gather_rank_reports(rank_report(timing, rank).dump(), rank, world_size);
    if (rank != 0) return;

    const char* job_id = std::getenv("SLURM_JOB_ID");
    const auto directory = std::filesystem::path("build_reports") / (job_id ? job_id : build_id);
    std::filesystem::create_directories(directory);

    const json report = {
        {"format_version", 1},
        {"job_id", job_id ? json(job_id) : json(nullptr)},
        {"build_id", build_id},
        {"rank_count", world_size},
        {"threshold", threshold},
        {"graph_publication_seconds", timing.elapsed_seconds},
        {"ranks", std::move(ranks)},
    };

    const auto path = directory / "report.json";
    const auto temporary_path = directory / ".report.json.tmp";
    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.open(temporary_path, std::ios::binary);
    output << report.dump(2) << '\n';
    output.close();
    std::filesystem::rename(temporary_path, path);
    std::printf("Build report: %s\n", path.c_str());
}
