#include "startup_utilities.h"
#include <charconv>
#include <cstdio>
#include <exception>
#include <string_view>

bool parse_host_options(int argc, char** argv, int rank, host_options& options) {
    if (argc != 5 && argc != 6) {
        if (rank == 0) {
            std::fprintf(stderr,
                         "Usage: %s <graph_host_url> <source_host_url> <query_port> <build_id>"
                         " [embedding_server_url]\n",
                         argv[0]);
        }
        return false;
    }

    const std::string_view port(argv[3]);
    const auto [end, error] = std::from_chars(port.data(), port.data() + port.size(), options.query_port);
    if (error != std::errc{} || end != port.data() + port.size() ||
        options.query_port < 1 || options.query_port > 65535) {
        if (rank == 0) {
            std::fprintf(stderr, "query_port must be an integer between 1 and 65535\n");
        }
        return false;
    }

    options.graph_host_url = argv[1];
    options.source_host_url = argv[2];
    options.build_id = argv[4];
    if (argc == 6) options.embedding.server_url = argv[5];
    return true;
}

bool load_build_manifest(host_options& options, std::vector<std::string>& subgraph_paths) {
    try {
        httplib::Client client(options.graph_host_url.c_str());
        std::string* model = options.embedding.server_url.empty() ? nullptr : &options.embedding.model;
        populate_subgraph_paths(client, options.build_id, subgraph_paths, model);
        return true;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Failed to load build '%s': %s\n",
                     options.build_id.c_str(), error.what());
        return false;
    }
}
