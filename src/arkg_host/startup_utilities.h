#pragma once

#include "query_utilities.h"
#include <string>
#include <vector>

struct host_options {
    std::string graph_host_url;
    std::string source_host_url;
    int query_port;
    std::string build_id;
    query_embedding_config embedding;
};

bool parse_host_options(int argc, char** argv, int rank, host_options& options);
bool load_build_manifest(host_options& options, std::vector<std::string>& subgraph_paths);
