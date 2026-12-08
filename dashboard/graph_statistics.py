"""Analyze a saved build from the repository root on the Slurm batch node."""

import json
import mmap
import re
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from dashboard.cluster import REPORT_ROOTS, graph_manifest_path, read_indices, read_json, recorded_build


@contextmanager
def map_neighbors(path, count):
    # CSR files contain little-endian uint64 values. Map the largest array on
    # little-endian hosts so analyzing a shard does not allocate another copy.
    if count == 0:
        yield ()
    elif sys.byteorder != "little":
        yield read_indices(path, count)
    else:
        with path.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            with memoryview(mapped).cast("Q") as values:
                yield values


def inspect_components(offsets, neighbors, documents):
    visited = bytearray(len(documents))
    cross_file_nodes = bytearray(len(documents))
    cross_file_edges = 0
    sizes = Counter()
    for node in range(len(documents)):
        if visited[node]:
            continue
        visited[node] = 1
        pending = [node]
        size = 0
        while pending:
            current = pending.pop()
            size += 1
            for index in range(offsets[current], offsets[current + 1]):
                neighbor = neighbors[index]
                if current < neighbor and documents[current] != documents[neighbor]:
                    cross_file_edges += 1
                    cross_file_nodes[current] = 1
                    cross_file_nodes[neighbor] = 1
                if not visited[neighbor]:
                    visited[neighbor] = 1
                    pending.append(neighbor)
        sizes[size] += 1
    return sizes, cross_file_edges, sum(cross_file_nodes)


def degree_at(ordered_degrees, position):
    for degree, count in ordered_degrees:
        position -= count
        if position <= 0:
            return degree


def histogram(counts, by_component_size=False):
    bins = Counter()
    for value, count in counts.items():
        first = 1 << (value.bit_length() - 1) if value else 0
        bins[first] += value * count if by_component_size else count
    return [
        {"range": str(first) if first < 2 else f"{first}-{2 * first - 1}", "chunks": count}
        for first, count in sorted(bins.items())
    ]


def percent(count, total):
    return 100 * count / total if total else None


def structure_metrics(degrees, components, nodes, edges, possible_edges):
    ordered = sorted(degrees.items())
    return {
        "possible_edges": possible_edges,
        "density": edges / possible_edges if possible_edges else 0,
        "average_degree": 2 * edges / nodes if nodes else 0,
        "median_degree": (degree_at(ordered, (nodes + 1) // 2) + degree_at(ordered, nodes // 2 + 1)) / 2
                         if nodes else None,
        "p95_degree": degree_at(ordered, (95 * nodes + 99) // 100) if nodes else None,
        "max_degree": ordered[-1][0] if nodes else None,
        "isolates": degrees[0],
        "isolates_pct": percent(degrees[0], nodes),
        "components": sum(components.values()),
        "largest_component_size": max(components, default=0),
        "degree_histogram": histogram(degrees),
        "component_size_histogram": histogram(components, by_component_size=True),
    }


def storage_metrics(csr_bytes, embedding_bytes, metadata_bytes, nodes):
    return {
        "csr_bytes": csr_bytes,
        "embedding_bytes": embedding_bytes,
        "metadata_bytes": metadata_bytes,
        "total_bytes": csr_bytes + embedding_bytes + metadata_bytes,
        "csr_bytes_per_chunk": csr_bytes / nodes if nodes else None,
    }


def cross_file_metrics(edges, cross_edges, cross_nodes, eligible_nodes):
    return {
        "cross_file_edges": cross_edges,
        "cross_file_edge_pct": percent(cross_edges, edges) if eligible_nodes else None,
        "cross_file_chunks": cross_nodes,
        "cross_file_eligible_chunks": eligible_nodes,
        "cross_file_coverage_pct": percent(cross_nodes, eligible_nodes),
    }


def analyze_shard(build_dir, shard, files):
    if not re.fullmatch(r"shard-\d+", shard["id"]):
        raise ValueError(f"Unexpected shard ID {shard['id']!r}")
    directory = build_dir / "shards" / shard["id"]
    nodes, entries = shard["node_count"], shard["neighbor_count"]
    offset_path = directory / files["offsets"]
    neighbor_path = directory / files["neighbors"]
    offsets = read_indices(offset_path, nodes + 1)
    documents = read_indices(directory / files["doc_indices"], nodes)
    degrees = Counter(offsets[node + 1] - offsets[node] for node in range(nodes))
    with map_neighbors(neighbor_path, entries) as neighbors:
        components, cross_edges, cross_nodes = inspect_components(offsets, neighbors, documents)

    has_multiple_files = shard["document_count"] > 1
    stats = {
        **shard,
        "edges": entries // 2,
        **structure_metrics(degrees, components, nodes, entries // 2, nodes * (nodes - 1) // 2),
        "largest_component_pct": percent(max(components, default=0), nodes),
        **cross_file_metrics(entries // 2, cross_edges, cross_nodes, nodes if has_multiple_files else 0),
        **storage_metrics(
            offset_path.stat().st_size + neighbor_path.stat().st_size,
            (directory / files["embeddings"]).stat().st_size,
            sum((directory / filename).stat().st_size for key, filename in files.items()
                if key not in {"offsets", "neighbors", "embeddings"}),
            nodes,
        ),
    }
    return stats, degrees, components


def analyze_graph(manifest_path):
    manifest = read_json(manifest_path)
    shards = []
    all_degrees, all_components = Counter(), Counter()
    for shard in manifest["shards"]:
        stats, degrees, components = analyze_shard(manifest_path.parent, shard, manifest["files"])
        shards.append(stats)
        all_degrees.update(degrees)
        all_components.update(components)

    counts = {
        key: sum(shard[key] for shard in shards)
        for key in ("node_count", "document_count", "edges", "possible_edges", "cross_file_edges",
                    "cross_file_chunks", "cross_file_eligible_chunks", "csr_bytes",
                    "embedding_bytes", "metadata_bytes")
    }
    nodes, edges = counts["node_count"], counts["edges"]
    summary = {
        **counts,
        **structure_metrics(all_degrees, all_components, nodes, edges, counts["possible_edges"]),
        **cross_file_metrics(edges, counts["cross_file_edges"], counts["cross_file_chunks"],
                             counts["cross_file_eligible_chunks"]),
        **storage_metrics(counts["csr_bytes"], counts["embedding_bytes"],
                          counts["metadata_bytes"] + manifest_path.stat().st_size, nodes),
    }
    return {"format_version": 1, "summary": summary, "shards": shards}


def update_build_report(job_id):
    if not re.fullmatch(r"[0-9]{1,18}", job_id):
        raise ValueError("Expected a numeric Slurm job ID")
    path = REPORT_ROOTS["build"] / job_id / "report.json"
    report = read_json(path) or {"job_id": job_id}
    build_id = report.get("build_id") or recorded_build(job_id)
    manifest_path = graph_manifest_path(build_id)
    if manifest_path is None:
        raise ValueError(f"No saved graph manifest for job {job_id}")

    start = perf_counter()
    statistics = analyze_graph(manifest_path)
    statistics["analysis_seconds"] = perf_counter() - start
    report.update(build_id=build_id, graph_statistics=statistics)

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            json.dump(report, output, indent=2)
            output.write("\n")
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Graph statistics: {path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 -B -m dashboard.graph_statistics <slurm_job_id>")
    try:
        update_build_report(sys.argv[1])
    except (OSError, ValueError, EOFError) as error:
        raise SystemExit(f"Graph statistics failed: {error}") from error
