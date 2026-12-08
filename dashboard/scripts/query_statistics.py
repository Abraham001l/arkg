"""Summarize saved query results after measuring the query batch."""

import hashlib
import json
import re
import sys
from math import ceil
from pathlib import Path
from statistics import mean, median
from tempfile import NamedTemporaryFile


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified_labels(report):
    build_id = report["build_id"]
    if not re.fullmatch(r"build-[A-Za-z0-9]+", build_id):
        return {}
    query_set = Path(report["query_set"]).stem
    label_path = Path("query_sets") / f"{query_set}.judgments.json"
    if not label_path.is_file():
        return {}

    try:
        labels = read_json(label_path)
        if labels["version"] != 1:
            return {}
        roots = (Path("graph_builds"), Path("storage/.arkg-graphs"))
        build_dir = next((root / build_id for root in roots
                          if (root / build_id / "manifest.json").is_file()), None)
        if build_dir is None:
            return {}
        manifest = read_json(build_dir / "manifest.json")
        if manifest.get("chunk_offsets") != "document_extracted_text_bytes":
            return {}

        indexed_paths = set()
        for shard in manifest["shards"]:
            indexed_paths.update(Path(path).resolve() for path in read_json(
                build_dir / shard["path"] / manifest["files"]["doc_paths"]))

        valid_sources = {}
        datasets = Path("datasets").resolve()
        aliases = labels.get("source_aliases", {})
        for name, digest in labels["sources"].items():
            for candidate in [name, *aliases.get(name, [])]:
                path = Path(candidate).resolve()
                if path in indexed_paths and path.is_relative_to(datasets) and path.is_file():
                    with path.open("rb") as source:
                        if hashlib.file_digest(source, "sha256").hexdigest() == digest:
                            valid_sources.setdefault(name, set()).add(path)
        return {
            query_id: dict(label, resolved_paths=valid_sources[label["source_file"]])
            for query_id, label in labels["queries"].items()
            if label["source_file"] in valid_sources
        }
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def span_key(match):
    return match["doc_path"], match["byte_offset"], match["byte_length"]


def ranked_candidates(shards):
    matches = [match for shard in shards for match in shard["matches"]]
    ordered = sorted(matches, key=lambda match: (-match["similarity"], span_key(match)))
    seen = set()
    unique = []
    for match in ordered:
        key = span_key(match)
        if key not in seen:
            seen.add(key)
            unique.append(match)
    return len(matches), unique


def expected_passage_rank(query, label, candidates, k):
    if (label is None or query.get("corpus_id") != label["corpus_id"] or
            query.get("expected_title") != label["title"]):
        return None

    start = label["byte_offset"]
    end = start + label["byte_length"]
    rank = next((
        position for position, match in enumerate(candidates[:k], start=1)
        if (Path(match["doc_path"]).resolve() in label["resolved_paths"] and
            2 * start <= 2 * match["byte_offset"] + match["byte_length"] < 2 * end)
    ), None)
    return {"title": label["title"], "rank": rank}


def add_query_statistics(report):
    queries = report["queries"]
    completed = [query for query in queries if "error" not in query and "response" in query]
    labels = verified_labels(report)
    top_k = report["top_k"]
    rows = []
    expected = []
    for query in completed:
        shards = query["response"]["results"]
        raw_count, candidates = ranked_candidates(shards)
        results = {
            "matches": raw_count,
            "unique_spans": len(candidates),
            "source_files": len({match["doc_path"] for match in candidates}),
            "source_bytes": sum(match["byte_length"] for match in candidates),
            "shards_with_matches": sum(bool(shard["matches"]) for shard in shards),
            "shards_returned": len(shards),
            "top_similarity": candidates[0]["similarity"] if candidates else None,
        }
        judged = expected_passage_rank(query, labels.get(query.get("id")), candidates, top_k)
        if judged is not None:
            results["expected_passage"] = judged
            expected.append(judged["rank"])
        query["retrieval_statistics"] = results
        rows.append(results)

    latencies = sorted(query["elapsed_seconds"] for query in completed if "elapsed_seconds" in query)
    similarity = [row["top_similarity"] for row in rows if row["top_similarity"] is not None]
    batch_seconds = report.get("queries_elapsed_seconds")
    report["query_statistics"] = {
        "format_version": 1,
        "requested": report.get("query_count", report.get("requested_query_count") or len(queries)),
        "attempted": len(queries),
        "completed": len(completed),
        "failed": sum("error" in query for query in queries),
        "queries_with_matches": sum(row["matches"] > 0 for row in rows),
        "queries_without_matches": sum(row["matches"] == 0 for row in rows),
        "latency_samples": len(latencies),
        "p95_latency_seconds": latencies[ceil(0.95 * len(latencies)) - 1] if latencies else None,
        "completed_queries_per_second": len(completed) / batch_seconds if batch_seconds else None,
        "mean_matches": mean(row["matches"] for row in rows) if rows else None,
        "mean_source_files": mean(row["source_files"] for row in rows) if rows else None,
        "duplicate_spans": sum(row["matches"] - row["unique_spans"] for row in rows),
        "median_top_similarity": median(similarity) if similarity else None,
        "labeled_passages": {
            "k": top_k,
            "judged": len(expected),
            "hits": sum(rank is not None for rank in expected),
            "mrr": mean(1 / rank if rank is not None else 0 for rank in expected) if expected else None,
        },
    }


def write_query_report(path, report):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            json.dump(report, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or not re.fullmatch(r"[0-9]{1,18}", sys.argv[1]):
        raise SystemExit("Usage: python3 -B dashboard/scripts/query_statistics.py <slurm_job_id>")
    path = Path("query_reports") / sys.argv[1] / "report.json"
    report = read_json(path)
    add_query_statistics(report)
    write_query_report(path, report)
    print(f"Query statistics: {path}")
