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
        verified = {}
        for query_id, entries in labels["queries"].items():
            passages = entries if isinstance(entries, list) else [entries]
            if passages and all(label["source_file"] in valid_sources for label in passages):
                verified[query_id] = [
                    dict(label, resolved_paths=valid_sources[label["source_file"]])
                    for label in passages
                ]
        return verified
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


def matches_passage(match, label, use_overlap):
    if Path(match["doc_path"]).resolve() not in label["resolved_paths"]:
        return False
    start, length = label["byte_offset"], label["byte_length"]
    match_start, match_length = match["byte_offset"], match["byte_length"]
    if use_overlap:
        overlap = min(start + length, match_start + match_length) - max(start, match_start)
        return 2 * overlap >= min(length, match_length)
    return 2 * start <= 2 * match_start + match_length < 2 * (start + length)


def rank_passage(label, candidates, use_overlap):
    rank = next((position for position, match in enumerate(candidates, start=1)
                 if matches_passage(match, label, use_overlap)), None)
    return {"title": label["title"], "rank": rank}


def summarize_evidence(questions, k):
    return {
        "k": k,
        "judged": len(questions),
        "hits": sum(bool(ranks) for ranks, _ in questions),
        "mrr": mean(1 / min(ranks) if ranks else 0 for ranks, _ in questions) if questions else None,
        "passages": sum(count for _, count in questions),
        "found_passages": sum(len(ranks) for ranks, _ in questions),
        "mean_recall": mean(len(ranks) / count for ranks, count in questions) if questions else None,
        "all_evidence_hits": sum(len(ranks) == count for ranks, count in questions),
    }


def add_query_statistics(report):
    queries = report["queries"]
    completed = [query for query in queries if "error" not in query and "response" in query]
    labels = verified_labels(report)
    top_k = report["top_k"]
    use_overlap = Path(report["query_set"]).stem == "hotpotqa-subset-eval"
    rows = []
    expected = []
    by_split = {}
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
        passages = labels.get(query.get("id"), [])
        if len(passages) == 1:
            label = passages[0]
            if (query.get("corpus_id") != label["corpus_id"] or
                    query.get("expected_title") != label["title"]):
                passages = []
        if passages:
            judged = [rank_passage(label, candidates[:top_k], use_overlap) for label in passages]
            if len(judged) == 1:
                results["expected_passage"] = judged[0]
            else:
                results["expected_passages"] = judged
            ranks = [passage["rank"] for passage in judged if passage["rank"] is not None]
            score = (ranks, len(judged))
            expected.append(score)
            if query.get("split"):
                by_split.setdefault(query["split"], []).append(score)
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
            **summarize_evidence(expected, top_k),
            "uses_overlap": use_overlap,
            "splits": [
                {"split": split, **summarize_evidence(scores, top_k)}
                for split, scores in by_split.items()
            ],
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
