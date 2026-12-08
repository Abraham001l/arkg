import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

if __package__:
    from .query_statistics import add_query_statistics, write_query_report
else:
    from query_statistics import add_query_statistics, write_query_report


BUILD_ID = "build-SaYbIz"
QUERY_SET = "hotpotqa-smoke"
QUERY_SET_NAMES = (QUERY_SET, "hotpotqa-subset-eval")
TOP_K = 3
GRAPH_PORT = 18085
QUERY_PORT = 18083
EMBEDDING_URL = "http://127.0.0.1:8080"
STARTUP_TIMEOUT = 90
QUERY_TIMEOUT = 60


def stop_process(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
    except ProcessLookupError:
        process.wait()


def start_service(services, run_dir, name, command):
    with (run_dir / f"{name}.log").open("w") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
    services.callback(stop_process, process)
    return process


def wait_until_ready(process, name, url, expected_status=200):
    deadline = time.monotonic() + STARTUP_TIMEOUT
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"{name} exited with status {process.returncode}. See {name}.log")
        try:
            with urlopen(url, timeout=1) as response:
                if response.status == expected_status:
                    return
        except HTTPError as error:
            with error:
                if error.code == expected_status:
                    return
        except OSError:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"{name} did not become ready within {STARTUP_TIMEOUT} seconds")


def read_server_timing(header):
    timings = {}
    for entry in header.split(","):
        match = re.fullmatch(r"(embedding|slot_wait|retrieval);dur=(\d+(?:\.\d+)?)", entry.strip())
        if match:
            name, milliseconds = match.groups()
            timings[name] = float(milliseconds) / 1000
    return timings


def submit_query(query_url, text, top_k):
    request = Request(
        f"{query_url}/query/text",
        data=json.dumps({"text": text, "top_k": top_k, "timing": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=QUERY_TIMEOUT) as response:
            timings = read_server_timing(response.headers.get("Server-Timing", ""))
            return json.load(response), timings
    except HTTPError as error:
        with error:
            message = error.read(4096).decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code}: {message}") from error


def run_queries(queries, query_url, records, top_k):
    for query in queries:
        record = dict(query)
        records.append(record)
        start = time.perf_counter()
        try:
            result, timings = submit_query(query_url, query["text"], top_k)
            record["response"] = result
            if timings:
                record["server_timing_seconds"] = timings
            shards = result["results"]
            if not shards or any("error" in shard for shard in shards):
                raise RuntimeError("One or more shards failed to return matches")
        except Exception as error:
            record["error"] = str(error)
            raise
        finally:
            record["elapsed_seconds"] = time.perf_counter() - start


def run_experiment(run_dir, host_ip, report, build_id, count, top_k):
    if not re.fullmatch(r"build-[A-Za-z0-9]+", build_id):
        raise ValueError("Invalid graph build ID")
    if not 1 <= top_k <= 20:
        raise ValueError("top-k must be between 1 and 20")
    graph_root = Path("graph_builds")
    manifest_path = graph_root / build_id / "manifest.json"
    legacy_root = Path("storage/.arkg-graphs")
    legacy_manifest = legacy_root / build_id / "manifest.json"
    if not manifest_path.is_file() and legacy_manifest.is_file():
        graph_root, manifest_path = legacy_root, legacy_manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report["embedding_model"] = manifest["embedding_model"]
    query_file = Path(report["query_set"])
    with query_file.open(encoding="utf-8") as source:
        queries = [json.loads(line) for line in source if line.strip()]
    if not queries:
        raise ValueError(f"No queries found in {query_file}")
    if count is not None:
        if not 1 <= count <= len(queries):
            raise ValueError(f"Query count must be between 1 and {len(queries)}")
        queries = queries[:count]
    report["query_count"] = len(queries)

    graph_url = f"http://{host_ip}:{GRAPH_PORT}"
    source_url = f"http://{host_ip}:18084"
    query_url = f"http://127.0.0.1:{QUERY_PORT}"
    manifest_query = urlencode({"path": f"{build_id}/manifest.json"})

    with ExitStack() as services:
        start = time.perf_counter()
        graph_host = start_service(services, run_dir, "graph-file-host",
                                   ["./build/file_host", str(graph_root), str(GRAPH_PORT), host_ip])
        wait_until_ready(graph_host, "graph-file-host", f"{graph_url}/get_file?{manifest_query}")
        report["startup_seconds"]["graph_file_host"] = time.perf_counter() - start

        start = time.perf_counter()
        embedding_host = start_service(services, run_dir, "llama-server", [
            "./llama.cpp/build/bin/llama-server",
            "--model", "./models/bge-small-en-v1.5-q8_0.gguf",
            "--embedding", "--host", "127.0.0.1", "--port", "8080", "--parallel", "8",
            "--n-gpu-layers", "99", "--threads", "4",
        ])
        wait_until_ready(embedding_host, "llama-server", f"{EMBEDDING_URL}/health")
        report["startup_seconds"]["embedding_server"] = time.perf_counter() - start

        start = time.perf_counter()
        query_host = start_service(services, run_dir, "arkg-host", [
            "mpirun", "--mca", "osc", "^ucx", "-np", "2",
            "--host", "alien1,alien2", "--map-by", "ppr:1:node", "--bind-to", "none",
            "./build/arkg_host", graph_url, source_url, str(QUERY_PORT), build_id, EMBEDDING_URL,
        ])
        # The listener starts after all shards are loaded. GET / has no route.
        wait_until_ready(query_host, "arkg-host", query_url + "/", expected_status=404)
        report["startup_seconds"]["query_host"] = time.perf_counter() - start

        start = time.perf_counter()
        try:
            run_queries(queries, query_url, report["queries"], top_k)
        finally:
            report["queries_elapsed_seconds"] = time.perf_counter() - start


def main(host_ip, build_id=BUILD_ID, count=None, top_k=TOP_K, query_set=QUERY_SET):
    job_id = os.environ["SLURM_JOB_ID"]
    run_dir = Path("query_reports") / job_id
    run_dir.mkdir(parents=True)
    report = {
        "job_id": job_id,
        "build_id": build_id,
        "query_set": f"query_sets/{query_set}.jsonl",
        "top_k": top_k,
        "requested_query_count": count,
        "status": "failed",
        "startup_seconds": {},
        "queries": [],
    }
    try:
        run_experiment(run_dir, host_ip, report, build_id, count, top_k)
        report["status"] = "completed"
    except (Exception, KeyboardInterrupt) as error:
        report["error"] = str(error) or type(error).__name__
        print(f"Query run failed: {report['error']}", file=sys.stderr)
    finally:
        path = run_dir / "report.json"
        add_query_statistics(report)
        write_query_report(path, report)
        print(f"Query report: {path}")
    return 0 if report["status"] == "completed" else 1


def handle_sigterm(signum, frame):
    raise InterruptedError("Slurm terminated the query job")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, handle_sigterm)
    parser = argparse.ArgumentParser()
    parser.add_argument("host_ip")
    parser.add_argument("build_id", nargs="?", default=BUILD_ID)
    parser.add_argument("count", type=int, nargs="?")
    parser.add_argument("top_k", type=int, nargs="?", default=TOP_K)
    parser.add_argument("query_set", nargs="?", default=QUERY_SET, choices=QUERY_SET_NAMES)
    args = parser.parse_args()
    sys.exit(main(args.host_ip, args.build_id, args.count, args.top_k, args.query_set))
