import json
import os
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


BUILD_ID = "build-SaYbIz"
QUERY_SET = Path("query_sets/hotpotqa-smoke.jsonl")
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


def submit_query(query_url, text):
    request = Request(
        f"{query_url}/query/text",
        data=json.dumps({"text": text, "top_k": TOP_K}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=QUERY_TIMEOUT) as response:
            return json.load(response)
    except HTTPError as error:
        with error:
            message = error.read(4096).decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code}: {message}") from error


def run_queries(queries, query_url, records):
    for query in queries:
        record = dict(query)
        records.append(record)
        start = time.perf_counter()
        try:
            result = submit_query(query_url, query["text"])
            record["response"] = result
            shards = result["results"]
            if not shards or any("error" in shard for shard in shards):
                raise RuntimeError("One or more shards failed to return matches")
        except Exception as error:
            record["error"] = str(error)
            raise
        finally:
            record["elapsed_seconds"] = time.perf_counter() - start


def run_experiment(run_dir, host_ip, report):
    graph_root = Path("storage/.arkg-graphs")
    manifest_path = graph_root / BUILD_ID / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report["embedding_model"] = manifest["embedding_model"]
    with QUERY_SET.open(encoding="utf-8") as source:
        queries = [json.loads(line) for line in source if line.strip()]
    if not queries:
        raise ValueError(f"No queries found in {QUERY_SET}")
    report["query_count"] = len(queries)

    graph_url = f"http://{host_ip}:{GRAPH_PORT}"
    source_url = f"http://{host_ip}:18084"
    query_url = f"http://127.0.0.1:{QUERY_PORT}"
    manifest_query = urlencode({"path": f"{BUILD_ID}/manifest.json"})

    with ExitStack() as services:
        start = time.perf_counter()
        graph_host = start_service(services, run_dir, "graph-file-host",
                                   ["./build/file_host", str(graph_root), str(GRAPH_PORT), host_ip])
        wait_until_ready(graph_host, "graph-file-host", f"{graph_url}/get_file?{manifest_query}")
        report["startup_seconds"]["graph_file_host"] = time.perf_counter() - start

        start = time.perf_counter()
        embedding_host = start_service(services, run_dir, "llama-server", [
            "bash", "scripts/run_llama_server.sh", "--n-gpu-layers", "99", "--threads", "4",
        ])
        wait_until_ready(embedding_host, "llama-server", f"{EMBEDDING_URL}/health")
        report["startup_seconds"]["embedding_server"] = time.perf_counter() - start

        start = time.perf_counter()
        query_host = start_service(services, run_dir, "arkg-host", [
            "mpirun", "--mca", "osc", "^ucx", "-np", "2",
            "--host", "alien1,alien2", "--map-by", "ppr:1:node", "--bind-to", "none",
            "./build/arkg_host", graph_url, source_url, str(QUERY_PORT), BUILD_ID, EMBEDDING_URL,
        ])
        # The listener starts after all shards are loaded. GET / has no route.
        wait_until_ready(query_host, "arkg-host", query_url + "/", expected_status=404)
        report["startup_seconds"]["query_host"] = time.perf_counter() - start

        run_queries(queries, query_url, report["queries"])


def main(host_ip):
    job_id = os.environ["SLURM_JOB_ID"]
    run_dir = Path("storage/query-runs") / job_id
    run_dir.mkdir(parents=True)
    report = {
        "job_id": job_id,
        "build_id": BUILD_ID,
        "query_set": str(QUERY_SET),
        "top_k": TOP_K,
        "status": "failed",
        "startup_seconds": {},
        "queries": [],
    }
    try:
        run_experiment(run_dir, host_ip, report)
        report["status"] = "completed"
    except (Exception, KeyboardInterrupt) as error:
        report["error"] = str(error) or type(error).__name__
        print(f"Query run failed: {report['error']}", file=sys.stderr)
    finally:
        path = run_dir / "report.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Query report: {path}")
    return 0 if report["status"] == "completed" else 1


def handle_sigterm(signum, frame):
    raise InterruptedError("Slurm terminated the query job")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, handle_sigterm)
    sys.exit(main(sys.argv[1]))
