"""Fixed Slurm operations. Also runnable over SSH with the repo as cwd."""

import array
import getpass
import json
import re
import subprocess
import sys
from pathlib import Path


GRAPH_ROOTS = (Path("graph_builds"), Path("storage/.arkg-graphs"))
REPORT_ROOTS = {"build": Path("build_reports"), "query": Path("query_reports")}
SCRIPT_ROOT = Path("dashboard/scripts")
LEGACY_SCRIPT_ROOT = Path("scripts/dashboard_slurm_control")
if not SCRIPT_ROOT.is_dir():
    # The localhost dashboard can connect to an older Alien checkout over SSH.
    SCRIPT_ROOT = LEGACY_SCRIPT_ROOT
DEFAULT_QUERY_SET = "hotpotqa-smoke"
QUERY_SET_LABELS = {
    DEFAULT_QUERY_SET: "HotpotQA smoke test",
    "hotpotqa-subset-eval": "HotpotQA subset evaluation",
}
DEFAULT_BUILD = "build-SaYbIz"
JOB_NAMES = {"build": "arkg-build", "query": "arkg-query"}
ACTIVE = {"PENDING", "CONFIGURING", "RUNNING", "COMPLETING", "SUSPENDED", "RESIZING"}
BUILD_ID = re.compile(r"build-[A-Za-z0-9]+")


def run(command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=12)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"{command[0]} exited with {result.returncode}")
    return result.stdout


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def read_log(kind, job_id):
    path = REPORT_ROOTS[kind] / f"{job_id}.log"
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 16_384))
            return stream.read().decode("utf-8", errors="replace")
    except FileNotFoundError:
        return ""


def recorded_build(job_id):
    path = REPORT_ROOTS["build"] / f"{job_id}.log"
    try:
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                match = re.search(r"Saved graph build (build-[A-Za-z0-9]+)", line)
                if match:
                    return match[1]
    except FileNotFoundError:
        pass
    return None


def graph_manifest_path(build_id):
    if not isinstance(build_id, str) or not BUILD_ID.fullmatch(build_id):
        return None
    for root in GRAPH_ROOTS:
        path = root / build_id / "manifest.json"
        if path.is_file():
            return path
    return None


def active_jobs():
    rows = run(["squeue", "-h", "-u", getpass.getuser(), "-n",
                "arkg-build,arkg-query", "-o", "%i|%j|%T|%V"]).splitlines()
    for row in rows:
        job_id, name, state, submitted = row.split("|")
        if job_id.isdecimal() and name in JOB_NAMES.values():
            yield dict(id=job_id, name=name, state=state, submitted=submitted, elapsed=None)


def jobs(job_id=None):
    args = ["sacct", "-X", "-n", "-P", "-u", getpass.getuser(),
            "--format=JobIDRaw,JobName,State,ElapsedRaw,Submit"]
    args += ["-j", job_id] if job_id else ["-S", "now-90days", "--name=arkg-build,arkg-query"]
    records = {}
    for line in run(args).splitlines():
        ident, name, state, elapsed, submitted = line.split("|")
        if ident.isdecimal() and name in JOB_NAMES.values():
            records[ident] = dict(id=ident, name=name, state=state.split()[0].rstrip("+"),
                                  submitted=submitted, elapsed=int(elapsed) if elapsed.isdecimal() else None)
    records.update({record["id"]: record for record in active_jobs()
                    if job_id is None or record["id"] == job_id})
    return sorted(records.values(), key=lambda row: int(row["id"]), reverse=True)


def history():
    sections = {kind: [] for kind in JOB_NAMES}
    for job in jobs():
        kind = "build" if job["name"] == JOB_NAMES["build"] else "query"
        if len(sections[kind]) == 30:
            continue
        if kind == "build":
            job["build_id"] = recorded_build(job["id"])
        else:
            report = read_json(REPORT_ROOTS[kind] / job["id"] / "report.json") or {}
            job["build_id"] = report.get("build_id")
            job["query_count"] = report.get("query_count")
        sections[kind].append(job)
    return sections


def query_options():
    script = SCRIPT_ROOT / "query_graph.sbatch"
    script_source = script.read_text(encoding="utf-8") if script.exists() else ""
    adjustable = "# ARKG_QUERY_OPTIONS_V1" in script_source
    builds = []
    build_ids = {path.parent.name for root in GRAPH_ROOTS
                 for path in root.glob("build-*/manifest.json")}
    for build_id in sorted(build_ids):
        if adjustable or build_id == DEFAULT_BUILD:
            path = graph_manifest_path(build_id)
            manifest = read_json(path) if path else None
            if manifest:
                builds.append({"id": build_id, "nodes": sum(s["node_count"] for s in manifest["shards"])})
    sets = []
    for name, label in QUERY_SET_LABELS.items():
        path = Path("query_sets") / f"{name}.jsonl"
        if path.is_file() and (name == DEFAULT_QUERY_SET or "# ARKG_QUERY_SETS_V1" in script_source):
            with path.open(encoding="utf-8") as source:
                count = sum(bool(line.strip()) for line in source)
            if count:
                sets.append({"name": name, "label": label, "count": count})
    return {"builds": builds, "query_sets": sets, "adjustable": adjustable, "default_build": DEFAULT_BUILD}


def read_indices(path, count):
    values = array.array("Q")
    with path.open("rb") as source:
        values.fromfile(source, count)
    if sys.byteorder != "little":
        values.byteswap()
    return values


def shard_statistics(build_dir, shard):
    nodes, neighbors = shard["node_count"], shard["neighbor_count"]
    stats = dict(shard, edges=neighbors // 2,
                 density=(neighbors / (nodes * (nodes - 1))) if nodes > 1 else 0,
                 average_degree=neighbors / nodes if nodes else 0,
                 isolates=None, components=None, largest_component_pct=None)
    # Detailed connectivity is optional for large shards. Counts still come from the manifest.
    if nodes > 100_000 or neighbors > 2_000_000:
        return stats
    if not re.fullmatch(r"shard-\d+", shard["id"]):
        raise ValueError("Unexpected shard ID")
    part = build_dir / "shards" / shard["id"]
    offsets = read_indices(part / "offsets.bin", nodes + 1)
    edges = read_indices(part / "neighbors.bin", neighbors)
    visited = bytearray(nodes)
    components = largest = isolates = 0
    for node in range(nodes):
        if offsets[node] == offsets[node + 1]:
            isolates += 1
        if visited[node]:
            continue
        visited[node] = 1
        pending, size = [node], 0
        while pending:
            current = pending.pop()
            size += 1
            for i in range(offsets[current], offsets[current + 1]):
                neighbor = edges[i]
                if not visited[neighbor]:
                    visited[neighbor] = 1
                    pending.append(neighbor)
        components += 1
        largest = max(largest, size)
    return dict(stats, isolates=isolates, components=components,
                largest_component_pct=100 * largest / nodes if nodes else 0)


def details(kind, job_id):
    if kind not in JOB_NAMES or not re.fullmatch(r"[0-9]{1,18}", job_id):
        raise ValueError("Invalid run")
    job = next((job for job in jobs(job_id) if job["name"] == JOB_NAMES[kind]), None)
    if job is None:
        return None
    log = read_log(kind, job_id) if job["state"] not in ACTIVE else ""
    data = {"job": job, "log": re.sub(r"\x1b\[[0-9;]*m", "", log),
            "manifest": None, "shards": [], "report": None}
    if kind == "build":
        data["report"] = read_json(REPORT_ROOTS[kind] / job_id / "report.json")
        report = data["report"] or {}
        build_id = report.get("build_id") or recorded_build(job_id)
        path = graph_manifest_path(build_id)
        manifest = read_json(path) if path else None
        if manifest:
            data["manifest"] = manifest
            statistics = report.get("graph_statistics")
            data["shards"] = (statistics["shards"] if statistics else
                              [shard_statistics(path.parent, shard) for shard in manifest["shards"]])
    else:
        data["report"] = read_json(REPORT_ROOTS[kind] / job_id / "report.json")
    return data


def submit(kind, build_id=DEFAULT_BUILD, count=6, top_k=3, query_set=DEFAULT_QUERY_SET):
    import fcntl

    if kind == "build":
        source_root = Path("datasets/hotpotqa_subset")
        inputs = list(source_root.glob("part-*.txt"))
        if len(inputs) != 12 or sum(path.stat().st_size for path in inputs) > 6_000_000:
            raise ValueError("The build preset requires the 12-file HotpotQA subset in datasets/hotpotqa_subset.")
        script, args = "build_graph.sbatch", ["--time=00:10:00", str(SCRIPT_ROOT / "build_graph.sbatch")]
    elif kind == "query":
        options = query_options()
        selected = next((item for item in options["query_sets"] if item["name"] == query_set), None)
        if (selected is None or build_id not in {item["id"] for item in options["builds"]}
                or type(count) is not int or type(top_k) is not int
                or not 1 <= count <= selected["count"] or not 1 <= top_k <= 20):
            raise ValueError("Choose an available graph and query set, a valid count, and a top-k between 1 and 20.")
        script, args = "query_graph.sbatch", [str(SCRIPT_ROOT / "query_graph.sbatch")]
        if options["adjustable"]:
            args += [build_id, str(count), str(top_k)]
            if query_set != DEFAULT_QUERY_SET:
                args.append(query_set)
        elif (build_id, count, top_k) != (DEFAULT_BUILD, selected["count"], 3):
            raise ValueError("This checkout currently supports only the default query settings.")
    else:
        raise ValueError("Invalid job type")

    if not (SCRIPT_ROOT / script).is_file():
        raise ValueError("The selected job script is missing.")
    lock_path = Path("storage/dashboard/submit.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if next(active_jobs(), None):
            raise ValueError("An ARKG job is already queued or running. Wait for it to finish.")
        job_id = run(["sbatch", "--parsable", *args]).strip().split(";")[0]
        if not job_id.isdecimal():
            raise RuntimeError("Slurm did not return a job ID.")
        return job_id


if __name__ == "__main__":
    operations = {"history": history, "options": query_options, "details": details, "submit": submit}
    try:
        result = operations[sys.argv[1]](**json.loads(sys.argv[2]))
        print(json.dumps({"result": result}))
    except ValueError as error:
        print(json.dumps({"invalid": str(error)}))
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(json.dumps({"error": str(error)}))
