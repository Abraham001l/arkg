"""ARKG's local dashboard. Set ARKG_DASHBOARD_SSH to use a remote Slurm login."""

import hmac
import json
import os
import re
import secrets
import shlex
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.trustedhost import TrustedHostMiddleware


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
BRIDGE = HERE / "cluster.py"
ACTIVE = {"PENDING", "CONFIGURING", "RUNNING", "COMPLETING", "SUSPENDED", "RESIZING"}
CSRF = secrets.token_urlsafe(32)
SSH_HOST = os.environ.get("ARKG_DASHBOARD_SSH", "")
if SSH_HOST and not re.fullmatch(r"(?:[a-zA-Z0-9_.-]+@)?[a-zA-Z0-9][a-zA-Z0-9.-]*", SSH_HOST):
    raise ValueError("ARKG_DASHBOARD_SSH must be a host name or user@host")

app = FastAPI(title="ARKG Experiments", docs_url=None, redoc_url=None, openapi_url=None)
allowed = os.environ.get("ARKG_DASHBOARD_ALLOWED_HOSTS", "localhost,127.0.0.1")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=[host.strip() for host in allowed.split(",")])
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
templates = Jinja2Templates(directory=HERE / "templates")


class ClusterUnavailable(Exception):
    pass


def cluster(operation, **inputs):
    arguments = [operation, json.dumps(inputs)]
    try:
        if SSH_HOST:
            remote = 'cd "$HOME/work/arkg" && ' + shlex.join(["python3", "-", *arguments])
            command = [os.environ.get("ARKG_DASHBOARD_SSH_BIN", "ssh"), "-T", "-o", "BatchMode=yes",
                       "-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=yes", SSH_HOST, remote]
            source = BRIDGE.read_text(encoding="utf-8")
            # A submission can already have reached Slurm when an SSH connection fails.
            for _ in range(1 if operation == "submit" else 2):
                result = subprocess.run(command, input=source, capture_output=True,
                                        text=True, encoding="utf-8", timeout=30)
                if result.returncode != 255:
                    break
        else:
            result = subprocess.run([sys.executable, "-B", str(BRIDGE), *arguments], cwd=REPO,
                                    capture_output=True, text=True, encoding="utf-8", timeout=30)
        if result.returncode:
            raise ClusterUnavailable(result.stderr.strip()[-500:] or "The job service did not respond.")
        body = json.loads(result.stdout)
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
        raise ClusterUnavailable(f"Could not reach the Slurm job service: {error}") from error
    if "invalid" in body:
        raise ValueError(body["invalid"])
    if "error" in body:
        raise ClusterUnavailable(body["error"])
    return body["result"]


def render(request, template, status_code=200, **context):
    return templates.TemplateResponse(request=request, name=template, status_code=status_code,
                                      context={"csrf": CSRF, "active_states": ACTIVE, **context})


@app.get("/")
def home(request: Request):
    try:
        histories = cluster("history")
        return render(request, "home.html", page="home", histories=histories)
    except ClusterUnavailable as error:
        return render(request, "home.html", page="home", histories={"build": [], "query": []},
                      error=str(error))


def form(request, kind, build_id="", count=None, top_k=3, error=None, status=200,
         query_set="hotpotqa-smoke"):
    options = None
    try:
        if kind == "query":
            options = cluster("options")
    except ClusterUnavailable as unavailable:
        return render(request, "analysis.html", status_code=503, page=kind, form=True,
                      unavailable=str(unavailable))
    query_sets = options["query_sets"] if options else []
    selected = next((entry for entry in query_sets if entry["name"] == query_set),
                    query_sets[0] if query_sets else None)
    return render(request, "analysis.html", status_code=status, page=kind, form=True, options=options,
                  build_id=build_id or (options["default_build"] if options else ""),
                  count=count if count is not None else (selected["count"] if selected else 0),
                  top_k=top_k, error=error, query_set=selected)


@app.get("/build")
def new_build(request: Request):
    return form(request, "build")


@app.get("/query")
def new_query(request: Request, build_id: str = "", count: int | None = None, top_k: int = 3,
              query_set: str = "hotpotqa-smoke"):
    return form(request, "query", build_id, count, top_k, query_set=query_set)


@app.post("/{kind}", include_in_schema=False)
def start_run(request: Request, kind: str, csrf: Annotated[str, Form()],
              build_id: Annotated[str, Form()] = "", count: Annotated[int, Form()] = 6,
              top_k: Annotated[int, Form()] = 3,
              query_set: Annotated[str, Form()] = "hotpotqa-smoke"):
    if kind not in {"build", "query"}:
        raise HTTPException(404)
    if not hmac.compare_digest(csrf.encode("utf-8"), CSRF.encode("utf-8")):
        raise HTTPException(403, "Refresh the page before submitting a run.")
    inputs = {"kind": kind}
    if kind == "query":
        inputs.update(build_id=build_id, count=count, top_k=top_k, query_set=query_set)
    try:
        job_id = cluster("submit", **inputs)
    except ValueError as error:
        return form(request, kind, build_id, count, top_k, str(error), 409, query_set)
    except ClusterUnavailable as error:
        return form(request, kind, build_id, count, top_k, str(error), 503, query_set)
    return RedirectResponse(f"/{kind}/{job_id}", status_code=303)


def build_timing_chart(report):
    ranks = report.get("ranks")
    if not ranks:
        return None

    stage_labels = {
        "discover_documents": "Discover files",
        "load_documents": "Load documents",
        "distribute_documents": "Distribute documents",
        "wait_and_receive_documents": "Wait and receive",
        "parallel_region": "Chunking and embedding",
        "adjacency": "Build adjacency",
        "csr": "Build CSR",
        "save_graph": "Save graph",
        "other": "Other builder work",
    }
    scale = max(rank["elapsed_seconds"] for rank in ranks) or 1
    rows = []
    visible = set()
    for rank in ranks:
        stages = dict(rank["stages_seconds"])
        stages["other"] = max(0, rank["elapsed_seconds"] - sum(stages.values()))
        phases = [
            {"key": key, "label": label, "seconds": stages[key], "percent": 100 * stages[key] / scale}
            for key, label in stage_labels.items()
            if stages.get(key, 0) > 0
        ]
        visible.update(phase["key"] for phase in phases)
        rows.append(dict(rank, phases=phases))

    return {
        "elapsed_seconds": report["graph_publication_seconds"],
        "ranks": rows,
        "legend": [(key, label) for key, label in stage_labels.items() if key in visible],
    }


def query_timing_summary(report):
    labels = {
        "embedding": "Embedding request",
        "slot_wait": "Query slot wait",
        "retrieval": "Distributed retrieval",
    }
    phases = []
    for name, label in labels.items():
        durations = [query["server_timing_seconds"][name] * 1000 for query in report["queries"]
                     if "error" not in query and name in query.get("server_timing_seconds", {})]
        if durations:
            phases.append({"label": label, "median_ms": statistics.median(durations),
                           "samples": len(durations)})
    return phases


@app.get("/{kind}/{job_id}")
def run_details(request: Request, kind: str, job_id: str):
    if kind not in {"build", "query"} or not re.fullmatch(r"[0-9]{1,18}", job_id):
        raise HTTPException(404)
    try:
        data = cluster("details", kind=kind, job_id=job_id)
    except ClusterUnavailable as error:
        return render(request, "analysis.html", status_code=503, page=kind, unavailable=str(error))
    if data is None:
        return render(request, "analysis.html", status_code=404, page=kind,
                      unavailable="This job is not visible in the ARKG Slurm history.")

    report = data["report"] or {}
    durations = [query["elapsed_seconds"] * 1000 for query in report.get("queries", [])
                 if "elapsed_seconds" in query and "error" not in query]
    latency = ({"median": statistics.median(durations), "max": max(durations)}
               if durations else None)
    totals = {key: sum(shard[key] for shard in data["shards"])
              for key in ("document_count", "node_count", "edges")}
    timing = build_timing_chart(report) if kind == "build" else None
    query_timing = query_timing_summary(report) if kind == "query" and report else None
    return render(request, "analysis.html", page=kind, data=data, latency=latency,
                  totals=totals, timing=timing, query_timing=query_timing)
