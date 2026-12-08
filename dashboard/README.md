# ARKG dashboard

The dashboard has three views: Home with separate build and query histories,
Graph Build Analysis, and Query Analysis. Each analysis page can start a new
job or show the results of an existing job at its own URL.

## Open on localhost

From the repository root, use an existing Python environment or create one:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r dashboard/requirements.txt
ARKG_DASHBOARD_SSH=abraham01cyb@alien1 python -B -m uvicorn app:app \
    --app-dir dashboard --host 127.0.0.1 --port 8765
```

Open http://127.0.0.1:8765. SSH mode requires an already trusted SSH host key
and key-based authentication to the Alien checkout at `~/work/arkg`. If the keys
are available through Windows OpenSSH, set `ARKG_DASHBOARD_SSH_BIN=ssh.exe`.
To run on the Slurm login node itself, omit `ARKG_DASHBOARD_SSH` and use the
same loopback bind. Keep the dashboard on loopback during local development.

If you prefer PowerShell and already have `uv` installed, run the same app
with Windows OpenSSH:

```powershell
$dashboardPath = '\\wsl.localhost\Ubuntu\home\abrah\projects\arkg\dashboard'
$dashboardEnv = Join-Path $env:LOCALAPPDATA 'arkg-dashboard-venv'
uv venv $dashboardEnv --python 3.12
$dashboardPython = Join-Path $dashboardEnv 'Scripts\python.exe'
uv pip install --python $dashboardPython -r (Join-Path $dashboardPath 'requirements.txt')
$env:ARKG_DASHBOARD_SSH = 'abraham01cyb@alien1'
& $dashboardPython -B -m uvicorn app:app --app-dir $dashboardPath --host 127.0.0.1 --port 8765
```

## What the controls run

- **Build new graph** uses the 12-part, 5.3 MB HotpotQA subset from
  `datasets/hotpotqa_subset/` and saves graphs in `graph_builds/`. It retains
  the original smoke passages and adds the next nine parts of the corpus.
  The dashboard caps this preset at 6 MB because the builder uses a dense matrix.
  Each node uses one GPU-backed embedding server with 12 slots and a
  512-token logical and physical batch size. The builder sends at most
  64 chunks per HTTP request.
- **New query test** uses the local `query_sets/hotpotqa-smoke.jsonl` file.
  Place it on the Slurm checkout before running a query test. The optional
  HotpotQA subset evaluation set contains all 96 official questions whose two
  supporting passages occur in the 12-part corpus. Query Analysis reports
  evidence recall and both-passages hits separately for each source split. With the updated
  script on the Slurm checkout, the form accepts any available build, the
  number of questions, and the number of matches per shard. A checkout with
  the older script exposes its fixed smoke-test settings.
- The histories show up to 30 jobs of each type from the last 90 days. Slurm
  status refreshes while a run is active. After publishing a graph, the Slurm
  job computes graph statistics from the saved shards and adds them to the
  build report. To populate statistics for a historical job, run
  `python3 -B -m dashboard.graph_statistics <job_id>` from the repository root
  on the node holding the graph files.
- Build results show the Slurm runtime. The job log is saved to
  `build_reports/<job_id>.log`. The builder writes phase timings by rank and
  worker to `build_reports/<job_id>/report.json` after publishing the graph.
  Graph Build Analysis shows the elapsed time through publication, rank phase
  bars on a shared scale, and worker details. Older builds still show graph metrics.
  A run outside Slurm uses the build ID as the report directory. Set
  `ARKG_PRINT_CSR=1` when running the builder directly to print the graph.
- Query reports distinguish host startup from per-query latency, which includes
  embedding and retrieval. New runs also show query batch elapsed time,
  embedding request time, query slot wait, distributed retrieval, and
  per-shard search and packing. Query Analysis also shows observed p95,
  sequential batch throughput, and retrieval coverage. If a matching
  query-set judgments sidecar is present, the report scores Hit@K and MRR@K
  against verified expected passage byte ranges. Scoring uses the deduplicated
  top K returned spans across shards, where K is the configured per-shard limit.
  The report and service logs live in
  `query_reports/<job_id>/`, and the Slurm log is `query_reports/<job_id>.log`.
  To compute statistics from an existing report, run
  `python3 -B dashboard/scripts/query_statistics.py <job_id>` on the Slurm node.
  The optional smoke judgments file lives at
  `query_sets/hotpotqa-smoke.judgments.json` outside Git. It maps each labeled
  question to one passage and records SHA-256 digests of the packed source files.

All question sets live in `query_sets/`. Put full input datasets in
`datasets/` and keep the three-part smoke dataset in its own subfolder.
Git tracks only the folder placeholders in `query_sets/`, `datasets/`,
`graph_builds/`, `build_reports/`, and `query_reports/`. Existing graphs in
`storage/.arkg-graphs/` and the old three-part input in
`storage/full_hotpotqa_rawdata/` remain readable.
