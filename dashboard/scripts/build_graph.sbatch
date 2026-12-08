#!/usr/bin/env bash
#SBATCH --job-name=arkg-build
#SBATCH --partition=main
#SBATCH --nodelist=alien1,alien2
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:rtx_5070:1
#SBATCH --time=02:00:00
#SBATCH --output=build_reports/%j.log

set -euo pipefail
cd -- "$HOME/work/arkg"

export PATH="$HOME/.local/openmpi-5.0.10/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.local/openmpi-5.0.10/lib:$HOME/.local/openblas/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

server_pids=()
cleanup() {
    for pid in "${server_pids[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    for pid in "${server_pids[@]}"; do
        wait "$pid" 2>/dev/null || true
    done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

wait_for_http() {
    local url=$1 pid=$2
    for ((attempt = 0; attempt < 120; ++attempt)); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "Server exited before it was ready: $url" >&2
            return 1
        fi
        if curl --fail --silent --max-time 1 "$url" >/dev/null; then
            return 0
        fi
        sleep 1
    done
    echo "Timed out waiting for $url" >&2
    return 1
}

# Internal entry point launched once per node by mpirun.
if [[ ${1:-} == --rank ]]; then
    ./llama.cpp/build/bin/llama-server \
        --model ./models/bge-small-en-v1.5-q8_0.gguf \
        --embedding --host 127.0.0.1 --port 8080 --parallel 8 \
        --n-gpu-layers 99 &
    server_pids+=("$!")
    wait_for_http http://127.0.0.1:8080/health "$!"
    ./build/arkg_builder "$2" "$3"
    exit
fi

if [[ $# != 0 || -z ${SLURM_JOB_ID:-} || $(hostname -s) != alien1 ]]; then
    echo "Submit this job with sbatch from the ARKG checkout on alien1." >&2
    exit 1
fi

source_root="$PWD/datasets/hotpotqa_smoke"
if [[ ! -d $source_root ]]; then
    source_root="$PWD/storage/full_hotpotqa_rawdata"
fi
graph_root="$PWD/graph_builds"
if [[ ! -d $source_root || -z $(find "$source_root" -type f -name '*.txt' -print -quit) ]]; then
    echo "No input text files found in $source_root" >&2
    exit 1
fi
mkdir -p -- "$graph_root"

# Use the tailnet IP so both ranks can reach alien1's file hosts.
host_ip=$(tailscale ip -4)
source_url="http://$host_ip:18084"
graph_url="http://$host_ip:18085"

./build/file_host "$source_root" 18084 "$host_ip" &
server_pids+=("$!")
wait_for_http "$source_url/crawl_dir" "$!"

./build/file_host "$graph_root" 18085 "$host_ip" &
server_pids+=("$!")
wait_for_http "$graph_url/crawl_dir" "$!"

mpirun --mca osc '^ucx' -np 2 --map-by ppr:1:node --bind-to none -x SLURM_JOB_ID \
    bash "$PWD/dashboard/scripts/build_graph.sbatch" \
    --rank "$source_url" "$graph_url"

python3 -B -m dashboard.graph_statistics "$SLURM_JOB_ID"
