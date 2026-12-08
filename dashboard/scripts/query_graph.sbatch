#!/usr/bin/env bash
#SBATCH --job-name=arkg-query
#SBATCH --partition=main
#SBATCH --nodelist=alien1,alien2
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:rtx_5070:1
#SBATCH --time=00:10:00
#SBATCH --signal=B:TERM@30
#SBATCH --output=query_reports/%j.log

set -euo pipefail
cd -- "$HOME/work/arkg"

# ARKG_QUERY_OPTIONS_V1
# ARKG_QUERY_SETS_V1
if [[ ( $# != 0 && $# != 3 && $# != 4 ) || -z ${SLURM_JOB_ID:-} || $(hostname -s) != alien1 ]]; then
    echo "Submit this job with sbatch from the ARKG checkout on alien1." >&2
    echo "Optional arguments: <build_id> <query_count> <top_k> [query_set]" >&2
    exit 1
fi

export PATH="$HOME/.local/openmpi-5.0.10/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.local/openmpi-5.0.10/lib:$HOME/.local/openblas/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec python3 -B dashboard/scripts/run_query_experiment.py "$(tailscale ip -4)" "$@"
