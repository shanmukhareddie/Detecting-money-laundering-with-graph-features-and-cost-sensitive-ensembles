#!/bin/bash
#SBATCH --nodes=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --export=NONE
#SBATCH --propagate=NONE
# Run one project script. Normally submitted by dce/submit_all.sh, e.g.
#   sbatch -p cpu_prod --job-name=baselines dce/job.sbatch train_baselines.py
# Add --gpu to the script arguments to use the GPU (only if one is visible).
set -euo pipefail
cd ~/aml_project
source ~/aml_venv/bin/activate
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg

echo "job $SLURM_JOB_ID on $(hostname), partition $SLURM_JOB_PARTITION, $(nproc) cpus"
echo "command: python $*"

args=()
for a in "$@"; do
    if [[ $a == --gpu ]] && ! nvidia-smi >/dev/null 2>&1; then
        echo "no GPU visible on this node, running on CPU instead"
        continue
    fi
    args+=("$a")
done
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true

time python "${args[@]}"
