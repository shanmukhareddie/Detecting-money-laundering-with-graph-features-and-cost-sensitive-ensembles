#!/bin/bash
# Submit the whole pipeline as dependent jobs. Run from ~/aml_project on the DCE:
#   bash dce/submit_all.sh
#
# Partitions can be changed with environment variables, e.g. for labwork accounts
# (2 hour limit per job):
#   CPU_PART=cpu_tp GPU_PART=gpu_tp bash dce/submit_all.sh
set -euo pipefail
cd ~/aml_project
mkdir -p logs

CPU_PART=${CPU_PART:-cpu_prod}       # kyle nodes: 16 cores, 64 GB, 12 h
GPU_PART=${GPU_PART:-gpu_prod_long}  # sh nodes: RTX 3090 / 3080 / 1080Ti, 48 h
GPU_TIME=${GPU_TIME:-08:00:00}
# SLURM gives 2 CPUs by default; ask for the whole node
CPU_CPUS=${CPU_CPUS:-32}           # kyle: 2 x 8 cores x 2 threads
GPU_CPUS=${GPU_CPUS:-8}
CPU_TIME=${CPU_TIME:-06:00:00}

submit() {  # submit <partition> <time> <name> <dependency or ""> <script args...>
    local part=$1 time=$2 name=$3 dep=$4; shift 4
    local cpus=$CPU_CPUS; [[ $part == gpu* ]] && cpus=$GPU_CPUS
    sbatch --parsable -p "$part" --time "$time" --job-name "$name" --cpus-per-task "$cpus" \
        ${dep:+--dependency=afterok:$dep} dce/job.sbatch "$@"
}

features=$(submit "$CPU_PART" 01:00:00 features "" build_features.py)

# CPU-only steps
baselines=$(submit "$CPU_PART" "$CPU_TIME" baselines "$features" train_baselines.py)
imbalance=$(submit "$CPU_PART" "$CPU_TIME" imbalance "$baselines" imbalance_experiments.py)
anomaly=$(submit "$CPU_PART" "$CPU_TIME" anomaly "$imbalance" anomaly_detection.py)

# GPU steps (tuning needs the CatBoost model, cost/calibration needs the tuned model)
boosting=$(submit "$GPU_PART" "$GPU_TIME" boosting "$features" train_boosting.py --gpu)
tuning=$(submit "$GPU_PART" "$GPU_TIME" tuning "$boosting" tune_and_ensemble.py --gpu)
cost=$(submit "$GPU_PART" 01:00:00 cost "$tuning" cost_and_calibration.py)
shap=$(submit "$GPU_PART" 01:00:00 shap "$cost" explain_shap.py --model lightgbm_tuned)

echo "features $features | baselines $baselines -> imbalance $imbalance -> anomaly $anomaly"
echo "boosting $boosting -> tuning $tuning -> cost $cost -> shap $shap"
echo "watch with: squeue -u \$USER    logs in ~/aml_project/logs/"
