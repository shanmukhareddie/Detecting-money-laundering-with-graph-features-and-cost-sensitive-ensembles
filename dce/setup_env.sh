#!/bin/bash
#SBATCH --job-name=aml_setup
#SBATCH --partition=cpu_inter
#SBATCH --nodes=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Create the Python environment in ~/aml_venv (once).
# Run on the login node:   cd ~/aml_project && bash dce/setup_env.sh
# or as a job:             cd ~/aml_project && mkdir -p logs && sbatch dce/setup_env.sh
set -euo pipefail
cd ~/aml_project

python3 --version
python3 -m venv ~/aml_venv
source ~/aml_venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -c "import xgboost, lightgbm, catboost, networkx; print('environment ok')"
