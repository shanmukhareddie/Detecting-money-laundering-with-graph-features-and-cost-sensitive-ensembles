#!/bin/bash
# Copy code and raw data to the DCE.
#   bash dce/upload.sh <user>@dce.metz.centralesupelec.fr
set -euo pipefail
REMOTE=${1:?usage: bash dce/upload.sh <user>@dce.metz.centralesupelec.fr}
cd "$(dirname "$0")/.."

rsync -av --partial --progress \
    --exclude .venv --exclude .git --exclude __pycache__ --exclude catboost_info \
    --exclude 'data/processed/*.parquet' --exclude 'models/*.joblib' --exclude reports/ --exclude report/ --exclude dce_results/ --exclude logs/ \
    ./ "$REMOTE:~/aml_project/"
