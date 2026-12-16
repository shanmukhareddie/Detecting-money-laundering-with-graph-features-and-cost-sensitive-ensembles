#!/bin/bash
# Copy results, plots and job logs back from the DCE into dce_results/.
#   bash dce/download_results.sh <user>@dce.metz.centralesupelec.fr
set -euo pipefail
REMOTE=${1:?usage: bash dce/download_results.sh <user>@dce.metz.centralesupelec.fr}
cd "$(dirname "$0")/.."

mkdir -p dce_results
rsync -av "$REMOTE:~/aml_project/reports/" dce_results/reports/
rsync -av "$REMOTE:~/aml_project/logs/" dce_results/logs/
