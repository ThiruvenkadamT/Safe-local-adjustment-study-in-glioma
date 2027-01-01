#!/usr/bin/env bash
# All training runs. Needs a GPU, the scans and BrainIAC.ckpt (see data/README.md).
# Usage: bash run_training.sh <folder with scans> <path of BrainIAC.ckpt>
set -euo pipefail
scans="$(realpath "$1")"
weights="$(realpath "$2")"
cd "$(dirname "$0")"

python training/main.py --scans "$scans"
python training/brainiac.py --scans "$scans" --weights "$weights"
python training/comparisons.py --scans "$scans"
python training/clinical.py --scans "$scans"
python training/image_settings.py --scans "$scans"
echo "Predictions are in new_predictions/. Analyze them with: PREDICTIONS_DIR=new_predictions bash run_analysis.sh"
