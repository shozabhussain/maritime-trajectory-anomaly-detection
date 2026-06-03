#!/bin/bash

set -euo pipefail

SIC_USER="dsbwl26_team013"
BASE="/home/${SIC_USER}/data-science"

echo "=============================================="
echo " Maritime Anomaly Detection — LSTM Autoencoder"
echo " User    : ${SIC_USER}"
echo " Base    : ${BASE}"
echo " Started : $(date)"
echo "=============================================="

# Install missing Python dependencies (pytorch/pytorch image already has torch + numpy)
echo ""
echo "[setup] Installing dependencies..."
pip install --quiet \
    scikit-learn \
    shap \
    pandas \
    joblib


# Verify GPU is available
echo ""
echo "[gpu] Checking GPU..."
python -c "
import torch
print(f'  CUDA available : {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU            : {torch.cuda.get_device_name(0)}')
    print(f'  VRAM           : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
"

# Create output directories
mkdir -p \
    "${BASE}/results/models" \
    "${BASE}/results/output" \
    "${BASE}/cluster/logs"

# ---------------------------------------------------------------------------
# Run the pipeline
#
# --ais_dir   : points to a folder with all December 2021 CSV files
#               (all *.csv files are picked up automatically)
# --dtu_pkl   : DTU evaluation pickle (paper setting: 600_43200_120)
# ---------------------------------------------------------------------------
echo ""
echo "[run] Starting training pipeline..."
echo ""

python "${BASE}/code/main.py" \
    --ais_dir          "${BASE}/data/ais_december_2021" \
    --dtu_pkl          "${BASE}/data/dtu/data_AIS_Custom_13122021_13122021_CarFisHigMilPasPleSaiTan_600_43200_120.pkl" \
    --model_dir        "${BASE}/results/models" \
    --results_dir      "${BASE}/results/output" \
    --batch_size       128 \
    --threshold_method "percentile" \
    --epochs           300 \

echo ""
echo "=============================================="
echo " Pipeline finished: $(date)"
echo " Results in: ${BASE}/results/output/"
echo "=============================================="
