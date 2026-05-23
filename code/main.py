"""
main.py
=======
End-to-end pipeline for the maritime anomaly detection project.

Hypothesis H7 : LSTM-AE trained on normal AIS trajectories achieves
                ROC-AUC > 0.79 on the DTU evaluation dataset.
Hypothesis H8 : Per-feature SHAP explanations improve operator trust
                without sacrificing detection performance.

Usage
-----
    python main.py

Edit the CONFIG section below to point to your local data files.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import torch

from evaluate import full_evaluation
from model import LSTMAutoencoder
from preprocessing import (
    FEATURES,
    SEQ_LEN,
    apply_scaler,
    build_sequences,
    encode_circular_features,
    load_dtu_dataset,
    run_preprocessing_pipeline,
)
from train import calibrate_threshold, train

# ---------------------------------------------------------------------------
# CONFIG  ← edit these paths before running
# ---------------------------------------------------------------------------

# Raw AIS CSV files from web.ais.dk (December 2021, Danish waters)
AIS_CSV_PATHS: list[str] = [
    "data/aisdk-2021-12-13.csv",  # add more weeks as needed
    # "data/aisdk-2021-12-14.csv",
]

# DTU evaluation pickle (data + datasetInfo)
DTU_DATA_PKL = "data/data_AIS_Custom_20211213_20211213_" "0_600_43200_120.pkl"

# Output directories
MODEL_DIR = "models"
RESULTS_DIR = "results"
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

HP = dict(
    input_dim=len(FEATURES),  # 7 features after circular encoding
    hidden_dim=64,
    latent_dim=32,
    seq_len=SEQ_LEN,  # 150 steps × 2 min = 5 h
    num_layers=2,
    dropout=0.2,
)

TRAIN_KWARGS = dict(
    epochs=100,
    batch_size=64,
    lr=1e-3,
    weight_decay=1e-5,
    val_split=0.1,
    patience=10,
    checkpoint_dir=MODEL_DIR,
)

THRESHOLD_METHOD = "mahalanobis"  # or "percentile"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _setup_dirs() -> None:
    for d in [MODEL_DIR, RESULTS_DIR, "data"]:
        Path(d).mkdir(parents=True, exist_ok=True)


def _save_results(results: dict, path: str) -> None:
    """Persist numeric results to JSON (skips non-serialisable arrays)."""
    serialisable = {
        k: (
            float(v)
            if isinstance(v, (float, np.floating))
            else (
                int(v)
                if isinstance(v, (int, np.integer))
                else bool(v) if isinstance(v, (bool, np.bool_)) else None
            )
        )
        for k, v in results.items()
        if not isinstance(v, (np.ndarray, dict))
    }
    with open(path, "w") as f:
        json.dump(serialisable, f, indent=2)
    print(f"Results saved → {path}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def main() -> None:
    _setup_dirs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    # ------------------------------------------------------------------ #
    # 1.  Preprocess AIS training data                                    #
    # ------------------------------------------------------------------ #
    print("=" * 60)
    print("STEP 1  Preprocessing AIS training data")
    print("=" * 60)

    X_train, masks_train, _, scaler = run_preprocessing_pipeline(
        AIS_CSV_PATHS,
        scaler_path=SCALER_PATH,
        seq_len=SEQ_LEN,
    )
    print(f"Training sequences: {X_train.shape}\n")

    # ------------------------------------------------------------------ #
    # 2.  Train LSTM Autoencoder                                          #
    # ------------------------------------------------------------------ #
    print("=" * 60)
    print("STEP 2  Training LSTM Autoencoder")
    print("=" * 60)

    model = LSTMAutoencoder(**HP)
    print(model, "\n")

    model, history = train(model, X_train, masks_train, device=device, **TRAIN_KWARGS)

    # Save training history
    history_path = os.path.join(RESULTS_DIR, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    # ------------------------------------------------------------------ #
    # 3.  Calibrate anomaly threshold on held-out normal data             #
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 60)
    print("STEP 3  Threshold calibration")
    print("=" * 60)

    threshold, normal_scores = calibrate_threshold(
        model,
        X_train,
        masks_train,
        method=THRESHOLD_METHOD,
        device=device,
    )

    # ------------------------------------------------------------------ #
    # 4.  Load & preprocess DTU evaluation dataset                        #
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 60)
    print("STEP 4  Loading DTU evaluation dataset")
    print("=" * 60)

    X_dtu_raw, masks_dtu, y_true = load_dtu_dataset(DTU_DATA_PKL)
    print(f"DTU dataset: {X_dtu_raw.shape}  |  anomalies: {y_true.sum()}/{len(y_true)}")

    # Normalise DTU data with the TRAINING scaler (no re-fitting!)
    import pandas as pd

    df_dtu = pd.DataFrame(
        X_dtu_raw.reshape(-1, HP["input_dim"]),
        columns=FEATURES,
    )
    df_dtu = apply_scaler(df_dtu, scaler)
    X_dtu = df_dtu.values.reshape(X_dtu_raw.shape).astype(np.float32)

    # ------------------------------------------------------------------ #
    # 5.  Evaluate – Hypothesis H7                                        #
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 60)
    print("STEP 5  Evaluation (H7: ROC-AUC > 0.79)")
    print("=" * 60)

    results = full_evaluation(
        model,
        X_dtu,
        masks_dtu,
        y_true,
        threshold=threshold,
        feature_names=FEATURES,
        device=device,
    )
    _save_results(results, os.path.join(RESULTS_DIR, "h7_results.json"))

    # ------------------------------------------------------------------ #
    # 6.  Per-feature errors for H8 (SHAP input)                         #
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 60)
    print("STEP 6  Per-feature reconstruction errors (H8 prep)")
    print("=" * 60)

    feat_errors = results["feature_errors"]
    print("  Mean reconstruction error per feature (anomalous trajectories):")
    anomaly_idx = np.where(y_true == 1)[0]
    for name, errs in feat_errors.items():
        mean_normal = errs[y_true == 0].mean()
        mean_anomaly = errs[anomaly_idx].mean()
        print(f"    {name:<18s}: normal={mean_normal:.5f}  anomaly={mean_anomaly:.5f}")

    # Save feature errors for SHAP analysis
    np.save(
        os.path.join(RESULTS_DIR, "feature_errors.npy"),
        np.stack(list(feat_errors.values()), axis=1),
    )

    # ------------------------------------------------------------------ #
    # 7.  Summary                                                         #
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(
        f"  ROC-AUC : {results['roc_auc']:.4f}  "
        f"({'BEATS' if results['beats_baseline'] else 'MISSES'} baseline 0.79)"
    )
    print(f"  PR-AUC  : {results['pr_auc']:.4f}")
    print(f"  F1      : {results['f1']:.4f}  " f"(at threshold {threshold:.5f})")
    print(
        f"  Best-F1 : {results['best_f1']:.4f}  "
        f"(at threshold {results['best_f1_threshold']:.5f})"
    )


if __name__ == "__main__":
    main()
