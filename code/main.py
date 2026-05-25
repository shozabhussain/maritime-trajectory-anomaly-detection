import json
import os
from pathlib import Path

import joblib
import numpy as np
import torch

from evaluate import full_evaluation, get_preprocessed_dtu_dataset
from model import LSTMAutoencoder
from preprocessing import (
    FEATURES,
    SEQ_LEN,
    run_preprocessing_pipeline,
)
from train import calibrate_threshold, train

# region Config
AIS_CSV_PATHS: list[str] = [
    "C:/Users/mastm/Downloads/aisdk-2021-12/aisdk-2021-12-13.csv"  # add more weeks as needed
]

DTU_DATA_PKL = "C:/Users/mastm/Downloads/DS Validation Data/data_AIS_Custom_13122021_13122021_CarFisHigMilPasPleSaiTan_600_43200_120.pkl"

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

# endregion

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


# region Main


def main() -> None:
    _setup_dirs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    print("Preprocessing AIS training data")
    X_train, masks_train, _, scaler = run_preprocessing_pipeline(
        AIS_CSV_PATHS,
    )
    joblib.dump(scaler, SCALER_PATH)
    print(f"Training sequences: {X_train.shape}\n")

    print("Training LSTM Autoencoder")
    model = LSTMAutoencoder(**HP)
    print(model, "\n")

    model, history = train(model, X_train, masks_train, device=device, **TRAIN_KWARGS)

    # Save training history
    history_path = os.path.join(RESULTS_DIR, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    print("Threshold calibration")
    threshold, normal_scores = calibrate_threshold(
        model,
        X_train,
        masks_train,
        method=THRESHOLD_METHOD,
        device=device,
    )

    # Evaluate
    print("Loading DTU evaluation dataset")
    X_dtu, masks_dtu, y_true = get_preprocessed_dtu_dataset(
        pkl_path=DTU_DATA_PKL, scaler=scaler
    )

    print("Evaluation (H7: ROC-AUC > 0.79)")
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

    # Per-feature errors for H8 (SHAP input)

    print("Per-feature reconstruction errors (H8 prep)")

    feat_errors = results["feature_errors"]
    print("Mean reconstruction error per feature (anomalous trajectories):")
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

    # Summary                                                         #
    print("\n")
    print("SUMMARY")

    print(
        f"ROC-AUC: {results['roc_auc']:.4f}  "
        f"({'BEATS' if results['beats_baseline'] else 'MISSES'} baseline 0.79)"
    )
    print(f"PR-AUC: {results['pr_auc']:.4f}")
    print(f"F1: {results['f1']:.4f}  " f"(at threshold {threshold:.5f})")
    print(
        f"Best-F1: {results['best_f1']:.4f}  "
        f"(at threshold {results['best_f1_threshold']:.5f})"
    )


if __name__ == "__main__":
    main()

# endregion
