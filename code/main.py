import argparse
import json
import os
import random
from pathlib import Path

import joblib
import numpy as np
import torch

from evaluate import full_evaluation, get_preprocessed_dtu_dataset
from model import LSTMAE
from preprocessing import (
    FEATURE_SETS,
    SEQ_LEN,
    run_preprocessing_pipeline,
)
from train import calibrate_threshold, train

# region Config

DEFAULT_AIS_CSV_PATHS: list[str] = [
    "C:/Users/mastm/Downloads/aisdk-2021-12/aisdk-2021-12-01.csv",
    "C:/Users/mastm/Downloads/aisdk-2021-12/aisdk-2021-12-02.csv",
    "C:/Users/mastm/Downloads/aisdk-2021-12/aisdk-2021-12-03.csv",
    "C:/Users/mastm/Downloads/aisdk-2021-12/aisdk-2021-12-04.csv",
    "C:/Users/mastm/Downloads/aisdk-2021-12/aisdk-2021-12-05.csv",
]

DEFAULT_DTU_DATA_PKL = "data/dtu/data_AIS_Custom_13122021_13122021_CarFisHigMilPasPleSaiTan_600_43200_120.pkl"

MODEL_DIR = "models"
RESULTS_DIR = "results"

# endregion


# region Helpers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Maritime Anomaly Detection - LSTM Autoencoder Pipeline"
    )

    # Paths
    ais_group = parser.add_mutually_exclusive_group()
    ais_group.add_argument(
        "--ais_dir",
        default=None,
        metavar="DIR",
    )
    parser.add_argument(
        "--dtu_pkl",
        default=DEFAULT_DTU_DATA_PKL,
        metavar="FILE",
    )
    parser.add_argument("--model_dir", default=MODEL_DIR, metavar="DIR")
    parser.add_argument("--results_dir", default=RESULTS_DIR, metavar="DIR")

    # Hyperparameters
    parser.add_argument("--hidden_size", type=int, default=64, metavar="N")
    parser.add_argument("--latent_size", type=int, default=3, metavar="N")
    parser.add_argument("--num_layers", type=int, default=1, metavar="N")
    parser.add_argument("--dropout", type=float, default=0.0, metavar="F")
    parser.add_argument("--epochs", type=int, default=150, metavar="N")
    parser.add_argument("--batch_size", type=int, default=32, metavar="N")
    parser.add_argument("--lr", type=float, default=1e-4, metavar="F")
    parser.add_argument("--patience", type=int, default=20, metavar="N")
    parser.add_argument("--weight_decay", type=float, default=1e-5, metavar="F")
    parser.add_argument("--val_split", type=float, default=0.1, metavar="F")
    parser.add_argument(
        "--threshold_method",
        default="percentile",
        choices=["gaussian_3sigma", "percentile"],
    )

    # Ablation knobs
    parser.add_argument(
        "--feature_set",
        default="base7",
        choices=list(FEATURE_SETS.keys()),
    )
    parser.add_argument(
        "--decoder_type",
        default="autoregressive",
        choices=["autoregressive", "repeat"],
    )
    parser.add_argument("--seed", type=int, default=42, metavar="N")

    return parser.parse_args()


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _setup_dirs(*dirs: str) -> None:
    for d in dirs:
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
    print(f"Results saved -> {path}")


# endregion

# region Resolve CLI args

args = parse_args()

if args.ais_dir is not None:
    _ais_dir = Path(args.ais_dir)
    if not _ais_dir.is_dir():
        raise FileNotFoundError(f"--ais_dir does not exist: {_ais_dir}")
    AIS_CSV_PATHS: list[str] = sorted(str(p) for p in _ais_dir.glob("*.csv"))
    if not AIS_CSV_PATHS:
        raise FileNotFoundError(f"No *.csv files found in {_ais_dir}")
    print(f"[config] Found {len(AIS_CSV_PATHS)} CSV file(s) in {_ais_dir}")
else:
    AIS_CSV_PATHS = DEFAULT_AIS_CSV_PATHS

DTU_DATA_PKL: str = args.dtu_pkl
THRESHOLD_METHOD: str = args.threshold_method
FEATURE_SET: str = args.feature_set
SEED: int = args.seed
MODEL_DIR = args.model_dir
RESULTS_DIR = args.results_dir
SCALER_PATH: str = os.path.join(MODEL_DIR, "scaler.pkl")

HP = dict(
    input_size=len(FEATURE_SETS[FEATURE_SET]),
    hidden_size=args.hidden_size,
    latent_size=args.latent_size,
    seq_len=SEQ_LEN,
    num_layers=args.num_layers,
    dropout=args.dropout,
    decoder_type=args.decoder_type,
)

TRAIN_KWARGS = dict(
    epochs=args.epochs,
    batch_size=args.batch_size,
    lr=args.lr,
    weight_decay=args.weight_decay,
    val_split=args.val_split,
    patience=args.patience,
    checkpoint_dir=MODEL_DIR,
)

# endregion

# region Main


def main() -> None:
    _setup_dirs(MODEL_DIR, RESULTS_DIR)
    _set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"Device: {device}  |  feature_set: {FEATURE_SET}  |  "
        f"decoder: {args.decoder_type}  |  seed: {SEED}\n"
    )

    print("Preprocessing AIS training data")
    x_train, masks_train, _, scaler = run_preprocessing_pipeline(
        AIS_CSV_PATHS,
        feature_set=FEATURE_SET,
    )
    joblib.dump(scaler, SCALER_PATH)
    print(f"Training sequences: {x_train.shape}\n")

    print("Training LSTM Autoencoder")
    model = LSTMAE(**HP)
    print(model, "\n")

    model, history = train(model, x_train, masks_train, device=device, **TRAIN_KWARGS)

    # Save training history
    history_path = os.path.join(RESULTS_DIR, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    print("Threshold calibration")
    threshold, _ = calibrate_threshold(
        model=model,
        x_train=x_train,
        masks_normal=masks_train,
        method=THRESHOLD_METHOD,
        device=device,
    )

    # Persist hyperparams + threshold for downstream consumers (H8: explain_real.py).
    meta_path = os.path.join(MODEL_DIR, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(
            {"threshold": float(threshold),
             "threshold_method": THRESHOLD_METHOD,
             "hp": HP},
            f, indent=2,
        )
    print(f"Model meta saved -> {meta_path}")

    # Evaluate
    print("Loading DTU evaluation dataset")
    x_dtu, masks_dtu, y_true = get_preprocessed_dtu_dataset(
        pkl_path=DTU_DATA_PKL, scaler=scaler, feature_set=FEATURE_SET
    )

    print("Evaluation (H7: ROC-AUC > 0.79)")
    results = full_evaluation(
        model=model,
        x_dtu=x_dtu,
        masks_dtu=masks_dtu,
        y_true=y_true,
        threshold=threshold,
        feature_names=FEATURE_SETS[FEATURE_SET],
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

    # Summary
    print("\nSUMMARY")
    print(
        f"ROC-AUC: {results['roc_auc']:.4f}  "
        f"({'BEATS' if results['beats_baseline'] else 'MISSES'} baseline 0.79)"
    )
    print(f"PR-AUC: {results['pr_auc']:.4f}")
    print(f"F1: {results['f1']:.4f}  (at threshold {threshold:.5f})")
    print(
        f"Best-F1: {results['best_f1']:.4f}  "
        f"(at threshold {results['best_f1_threshold']:.5f})"
    )


if __name__ == "__main__":
    main()

# endregion
