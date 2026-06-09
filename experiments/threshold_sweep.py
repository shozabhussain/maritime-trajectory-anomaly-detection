import json
import os

import joblib
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from evaluate import (
    BASELINE_AUC,
    compute_scores,
    evaluate,
    find_best_f1_threshold,
    get_preprocessed_dtu_dataset,
)
from experiments.utils import load_trained_model
from main import AIS_CSV_PATHS, DTU_DATA_PKL, MODEL_DIR, RESULTS_DIR
from preprocessing import (
    run_preprocessing_pipeline,
)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    model = load_trained_model(device)

    x_train, m_train, _, _ = run_preprocessing_pipeline(AIS_CSV_PATHS, scaler)

    train_scores = compute_scores(model, x_train, m_train, device=device)  # mean agg
    mu, sigma = float(train_scores.mean()), float(train_scores.std())
    print(f"Train scores: mean={mu:.5f}  std={sigma:.5f}", flush=True)

    x_dtu, m_dtu, y_true = get_preprocessed_dtu_dataset(DTU_DATA_PKL, scaler)
    dtu_scores = compute_scores(model, x_dtu, m_dtu, device=device)
    roc = float(roc_auc_score(y_true, dtu_scores))

    thresholds = {
        "mu+3sigma": mu + 3 * sigma,
        "mu+2.5sigma": mu + 2.5 * sigma,
        "mu+2sigma": mu + 2 * sigma,
        "p95_train": float(np.percentile(train_scores, 95)),
        "p90_train": float(np.percentile(train_scores, 90)),
    }
    rows = {name: evaluate(dtu_scores, y_true, thr) for name, thr in thresholds.items()}
    best_thr, _ = find_best_f1_threshold(dtu_scores, y_true)
    rows["best_f1(oracle)"] = evaluate(dtu_scores, y_true, best_thr)

    print(
        f"\nDTU _120: {int(y_true.sum())}/{len(y_true)} anomalies | "
        f"ROC-AUC={roc:.4f} (threshold-independent, beats 0.79={roc > BASELINE_AUC})"
    )
    hdr = (
        f"{'threshold':<16}{'value':>10}{'Prec':>8}{'Rec':>8}{'F1':>8}"
        f"{'TP':>5}{'FN':>5}{'FP':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, m in rows.items():
        print(
            f"{name:<16}{m['threshold']:>10.4f}{m['precision']:>8.3f}{m['recall']:>8.3f}"
            f"{m['f1']:>8.3f}{m['tp']:>5d}{m['fn']:>5d}{m['fp']:>5d}"
        )

    out = {
        "roc_auc": roc,
        "aggregation": "mean",
        "train_mu": mu,
        "train_sigma": sigma,
        "n_anomalies": int(y_true.sum()),
        "n_total": int(len(y_true)),
        "thresholds": rows,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "threshold_sweep.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {os.path.join(RESULTS_DIR, 'threshold_sweep.json')}")


if __name__ == "__main__":
    main()
