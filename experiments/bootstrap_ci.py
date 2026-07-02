import json
import os

import joblib
import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from evaluate import compute_scores, get_preprocessed_dtu_dataset
from experiments.utils import load_trained_model
from main import DTU_DATA_PKL, MODEL_DIR, RESULTS_DIR

N_BOOT = 2000
SEED = 42

def _calibrated_threshold() -> float:
    """The operating threshold from the published run (p95 of training scores).

    Read from h7_results.json so the F1 CI is computed at exactly the reported
    operating point rather than re-deriving it here.
    """
    with open(os.path.join(RESULTS_DIR, "h7_results.json")) as f:
        return float(json.load(f)["threshold"])


def _metrics(scores: np.ndarray, y_true: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (scores > threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def stratified_bootstrap(
    scores: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
    n_boot: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)

    samples: dict[str, list[float]] = {"roc_auc": [], "pr_auc": [], "f1": []}
    for _ in range(n_boot):
        idx = np.concatenate(
            [
                rng.choice(pos_idx, size=pos_idx.size, replace=True),
                rng.choice(neg_idx, size=neg_idx.size, replace=True),
            ]
        )
        m = _metrics(scores[idx], y_true[idx], threshold)
        for k, v in m.items():
            samples[k].append(v)

    point = _metrics(scores, y_true, threshold)
    out: dict[str, dict[str, float]] = {}
    for k, vals in samples.items():
        arr = np.asarray(vals)
        out[k] = {
            "point": point[k],
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)),
            "ci_lower": float(np.percentile(arr, 2.5)),
            "ci_upper": float(np.percentile(arr, 97.5)),
        }
    return out


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    model = load_trained_model(device)

    x_dtu, masks_dtu, y_true = get_preprocessed_dtu_dataset(DTU_DATA_PKL, scaler)
    scores = compute_scores(model, x_dtu, masks_dtu, device=device)  # mean aggregation

    threshold = _calibrated_threshold()
    point_roc = roc_auc_score(y_true, scores)
    print(
        f"Sanity: point ROC-AUC = {point_roc:.4f} "
        f"(should match published h7_results ~0.837)\n"
    )

    ci = stratified_bootstrap(scores, y_true, threshold, N_BOOT, SEED)

    # ---- paste-ready table ----
    print(
        f"Stratified bootstrap ({N_BOOT} replicates, seed {SEED}, "
        f"{int(y_true.sum())}/{len(y_true)} anomalies, threshold={threshold:.4f})\n"
    )
    hdr = f"{'metric':<10}{'point':>9}{'mean':>9}{'std':>8}{'95% CI':>20}"
    print(hdr)
    print("-" * len(hdr))
    for name in ("roc_auc", "pr_auc", "f1"):
        s = ci[name]
        ci_str = f"[{s['ci_lower']:.3f}, {s['ci_upper']:.3f}]"
        print(
            f"{name:<10}{s['point']:>9.4f}{s['mean']:>9.4f}{s['std']:>8.4f}{ci_str:>20}"
        )

    out = {
        "n_boot": N_BOOT,
        "seed": SEED,
        "threshold": threshold,
        "n_anomalies": int(y_true.sum()),
        "n_total": int(len(y_true)),
        "method": "stratified_bootstrap_eval_only",
        "metrics": ci,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    dest = os.path.join(RESULTS_DIR, "bootstrap_ci.json")
    with open(dest, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {dest}")


if __name__ == "__main__":
    main()
