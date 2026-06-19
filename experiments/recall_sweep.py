import json
import os
import joblib
import torch

from typing import get_args

from evaluate import (
    Aggregation,
    aggregate_scores,
    compute_timestep_errors,
    evaluate,
    get_preprocessed_dtu_dataset,
)
from experiments.utils import load_trained_model
from main import DTU_DATA_PKL, MODEL_DIR, RESULTS_DIR


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    model = load_trained_model(device)

    x_dtu, masks_dtu, y_true = get_preprocessed_dtu_dataset(DTU_DATA_PKL, scaler)

    grid, masks = compute_timestep_errors(model, x_dtu, masks_dtu, device=device)

    rows: dict[str, dict] = {}

    for agg in get_args(Aggregation):
        scores = aggregate_scores(grid, masks, method=agg)
        rows[agg] = evaluate(scores, y_true, use_best_f1=True)

    # ---- table (metrics at each aggregation's best-F1 threshold) ----
    n_anom = int(y_true.sum())
    print(f"\nDTU: {n_anom} anomalies / {len(y_true)} trajectories")
    print("Metrics at each aggregation's F1-optimal threshold:\n")
    hdr = (
        f"{'aggregation':<12}{'ROC-AUC':>9}{'PR-AUC':>9}{'F1*':>8}"
        f"{'Prec*':>8}{'Rec*':>8}{'TP':>5}{'FN':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for agg, m in rows.items():
        mark = "  <- beats 0.79" if m["beats_baseline"] else ""
        print(
            f"{agg:<12}{m['roc_auc']:>9.4f}{m['pr_auc']:>9.4f}{m['f1']:>8.4f}"
            f"{m['precision']:>8.4f}{m['recall']:>8.4f}{m['tp']:>5d}{m['fn']:>5d}{mark}"
        )

    # 'mean' must reproduce the published ROC-AUC (~0.837) - sanity check.
    print(
        f"\nSanity: mean-aggregation ROC-AUC = {rows['mean']['roc_auc']:.4f} "
        f"(should match published h7_results ~0.837)"
    )

    out = os.path.join(RESULTS_DIR, "recall_sweep.json")
    with open(out, "w") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
