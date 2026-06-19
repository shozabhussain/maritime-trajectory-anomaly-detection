import json
import os

import joblib
import matplotlib

from experiments.utils import load_trained_model
from main import DTU_DATA_PKL, MODEL_DIR, RESULTS_DIR

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from evaluate import (
    compute_scores,
    evaluate,
    find_best_f1_threshold,
    get_preprocessed_dtu_dataset,
    pr_curve_data,
    roc_curve_data,
)

PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(PLOTS_DIR, exist_ok=True)

    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    model = load_trained_model(device)

    with open(os.path.join(RESULTS_DIR, "threshold_sweep.json")) as f:
        sweep = json.load(f)
    threshold = sweep["thresholds"]["p95_train"]["threshold"]
    print(
        f"Operating point: mean aggregation @ p95 training threshold = {threshold:.4f}"
    )

    x_dtu, masks_dtu, y_true = get_preprocessed_dtu_dataset(DTU_DATA_PKL, scaler)
    scores = compute_scores(model, x_dtu, masks_dtu, device=device)

    results = evaluate(scores, y_true, threshold)
    best_thr, best_f1 = find_best_f1_threshold(scores, y_true)
    results["best_f1_threshold"] = best_thr
    results["best_f1"] = best_f1
    results["aggregation"] = "mean"
    results["threshold_method"] = "p95_train"

    # ---- save official results (scalars only) ----
    serialisable = {
        k: v for k, v in results.items() if isinstance(v, (int, float, bool, str))
    }
    out_json = os.path.join(RESULTS_DIR, "h7_results.json")
    with open(out_json, "w") as f:
        json.dump(serialisable, f, indent=2)
    print(f"Official results -> {out_json}")

    # ---- plots ----
    roc = roc_curve_data(scores, y_true)
    pr = pr_curve_data(scores, y_true)

    # ROC
    plt.figure(figsize=(5, 5))
    plt.plot(
        roc["fpr"],
        roc["tpr"],
        color="C0",
        label=f"LSTM-AE (AUC = {results['roc_auc']:.3f})",
    )
    plt.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (DTU, N=521)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "roc_curve.png"), dpi=150)
    plt.close()

    # PR
    base_rate = float(y_true.mean())
    plt.figure(figsize=(5, 5))
    plt.plot(
        pr["recall"],
        pr["precision"],
        color="C1",
        label=f"LSTM-AE (AP = {results['pr_auc']:.3f})",
    )
    plt.axhline(
        base_rate, ls="--", color="gray", lw=1, label=f"chance ({base_rate:.3f})"
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (DTU, N=521)")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "pr_curve.png"), dpi=150)
    plt.close()

    # Confusion matrix at p95
    y_pred = (scores > threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    disp = ConfusionMatrixDisplay(cm, display_labels=["normal", "anomaly"])
    disp.plot(cmap="Blues", colorbar=False)
    plt.title(f"Confusion Matrix (p95, thr={threshold:.1f})")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
