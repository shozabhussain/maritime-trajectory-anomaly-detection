import pickle
from typing import Literal

import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from model import LSTMAE
from preprocessing import (
    FEATURE_SETS,
    pad_or_truncate,
)

BASELINE_AUC = 0.79


# region DTU preprocessing


def get_preprocessed_dtu_dataset(
    pkl_path: str, scaler: StandardScaler, feature_set: str = "base7"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = FEATURE_SETS[feature_set]
    tracks = []

    with open(pkl_path, "rb") as f:
        while True:
            try:
                tracks.append(pickle.load(f))
            except EOFError:
                break

    info_path = pkl_path.replace("data_", "datasetInfo_")
    with open(info_path, "rb") as f:
        info = pickle.load(f)

    outlier_labels = info["outlierLabels"]  # ndarray (N,) int32

    trajectories, labels = [], []
    for i, track in enumerate(tracks):
        sog = np.array(track["speed"], dtype=np.float32)
        cog_raw = np.array(track["course"], dtype=np.float32)

        heading_raw = np.array(track.get("heading", cog_raw), dtype=np.float32)
        heading_raw = np.where(heading_raw == 511, np.nan, heading_raw)

        cog_sin = np.sin(np.deg2rad(cog_raw))
        cog_cos = np.cos(np.deg2rad(cog_raw))

        heading_sin = np.sin(np.deg2rad(heading_raw))
        heading_cos = np.cos(np.deg2rad(heading_raw))
        heading_sin = np.where(np.isnan(heading_sin), cog_sin, heading_sin)
        heading_cos = np.where(np.isnan(heading_cos), cog_cos, heading_cos)

        rot = np.diff(cog_raw, prepend=cog_raw[0])
        rot = ((rot + 180) % 360) - 180

        acc = np.diff(sog, prepend=sog[0])

        lat = np.array(track["lat"], dtype=np.float32)
        lon = np.array(track["lon"], dtype=np.float32)

        channels = {
            "sog": sog,
            "cog_sin": cog_sin,
            "cog_cos": cog_cos,
            "heading_sin": heading_sin,
            "heading_cos": heading_cos,
            "rot": rot,
            "acc": acc,
            "lat": lat,
            "lon": lon,
        }

        seq = np.stack([channels[f] for f in features], axis=1)
        seq = np.nan_to_num(seq, nan=0.0)
        trajectories.append(seq)
        labels.append(int(outlier_labels[i]))

    seqs, masks = zip(*[pad_or_truncate(s) for s in trajectories])

    x_dtu_raw = np.stack(seqs)
    masks_dtu = np.stack(masks)
    y_true = np.array(labels, dtype=np.int64)

    print(f"DTU dataset: {x_dtu_raw.shape}  |  anomalies: {y_true.sum()}/{len(y_true)}")

    flat = x_dtu_raw.reshape(-1, len(features))
    x_dtu = scaler.transform(flat).reshape(x_dtu_raw.shape).astype(np.float32)

    return x_dtu, masks_dtu, y_true


def load_dtu_raw_latlon(pkl_path: str) -> np.ndarray:
    """Padded raw (unscaled) lat/lon for each DTU trajectory, shape (N, SEQ_LEN, 2).

    Uses the same pad_or_truncate as the feature sequences so timestep indices
    line up with the model input — peak_t from explain.py addresses the same
    point in both arrays.
    """
    tracks = []
    with open(pkl_path, "rb") as f:
        while True:
            try:
                tracks.append(pickle.load(f))
            except EOFError:
                break

    padded = []
    for track in tracks:
        latlon = np.stack(
            [np.array(track["lat"], dtype=np.float32),
             np.array(track["lon"], dtype=np.float32)],
            axis=1,
        )
        arr, _ = pad_or_truncate(latlon)
        padded.append(arr)
    return np.stack(padded)


# region Score computation


def compute_scores(
    model: LSTMAE,
    x: np.ndarray,
    masks: np.ndarray,
    device: str = "cpu",
) -> np.ndarray:
    model.eval()
    x_tensor = torch.tensor(x, dtype=torch.float32).to(device)
    m_tensor = torch.tensor(masks, dtype=torch.bool).to(device)
    with torch.no_grad():
        scores = model.anomaly_score(x_tensor, m_tensor).cpu().numpy()
    return scores


def compute_feature_errors(
    model: LSTMAE,
    x: np.ndarray,
    masks: np.ndarray,
    feature_names: list[str],
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    model.eval()
    x_tensor = torch.tensor(x, dtype=torch.float32).to(device)
    m_tensor = torch.tensor(masks, dtype=torch.bool).to(device)
    with torch.no_grad():
        errs = model.feature_reconstruction_error(x_tensor, m_tensor).cpu().numpy()

    return {name: errs[:, i] for i, name in enumerate(feature_names)}


# endregion

# region Score aggregation

Aggregation = Literal["mean", "max", "topk_mean", "p95"]


def compute_timestep_errors(
    model: LSTMAE,
    x: np.ndarray,
    masks: np.ndarray,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    x_tensor = torch.tensor(x, dtype=torch.float32).to(device)
    m_tensor = torch.tensor(masks, dtype=torch.bool).to(device)

    with torch.no_grad():
        grid = model.timestep_reconstruction_error(x_tensor, m_tensor).cpu().numpy()

    return grid, masks.astype(bool)


def aggregate_scores(
    error_grid: np.ndarray,
    masks: np.ndarray,
    method: Aggregation = "mean",
    topk_frac: float = 0.1,
    percentile: float = 95.0,
) -> np.ndarray:
    n = error_grid.shape[0]
    scores = np.zeros(n, dtype=np.float64)

    for i in range(n):
        valid = error_grid[i][masks[i]]
        if valid.size == 0:
            continue
        if method == "mean":
            scores[i] = valid.mean()
        elif method == "max":
            scores[i] = valid.max()
        elif method == "topk_mean":
            k = max(1, int(round(topk_frac * valid.size)))
            scores[i] = np.sort(valid)[-k:].mean()
        else:  # method == "p95"
            scores[i] = float(np.percentile(valid, percentile))

    return scores


# endregion

# region Evaluate


def evaluate(
    scores: np.ndarray,
    y_true: np.ndarray,
    threshold: float | None = None,
    use_best_f1: bool = False,
) -> dict:
    if use_best_f1:
        threshold, best_f1 = find_best_f1_threshold(scores=scores, y_true=y_true)

    y_pred = (scores > threshold).astype(int)

    roc_auc = roc_auc_score(y_true, scores)
    pr_auc = average_precision_score(y_true, scores)

    # Handle edge case: no positives predicted
    if use_best_f1:
        f1 = best_f1
    else:
        f1 = f1_score(y_true, y_pred, zero_division=0)

    pre = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    results = dict(
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        f1=f1,
        precision=pre,
        recall=rec,
        tp=int(tp),
        fp=int(fp),
        tn=int(tn),
        fn=int(fn),
        threshold=threshold,
        n_anomalies=int(y_true.sum()),
        n_normal=int((1 - y_true).sum()),
        beats_baseline=roc_auc > BASELINE_AUC,
    )

    _print_results(results)

    return results


def _print_results(results: dict) -> None:
    sep = "-" * 50
    print(f"\n{sep}")
    print(
        f"  Evaluation on DTU dataset (N={results['n_normal']+results['n_anomalies']})"
    )
    print(sep)
    print(
        f"ROC-AUC: {results['roc_auc']:.4f}. Beats baseline? {results['beats_baseline']}"
    )
    print(f"PR-AUC: {results['pr_auc']:.4f}")
    print(f"F1: {results['f1']:.4f}")
    print(f"Precision: {results['precision']:.4f}   Recall: {results['recall']:.4f}")
    print(
        f"TP={results['tp']}  FP={results['fp']}  TN={results['tn']}  FN={results['fn']}"
    )
    print(sep)

    hints = []

    if not results["beats_baseline"]:
        hints.append("below baseline - fix the model before touching the threshold")

    auc_gap = results["roc_auc"] - results["pr_auc"]
    if auc_gap > 0.15:
        hints.append(f"ROC/PR gap {auc_gap:.2f} - too many FP on the rare class")

    if results["fn"] > 0 and results["fp"] == 0:
        hints.append(f"threshold too high - missing {results['fn']} anomalies")
    elif results["fp"] > 0 and results["fn"] == 0:
        hints.append(f"threshold too low - {results['fp']} false alarms, no misses")
    elif results["fn"] > results["fp"] * 2:
        hints.append(
            f"FN ({results['fn']}) >> FP ({results['fp']}) - lower the threshold"
        )
    elif results["fp"] > results["fn"] * 2:
        hints.append(
            f"FP ({results['fp']}) >> FN ({results['fn']}) - raise the threshold"
        )

    if results["precision"] > 0 and results["recall"] > 0:
        if results["precision"] < 0.4 and results["recall"] > 0.7:
            hints.append("catching most anomalies but too noisy - raise threshold")
        elif results["recall"] < 0.4 and results["precision"] > 0.7:
            hints.append("clean flags but missing too much - lower threshold")

    if results["f1"] == 0.0:
        hints.append("F1=0, model flags nothing - run find_best_f1_threshold()")

    if hints:
        print("  !  " + " | ".join(hints))
        print(sep)


# endregion

# region Plots


def roc_curve_data(
    scores: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return FPR, TPR, thresholds for a ROC curve plot."""
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    return {"fpr": fpr, "tpr": tpr, "thresholds": thresholds}


def pr_curve_data(
    scores: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return Precision, Recall, thresholds for a PR curve plot."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    return {"precision": precision, "recall": recall, "thresholds": thresholds}


def find_best_f1_threshold(
    scores: np.ndarray,
    y_true: np.ndarray,
) -> tuple[float, float]:
    # F1 = 2 * (Precision * Recall) / (Precision + Recall)

    precision, recall, thresholds = precision_recall_curve(y_true, scores)

    # Avoid division by zero
    denom = precision + recall
    f1s = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
    best = np.argmax(f1s[:-1])  # last element has no threshold
    return float(thresholds[best]), float(f1s[best])


# endregion

# region Full pipeline


def full_evaluation(
    model: LSTMAE,
    x_dtu: np.ndarray,
    masks_dtu: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
    feature_names: list[str] | None = None,
    device: str = "cpu",
) -> dict:
    scores = compute_scores(model, x_dtu, masks_dtu, device=device)
    results = evaluate(scores, y_true, threshold)

    best_thr, best_f1 = find_best_f1_threshold(scores, y_true)
    gap = best_thr - threshold
    direction = "raise" if gap > 0 else "lower"
    print(
        f"Best-F1 threshold: {best_thr:.5f}  ->  F1={best_f1:.4f}  (calibrated: {threshold:.5f}, {direction} by {abs(gap):.5f})"
    )

    feat_errs = compute_feature_errors(model, x_dtu, masks_dtu, feature_names, device)
    results["scores"] = scores
    results["feature_errors"] = feat_errs
    results["best_f1_threshold"] = best_thr
    results["best_f1"] = best_f1
    return results


# endregion
