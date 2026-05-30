import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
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
from preprocessing import FEATURES, apply_scaler, pad_or_truncate

BASELINE_AUC = 0.79


# region DTU preprocessing


def get_preprocessed_dtu_dataset(
    pkl_path: str, scaler: MinMaxScaler
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # The file stores N trajectories as N sequentially pickled dicts.
    # A single pickle.load() only returns the first one; loop until EOFError.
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
        lat = np.array(track["lat"], dtype=np.float32)
        lon = np.array(track["lon"], dtype=np.float32)
        sog = np.array(track["speed"], dtype=np.float32)
        cog_raw = np.array(track["course"], dtype=np.float32)

        cog_sin = np.sin(np.deg2rad(cog_raw))
        cog_cos = np.cos(np.deg2rad(cog_raw))
        # Heading not in DTU data – use COG as fallback
        heading_sin = cog_sin.copy()
        heading_cos = cog_cos.copy()

        seq = np.stack(
            [lat, lon, sog, cog_sin, cog_cos, heading_sin, heading_cos], axis=1
        )
        seq = np.nan_to_num(seq, nan=0.0)
        trajectories.append(seq)
        labels.append(int(outlier_labels[i]))

    seqs, masks = zip(*[pad_or_truncate(s) for s in trajectories])

    x_dtu_raw = np.stack(seqs)
    masks_dtu = np.stack(masks)
    y_true = np.array(labels, dtype=np.int64)

    print(f"DTU dataset: {x_dtu_raw.shape}  |  anomalies: {y_true.sum()}/{len(y_true)}")

    df_dtu = pd.DataFrame(
        x_dtu_raw.reshape(-1, len(FEATURES)),
        columns=FEATURES,
    )
    df_dtu = apply_scaler(df_dtu, scaler)
    x_dtu = df_dtu.values.reshape(x_dtu_raw.shape).astype(np.float32)

    return x_dtu, masks_dtu, y_true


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
    feature_names: list[str] | None = None,
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    model.eval()
    x_tensor = torch.tensor(x, dtype=torch.float32).to(device)
    m_tensor = torch.tensor(masks, dtype=torch.bool).to(device)
    with torch.no_grad():
        errs = model.feature_reconstruction_error(x_tensor, m_tensor).cpu().numpy()

    d = errs.shape[1]
    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(d)]
    return {name: errs[:, i] for i, name in enumerate(feature_names)}


# endregion

# region Evaluate


def evaluate(
    scores: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
    verbose: bool = True,
) -> dict:
    y_pred = (scores > threshold).astype(int)

    roc_auc = roc_auc_score(y_true, scores)
    pr_auc = average_precision_score(y_true, scores)

    # Handle edge case: no positives predicted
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

    if verbose:
        _print_results(results)

    return results


def _print_results(r: dict) -> None:
    sep = "─" * 50
    print(f"\n{sep}")
    print(f"  Evaluation on DTU dataset (N={r['n_normal']+r['n_anomalies']})")
    print(sep)
    print(f"ROC-AUC: {r['roc_auc']:.4f}. Beats baseline? {r['beats_baseline']}")
    print(f"PR-AUC: {r['pr_auc']:.4f}")
    print(f"F1: {r['f1']:.4f}")
    print(f"Precision: {r['precision']:.4f}   Recall: {r['recall']:.4f}")
    print(f"TP={r['tp']}  FP={r['fp']}  TN={r['tn']}  FN={r['fn']}")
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
    print(f"Best-F1 threshold: {best_thr:.5f}  →  F1={best_f1:.4f}")

    feat_errs = compute_feature_errors(model, x_dtu, masks_dtu, feature_names, device)
    results["scores"] = scores
    results["feature_errors"] = feat_errs
    results["best_f1_threshold"] = best_thr
    results["best_f1"] = best_f1
    return results


# endregion
