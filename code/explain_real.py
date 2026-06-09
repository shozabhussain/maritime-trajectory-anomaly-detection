"""
Test explain.py on real data: the trained LSTM-AE and the DTU evaluation set.

Picks a few interesting trajectories (top-scoring overall, top-ranked
anomalies, lowest-scoring normals) and prints their explanations.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from evaluate import get_preprocessed_dtu_dataset, load_dtu_raw_latlon
from explain import MODEL_FEATURES, explain_one, make_callables
from model import LSTMAE


REPO = HERE.parent
MODEL_PATH = REPO / "models" / "lstm_ae_best.pt"
SCALER_PATH = REPO / "models" / "scaler.pkl"
META_PATH = REPO / "models" / "meta.json"
DTU_PKL = REPO / "data" / "DTU Dataset" / (
    "data_AIS_Custom_13122021_13122021_CarFisHigMilPasPleSaiTan_600_99999999_0.pkl"
)


def load_artifacts():
    with open(META_PATH) as f:
        meta = json.load(f)
    hp = meta["hp"]

    model = LSTMAE(
        input_size=hp["input_size"],
        hidden_size=hp["hidden_size"],
        latent_size=hp["latent_size"],
        seq_len=hp["seq_len"],
        num_layers=hp["num_layers"],
        dropout=hp["dropout"],
    )
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()

    scaler = joblib.load(SCALER_PATH)
    return model, scaler, meta


def pick_trajectories(scores, y_true, n_each=3):
    """Top-N highest scores, top-N ranked anomalies, bottom-N normals."""
    chosen = list(np.argsort(scores)[::-1][:n_each])

    anom_idx = np.where(y_true == 1)[0]
    chosen += list(anom_idx[np.argsort(scores[anom_idx])[::-1]][:n_each])

    norm_idx = np.where(y_true == 0)[0]
    chosen += list(norm_idx[np.argsort(scores[norm_idx])][:n_each])

    seen, out = set(), []
    for i in chosen:
        i = int(i)
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def main():
    model, scaler, meta = load_artifacts()
    threshold = float(meta["threshold"])
    print(f"Model: input={meta['hp']['input_size']}  seq_len={meta['hp']['seq_len']}  threshold={threshold:.4f}")
    assert meta["hp"]["input_size"] == len(MODEL_FEATURES)

    x_dtu, masks_dtu, y_true = get_preprocessed_dtu_dataset(str(DTU_PKL), scaler)
    raw_latlon = load_dtu_raw_latlon(str(DTU_PKL))
    assert raw_latlon.shape[:2] == x_dtu.shape[:2], (raw_latlon.shape, x_dtu.shape)

    x_t = torch.tensor(x_dtu, dtype=torch.float32)
    m_t = torch.tensor(masks_dtu, dtype=torch.bool)
    with torch.no_grad():
        scores = model.anomaly_score(x_t, m_t).numpy()

    print(f"\nScore range: [{scores.min():.4f}, {scores.max():.4f}]  mean={scores.mean():.4f}")
    print(f"Flagged at threshold {threshold:.4f}: {int((scores > threshold).sum())}/{len(scores)}")
    print(f"Labelled anomalies: {int(y_true.sum())}/{len(y_true)}")

    picks = pick_trajectories(scores, y_true, n_each=3)
    print(f"\nExplaining {len(picks)} trajectories: {picks}\n")

    predict_fn, score_fn = make_callables(model)

    print("=" * 78)
    for idx in picks:
        label = "ANOMALY" if y_true[idx] == 1 else "normal"
        print(f"\nTrajectory #{idx}  label={label}  score={scores[idx]:.4f}")
        exp = explain_one(
            x=x_dtu[idx], mask=masks_dtu[idx],
            traj_id=f"dtu_{idx}_{label}", threshold=threshold,
            predict_fn=predict_fn, score_fn=score_fn,
            raw_latlon=raw_latlon[idx],
            use_shap=False,
        )
        print(json.dumps(exp.to_operator_payload(), indent=2))
        print("-" * 78)

    assert scores.max() > scores.min()
    print("\n[OK] real-data test passed.")


if __name__ == "__main__":
    main()
