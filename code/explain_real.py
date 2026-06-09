"""
Test explain.py on real data: the trained LSTM-AE and the DTU evaluation set.

Picks a few interesting trajectories (top-scoring overall, top-ranked
anomalies, lowest-scoring normals) and prints their explanations. Pass
--shap to also compute GradientExplainer attributions and compare them
to reconstruction-share attribution side by side.
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from evaluate import get_preprocessed_dtu_dataset, load_dtu_raw_latlon
from explain import (
    MODEL_FEATURES, actionability_score, explain_one, make_callables, verify_faithfulness,
)
from model import LSTMAE


REPO = HERE.parent
MODEL_PATH = REPO / "models" / "lstm_ae_best.pt"
SCALER_PATH = REPO / "models" / "scaler.pkl"
META_PATH = REPO / "models" / "meta.json"
DTU_PKL = REPO / "data" / "DTU Dataset" / (
    "data_AIS_Custom_13122021_13122021_CarFisHigMilPasPleSaiTan_600_43200_120.pkl"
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


def build_shap_background(x_dtu, y_true, n=20, seed=0):
    """Background set for GradientExplainer: a sample of labelled-normal DTU rows."""
    rng = np.random.default_rng(seed)
    norm_idx = np.where(y_true == 0)[0]
    chosen = rng.choice(norm_idx, size=min(n, len(norm_idx)), replace=False)
    return torch.tensor(x_dtu[chosen], dtype=torch.float32)


def _print_attribution_comparison(exp):
    """Side-by-side per-group share for recon vs SHAP, plus top-group agreement."""
    recon, shap = exp.why_recon, exp.why_shap
    keys = list(recon.keys())
    width = max(len(k) for k in keys)
    print(f"  {'group':<{width}}  recon%   shap%")
    for k in keys:
        r = recon[k] * 100
        s = shap[k] * 100
        print(f"  {k:<{width}}  {r:6.1f}  {s:6.1f}")
    top_recon = max(recon, key=recon.get)
    top_shap = max(shap, key=shap.get)
    agree = "AGREE" if top_recon == top_shap else "DISAGREE"
    print(f"  top: recon={top_recon}  shap={top_shap}  -> {agree}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shap", action="store_true",
                        help="Also compute GradientExplainer SHAP attributions and compare.")
    parser.add_argument("--shap_bg", type=int, default=20,
                        help="Background set size for GradientExplainer.")
    parser.add_argument("--out", default=str(REPO / "results" / "h8_results.json"),
                        help="Path to write H8 quantitative results JSON.")
    args = parser.parse_args()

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

    shap_background = (
        build_shap_background(x_dtu, y_true, n=args.shap_bg) if args.shap else None
    )
    if args.shap:
        print(f"SHAP background: {tuple(shap_background.shape)}\n")

    results = {
        "detection_context": {
            "threshold": float(threshold),
            "threshold_method": str(meta.get("threshold_method", "?")),
            "n_flagged": int((scores > threshold).sum()),
            "n_anomalies_dtu": int(y_true.sum()),
            "n_trajectories_dtu": int(len(y_true)),
            "score_min": float(scores.min()),
            "score_max": float(scores.max()),
            "score_mean": float(scores.mean()),
        },
    }

    # Faithfulness sanity check on a sample of picks
    print("Faithfulness sanity check (first 3 picks)")
    faith_checks = []
    for idx in picks[:3]:
        chk = verify_faithfulness(
            x=x_dtu[idx], mask=masks_dtu[idx],
            predict_fn=predict_fn, score_fn=score_fn,
        )
        print(f"  #{idx}  score_model={chk['score_model']:.6f}  contribs_sum={chk['contribs_sum']:.6f}"
              f"  match={chk['score_match']}  shares_sum_to_1={chk['shares_sum_to_1']}")
        faith_checks.append({
            "idx": int(idx),
            "score_model": chk["score_model"],
            "contribs_sum": chk["contribs_sum"],
            "abs_deviation": abs(chk["score_model"] - chk["contribs_sum"]),
            "score_match": chk["score_match"],
            "shares_sum_to_1": chk["shares_sum_to_1"],
        })
    results["faithfulness"] = {
        "n_checked": len(faith_checks),
        "all_passed": all(c["score_match"] and c["shares_sum_to_1"] for c in faith_checks),
        "max_abs_deviation": max((c["abs_deviation"] for c in faith_checks), default=0.0),
        "per_trajectory": faith_checks,
    }

    print("\n" + "=" * 78)
    example_payloads = []
    for idx in picks:
        label = "ANOMALY" if y_true[idx] == 1 else "normal"
        is_flagged = bool(scores[idx] > threshold)
        use_shap_here = args.shap and is_flagged  # paper: SHAP applied only to flagged
        print(f"\nTrajectory #{idx}  label={label}  score={scores[idx]:.4f}  flagged={is_flagged}")
        exp = explain_one(
            x=x_dtu[idx], mask=masks_dtu[idx],
            traj_id=f"dtu_{idx}_{label}", threshold=threshold,
            predict_fn=predict_fn, score_fn=score_fn,
            raw_latlon=raw_latlon[idx],
            use_shap=use_shap_here, shap_model=model, shap_background=shap_background,
        )
        payload = exp.to_operator_payload()
        payload["dtu_label"] = label
        print(json.dumps(payload, indent=2))
        if use_shap_here:
            _print_attribution_comparison(exp)
        print("-" * 78)
        example_payloads.append(payload)
    results["example_payloads"] = example_payloads

    # Attribution-agreement rate across all flagged trajectories (paper H8 metric).
    if args.shap:
        flagged_idx = np.where(scores > threshold)[0]
        print(f"\n{'=' * 78}\nAttribution agreement rate over all flagged trajectories ({len(flagged_idx)})")
        per_traj = []
        agree = 0
        for idx in flagged_idx:
            exp = explain_one(
                x=x_dtu[idx], mask=masks_dtu[idx],
                traj_id=f"dtu_{idx}", threshold=threshold,
                predict_fn=predict_fn, score_fn=score_fn,
                raw_latlon=raw_latlon[idx],
                use_shap=True, shap_model=model, shap_background=shap_background,
            )
            tr = max(exp.why_recon, key=exp.why_recon.get)
            ts = max(exp.why_shap, key=exp.why_shap.get)
            is_agree = tr == ts
            print(f"  #{idx}  recon={tr}  shap={ts}  -> {'AGREE' if is_agree else 'DISAGREE'}")
            per_traj.append({
                "idx": int(idx),
                "score": float(scores[idx]),
                "top_recon": tr,
                "top_shap": ts,
                "agree": bool(is_agree),
            })
            if is_agree:
                agree += 1
        rate = (agree / len(flagged_idx)) if len(flagged_idx) else None
        if rate is not None:
            print(f"\nAgreement rate: {agree}/{len(flagged_idx)} = {rate*100:.1f}%")
        results["attribution_agreement"] = {
            "scope": "flagged_only",
            "n": int(len(flagged_idx)),
            "n_agree": int(agree),
            "rate": rate,
            "per_trajectory": per_traj,
        }
    else:
        results["attribution_agreement"] = None

    # Operator-trust proxy: actionability checklist across flagged trajectories.
    # Condition A = score only.  Condition B = full structured explanation.
    flagged_idx = np.where(scores > threshold)[0]
    print(f"\n{'=' * 78}\nActionability (operator-trust proxy) over flagged trajectories ({len(flagged_idx)})")
    per_traj_act = []
    a_total, b_total = 0.0, 0.0
    for idx in flagged_idx:
        # Build both payloads from the same explanation object.
        use_shap_here = args.shap
        exp = explain_one(
            x=x_dtu[idx], mask=masks_dtu[idx],
            traj_id=f"dtu_{idx}", threshold=threshold,
            predict_fn=predict_fn, score_fn=score_fn,
            raw_latlon=raw_latlon[idx],
            use_shap=use_shap_here, shap_model=model, shap_background=shap_background,
        )
        a_score = actionability_score(exp.to_score_only_payload())
        b_score = actionability_score(exp.to_operator_payload())
        a_total += a_score["score"]
        b_total += b_score["score"]
        per_traj_act.append({
            "idx": int(idx),
            "score_only": a_score,
            "full_explanation": b_score,
        })
        print(f"  #{idx}  score_only={a_score['score']:.2f}  full={b_score['score']:.2f}")

    n_flag = max(len(flagged_idx), 1)
    a_mean = a_total / n_flag
    b_mean = b_total / n_flag
    ratio = (b_mean / a_mean) if a_mean > 0 else None
    print(f"\nMean actionability:  score-only={a_mean:.3f}   full-explanation={b_mean:.3f}")
    if ratio is not None:
        print(f"Ratio (full / score-only): {ratio:.2f}x")

    results["operator_trust_proxy"] = {
        "metric": "actionability_checklist",
        "questions": ["what", "when", "where", "why"],
        "n_flagged": int(len(flagged_idx)),
        "mean_score_only": a_mean,
        "mean_full_explanation": b_mean,
        "ratio": ratio,
        "per_trajectory": per_traj_act,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nH8 results saved -> {out_path}")

    assert scores.max() > scores.min()
    print("\n[OK] real-data test passed.")


if __name__ == "__main__":
    main()
