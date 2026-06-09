"""
H8: explanations for flagged AIS trajectories.

For each flagged trajectory we produce:
  - when:  the timestep window where reconstruction error is highest
  - where: the position at that peak (in scaled units)
  - why:   per-feature share of the anomaly score (reconstruction-based,
           and optionally SHAP)
  - summary: a short text description
"""

from dataclasses import dataclass

import numpy as np
import torch


# Must match preprocessing.FEATURES order.
MODEL_FEATURES = ["sog", "cog_sin", "cog_cos", "heading_sin", "heading_cos", "rot", "acc"]

# Operator-readable grouping of model features. Course (direction of motion) and
# heading (where the bow points) are kept separate: a mismatch is itself a
# meaningful signal (drift, evasion).
OPERATOR_GROUPS = {
    "speed":    ["sog"],
    "course":   ["cog_sin", "cog_cos"],
    "heading":  ["heading_sin", "heading_cos"],
    "dynamics": ["rot", "acc"],
}


@dataclass
class TrajectoryExplanation:
    traj_id: str
    anomaly_score: float
    flagged: bool
    threshold: float

    when_start: int
    when_end: int
    where_lat: float
    where_lon: float

    why_recon: dict           # share per operator feature, sums to 1
    why_shap: dict | None     # same shape, None if SHAP skipped

    # raw signals for plotting later
    temporal_profile: list
    feature_error_grid: list
    shap_grid: list | None

    summary: str = ""

    def to_operator_payload(self):
        """The dict shown as 'Condition B' in the H8 A/B comparison."""
        return {
            "traj_id": self.traj_id,
            "score": round(self.anomaly_score, 4),
            "flagged": self.flagged,
            "when": f"timesteps {self.when_start}-{self.when_end}",
            "where": {"lat": round(self.where_lat, 3),
                      "lon": round(self.where_lon, 3)},
            "why": {k: round(v, 3) for k, v in self.why_recon.items()},
            "why_shap": (None if self.why_shap is None
                         else {k: round(v, 3) for k, v in self.why_shap.items()}),
            "summary": self.summary,
        }

    def to_score_only_payload(self):
        """The dict shown as 'Condition A' (score only)."""
        return {"traj_id": self.traj_id,
                "score": round(self.anomaly_score, 4),
                "flagged": self.flagged}


def make_callables(model):
    """Wrap a trained LSTMAE into (predict_fn, score_fn)."""
    model.eval()

    def predict_fn(x):
        with torch.no_grad():
            return model(x)

    def score_fn(x, mask):
        with torch.no_grad():
            return model.anomaly_score(x, mask)

    return predict_fn, score_fn


def temporal_profile(x, x_hat, mask):
    """Mean squared error per timestep. Padded steps become NaN."""
    err = (x - x_hat) ** 2
    per_t = err.mean(axis=1)
    return np.where(mask, per_t, np.nan)


def locate_peak(profile, mask, percentile=85.0, min_window=5):
    """Largest contiguous window above the trajectory's own `percentile`-th
    value. Falls back to argmax if no run reaches `min_window` steps."""
    valid_vals = profile[mask]
    if len(valid_vals) == 0 or np.all(np.isnan(valid_vals)):
        return (0, 0)

    thresh = np.nanpercentile(valid_vals, percentile)
    high = (profile >= thresh) & mask

    best_start, best_end, best_len = 0, 0, 0
    run_start = None
    for t in range(len(profile)):
        if high[t]:
            if run_start is None:
                run_start = t
        elif run_start is not None:
            if t - run_start > best_len:
                best_start, best_end, best_len = run_start, t, t - run_start
            run_start = None
    if run_start is not None and len(profile) - run_start > best_len:
        best_start, best_end, best_len = run_start, len(profile), len(profile) - run_start

    if best_len < min_window:
        # No contiguous window found, pick the single peak instead.
        peak_t = int(np.nanargmax(np.where(mask, profile, -np.inf)))
        return (peak_t, min(peak_t + min_window, len(profile)))
    return (best_start, best_end)


def feature_error_grid(x, x_hat, mask):
    """Squared error per (timestep, feature). Padded rows zeroed out."""
    err = (x - x_hat) ** 2
    return err * mask[:, None]


def feature_contributions_from_recon(err_grid, feature_names=MODEL_FEATURES):
    """Per-feature share of total error. Sums to 1."""
    per_feat = err_grid.sum(axis=0)
    total = per_feat.sum()
    share = per_feat / total if total > 0 else np.full_like(per_feat, 1.0 / len(per_feat))
    return {name: float(s) for name, s in zip(feature_names, share)}


def aggregate_to_operator_features(shares, groups=OPERATOR_GROUPS):
    """Collapse model features into operator concepts (position/speed/course).
    Renormalises so the operator dict still sums to 1."""
    out = {op: sum(shares.get(m, 0.0) for m in members)
           for op, members in groups.items()}
    s = sum(out.values())
    if s > 0:
        out = {k: v / s for k, v in out.items()}
    return out


def compute_shap_values(model, x_batch, mask_batch, background, device="cpu"):
    """SHAP values shape (B, T, F) for the scalar anomaly_score output.

    Uses GradientExplainer (DeepExplainer is unreliable on LSTM ops).
    Per-trajectory loop because each row has its own mask.
    """
    import shap

    model.eval()

    class ScoreWrapper(torch.nn.Module):
        def __init__(self, inner, mask):
            super().__init__()
            self.inner = inner
            self.register_buffer("mask", mask)

        def forward(self, x):
            B = x.shape[0]
            m = self.mask.unsqueeze(0).expand(B, -1) if self.mask.ndim == 1 else self.mask
            return self.inner.anomaly_score(x, m).unsqueeze(-1)

    bg = background.to(device)
    out = np.zeros(x_batch.shape, dtype=np.float32)
    for i in range(x_batch.shape[0]):
        wrapped = ScoreWrapper(model, mask_batch[i].to(device)).to(device)
        explainer = shap.GradientExplainer(wrapped, bg)
        sv = explainer.shap_values(x_batch[i:i + 1].to(device))
        sv = sv[0] if isinstance(sv, list) else sv
        out[i] = np.asarray(sv).reshape(x_batch.shape[1:])
    return out


def feature_contributions_from_shap(shap_grid, mask, feature_names=MODEL_FEATURES):
    """Per-feature share of |SHAP|, masked. Sums to 1."""
    abs_shap = np.abs(shap_grid) * mask[:, None]
    per_feat = abs_shap.sum(axis=0)
    total = per_feat.sum()
    share = per_feat / total if total > 0 else np.full_like(per_feat, 1.0 / len(per_feat))
    return {name: float(s) for name, s in zip(feature_names, share)}


def summarize(when_start, when_end, where_lat, where_lon, why, top_k=2):
    """Short text description built from when/where/why."""
    top = sorted(why.items(), key=lambda kv: -kv[1])[:top_k]
    top_str = ", ".join(f"{name} ({pct*100:.0f}%)" for name, pct in top)
    if np.isnan(where_lat) or np.isnan(where_lon):
        where_phrase = ""
    else:
        where_phrase = f" near position (lat~{where_lat:.2f}, lon~{where_lon:.2f})"
    return (f"Anomalous behavior between timesteps {when_start} and {when_end}"
            f"{where_phrase}. Primary contributing features: {top_str}.")


def explain_one(*, x, mask, traj_id, threshold, predict_fn, score_fn,
                feature_names=MODEL_FEATURES, operator_groups=OPERATOR_GROUPS,
                raw_latlon=None,
                use_shap=False, shap_model=None, shap_background=None, device="cpu"):
    """Build a TrajectoryExplanation for one trajectory."""
    x_t = torch.tensor(x[None], dtype=torch.float32, device=device)
    m_t = torch.tensor(mask[None], dtype=torch.bool, device=device)

    x_hat_t = predict_fn(x_t)
    score = float(score_fn(x_t, m_t).item())
    flagged = score > threshold

    x_hat = x_hat_t.detach().cpu().numpy()[0]
    profile = temporal_profile(x, x_hat, mask)
    when_start, when_end = locate_peak(profile, mask)
    err_grid = feature_error_grid(x, x_hat, mask)

    feat_shares = feature_contributions_from_recon(err_grid, feature_names)
    why_recon = aggregate_to_operator_features(feat_shares, operator_groups)

    shap_grid_arr = None
    why_shap = None
    if use_shap:
        if shap_model is None or shap_background is None:
            raise ValueError("use_shap=True needs shap_model and shap_background")
        shap_vals = compute_shap_values(shap_model, x_t, m_t, shap_background, device)[0]
        shap_grid_arr = shap_vals
        feat_shap = feature_contributions_from_shap(shap_vals, mask, feature_names)
        why_shap = aggregate_to_operator_features(feat_shap, operator_groups)

    # Position at the peak. Preference order: raw lat/lon supplied by the
    # caller (model no longer ingests them), then lat/lon-in-features fallback
    # for older feature sets, then NaN.
    peak_t = int((when_start + when_end) // 2)
    if raw_latlon is not None:
        where_lat = float(raw_latlon[peak_t, 0])
        where_lon = float(raw_latlon[peak_t, 1])
    elif "lat" in feature_names and "lon" in feature_names:
        where_lat = float(x[peak_t, feature_names.index("lat")])
        where_lon = float(x[peak_t, feature_names.index("lon")])
    else:
        where_lat = float("nan")
        where_lon = float("nan")

    summary = summarize(when_start, when_end, where_lat, where_lon, why_recon)

    return TrajectoryExplanation(
        traj_id=traj_id,
        anomaly_score=score,
        flagged=bool(flagged),
        threshold=float(threshold),
        when_start=when_start,
        when_end=when_end,
        where_lat=where_lat,
        where_lon=where_lon,
        why_recon=why_recon,
        why_shap=why_shap,
        temporal_profile=profile.tolist(),
        feature_error_grid=err_grid.tolist(),
        shap_grid=shap_grid_arr.tolist() if shap_grid_arr is not None else None,
        summary=summary,
    )


def verify_faithfulness(*, x, mask, predict_fn, score_fn,
                        feature_names=MODEL_FEATURES, device="cpu", tol=1e-4):
    """Verify the reconstruction decomposition is exactly the model's score.

    model.anomaly_score(x, mask) = (sum_{t,f} err[t,f] * mask[t]) / sum_t mask[t]
                                 = sum_f ( mean over valid t of err[t,f] )

    So if we define per-feature contribution[f] := mean over valid t of err[t,f],
    then sum_f contribution[f] == anomaly_score exactly.
    """
    x_t = torch.tensor(x[None], dtype=torch.float32, device=device)
    m_t = torch.tensor(mask[None], dtype=torch.bool, device=device)

    x_hat = predict_fn(x_t).detach().cpu().numpy()[0]
    score_model = float(score_fn(x_t, m_t).item())

    err = (x - x_hat) ** 2
    mask_b = mask.astype(bool)
    denom = max(int(mask_b.sum()), 1)

    contribs = (err * mask_b[:, None]).sum(axis=0) / denom   # shape (F,)
    contribs_sum = float(contribs.sum())

    err_grid = feature_error_grid(x, x_hat, mask)
    shares = feature_contributions_from_recon(err_grid, feature_names)

    return {
        "score_model": score_model,
        "contribs_sum": contribs_sum,
        "score_match": abs(score_model - contribs_sum) < tol,
        "shares_sum_to_1": abs(sum(shares.values()) - 1.0) < tol,
    }


def actionability_score(payload):
    """Operator-trust proxy: how many of the four questions an operator needs
    to act on an alert does the payload actually answer?

    Q1 what:  is there an alert?           -> payload has flagged=True
    Q2 when:  at which timesteps?          -> payload has a non-trivial 'when'
    Q3 where: at which lat/lon?            -> payload has finite 'where' coords
    Q4 why:   which behaviour aspect?      -> payload has a non-empty 'why' dict

    A score-only output answers only Q1 (0.25); a full structured explanation
    answers all four (1.00). Used as the H8 actionability comparison between
    Condition A (score only) and Condition B (full explanation).
    """
    checks = {}

    checks["what"] = bool(payload.get("flagged", False))

    when = payload.get("when")
    checks["when"] = bool(when) and "-" in str(when)

    where = payload.get("where") or {}
    lat, lon = where.get("lat"), where.get("lon")
    checks["where"] = (
        lat is not None and lon is not None
        and not (isinstance(lat, float) and np.isnan(lat))
        and not (isinstance(lon, float) and np.isnan(lon))
    )

    why = payload.get("why") or {}
    checks["why"] = isinstance(why, dict) and len(why) > 0 and sum(why.values()) > 0

    score = sum(1 for v in checks.values() if v) / len(checks)
    return {"score": score, "checks": checks}


def explain_batch(*, X, masks, traj_ids, threshold, predict_fn, score_fn,
                  feature_names=MODEL_FEATURES, operator_groups=OPERATOR_GROUPS,
                  raw_latlons=None,
                  use_shap=False, shap_model=None, shap_background=None, device="cpu"):
    """Run explain_one over a batch of trajectories."""
    out = []
    for i, tid in enumerate(traj_ids):
        out.append(explain_one(
            x=X[i], mask=masks[i], traj_id=tid, threshold=threshold,
            predict_fn=predict_fn, score_fn=score_fn,
            feature_names=feature_names, operator_groups=operator_groups,
            raw_latlon=None if raw_latlons is None else raw_latlons[i],
            use_shap=use_shap, shap_model=shap_model,
            shap_background=shap_background, device=device,
        ))
    return out
