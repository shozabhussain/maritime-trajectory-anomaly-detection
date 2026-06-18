from dataclasses import dataclass

import numpy as np
import shap
import torch

from model import LSTMAE


MODEL_FEATURES = ["sog", "cog_sin", "cog_cos", "heading_sin", "heading_cos", "rot", "acc"]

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

    why_recon: dict[str, float]
    why_shap: dict[str, float] | None

    temporal_profile: list[float]
    feature_error_grid: list[list[float]]
    shap_grid: list[list[float]] | None

    summary: str = ""

    def to_operator_payload(self) -> dict:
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

    def to_score_only_payload(self) -> dict:
        return {"traj_id": self.traj_id,
                "score": round(self.anomaly_score, 4),
                "flagged": self.flagged}


class ScoreWrapper(torch.nn.Module):
    def __init__(self, inner: LSTMAE, mask: torch.Tensor):
        super().__init__()
        self.inner = inner
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        m = self.mask.unsqueeze(0).expand(B, -1) if self.mask.ndim == 1 else self.mask
        return self.inner.anomaly_score(x, m).unsqueeze(-1)


def temporal_profile(x: np.ndarray, x_hat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    err = (x - x_hat) ** 2
    per_t = err.mean(axis=1)
    return np.where(mask, per_t, np.nan)


def locate_peak(profile: np.ndarray, mask: np.ndarray,
                percentile: float = 85.0, min_window: int = 5) -> tuple[int, int]:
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
        # no contiguous window long enough; fall back to the single peak step
        peak_t = int(np.nanargmax(np.where(mask, profile, -np.inf)))
        return (peak_t, min(peak_t + min_window, len(profile)))
    return (best_start, best_end)


def feature_error_grid(x: np.ndarray, x_hat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    err = (x - x_hat) ** 2
    return err * mask[:, None]


def feature_contributions(grid: np.ndarray,
                          feature_names: list[str] = MODEL_FEATURES) -> dict[str, float]:
    per_feat = grid.sum(axis=0)
    total = per_feat.sum()
    share = per_feat / total if total > 0 else np.full_like(per_feat, 1.0 / len(per_feat))
    return {name: float(s) for name, s in zip(feature_names, share)}


def aggregate_to_operator_features(shares: dict[str, float],
                                   groups: dict[str, list[str]] = OPERATOR_GROUPS) -> dict[str, float]:
    out = {op: sum(shares.get(m, 0.0) for m in members)
           for op, members in groups.items()}
    s = sum(out.values())
    if s > 0:
        out = {k: v / s for k, v in out.items()}
    return out


def compute_shap_values(model: LSTMAE, x_batch: torch.Tensor, mask_batch: torch.Tensor,
                        background: torch.Tensor, device: str = "cpu") -> np.ndarray:
    model.eval()
    bg = background.to(device)
    out = np.zeros(x_batch.shape, dtype=np.float32)
    for i in range(x_batch.shape[0]):
        wrapped = ScoreWrapper(model, mask_batch[i].to(device)).to(device)
        explainer = shap.GradientExplainer(wrapped, bg)
        sv = explainer.shap_values(x_batch[i:i + 1].to(device))
        sv = sv[0] if isinstance(sv, list) else sv
        out[i] = np.asarray(sv).reshape(x_batch.shape[1:])
    return out


def summarize(when_start: int, when_end: int,
              where_lat: float, where_lon: float,
              why: dict[str, float], top_k: int = 2) -> str:
    top = sorted(why.items(), key=lambda kv: -kv[1])[:top_k]
    top_str = ", ".join(f"{name} ({pct*100:.0f}%)" for name, pct in top)
    if np.isnan(where_lat) or np.isnan(where_lon):
        where_phrase = ""
    else:
        where_phrase = f" near position (lat~{where_lat:.2f}, lon~{where_lon:.2f})"
    return (f"Anomalous behavior between timesteps {when_start} and {when_end}"
            f"{where_phrase}. Primary contributing features: {top_str}.")


def explain_one(*, x: np.ndarray, mask: np.ndarray, traj_id: str, threshold: float,
                model: LSTMAE,
                feature_names: list[str] = MODEL_FEATURES,
                operator_groups: dict[str, list[str]] = OPERATOR_GROUPS,
                raw_latlon: np.ndarray | None = None,
                use_shap: bool = False,
                shap_background: torch.Tensor | None = None,
                device: str = "cpu") -> TrajectoryExplanation:
    model.eval()
    x_t = torch.tensor(x[None], dtype=torch.float32, device=device)
    m_t = torch.tensor(mask[None], dtype=torch.bool, device=device)

    with torch.no_grad():
        x_hat_t = model(x_t)
        score = float(model.anomaly_score(x_t, m_t).item())
    flagged = score > threshold

    x_hat = x_hat_t.detach().cpu().numpy()[0]
    profile = temporal_profile(x, x_hat, mask)
    when_start, when_end = locate_peak(profile, mask)
    err_grid = feature_error_grid(x, x_hat, mask)

    feat_shares = feature_contributions(err_grid, feature_names)
    why_recon = aggregate_to_operator_features(feat_shares, operator_groups)

    shap_grid_arr = None
    why_shap = None
    if use_shap:
        shap_vals = compute_shap_values(model, x_t, m_t, shap_background, device)[0]
        shap_grid_arr = shap_vals
        feat_shap = feature_contributions(np.abs(shap_vals) * mask[:, None], feature_names)
        why_shap = aggregate_to_operator_features(feat_shap, operator_groups)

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


def verify_faithfulness(*, x: np.ndarray, mask: np.ndarray, model: LSTMAE,
                        feature_names: list[str] = MODEL_FEATURES,
                        device: str = "cpu", tol: float = 1e-4) -> dict:
    model.eval()
    x_t = torch.tensor(x[None], dtype=torch.float32, device=device)
    m_t = torch.tensor(mask[None], dtype=torch.bool, device=device)

    with torch.no_grad():
        x_hat = model(x_t).detach().cpu().numpy()[0]
        score_model = float(model.anomaly_score(x_t, m_t).item())

    err = (x - x_hat) ** 2
    mask_b = mask.astype(bool)
    denom = max(int(mask_b.sum()), 1)

    contribs = (err * mask_b[:, None]).sum(axis=0) / denom
    contribs_sum = float(contribs.sum())

    err_grid = feature_error_grid(x, x_hat, mask)
    shares = feature_contributions(err_grid, feature_names)

    return {
        "score_model": score_model,
        "contribs_sum": contribs_sum,
        "score_match": abs(score_model - contribs_sum) < tol,
        "shares_sum_to_1": abs(sum(shares.values()) - 1.0) < tol,
    }


def actionability_score(payload: dict) -> dict:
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


def explain_batch(*, X: np.ndarray, masks: np.ndarray, traj_ids: list[str],
                  threshold: float, model: LSTMAE,
                  feature_names: list[str] = MODEL_FEATURES,
                  operator_groups: dict[str, list[str]] = OPERATOR_GROUPS,
                  raw_latlons: np.ndarray | None = None,
                  use_shap: bool = False,
                  shap_background: torch.Tensor | None = None,
                  device: str = "cpu") -> list[TrajectoryExplanation]:
    return [
        explain_one(
            x=X[i], mask=masks[i], traj_id=tid, threshold=threshold,
            model=model,
            feature_names=feature_names, operator_groups=operator_groups,
            raw_latlon=None if raw_latlons is None else raw_latlons[i],
            use_shap=use_shap, shap_background=shap_background, device=device,
        )
        for i, tid in enumerate(traj_ids)
    ]
