"""
train.py
========
Training loop, early stopping, and anomaly-threshold calibration for the
LSTM Autoencoder.

References
----------
Malhotra et al. (2016) arXiv:1607.00148   – threshold via Mahalanobis dist.
Kieu et al. (2019) IJCAI 0378             – ensemble variance reduction
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from model import LSTMAutoencoder


# ---------------------------------------------------------------------------
# Masked MSE loss
# ---------------------------------------------------------------------------

def masked_mse(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    Mean squared error that ignores zero-padded time steps.

    Parameters
    ----------
    x, x_hat : (batch, seq_len, d)
    mask      : (batch, seq_len) bool – True for real steps
    """
    error = (x - x_hat).pow(2)                    # (batch, seq_len, d)
    w     = mask.unsqueeze(-1).float()             # (batch, seq_len, 1)
    return (error * w).sum() / w.sum().clamp(min=1.0)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(
    model: LSTMAutoencoder,
    X_train: np.ndarray,
    masks_train: np.ndarray,
    *,
    epochs: int         = 100,
    batch_size: int     = 64,
    lr: float           = 1e-3,
    weight_decay: float = 1e-5,
    val_split: float    = 0.1,
    patience: int       = 10,
    grad_clip: float    = 1.0,
    checkpoint_dir: str = "models",
    device: str | None  = None,
) -> tuple[LSTMAutoencoder, list[dict]]:
    """
    Train the LSTM Autoencoder on *normal* AIS trajectories only.

    Parameters
    ----------
    model           : uninitialised LSTMAutoencoder
    X_train         : (N, seq_len, d) float32 – normal training sequences
    masks_train     : (N, seq_len) bool        – True = real step
    epochs          : maximum training epochs
    batch_size      : mini-batch size
    lr              : initial learning rate for Adam
    weight_decay    : L2 regularisation
    val_split       : fraction of training data held out for validation
    patience        : early-stopping patience (epochs without improvement)
    grad_clip       : max norm for gradient clipping
    checkpoint_dir  : directory to save the best model weights
    device          : 'cuda', 'cpu', or None (auto-detect)

    Returns
    -------
    model   : best model (weights restored from checkpoint)
    history : list of dicts with keys 'epoch', 'train_loss', 'val_loss'
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on {device}  |  model params: {model.num_parameters:,}")
    model = model.to(device)

    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    ckpt_path = os.path.join(checkpoint_dir, "lstm_ae_best.pt")

    # Split train / validation
    n     = len(X_train)
    n_val = max(1, int(n * val_split))
    idx   = torch.randperm(n)

    def _to_tensor(arr, dtype=torch.float32):
        return torch.tensor(arr, dtype=dtype).to(device)

    X_t = _to_tensor(X_train)
    M_t = _to_tensor(masks_train, dtype=torch.bool)

    X_val, M_val = X_t[idx[:n_val]], M_t[idx[:n_val]]
    X_tr,  M_tr  = X_t[idx[n_val:]], M_t[idx[n_val:]]

    loader = DataLoader(
        TensorDataset(X_tr, M_tr),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,        # keeps batch size stable for LSTM
    )

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5, verbose=True
    )

    best_val    = float("inf")
    no_improve  = 0
    history     = []

    for epoch in range(1, epochs + 1):
        # ---- forward + backward pass ----
        model.train()
        train_loss = 0.0
        for xb, mb in loader:
            optimizer.zero_grad()
            x_hat, _ = model(xb)
            loss      = masked_mse(xb, x_hat, mb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(loader)

        # ---- validation ----
        model.eval()
        with torch.no_grad():
            x_hat_v, _ = model(X_val)
            val_loss    = masked_mse(X_val, x_hat_v, M_val).item()

        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:4d}/{epochs} │ "
                  f"train {train_loss:.5f} │ val {val_loss:.5f}")

        # ---- early stopping ----
        if val_loss < best_val - 1e-5:
            best_val   = val_loss
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch} (best val: {best_val:.5f})")
                break

    # Restore best weights
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    print(f"\nTraining complete.  Best val loss: {best_val:.5f}")
    return model, history


# ---------------------------------------------------------------------------
# Threshold calibration
# ---------------------------------------------------------------------------

def calibrate_threshold(
    model: LSTMAutoencoder,
    X_normal: np.ndarray,
    masks_normal: np.ndarray,
    *,
    method: str     = "mahalanobis",
    percentile: float = 95.0,
    k_sigma: float    = 3.0,
    device: str       = "cpu",
) -> tuple[float, np.ndarray]:
    """
    Determine the anomaly-score threshold from the distribution of
    reconstruction errors on *held-out normal* data.

    Two methods are provided:

    'percentile'
        Simple and robust.  The threshold is the *percentile*-th percentile
        of normal scores.  At 95 % this means ~5 % of normal trajectories
        will be flagged as false positives.

    'mahalanobis'
        Assumes scores are approximately Gaussian; sets threshold at
        μ + k_sigma × σ (default k=3 → ~99.7 % coverage).
        Recommended by Malhotra et al. (2016).

    Returns
    -------
    threshold : float
    scores    : (N,) reconstruction error for all normal trajectories
    """
    model.eval()
    X_t = torch.tensor(X_normal, dtype=torch.float32).to(device)
    M_t = torch.tensor(masks_normal, dtype=torch.bool).to(device)

    with torch.no_grad():
        scores = model.anomaly_score(X_t, M_t).cpu().numpy()

    if method == "percentile":
        threshold = float(np.percentile(scores, percentile))
    elif method == "mahalanobis":
        mu, sigma = scores.mean(), scores.std()
        threshold = float(mu + k_sigma * sigma)
    else:
        raise ValueError(f"Unknown method: {method!r}. Choose 'percentile' or 'mahalanobis'.")

    print(f"\nThreshold calibration ({method}):")
    print(f"  normal scores – mean: {scores.mean():.5f}, "
          f"std: {scores.std():.5f}, max: {scores.max():.5f}")
    print(f"  threshold     → {threshold:.5f}")
    return threshold, scores


# ---------------------------------------------------------------------------
# Ensemble training (optional upgrade – Kieu et al., 2019)
# ---------------------------------------------------------------------------

def train_ensemble(
    model_fn,
    X_train: np.ndarray,
    masks_train: np.ndarray,
    n_models: int = 5,
    **train_kwargs,
) -> list[LSTMAutoencoder]:
    """
    Train *n_models* independent LSTM-AEs with different random seeds.
    Anomaly score = mean of individual scores (reduces variance).

    model_fn : callable that returns a fresh LSTMAutoencoder instance
    """
    ensemble = []
    for i in range(n_models):
        torch.manual_seed(i * 42)
        print(f"\n─── Ensemble member {i + 1}/{n_models} ───")
        m = model_fn()
        m, _ = train(m, X_train, masks_train, **train_kwargs)
        ensemble.append(m)
    return ensemble


def ensemble_score(
    ensemble: list[LSTMAutoencoder],
    X: np.ndarray,
    masks: np.ndarray,
    device: str = "cpu",
) -> np.ndarray:
    """Average reconstruction error across all ensemble members."""
    all_scores = []
    X_t = torch.tensor(X,     dtype=torch.float32).to(device)
    M_t = torch.tensor(masks, dtype=torch.bool).to(device)
    for m in ensemble:
        m.eval()
        with torch.no_grad():
            all_scores.append(m.anomaly_score(X_t, M_t).cpu().numpy())
    return np.stack(all_scores).mean(axis=0)
