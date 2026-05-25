import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from model import LSTMAutoencoder


def _masked_mse(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    error = (x - x_hat).pow(2)
    w = mask.unsqueeze(-1).float()
    return (error * w).sum() / w.sum().clamp(
        min=1.0
    )  # MSE with ignoring zero-padded time steps


# region Training


def train(
    model: LSTMAutoencoder,
    X_train: np.ndarray,
    masks_train: np.ndarray,
    *,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    val_split: float = 0.1,
    patience: int = 10,
    grad_clip: float = 1.0,
    checkpoint_dir: str = "models",
    device: str | None = None,
) -> tuple[LSTMAutoencoder, list[dict]]:

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Training on {device}  |  model params: {model.num_parameters:,}")
    model = model.to(device)

    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, "lstm_ae_best.pt")

    # Split train / validation
    n = len(X_train)
    n_val = max(1, int(n * val_split))
    idx = torch.randperm(n)

    X_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    M_t = torch.tensor(masks_train, dtype=torch.bool).to(device)

    X_val, M_val = X_t[idx[:n_val]], M_t[idx[:n_val]]
    X_tr, M_tr = X_t[idx[n_val:]], M_t[idx[n_val:]]

    loader = DataLoader(
        TensorDataset(X_tr, M_tr),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,  # keeps batch size stable for LSTM
    )

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5
    )

    best_val = float("inf")
    no_improve = 0
    history = []

    for epoch in range(1, epochs + 1):
        # ---- forward + backward pass ----
        model.train()
        train_loss = 0.0
        for xb, mb in loader:
            optimizer.zero_grad()
            x_hat, _ = model(xb)
            loss = _masked_mse(xb, x_hat, mb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(loader)

        # ---- validation ----
        model.eval()
        with torch.no_grad():
            x_hat_v, _ = model(X_val)
            val_loss = _masked_mse(X_val, x_hat_v, M_val).item()

        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:4d}/{epochs} │ "
                f"train_loss {train_loss:.5f} │ val_loss {val_loss:.5f}"
            )

        # ---- early stopping ----
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            no_improve = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch} (best val: {best_val:.5f})")
                break

    # Restore best weights
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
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
    method: str = "mahalanobis",
    percentile: float = 95.0,
    k_sigma: float = 3.0,
    device: str = "cpu",
) -> tuple[float, np.ndarray]:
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
        raise ValueError(
            f"Unknown method: {method!r}. Choose 'percentile' or 'mahalanobis'."
        )

    print(f"\nThreshold calibration ({method}):")
    print(
        f"  normal scores – mean: {scores.mean():.5f}, "
        f"std: {scores.std():.5f}, max: {scores.max():.5f}"
    )
    print(f"  threshold     → {threshold:.5f}")
    return threshold, scores
