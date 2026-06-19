import os
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from model import LSTMAE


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
    model: LSTMAE,
    x: np.ndarray,
    masks: np.ndarray,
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
) -> tuple[LSTMAE, list[dict]]:

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Training on {device}")
    model = model.to(device)

    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, "lstm_ae_best.pt")

    # Split train / validation
    n = len(x)
    n_val = max(1, int(n * val_split))
    idx = torch.randperm(n)

    x_tensor = torch.tensor(x, dtype=torch.float32).to(device)
    m_tensor = torch.tensor(masks, dtype=torch.bool).to(device)

    x_val, m_val = x_tensor[idx[:n_val]], m_tensor[idx[:n_val]]
    x_train, m_train = x_tensor[idx[n_val:]], m_tensor[idx[n_val:]]

    loader = DataLoader(
        TensorDataset(x_train, m_train),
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
            x_hat = model(xb)
            loss = _masked_mse(xb, x_hat, mb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(loader)

        # ---- validation ----
        model.eval()
        with torch.no_grad():
            x_hat_v = model(x_val)
            val_loss = _masked_mse(x_val, x_hat_v, m_val).item()

        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:4d}/{epochs} | "
                f"train_loss {train_loss:.5f} | val_loss {val_loss:.5f}"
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


# endregion

# region threshold

Threshold = Literal["gaussian_3sigma", "percentile"]


def calibrate_threshold(
    model: LSTMAE,
    x_train: np.ndarray,
    masks_normal: np.ndarray,
    method: Threshold = "gaussian_3sigma",
    percentile: float = 95.0,
    k_sigma: float = 3.0,
    device: str = "cpu",
) -> tuple[float, np.ndarray]:
    model.eval()
    x_tensor = torch.tensor(x_train, dtype=torch.float32)
    m_tensor = torch.tensor(masks_normal, dtype=torch.bool)

    all_scores = []
    batch_size = 256
    with torch.no_grad():
        for i in range(0, len(x_tensor), batch_size):
            xb = x_tensor[i : i + batch_size].to(device)
            mb = m_tensor[i : i + batch_size].to(device)
            all_scores.append(model.anomaly_score(xb, mb).cpu())
    scores = torch.cat(all_scores).numpy()

    if method == "percentile":
        threshold = float(np.percentile(scores, percentile))
    else:
        mu, sigma = scores.mean(), scores.std()
        threshold = float(mu + k_sigma * sigma)

    print(f"\nThreshold calibration ({method}):")
    print(
        f"  normal scores - mean: {scores.mean():.5f}, std: {scores.std():.5f}, max: {scores.max():.5f}"
    )
    print(f"threshold -> {threshold:.5f}")
    return threshold, scores


# endregion
