"""
model.py
========
LSTM Autoencoder architecture for unsupervised maritime trajectory anomaly
detection (Hypothesis H7).

Architecture
------------
  Encoder : stacked LSTM  →  linear projection  →  latent vector z
  Decoder : linear expand →  stacked LSTM        →  reconstructed sequence

The model is trained exclusively on *normal* trajectories.  At inference
time a high reconstruction error signals an anomalous trajectory.

References
----------
Malhotra et al. (2016) "LSTM-Based Encoder-Decoder for Multi-Sensor
    Anomaly Detection." ICML Workshop on Anomaly Detection.
    arXiv:1607.00148
Liang et al. (2023) "Unsupervised maritime anomaly detection for
    intelligent situational awareness using AIS data."
    Knowledge-Based Systems, 111313.
"""

from __future__ import annotations

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Sub-modules
# ---------------------------------------------------------------------------

class LSTMEncoder(nn.Module):
    """
    Encodes a variable-length sequence to a fixed-size latent vector.

    Parameters
    ----------
    input_dim  : number of input features (d)
    hidden_dim : LSTM hidden state size
    latent_dim : bottleneck size (size of z)
    num_layers : stacked LSTM depth
    dropout    : dropout between LSTM layers (ignored when num_layers == 1)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, seq_len, input_dim)

        Returns
        -------
        z : (batch, latent_dim)
        """
        _, (h_n, _) = self.lstm(x)
        # h_n : (num_layers, batch, hidden_dim) – take the final layer
        z = self.fc(h_n[-1])
        return z


class LSTMDecoder(nn.Module):
    """
    Reconstructs the original sequence from the latent vector z.

    Design choice: z is projected to the initial hidden state of the decoder
    LSTM; the decoder input at each time step is a zero tensor.  This is the
    simplest and most stable decoder variant (Malhotra et al., 2016).

    Parameters
    ----------
    latent_dim : size of z
    hidden_dim : LSTM hidden state size (should match encoder)
    output_dim : number of output features (must equal encoder input_dim)
    seq_len    : number of time steps to reconstruct
    num_layers : stacked LSTM depth
    dropout    : dropout between LSTM layers
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int,
        output_dim: int,
        seq_len: int,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.seq_len    = seq_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Project z to initial hidden state
        self.fc_h = nn.Linear(latent_dim, hidden_dim * num_layers)
        self.fc_c = nn.Linear(latent_dim, hidden_dim * num_layers)

        self.lstm = nn.LSTM(
            input_size=output_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        z : (batch, latent_dim)

        Returns
        -------
        x_hat : (batch, seq_len, output_dim)
        """
        batch = z.size(0)

        # Initialise hidden and cell states from z
        h0 = self.fc_h(z).view(self.num_layers, batch, self.hidden_dim)
        c0 = self.fc_c(z).view(self.num_layers, batch, self.hidden_dim)

        # Zero input sequence – decoder generates purely from hidden state
        dec_in = torch.zeros(
            batch, self.seq_len, self.output_layer.out_features,
            device=z.device,
        )
        out, _ = self.lstm(dec_in, (h0, c0))
        return self.output_layer(out)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class LSTMAutoencoder(nn.Module):
    """
    LSTM Autoencoder for unsupervised anomaly detection on AIS trajectories.

    Recommended hyperparameters (starting point – tune via ablation):

        input_dim  = 7    (lat, lon, sog, cog_sin, cog_cos, hdg_sin, hdg_cos)
        hidden_dim = 64
        latent_dim = 32   (~50 % compression of hidden state)
        seq_len    = 150  (2-min resampling × 5 h ≈ DTU median track length)
        num_layers = 2
        dropout    = 0.2

    Usage
    -----
    >>> model = LSTMAutoencoder()
    >>> x_hat, z = model(x)                # forward pass
    >>> scores   = model.anomaly_score(x)  # per-trajectory reconstruction error
    """

    def __init__(
        self,
        input_dim: int  = 7,
        hidden_dim: int = 64,
        latent_dim: int = 32,
        seq_len: int    = 150,
        num_layers: int = 2,
        dropout: float  = 0.2,
    ) -> None:
        super().__init__()
        self.encoder = LSTMEncoder(input_dim, hidden_dim, latent_dim,
                                   num_layers, dropout)
        self.decoder = LSTMDecoder(latent_dim, hidden_dim, input_dim,
                                   seq_len, num_layers, dropout)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x : (batch, seq_len, input_dim)

        Returns
        -------
        x_hat : (batch, seq_len, input_dim)  – reconstruction
        z     : (batch, latent_dim)          – latent representation
        """
        z     = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z

    def anomaly_score(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Compute a scalar reconstruction-error anomaly score per trajectory.

        The score is the mean squared error (MSE) over all non-padded time
        steps and all features.  Higher score → more anomalous.

        Parameters
        ----------
        x    : (batch, seq_len, input_dim)
        mask : (batch, seq_len) bool tensor; False marks zero-padded steps.
               If None, all steps are included.

        Returns
        -------
        scores : (batch,) float32
        """
        x_hat, _ = self.forward(x)
        error = (x - x_hat).pow(2)          # (batch, seq_len, d)

        if mask is not None:
            w      = mask.unsqueeze(-1).float()   # (batch, seq_len, 1)
            scores = (error * w).sum(dim=(1, 2))
            counts = w.sum(dim=(1, 2)).clamp(min=1.0)
            scores = scores / counts
        else:
            scores = error.mean(dim=(1, 2))

        return scores                         # (batch,)

    def feature_reconstruction_error(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Per-feature reconstruction error – used as SHAP input for H8.

        Returns
        -------
        errors : (batch, input_dim) float32
            Mean squared error per feature, averaged over time steps.
        """
        x_hat, _ = self.forward(x)
        error = (x - x_hat).pow(2)           # (batch, seq_len, d)

        if mask is not None:
            w      = mask.unsqueeze(-1).float()
            errors = (error * w).sum(dim=1)
            counts = w.sum(dim=1).clamp(min=1.0)
            errors = errors / counts
        else:
            errors = error.mean(dim=1)

        return errors                         # (batch, d)

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        enc = self.encoder
        dec = self.decoder
        return (
            f"LSTMAutoencoder(\n"
            f"  encoder: {enc.lstm.input_size}→{enc.lstm.hidden_size}"
            f"→latent({enc.fc.out_features})\n"
            f"  decoder: latent({dec.fc_h.in_features})→"
            f"{dec.lstm.hidden_size}→{dec.output_layer.out_features}\n"
            f"  seq_len={dec.seq_len}, layers={enc.lstm.num_layers}, "
            f"params={self.num_parameters:,}\n)"
        )
