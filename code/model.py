import torch
import torch.nn as nn


class LSTMEncoder(nn.Module):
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
        _, (h_n, _) = self.lstm(x)
        # h_n : (num_layers, batch, hidden_dim) – take the final layer
        z = self.fc(h_n[-1])
        return z


class LSTMDecoder(nn.Module):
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
        self.seq_len = seq_len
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
        batch = z.size(0)

        # Initialise hidden and cell states from z
        h0 = self.fc_h(z).view(self.num_layers, batch, self.hidden_dim)
        c0 = self.fc_c(z).view(self.num_layers, batch, self.hidden_dim)

        # Zero input sequence – decoder generates purely from hidden state
        dec_in = torch.zeros(
            batch,
            self.seq_len,
            self.output_layer.out_features,
            device=z.device,
        )
        out, _ = self.lstm(dec_in, (h0, c0))
        return self.output_layer(out)



class LSTMAutoencoder(nn.Module):
    def __init__(
        self,
        input_dim: int = 7,
        hidden_dim: int = 64,
        latent_dim: int = 32,
        seq_len: int = 150,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.encoder = LSTMEncoder(
            input_dim, hidden_dim, latent_dim, num_layers, dropout
        )
        self.decoder = LSTMDecoder(
            latent_dim, hidden_dim, input_dim, seq_len, num_layers, dropout
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z

    def anomaly_score(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_hat, _ = self.forward(x)
        error = (x - x_hat).pow(2)

        if mask is not None:
            w = mask.unsqueeze(-1).float()
            scores = (error * w).sum(dim=(1, 2))
            counts = w.sum(dim=(1, 2)).clamp(min=1.0)
            scores = scores / counts
        else:
            scores = error.mean(dim=(1, 2))

        return scores

    def feature_reconstruction_error(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_hat, _ = self.forward(x)
        error = (x - x_hat).pow(2)  # (batch, seq_len, d)

        if mask is not None:
            w = mask.unsqueeze(-1).float()
            errors = (error * w).sum(dim=1)
            counts = w.sum(dim=1).clamp(min=1.0)
            errors = errors / counts
        else:
            errors = error.mean(dim=1)

        return errors  # (batch, d)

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
