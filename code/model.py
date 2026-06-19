from typing import Literal

import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        latent_size: int,
        num_layers: int,
        dropout: float,
    ):
        super(Encoder, self).__init__()

        self.lstm_enc = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True,
        )
        self.fc = nn.Linear(in_features=hidden_size, out_features=latent_size)

    def forward(self, x: torch.Tensor):
        _, (last_h_state, _) = self.lstm_enc(x)
        x_enc = last_h_state[-1]  # take last layer: (batch, hidden)

        return self.fc(x_enc)


DecoderType = Literal["autoregressive", "repeat"]


class Decoder(nn.Module):
    def __init__(
        self,
        output_size: int,
        hidden_size: int,
        latent_size: int,
        seq_len: int,
        num_layers: int,
        dropout: float,
        decoder_type: DecoderType = "autoregressive",
    ):
        super(Decoder, self).__init__()
        self.seq_len = seq_len
        self.decoder_type = decoder_type

        # autoregressive: input = previous-step reconstruction + latent context
        # repeat:         input = latent context repeated at every timestep
        lstm_input_size = (
            output_size + latent_size
            if decoder_type == "autoregressive"
            else latent_size
        )
        self.lstm_dec = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True,
        )
        self.fc = nn.Linear(in_features=hidden_size, out_features=output_size)

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        batch_size = z.size(0)

        # Expand latent to all timesteps: (batch, latent) -> (batch, seq_len, latent)
        z_expanded = z.unsqueeze(1).expand(-1, self.seq_len, -1)

        if self.decoder_type == "autoregressive":
            # Shift x right by one step: [zeros, x[0], x[1], ..., x[T-2]]
            start = torch.zeros(batch_size, 1, x.size(2), device=z.device)
            shifted = torch.cat([start, x[:, :-1, :]], dim=1)
            dec_input = torch.cat([shifted, z_expanded], dim=-1)
        else:  # "repeat": classic repeat-the-latent decoding
            dec_input = z_expanded

        dec_out, _ = self.lstm_dec(dec_input)
        dec_out = self.fc(dec_out)

        return dec_out


class LSTMAE(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        latent_size: int,
        seq_len: int,
        num_layers: int,
        dropout: float,
        decoder_type: DecoderType = "autoregressive",
    ):
        super(LSTMAE, self).__init__()

        self.encoder = Encoder(
            input_size=input_size,
            hidden_size=hidden_size,
            latent_size=latent_size,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.decoder = Decoder(
            output_size=input_size,
            hidden_size=hidden_size,
            latent_size=latent_size,
            seq_len=seq_len,
            num_layers=num_layers,
            dropout=dropout,
            decoder_type=decoder_type,
        )

    def forward(self, x):
        z = self.encoder(x)
        x_dec = self.decoder(z, x)

        return x_dec

    def anomaly_score(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_hat = self.forward(x)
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
        x_hat = self.forward(x)
        error = (x - x_hat).pow(2)

        if mask is not None:
            w = mask.unsqueeze(-1).float()
            scores = (error * w).sum(dim=1)
            counts = w.sum(dim=1).clamp(min=1.0)
            scores = scores / counts
        else:
            scores = error.mean(dim=1)

        return scores

    def timestep_reconstruction_error(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_hat = self.forward(x)
        error = (x - x_hat).pow(2).mean(dim=2)

        if mask is not None:
            error = error * mask.float()

        return error
