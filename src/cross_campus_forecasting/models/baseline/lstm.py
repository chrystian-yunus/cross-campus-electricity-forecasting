from __future__ import annotations

import torch
from torch import nn


def ensure_3d_hist(x: torch.Tensor, time_length: int, name: str = "x") -> torch.Tensor:
    """
    Convert historical tensor to (B, T, F).

    Supported:
      (B, T)       -> (B, T, 1)
      (B, T, F)    -> unchanged
      (B, T * F)   -> (B, T, F)
    """
    if x.dim() == 3:
        if x.shape[1] != time_length:
            raise ValueError(
                f"{name} has shape {tuple(x.shape)}, but expected time length T={time_length}."
            )
        return x

    if x.dim() == 2:
        batch_size, width = x.shape
        if width == time_length:
            return x.unsqueeze(-1)
        if width % time_length == 0:
            return x.reshape(batch_size, time_length, width // time_length)

    raise ValueError(
        f"{name} cannot be reshaped to (B,T,F). shape={tuple(x.shape)}, T={time_length}"
    )


def ensure_3d_future(x: torch.Tensor, horizon: int, name: str = "x_future") -> torch.Tensor:
    """
    Convert future tensor to (B, H, F).

    Supported:
      (B, H)       -> (B, H, 1)
      (B, H, F)    -> unchanged
      (B, H * F)   -> (B, H, F)
    """
    if x.dim() == 3:
        if x.shape[1] != horizon:
            raise ValueError(
                f"{name} has shape {tuple(x.shape)}, but expected horizon H={horizon}."
            )
        return x

    if x.dim() == 2:
        batch_size, width = x.shape
        if width == horizon:
            return x.unsqueeze(-1)
        if width % horizon == 0:
            return x.reshape(batch_size, horizon, width // horizon)

    raise ValueError(
        f"{name} cannot be reshaped to (B,H,F). shape={tuple(x.shape)}, H={horizon}"
    )


def make_lstm_inputs(
    x_elec: torch.Tensor,
    x_weat: torch.Tensor,
    x_time_hist: torch.Tensor,
    x_cal_fut: torch.Tensor,
    x_time_fut: torch.Tensor,
    horizon: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build LSTM historical and future inputs."""
    if x_elec.dim() == 2:
        time_length = x_elec.shape[1]
    elif x_elec.dim() == 3:
        time_length = x_elec.shape[1]
    else:
        raise ValueError(f"x_elec shape is invalid: {tuple(x_elec.shape)}")

    x_elec_3d = ensure_3d_hist(x_elec, time_length, "x_elec")
    x_weat_3d = ensure_3d_hist(x_weat, time_length, "x_weat")
    x_time_3d = ensure_3d_hist(x_time_hist, time_length, "x_time_hist")

    x_hist = torch.cat([x_elec_3d, x_weat_3d, x_time_3d], dim=-1)

    x_cal_3d = ensure_3d_future(x_cal_fut, horizon, "x_cal_fut")
    x_tf_3d = ensure_3d_future(x_time_fut, horizon, "x_time_fut")
    x_future = torch.cat([x_cal_3d, x_tf_3d], dim=-1)
    return x_hist, x_future


def infer_lstm_input_dims(loader, horizon: int, device: torch.device) -> tuple[int, int, int]:
    """Infer LSTM input dimensions from one batch."""
    batch = next(iter(loader))
    x_elec, x_weat, x_time_hist, x_cal_fut, x_time_fut, *_ = batch

    x_elec = x_elec.to(device)
    x_weat = x_weat.to(device)
    x_time_hist = x_time_hist.to(device)
    x_cal_fut = x_cal_fut.to(device)
    x_time_fut = x_time_fut.to(device)

    x_hist, x_future = make_lstm_inputs(
        x_elec,
        x_weat,
        x_time_hist,
        x_cal_fut,
        x_time_fut,
        horizon=horizon,
    )
    return x_hist.shape[-1], x_future.shape[-1], x_hist.shape[1]


class LSTMBaseline(nn.Module):
    """
    Multi-horizon LSTM baseline.

    Historical encoder:
      x_hist -> LSTM -> context

    Horizon decoder:
      context + future covariate at each horizon -> y_hat_h
    """

    def __init__(
        self,
        hist_input_dim: int,
        future_input_dim: int,
        horizon: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        future_hidden: int = 64,
    ):
        super().__init__()
        self.horizon = horizon
        self.hidden_dim = hidden_dim

        self.encoder = nn.LSTM(
            input_size=hist_input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.context_norm = nn.LayerNorm(hidden_dim)
        self.future_encoder = nn.Sequential(
            nn.Linear(future_input_dim, future_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(future_hidden, future_hidden),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + future_hidden, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        x_elec: torch.Tensor,
        x_weat: torch.Tensor,
        x_time_hist: torch.Tensor,
        x_cal_fut: torch.Tensor,
        x_time_fut: torch.Tensor,
    ) -> torch.Tensor:
        x_hist, x_future = make_lstm_inputs(
            x_elec,
            x_weat,
            x_time_hist,
            x_cal_fut,
            x_time_fut,
            horizon=self.horizon,
        )
        _, (h_n, _) = self.encoder(x_hist)
        context = self.context_norm(h_n[-1])
        fut_emb = self.future_encoder(x_future)
        context_h = context.unsqueeze(1).expand(-1, self.horizon, -1)
        dec_in = torch.cat([context_h, fut_emb], dim=-1)
        y_hat = self.head(dec_in).squeeze(-1)
        return y_hat
