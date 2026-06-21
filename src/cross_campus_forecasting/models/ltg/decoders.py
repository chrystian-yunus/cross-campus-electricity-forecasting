from __future__ import annotations

import torch
from torch import nn

from .components import SeriesDecomposition, TCNBlock


class DLinearForecaster(nn.Module):
    def __init__(self, seq_len: int, pred_len: int, kernel_size: int = 5):
        super().__init__()
        self.decomp = SeriesDecomposition(kernel_size)
        self.linear_t = nn.Linear(seq_len, pred_len)
        self.linear_s = nn.Linear(seq_len, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t, x_s = self.decomp(x)
        return self.linear_t(x_t) + self.linear_s(x_s)


class TCNForecaster(nn.Module):
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        hidden_dim: int = 32,
        kernel_size: int = 5,
        dilations: list[int] | None = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        if dilations is None:
            dilations = [1, 2, 4, 8]
        rf = 1 + (kernel_size - 1) * sum(dilations)
        assert rf >= seq_len, f"TCN RF={rf} < seq_len={seq_len}"

        self.input_proj = nn.Conv1d(1, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList(
            [TCNBlock(hidden_dim, kernel_size, d, dropout=dropout) for d in dilations]
        )
        self.output_proj = nn.Linear(hidden_dim, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x.unsqueeze(1))
        for block in self.blocks:
            h = block(h)
        h = h[..., -1]
        return self.output_proj(h)


def build_decoder(
    decoder_type: str,
    seq_len: int,
    pred_len: int,
    hidden_dim: int,
    kernel_size: int,
    dilations: list[int] | None = None,
) -> nn.Module:
    if decoder_type == "tcn":
        return TCNForecaster(
            seq_len,
            pred_len,
            hidden_dim=hidden_dim // 2,
            kernel_size=kernel_size,
            dilations=dilations,
        )
    if decoder_type == "dlinear":
        return DLinearForecaster(seq_len, pred_len, kernel_size)
    raise ValueError(f"Unknown decoder_type: {decoder_type}")


class LTGForecastingHead(nn.Module):
    """
    Main path:
      x_norm + shared_to_seq(z_shared) + aux_hist_proj(history covariates)
      → TCN/DLinear decoder → residual horizon

    Future path:
      future covariates reshape to (B,H,N_CAL+N_TIME)
      → MLP per horizon → residual horizon
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        z_shared_dim: int,
        z_specific_dim: int,
        aux_hist_dim: int,
        aux_fut_dim: int,
        hidden_dim: int = 64,
        kernel_size: int = 5,
        dilations: list[int] | None = None,
        decoder_type: str = "tcn",
        residual_forecast: bool = True,
        use_specific: bool = False,
        specific_scale: float = 0.0,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.residual_forecast = residual_forecast
        self.use_specific = use_specific
        self.specific_scale = specific_scale

        self.shared_to_seq = nn.Linear(z_shared_dim, seq_len)
        self.aux_hist_proj = nn.Linear(aux_hist_dim, seq_len)

        if use_specific:
            self.specific_to_seq = nn.Linear(z_specific_dim, seq_len)
            self.spec_gate = nn.Linear(z_specific_dim, seq_len)
        else:
            self.specific_to_seq = None
            self.spec_gate = None

        self.decoder = build_decoder(
            decoder_type,
            seq_len,
            pred_len,
            hidden_dim,
            kernel_size,
            dilations,
        )

        fut_step_dim = aux_fut_dim // pred_len
        assert aux_fut_dim % pred_len == 0, "aux_fut_dim must be divisible by pred_len"
        self.future_step_dim = fut_step_dim
        self.future_head = nn.Sequential(
            nn.Linear(fut_step_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        z_shared: torch.Tensor,
        z_specific: torch.Tensor,
        x_norm: torch.Tensor,
        x_weat: torch.Tensor,
        x_time_hist: torch.Tensor,
        x_cal_fut: torch.Tensor,
        x_time_fut: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = x_norm.shape[0]
        x_prime = x_norm + self.shared_to_seq(z_shared)

        if self.use_specific:
            gate = torch.sigmoid(self.spec_gate(z_specific))
            x_spec = self.specific_to_seq(z_specific)
            x_prime = x_prime + self.specific_scale * gate * x_spec

        aux_h = torch.cat([x_weat, x_time_hist], dim=-1)
        x_prime = x_prime + self.aux_hist_proj(aux_h)

        residual_hist = self.decoder(x_prime)

        aux_f = torch.cat([x_cal_fut, x_time_fut], dim=-1)
        aux_f = aux_f.view(batch_size, self.pred_len, self.future_step_dim)
        residual_future = self.future_head(aux_f).squeeze(-1)

        residual = residual_hist + residual_future
        if self.residual_forecast:
            baseline = x_norm[:, -1:].expand(-1, residual.shape[-1])
            return baseline + residual
        return residual
