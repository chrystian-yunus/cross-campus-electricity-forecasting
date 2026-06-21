from __future__ import annotations

import torch
from torch import nn


class RevIN(nn.Module):
    """Reversible Instance Normalization stateless."""

    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.eps = eps

    def normalize(self, x: torch.Tensor):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True).clamp_min(self.eps)
        return (x - mean) / std, mean, std

    def denormalize(self, x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return x * std + mean

    @staticmethod
    def normalize_target(y: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return (y - mean) / std


class SeriesDecomposition(nn.Module):
    """
    Dekomposisi time series: trend-cyclical + seasonal.
    Patch: replication padding, bukan zero padding.
    """

    def __init__(self, kernel_size: int = 5):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size sebaiknya ganjil"
        pad = kernel_size // 2
        self.pad = nn.ReplicationPad1d((pad, pad))
        self.avg_pool = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor):
        x_3d = x.unsqueeze(1)
        x_t = self.avg_pool(self.pad(x_3d))
        x_t = x_t.squeeze(1)
        x_s = x - x_t
        return x_t, x_s


class TCNBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=pad,
        )
        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)[..., : x.shape[-1]]
        h = self.norm(h.transpose(1, 2)).transpose(1, 2)
        h = self.dropout(self.act(h))
        return x + h
