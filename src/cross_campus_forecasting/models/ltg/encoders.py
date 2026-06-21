from __future__ import annotations

import torch
from torch import nn

from .components import TCNBlock


class MLPEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_log_var = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor):
        h = self.net(x)
        return self.fc_mu(h), self.fc_log_var(h)


class TCNEncoder(nn.Module):
    """Temporal encoder: dilated Conv1d + last-state pooling."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        kernel_size: int = 5,
        dilations: list[int] | None = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        if dilations is None:
            dilations = [1, 2, 4, 8]
        self.input_proj = nn.Conv1d(1, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList(
            [TCNBlock(hidden_dim, kernel_size, dilation=d, dropout=dropout) for d in dilations]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_log_var = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor):
        h = self.input_proj(x.unsqueeze(1))
        for block in self.blocks:
            h = block(h)
        h_last = h[..., -1]
        h_last = self.norm(h_last)
        return self.fc_mu(h_last), self.fc_log_var(h_last)


class CNNEncoder(nn.Module):
    """
    Ablation option: CNN without full global average pooling.
    Flattening preserves temporal positions, but uses more parameters.
    """

    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.fc = nn.Sequential(nn.Linear(hidden_dim * input_dim, hidden_dim), nn.GELU())
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_log_var = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor):
        h = self.conv(x.unsqueeze(1)).flatten(1)
        h = self.fc(h)
        return self.fc_mu(h), self.fc_log_var(h)


def build_encoder(
    encoder_type: str,
    input_dim: int,
    hidden_dim: int,
    latent_dim: int,
    kernel_size: int = 5,
    dilations: list[int] | None = None,
) -> nn.Module:
    if encoder_type == "tcn":
        return TCNEncoder(
            input_dim,
            hidden_dim,
            latent_dim,
            kernel_size=kernel_size,
            dilations=dilations,
        )
    if encoder_type == "cnn":
        return CNNEncoder(input_dim, hidden_dim, latent_dim)
    if encoder_type == "mlp":
        return MLPEncoder(input_dim, hidden_dim, latent_dim)
    raise ValueError(f"Unknown encoder_type: {encoder_type}")


class VAEDecoder(nn.Module):
    """Decoder domain-conditional: z + one-hot(domain) → reconstruction."""

    def __init__(self, latent_dim: int, hidden_dim: int, output_dim: int, n_domains: int):
        super().__init__()
        self.n_domains = n_domains
        self.net = nn.Sequential(
            nn.Linear(latent_dim + n_domains, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z: torch.Tensor, domain_id: torch.Tensor) -> torch.Tensor:
        dom_oh = torch.nn.functional.one_hot(domain_id.clamp(min=0), num_classes=self.n_domains).float()
        return self.net(torch.cat([z, dom_oh], dim=-1))


class ConditionalBetaVAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        n_domains: int,
        encoder_type: str = "tcn",
        tcn_kernel_size: int = 5,
        tcn_dilations: list[int] | None = None,
    ):
        super().__init__()
        self.encoder = build_encoder(
            encoder_type,
            input_dim,
            hidden_dim,
            latent_dim,
            kernel_size=tcn_kernel_size,
            dilations=tcn_dilations,
        )
        self.decoder = VAEDecoder(latent_dim, hidden_dim, input_dim, n_domains)

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return mu
        std = torch.exp(0.5 * log_var)
        return mu + torch.randn_like(std) * std

    def forward(self, x_comp: torch.Tensor, domain_id: torch.Tensor):
        mu, log_var = self.encoder(x_comp)
        mu = mu.clamp(-10, 10)
        log_var = log_var.clamp(-4, 10)
        z = self.reparameterize(mu, log_var)
        x_hat = self.decoder(z, domain_id)
        return x_hat, mu, log_var, z
