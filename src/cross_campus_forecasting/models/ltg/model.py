from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .components import RevIN, SeriesDecomposition
from .decoders import LTGForecastingHead
from .encoders import ConditionalBetaVAE
from .losses import domain_regularization_loss, split_shared_specific, vae_kl


class LTG(nn.Module):
    def __init__(
        self,
        seq_len: int = 48,
        pred_len: int = 6,
        aux_hist_dim: int = 576,
        aux_fut_dim: int = 48,
        z_shared_dim: int = 32,
        z_specific_dim: int = 32,
        hidden_dim: int = 64,
        latent_dim: int = 32,
        n_domains: int = 2,
        alpha: float = 0.5,
        kernel_size: int = 9,
        dilations: list[int] | None = None,
        lambda_reg: float = 0.05,
        lambda_aux: float = 0.05,
        encoder_type: str = "tcn",
        decoder_type: str = "tcn",
        residual_forecast: bool = True,
        specific_dropout: float = 0.3,
        use_specific_in_forecast: bool = False,
        specific_scale: float = 0.0,
        tcn_kernel_size: int = 5,
        domain_margin: float = 1.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.lambda_reg = lambda_reg
        self.lambda_aux = lambda_aux
        self.latent_dim = latent_dim
        self.domain_margin = domain_margin

        if dilations is None:
            dilations = [1, 2, 4, 8]

        self.revin = RevIN()
        self.decomp = SeriesDecomposition(kernel_size)

        self.vae_t = ConditionalBetaVAE(
            seq_len,
            hidden_dim,
            latent_dim,
            n_domains,
            encoder_type,
            tcn_kernel_size=tcn_kernel_size,
            tcn_dilations=dilations,
        )
        self.vae_s = ConditionalBetaVAE(
            seq_len,
            hidden_dim,
            latent_dim,
            n_domains,
            encoder_type,
            tcn_kernel_size=tcn_kernel_size,
            tcn_dilations=dilations,
        )

        self.specific_dropout = nn.Dropout(p=specific_dropout)
        self.aux_head = nn.Linear(2 * latent_dim, pred_len)
        self.fcast_head = LTGForecastingHead(
            seq_len=seq_len,
            pred_len=pred_len,
            z_shared_dim=z_shared_dim,
            z_specific_dim=z_specific_dim,
            aux_hist_dim=aux_hist_dim,
            aux_fut_dim=aux_fut_dim,
            hidden_dim=hidden_dim,
            kernel_size=tcn_kernel_size,
            dilations=dilations,
            decoder_type=decoder_type,
            residual_forecast=residual_forecast,
            use_specific=use_specific_in_forecast,
            specific_scale=specific_scale,
        )

    def encode(self, x_elec: torch.Tensor, domain_id: torch.Tensor) -> dict[str, torch.Tensor]:
        x_norm, revin_mean, revin_std = self.revin.normalize(x_elec)
        x_t, x_s = self.decomp(x_norm)
        dom = domain_id.clamp(min=0)

        x_hat_t, mu_t, lv_t, z_t = self.vae_t(x_t, dom)
        x_hat_s, mu_s, lv_s, z_s = self.vae_s(x_s, dom)

        return dict(
            x_norm=x_norm,
            x_t=x_t,
            x_s=x_s,
            x_hat_t=x_hat_t,
            x_hat_s=x_hat_s,
            mu_t=mu_t,
            lv_t=lv_t,
            z_t=z_t,
            mu_s=mu_s,
            lv_s=lv_s,
            z_s=z_s,
            revin_mean=revin_mean,
            revin_std=revin_std,
        )

    def latent_loss(self, enc: dict[str, torch.Tensor], beta: float) -> torch.Tensor:
        recon_t = F.mse_loss(enc["x_hat_t"], enc["x_t"])
        recon_s = F.mse_loss(enc["x_hat_s"], enc["x_s"])
        recon_sum = F.mse_loss(enc["x_hat_t"] + enc["x_hat_s"], enc["x_norm"])
        kl_t = vae_kl(enc["mu_t"], enc["lv_t"])
        kl_s = vae_kl(enc["mu_s"], enc["lv_s"])
        return recon_t + recon_s + 0.5 * recon_sum + beta * (kl_t + kl_s)

    def forward(
        self,
        x_elec: torch.Tensor,
        x_weat: torch.Tensor,
        x_time_hist: torch.Tensor,
        x_cal_fut: torch.Tensor,
        x_time_fut: torch.Tensor,
        domain_id: torch.Tensor,
        beta: float = 1.0,
        y_target: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        enc = self.encode(x_elec, domain_id)
        z_t, z_s = enc["z_t"], enc["z_s"]

        l_latent = self.latent_loss(enc, beta)
        z_all = torch.cat([z_t, z_s], dim=-1)
        y_aux_scaled = self.aux_head(z_all)

        if y_target is not None:
            y_target_scaled = self.revin.normalize_target(
                y_target,
                enc["revin_mean"],
                enc["revin_std"],
            )
            l_aux = F.l1_loss(y_aux_scaled, y_target_scaled)
        else:
            y_target_scaled = None
            l_aux = torch.tensor(0.0, device=z_t.device)

        z_sh_all, z_sp_all = split_shared_specific(z_t, z_s, self.alpha)
        z_sp_for_reg = self.specific_dropout(z_sp_all)

        seen = domain_id >= 0
        if seen.any():
            l_reg, reg_parts = domain_regularization_loss(
                z_sh_all[seen],
                z_sp_for_reg[seen],
                domain_id[seen],
                margin=self.domain_margin,
                return_parts=True,
            )
        else:
            l_reg = torch.tensor(0.0, device=z_t.device)
            reg_parts = {
                "shared_align": torch.tensor(0.0, device=z_t.device),
                "specific_margin": torch.tensor(0.0, device=z_t.device),
            }

        stage1_loss = l_latent + self.lambda_reg * l_reg + self.lambda_aux * l_aux
        y_hat_scaled = self.fcast_head(
            z_sh_all,
            z_sp_all,
            enc["x_norm"],
            x_weat,
            x_time_hist,
            x_cal_fut,
            x_time_fut,
        )
        y_hat = self.revin.denormalize(y_hat_scaled, enc["revin_mean"], enc["revin_std"])

        return dict(
            y_hat=y_hat,
            y_hat_scaled=y_hat_scaled,
            y_target_scaled=y_target_scaled,
            y_aux_scaled=y_aux_scaled,
            stage1_loss=stage1_loss,
            latent_loss=l_latent,
            reg_loss=l_reg,
            reg_shared_align=reg_parts["shared_align"],
            reg_specific_margin=reg_parts["specific_margin"],
            aux_loss=l_aux,
            z_t=z_t,
            z_s=z_s,
            z_shared=z_sh_all,
            z_specific=z_sp_all,
            revin_mean=enc["revin_mean"],
            revin_std=enc["revin_std"],
            domain_id=domain_id,
        )
