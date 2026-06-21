from __future__ import annotations

import torch
import torch.nn.functional as F


def vae_kl(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    return -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())


def active_units(mu: torch.Tensor, threshold: float = 1e-2) -> int:
    return int((mu.var(dim=0) > threshold).sum().item())


def split_shared_specific(z_t: torch.Tensor, z_s: torch.Tensor, alpha: float) -> tuple[torch.Tensor, torch.Tensor]:
    split_idx = max(1, int(alpha * z_t.shape[-1]))
    z_shared = torch.cat([z_t[:, :split_idx], z_s[:, :split_idx]], dim=-1)
    z_specific = torch.cat([z_t[:, split_idx:], z_s[:, split_idx:]], dim=-1)
    return z_shared, z_specific


def _zero_like_loss(z: torch.Tensor) -> torch.Tensor:
    return z.sum() * 0.0


def squared_proto_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a - b).pow(2).mean()


def domain_regularization_loss(
    z_shared: torch.Tensor,
    z_specific: torch.Tensor,
    domain_label: torch.Tensor,
    margin: float = 1.0,
    return_parts: bool = False,
):
    domain_label = domain_label.detach()
    unique_labels = torch.unique(domain_label)

    if unique_labels.numel() < 2:
        zero = _zero_like_loss(z_shared)
        if return_parts:
            return zero, {"shared_align": zero, "specific_margin": zero}
        return zero

    d1 = unique_labels[0]
    d2 = unique_labels[1]
    mask_d1 = domain_label == d1
    mask_d2 = domain_label == d2

    if (not mask_d1.any()) or (not mask_d2.any()):
        zero = _zero_like_loss(z_shared)
        if return_parts:
            return zero, {"shared_align": zero, "specific_margin": zero}
        return zero

    proto_shared_d1 = z_shared[mask_d1].mean(dim=0)
    proto_shared_d2 = z_shared[mask_d2].mean(dim=0)
    proto_specific_d1 = z_specific[mask_d1].mean(dim=0)
    proto_specific_d2 = z_specific[mask_d2].mean(dim=0)

    shared_align = squared_proto_distance(proto_shared_d1, proto_shared_d2)
    specific_dist2 = squared_proto_distance(proto_specific_d1, proto_specific_d2)
    margin2_tensor = torch.as_tensor(margin**2, device=z_specific.device, dtype=z_specific.dtype)
    specific_margin = F.relu(margin2_tensor - specific_dist2)
    total = shared_align + specific_margin

    if not torch.isfinite(total):
        zero = _zero_like_loss(z_shared)
        if return_parts:
            return zero, {"shared_align": zero, "specific_margin": zero}
        return zero

    if return_parts:
        return total, {
            "shared_align": shared_align,
            "specific_margin": specific_margin,
        }
    return total
