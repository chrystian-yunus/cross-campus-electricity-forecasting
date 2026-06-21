from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm

from cross_campus_forecasting.models.ltg.model import LTG

DEBUG_FINITE = True
MAX_DEBUG_PRINT = 5


def get_beta(epoch: int, beta_start: float, beta_max: float, beta_warmup: int) -> float:
    if beta_warmup <= 0:
        return beta_max
    return beta_start + min(1.0, epoch / beta_warmup) * (beta_max - beta_start)


def gradients_are_finite(model: nn.Module, verbose: bool = True) -> bool:
    bad = []
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        if not torch.isfinite(param.grad).all():
            nan_count = torch.isnan(param.grad).sum().item()
            inf_count = torch.isinf(param.grad).sum().item()
            bad.append((name, nan_count, inf_count))

    if len(bad) > 0:
        if verbose:
            print("\n[NON-FINITE GRADIENT]")
            for name, nan_count, inf_count in bad[:20]:
                print(f"  {name:60s} nan={nan_count} inf={inf_count}")
            if len(bad) > 20:
                print(f"  ... {len(bad) - 20} additional parameters are also affected")
        return False

    return True


def parameters_are_finite(model: nn.Module, verbose: bool = True) -> bool:
    bad = []
    for name, param in model.named_parameters():
        if not torch.isfinite(param).all():
            nan_count = torch.isnan(param).sum().item()
            inf_count = torch.isinf(param).sum().item()
            bad.append((name, nan_count, inf_count))

    if len(bad) > 0:
        if verbose:
            print("\n[NON-FINITE PARAMETER]")
            for name, nan_count, inf_count in bad[:20]:
                print(f"  {name:60s} nan={nan_count} inf={inf_count}")
            if len(bad) > 20:
                print(f"  ... {len(bad) - 20} additional parameters are also affected")
        return False

    return True


def to_device(device: torch.device, *tensors):
    return [t.to(device, non_blocking=True) for t in tensors]


def _safe_minmax_mean(t: torch.Tensor):
    if not torch.is_floating_point(t):
        return None
    t_det = t.detach()
    finite = torch.isfinite(t_det)
    if not finite.any():
        return None
    vals = t_det[finite]
    return vals.min().item(), vals.max().item(), vals.mean().item()


def tensor_report(name: str, t: torch.Tensor) -> bool:
    if not isinstance(t, torch.Tensor):
        print(f"  {name}: not a tensor")
        return False

    finite = torch.isfinite(t) if torch.is_floating_point(t) else torch.ones_like(t, dtype=torch.bool)
    ok = bool(finite.all().item())
    nan_count = torch.isnan(t).sum().item() if torch.is_floating_point(t) else 0
    inf_count = torch.isinf(t).sum().item() if torch.is_floating_point(t) else 0

    msg = (
        f"  {name:16s} shape={tuple(t.shape)} dtype={str(t.dtype):12s} "
        f"finite={ok} nan={nan_count} inf={inf_count}"
    )
    stats = _safe_minmax_mean(t)
    if stats is not None:
        mn, mx, mean = stats
        msg += f" min={mn:.6g} max={mx:.6g} mean={mean:.6g}"
    elif t.numel() > 0:
        msg += f" min={t.detach().min().item()} max={t.detach().max().item()}"
    print(msg)
    return ok


def batch_is_finite(batch_dict: dict[str, torch.Tensor], prefix: str = "BATCH") -> bool:
    ok_all = True
    bad_names = []

    for name, tensor in batch_dict.items():
        if torch.is_floating_point(tensor):
            ok = bool(torch.isfinite(tensor).all().item())
            if not ok:
                bad_names.append(name)
                ok_all = False

    if (not ok_all) and DEBUG_FINITE:
        print(f"\n[{prefix}] NON-FINITE INPUT DETECTED: {bad_names}")
        for name, tensor in batch_dict.items():
            tensor_report(name, tensor)

    return ok_all


def debug_model_output(out: dict[str, Any], prefix: str = "OUTPUT"):
    print(f"\n[{prefix}] NON-FINITE LOSS / OUTPUT")

    scalar_keys = [
        "stage1_loss",
        "latent_loss",
        "reg_loss",
        "reg_shared_align",
        "reg_specific_margin",
        "aux_loss",
    ]
    for key in scalar_keys:
        if key in out:
            value = out[key]
            if isinstance(value, torch.Tensor):
                if value.numel() == 1:
                    print(f"  {key:22s}: {value.detach().item()}")
                else:
                    tensor_report(key, value)
            else:
                print(f"  {key:22s}: {value}")

    tensor_keys = [
        "y_hat_scaled",
        "y_target_scaled",
        "y_hat",
        "y_aux_scaled",
        "revin_mean",
        "revin_std",
        "z_shared",
        "z_specific",
        "z_t",
        "z_s",
    ]
    for key in tensor_keys:
        if key in out and isinstance(out[key], torch.Tensor):
            tensor_report(key, out[key])


def domain_balanced_loss(losses_per_sample: torch.Tensor, campus_id: torch.Tensor) -> torch.Tensor:
    campus_id = campus_id.detach()
    vals = []
    for cid in [1, 2]:
        mask = campus_id == cid
        if mask.any():
            vals.append(losses_per_sample[mask].mean())
    if len(vals) == 0:
        return losses_per_sample.mean()
    return torch.stack(vals).mean()


@torch.no_grad()
def evaluate_macro_scaled(
    model: LTG,
    loader: DataLoader,
    device: torch.device,
    beta_max: float,
) -> dict[str, float]:
    model.eval()
    sum_c1 = cnt_c1 = 0.0
    sum_c2 = cnt_c2 = 0.0
    n_skipped = 0

    for x_elec, x_weat, x_time_hist, x_cal_fut, x_time_fut, y, domain_id, campus_id in loader:
        x_elec, x_weat, x_time_hist = to_device(device, x_elec, x_weat, x_time_hist)
        x_cal_fut, x_time_fut = to_device(device, x_cal_fut, x_time_fut)
        y, domain_id, campus_id = to_device(device, y, domain_id, campus_id)

        out = model(
            x_elec,
            x_weat,
            x_time_hist,
            x_cal_fut,
            x_time_fut,
            domain_id,
            beta=beta_max,
            y_target=y,
        )

        per_sample = F.l1_loss(
            out["y_hat_scaled"],
            out["y_target_scaled"],
            reduction="none",
        ).mean(dim=-1)

        if not torch.isfinite(per_sample).all():
            n_skipped += 1
            continue

        m1 = campus_id == 1
        m2 = campus_id == 2
        if m1.any():
            sum_c1 += per_sample[m1].sum().item()
            cnt_c1 += m1.sum().item()
        if m2.any():
            sum_c2 += per_sample[m2].sum().item()
            cnt_c2 += m2.sum().item()

    mae_c1 = sum_c1 / max(cnt_c1, 1)
    mae_c2 = sum_c2 / max(cnt_c2, 1)
    macro = 0.5 * mae_c1 + 0.5 * mae_c2
    return {
        "macro": macro,
        "c1": mae_c1,
        "c2": mae_c2,
        "skipped_batches": n_skipped,
    }


def train_stage1(
    model: LTG,
    train_ldr: DataLoader,
    device: torch.device,
    n_epochs: int,
    lr: float,
    beta_start: float,
    beta_max: float,
    beta_warmup: int,
    lambda_reg: float,
    lambda_aux: float,
    grad_clip: float,
) -> dict[str, list[float]]:
    print("=" * 72)
    print("  STAGE 1 — Pretrain latent representation")
    print("  Loss: latent + λ_reg*prototype_reg + λ_aux*aux_forecast_scaled")
    print(f"  KL beta: {beta_start} -> {beta_max} over {beta_warmup} epochs")
    print(f"  LAMBDA_REG={lambda_reg}  LAMBDA_AUX={lambda_aux}")
    print("=" * 72)

    for param in model.parameters():
        param.requires_grad = True
    for param in model.fcast_head.parameters():
        param.requires_grad = False

    opt = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    hist = {
        "total": [],
        "latent": [],
        "reg": [],
        "reg_shared": [],
        "reg_specific": [],
        "aux": [],
        "beta": [],
        "skip_pct": [],
    }
    debug_printed = 0

    for epoch in range(1, n_epochs + 1):
        model.train()
        beta_val = get_beta(epoch, beta_start, beta_max, beta_warmup)
        sums = {k: 0.0 for k in ["total", "latent", "reg", "reg_shared", "reg_specific", "aux"]}
        n_valid = 0
        n_skipped = 0

        pbar = tqdm(train_ldr, desc=f"S1 E{epoch:02d}/{n_epochs} β={beta_val:.3f}", leave=False, ncols=100)
        for x_elec, x_weat, x_time_hist, x_cal_fut, x_time_fut, y, domain_id, campus_id in pbar:
            x_elec, x_weat, x_time_hist = to_device(device, x_elec, x_weat, x_time_hist)
            x_cal_fut, x_time_fut = to_device(device, x_cal_fut, x_time_fut)
            y, domain_id, campus_id = to_device(device, y, domain_id, campus_id)

            batch = {
                "x_elec": x_elec,
                "x_weat": x_weat,
                "x_time_hist": x_time_hist,
                "x_cal_fut": x_cal_fut,
                "x_time_fut": x_time_fut,
                "y": y,
                "domain_id": domain_id,
                "campus_id": campus_id,
            }
            if DEBUG_FINITE and not batch_is_finite(batch, prefix="STAGE 1 INPUT"):
                n_skipped += 1
                debug_printed += 1
                if debug_printed == MAX_DEBUG_PRINT:
                    print("  Debug print limit reached; subsequent non-finite batches will still be skipped.")
                continue

            opt.zero_grad(set_to_none=True)
            out = model(
                x_elec,
                x_weat,
                x_time_hist,
                x_cal_fut,
                x_time_fut,
                domain_id,
                beta=beta_val,
                y_target=y,
            )
            loss = out["stage1_loss"]
            if not torch.isfinite(loss):
                n_skipped += 1
                if debug_printed < MAX_DEBUG_PRINT:
                    debug_model_output(out, prefix="STAGE 1")
                    debug_printed += 1
                continue

            loss.backward()
            if not gradients_are_finite(model, verbose=(debug_printed < MAX_DEBUG_PRINT)):
                n_skipped += 1
                opt.zero_grad(set_to_none=True)
                if debug_printed < MAX_DEBUG_PRINT:
                    print("[STAGE 1] Batch skipped due to NaN/Inf gradients.")
                    debug_printed += 1
                continue

            nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, model.parameters()), grad_clip)
            opt.step()
            if not parameters_are_finite(model, verbose=True):
                raise RuntimeError(
                    "Model parameters became NaN/Inf after optimizer.step(). "
                    "Training was stopped to avoid corrupting the model."
                )

            sums["total"] += loss.item()
            sums["latent"] += out["latent_loss"].item()
            sums["reg"] += out["reg_loss"].item()
            sums["reg_shared"] += out["reg_shared_align"].item()
            sums["reg_specific"] += out["reg_specific_margin"].item()
            sums["aux"] += out["aux_loss"].item()
            n_valid += 1
            pbar.set_postfix({"loss": f"{loss.item():.3f}", "skip": n_skipped})

        total_seen = n_valid + n_skipped
        skip_pct = 100.0 * n_skipped / max(total_seen, 1)
        if n_valid == 0:
            print(f"  x Epoch {epoch}: all batches were skipped. Check the NON-FINITE debug output above.")
            for key in ["total", "latent", "reg", "reg_shared", "reg_specific", "aux"]:
                hist[key].append(np.nan)
            hist["beta"].append(beta_val)
            hist["skip_pct"].append(skip_pct)
            break

        for key in ["total", "latent", "reg", "reg_shared", "reg_specific", "aux"]:
            hist[key].append(sums[key] / n_valid)
        hist["beta"].append(beta_val)
        hist["skip_pct"].append(skip_pct)

        print(
            f"  Epoch {epoch:2d}/{n_epochs} β={beta_val:.3f} | "
            f"total={hist['total'][-1]:.4f} "
            f"latent={hist['latent'][-1]:.4f} "
            f"reg={hist['reg'][-1]:.4f} "
            f"aux={hist['aux'][-1]:.4f} "
            f"skip={skip_pct:.1f}%"
        )

    for param in model.fcast_head.parameters():
        param.requires_grad = True
    print("OK Stage 1 complete\n")
    return hist


def train_stage2(
    model: LTG,
    train_ldr: DataLoader,
    val_ldr: DataLoader,
    device: torch.device,
    n_epochs: int,
    patience: int,
    beta_max: float,
    lr_s2_head: float,
    lr_s2_enc: float,
    rho: float,
    grad_clip: float,
) -> dict[str, list[float]]:
    print("=" * 72)
    print("  STAGE 2 — Forecasting")
    print("  Loss: domain-balanced MAE on the RevIN-normalized target + RHO*stage1")
    print(f"  LR head={lr_s2_head}  LR encoder={lr_s2_enc}  RHO={rho}")
    print("=" * 72)

    for param in model.parameters():
        param.requires_grad = True
    for param in list(model.vae_t.decoder.parameters()) + list(model.vae_s.decoder.parameters()):
        param.requires_grad = False

    opt = Adam(
        [
            {
                "params": list(model.fcast_head.parameters()) + list(model.aux_head.parameters()),
                "lr": lr_s2_head,
            },
            {
                "params": list(model.vae_t.encoder.parameters()) + list(model.vae_s.encoder.parameters()),
                "lr": lr_s2_enc,
            },
        ]
    )

    hist = {
        "train_mae_scaled": [],
        "val_mae_scaled": [],
        "val_mae_c1_scaled": [],
        "val_mae_c2_scaled": [],
        "train_skip_pct": [],
        "val_skipped_batches": [],
    }
    best_val = float("inf")
    best_state = None
    patience_c = 0
    debug_printed = 0

    for epoch in range(1, n_epochs + 1):
        model.train()
        sum_mae = 0.0
        n_valid = 0
        n_skipped = 0
        pbar = tqdm(train_ldr, desc=f"S2 E{epoch:02d}/{n_epochs}", leave=False, ncols=100)

        for x_elec, x_weat, x_time_hist, x_cal_fut, x_time_fut, y, domain_id, campus_id in pbar:
            x_elec, x_weat, x_time_hist = to_device(device, x_elec, x_weat, x_time_hist)
            x_cal_fut, x_time_fut = to_device(device, x_cal_fut, x_time_fut)
            y, domain_id, campus_id = to_device(device, y, domain_id, campus_id)

            batch = {
                "x_elec": x_elec,
                "x_weat": x_weat,
                "x_time_hist": x_time_hist,
                "x_cal_fut": x_cal_fut,
                "x_time_fut": x_time_fut,
                "y": y,
                "domain_id": domain_id,
                "campus_id": campus_id,
            }
            if DEBUG_FINITE and not batch_is_finite(batch, prefix="STAGE 2 INPUT"):
                n_skipped += 1
                debug_printed += 1
                continue

            opt.zero_grad(set_to_none=True)
            out = model(
                x_elec,
                x_weat,
                x_time_hist,
                x_cal_fut,
                x_time_fut,
                domain_id,
                beta=beta_max,
                y_target=y,
            )
            per_sample_mae = F.l1_loss(
                out["y_hat_scaled"],
                out["y_target_scaled"],
                reduction="none",
            ).mean(dim=-1)

            if not torch.isfinite(per_sample_mae).all():
                n_skipped += 1
                if debug_printed < MAX_DEBUG_PRINT:
                    debug_model_output(out, prefix="STAGE 2 PER-SAMPLE MAE")
                    debug_printed += 1
                continue

            balanced_mae = domain_balanced_loss(per_sample_mae, campus_id)
            loss = balanced_mae + rho * out["stage1_loss"]
            if not torch.isfinite(loss):
                n_skipped += 1
                if debug_printed < MAX_DEBUG_PRINT:
                    debug_model_output(out, prefix="STAGE 2 LOSS")
                    print(f"  balanced_mae: {balanced_mae.detach().item()}")
                    debug_printed += 1
                continue

            loss.backward()
            if not gradients_are_finite(model, verbose=(debug_printed < MAX_DEBUG_PRINT)):
                n_skipped += 1
                opt.zero_grad(set_to_none=True)
                if debug_printed < MAX_DEBUG_PRINT:
                    print("[STAGE 2] Batch skipped due to NaN/Inf gradients.")
                    debug_printed += 1
                continue

            nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, model.parameters()), grad_clip)
            opt.step()
            if not parameters_are_finite(model, verbose=True):
                raise RuntimeError(
                    "Model parameters became NaN/Inf after optimizer.step(). "
                    "Training was stopped to avoid corrupting the model."
                )

            sum_mae += balanced_mae.item()
            n_valid += 1
            pbar.set_postfix({"bal_mae_scaled": f"{balanced_mae.item():.4f}", "skip": n_skipped})

        train_mae = sum_mae / max(n_valid, 1)
        train_skip_pct = 100.0 * n_skipped / max(n_valid + n_skipped, 1)
        val_stats = evaluate_macro_scaled(model, val_ldr, device, beta_max)

        val_mae = val_stats["macro"]
        mae_c1 = val_stats["c1"]
        mae_c2 = val_stats["c2"]
        hist["train_mae_scaled"].append(train_mae)
        hist["val_mae_scaled"].append(val_mae)
        hist["val_mae_c1_scaled"].append(mae_c1)
        hist["val_mae_c2_scaled"].append(mae_c2)
        hist["train_skip_pct"].append(train_skip_pct)
        hist["val_skipped_batches"].append(val_stats["skipped_batches"])

        print(
            f"  Epoch {epoch:2d}/{n_epochs} | "
            f"train_scaled={train_mae:.4f} "
            f"val_macro_scaled={val_mae:.4f} "
            f"[C1={mae_c1:.4f} C2={mae_c2:.4f}] "
            f"skip={train_skip_pct:.1f}%",
            end="",
        )

        if val_mae < best_val:
            best_val = val_mae
            patience_c = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(" ← best ✓")
        else:
            patience_c += 1
            print(f" (patience {patience_c}/{patience})")
            if patience_c >= patience:
                print(f"\n  Early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        print(f"  Best val macro scaled MAE: {best_val:.4f}")

    for param in list(model.vae_t.decoder.parameters()) + list(model.vae_s.decoder.parameters()):
        param.requires_grad = True
    print("OK Stage 2 complete\n")
    return hist


def reset_weights(module: nn.Module) -> None:
    if hasattr(module, "reset_parameters"):
        module.reset_parameters()
