from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from cross_campus_forecasting.metrics.regression import metrics_table
from cross_campus_forecasting.models.ltg.losses import active_units
from cross_campus_forecasting.models.ltg.model import LTG
from cross_campus_forecasting.training.loops import to_device


def collect_predictions(
    model: LTG,
    loader: DataLoader,
    device: torch.device,
    beta_max: float,
):
    model.eval()
    ys, ps, ys_sc, ps_sc, campus = [], [], [], [], []
    z_shared, z_specific = [], []
    mus_t, mus_s = [], []

    with torch.no_grad():
        for x_elec, x_weat, x_time_hist, x_cal_fut, x_time_fut, y, domain_id, campus_id in loader:
            x_elec, x_weat, x_time_hist = to_device(device, x_elec, x_weat, x_time_hist)
            x_cal_fut, x_time_fut = to_device(device, x_cal_fut, x_time_fut)
            y, domain_id = to_device(device, y, domain_id)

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

            ys.append(y.cpu().numpy())
            ps.append(out["y_hat"].cpu().numpy())
            ys_sc.append(out["y_target_scaled"].cpu().numpy())
            ps_sc.append(out["y_hat_scaled"].cpu().numpy())
            campus.append(campus_id.numpy())
            z_shared.append(out["z_shared"].cpu().numpy())
            z_specific.append(out["z_specific"].cpu().numpy())
            mus_t.append(out["z_t"].cpu().numpy())
            mus_s.append(out["z_s"].cpu().numpy())

    return dict(
        y=np.concatenate(ys, axis=0),
        pred=np.concatenate(ps, axis=0),
        y_scaled=np.concatenate(ys_sc, axis=0),
        pred_scaled=np.concatenate(ps_sc, axis=0),
        campus=np.concatenate(campus, axis=0),
        z_shared=np.concatenate(z_shared, axis=0),
        z_specific=np.concatenate(z_specific, axis=0),
        z_t=np.concatenate(mus_t, axis=0),
        z_s=np.concatenate(mus_s, axis=0),
    )


def persistence_predictions(loader: DataLoader, horizon: int):
    ys, ps = [], []
    for x_elec, *_rest in loader:
        y = _rest[4]
        last = x_elec[:, -1:].repeat(1, horizon)
        ys.append(y.numpy())
        ps.append(last.numpy())
    return np.concatenate(ys, axis=0), np.concatenate(ps, axis=0)


def inverse_y_scale(arr, y_mean: float, y_std: float):
    return arr * y_std + y_mean


def build_final_reports(
    model: LTG,
    test_loader: DataLoader,
    device: torch.device,
    beta_max: float,
    horizon: int,
    y_mean: float,
    y_std: float,
):
    pred_test = collect_predictions(model, test_loader, device, beta_max)
    y_pers, p_pers = persistence_predictions(test_loader, horizon)

    y_true_kwh = inverse_y_scale(pred_test["y"], y_mean, y_std)
    y_pred_kwh = inverse_y_scale(pred_test["pred"], y_mean, y_std)
    y_pers_kwh = inverse_y_scale(y_pers, y_mean, y_std)
    p_pers_kwh = inverse_y_scale(p_pers, y_mean, y_std)

    metrics_kwh = pd.concat(
        [
            metrics_table(y_true_kwh, y_pred_kwh, prefix="LTG_patched_C3"),
            metrics_table(y_pers_kwh, p_pers_kwh, prefix="Persistence_C3"),
        ],
        ignore_index=True,
    )
    metrics_scaled = metrics_table(
        pred_test["y_scaled"],
        pred_test["pred_scaled"],
        prefix="LTG_patched_C3_scaled",
    )

    zt = torch.tensor(pred_test["z_t"], dtype=torch.float32)
    zs = torch.tensor(pred_test["z_s"], dtype=torch.float32)
    active_units_report = {
        "z_t": active_units(zt, threshold=1e-2),
        "z_s": active_units(zs, threshold=1e-2),
    }

    return {
        "pred_test": pred_test,
        "y_pers": y_pers,
        "p_pers": p_pers,
        "metrics_kwh": metrics_kwh,
        "metrics_scaled": metrics_scaled,
        "active_units": active_units_report,
        "y_true_kwh": y_true_kwh,
        "y_pred_kwh": y_pred_kwh,
        "y_pers_kwh": y_pers_kwh,
        "p_pers_kwh": p_pers_kwh,
    }


def save_training_curves(hist_s1: dict, hist_s2: dict, input_length: int, output_path: str | Path) -> None:
    output_path = Path(output_path)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))

    ax = axes[0][0]
    ax.plot(hist_s1["total"], label="total", lw=2)
    ax.plot(hist_s1["latent"], label="latent", linestyle="--")
    ax.plot(hist_s1["reg"], label="reg", linestyle=":")
    ax.plot(hist_s1["aux"], label="aux", linestyle="-.")
    ax.set_title("Stage 1 — loss components")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0][1]
    ax.plot(hist_s1["reg_shared"], label="shared prototype align")
    ax.plot(hist_s1["reg_specific"], label="specific margin")
    ax.set_title("Stage 1 — domain reg parts")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0][2]
    ax.plot(hist_s1["skip_pct"], marker="o")
    ax.axhline(1.0, linestyle="--", lw=1)
    ax.set_title("Stage 1 — skipped batches")
    ax.set_xlabel("epoch")
    ax.set_ylabel("skip (%)")
    ax.grid(alpha=0.3)

    ax = axes[1][0]
    ax.plot(hist_s2["train_mae_scaled"], label="train balanced MAE scaled", lw=2)
    ax.plot(hist_s2["val_mae_scaled"], label="val macro MAE scaled", linestyle="--", lw=2)
    ax.set_title("Stage 2 — normalized MAE")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MAE scaled")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1][1]
    ax.plot(hist_s2["val_mae_c1_scaled"], label="val C1")
    ax.plot(hist_s2["val_mae_c2_scaled"], label="val C2")
    ax.plot(hist_s2["val_mae_scaled"], label="macro", linestyle=":")
    ax.set_title("Stage 2 — source-domain validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MAE scaled")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1][2]
    ax.plot(hist_s2["train_skip_pct"], marker="o", label="train skip %")
    ax.set_title("Stage 2 — skipped batches")
    ax.set_xlabel("epoch")
    ax.set_ylabel("skip (%)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.suptitle(f"LTG patched — C1+C2 → C3 (T={input_length}h)", fontsize=11)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_scaled_prediction_plot(pred_test: dict, p_pers: np.ndarray, output_path: str | Path) -> None:
    output_path = Path(output_path)
    n_show = min(100, pred_test["y"].shape[0])
    fig = plt.figure(figsize=(12, 4))
    plt.plot(pred_test["y"][:n_show, 0], label="actual t+1")
    plt.plot(pred_test["pred"][:n_show, 0], label="LTG patched t+1", linestyle="--")
    plt.plot(p_pers[:n_show, 0], label="persistence t+1", linestyle=":")
    plt.title("C3 unseen — t+1 actual vs prediction")
    plt.xlabel("sample")
    plt.ylabel("electricity consumption")
    plt.legend()
    plt.grid(alpha=0.3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_kwh_prediction_plot(y_true_kwh: np.ndarray, y_pred_kwh: np.ndarray, p_pers_kwh: np.ndarray, output_path: str | Path) -> None:
    output_path = Path(output_path)
    n_plot = 100
    h = 0
    fig = plt.figure(figsize=(12, 4))
    plt.plot(y_true_kwh[:n_plot, h], label="actual t+1", linewidth=1.6)
    plt.plot(y_pred_kwh[:n_plot, h], label="LTG patched t+1", linestyle="--", linewidth=1.6)
    plt.plot(p_pers_kwh[:n_plot, h], label="persistence t+1", linestyle=":", linewidth=1.8)
    plt.title("C3 unseen — t+1 actual vs prediction")
    plt.xlabel("sample")
    plt.ylabel("electricity consumption (kWh)")
    plt.legend()
    plt.grid(alpha=0.3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
