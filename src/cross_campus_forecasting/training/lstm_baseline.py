from __future__ import annotations

import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm

from cross_campus_forecasting.metrics.regression import metrics_table
from cross_campus_forecasting.models.baseline.lstm import LSTMBaseline


def domain_balanced_mae_loss(
    y_hat: torch.Tensor,
    y: torch.Tensor,
    campus_id: torch.Tensor,
) -> torch.Tensor:
    """
    Domain-balanced MAE for source campuses.

    If campus_id contains 1 and 2:
      loss = 0.5 * MAE_C1 + 0.5 * MAE_C2
    Otherwise:
      fallback to normal MAE.
    """
    per_sample = F.l1_loss(y_hat, y, reduction="none").mean(dim=-1)
    vals = []
    for cid in [1, 2]:
        mask = campus_id == cid
        if mask.any():
            vals.append(per_sample[mask].mean())
    if len(vals) == 0:
        return per_sample.mean()
    return torch.stack(vals).mean()


@torch.no_grad()
def evaluate_lstm_val(model: LSTMBaseline, loader: DataLoader, device: torch.device):
    model.eval()

    sum_all = 0.0
    cnt_all = 0
    sum_c1 = 0.0
    cnt_c1 = 0
    sum_c2 = 0.0
    cnt_c2 = 0
    n_skipped = 0

    for x_elec, x_weat, x_time_hist, x_cal_fut, x_time_fut, y, _, campus_id in loader:
        x_elec = x_elec.to(device)
        x_weat = x_weat.to(device)
        x_time_hist = x_time_hist.to(device)
        x_cal_fut = x_cal_fut.to(device)
        x_time_fut = x_time_fut.to(device)
        y = y.to(device)
        campus_id = campus_id.to(device)

        y_hat = model(x_elec, x_weat, x_time_hist, x_cal_fut, x_time_fut)
        per_sample = F.l1_loss(y_hat, y, reduction="none").mean(dim=-1)

        if not torch.isfinite(per_sample).all():
            n_skipped += 1
            continue

        sum_all += per_sample.sum().item()
        cnt_all += per_sample.numel()

        m1 = campus_id == 1
        m2 = campus_id == 2
        if m1.any():
            sum_c1 += per_sample[m1].sum().item()
            cnt_c1 += m1.sum().item()
        if m2.any():
            sum_c2 += per_sample[m2].sum().item()
            cnt_c2 += m2.sum().item()

    val_all = sum_all / max(cnt_all, 1)
    val_c1 = sum_c1 / max(cnt_c1, 1)
    val_c2 = sum_c2 / max(cnt_c2, 1)
    val_macro = 0.5 * val_c1 + 0.5 * val_c2 if cnt_c1 > 0 and cnt_c2 > 0 else val_all

    return {
        "val_all": val_all,
        "val_macro": val_macro,
        "val_c1": val_c1,
        "val_c2": val_c2,
        "skipped": n_skipped,
    }


@torch.no_grad()
def predict_lstm(model: LSTMBaseline, loader: DataLoader, device: torch.device):
    model.eval()
    ys = []
    yhats = []
    ypersistence = []

    for x_elec, x_weat, x_time_hist, x_cal_fut, x_time_fut, y, _, _ in loader:
        x_elec = x_elec.to(device)
        x_weat = x_weat.to(device)
        x_time_hist = x_time_hist.to(device)
        x_cal_fut = x_cal_fut.to(device)
        x_time_fut = x_time_fut.to(device)
        y = y.to(device)

        y_hat = model(x_elec, x_weat, x_time_hist, x_cal_fut, x_time_fut)

        ys.append(y.detach().cpu().numpy())
        yhats.append(y_hat.detach().cpu().numpy())

        if x_elec.dim() == 2:
            last = x_elec[:, -1]
        elif x_elec.dim() == 3:
            last = x_elec[:, -1, 0]
        else:
            raise ValueError(f"x_elec invalid shape: {tuple(x_elec.shape)}")

        y_persist = last.unsqueeze(1).expand(-1, y.shape[1])
        ypersistence.append(y_persist.detach().cpu().numpy())

    y_true = np.concatenate(ys, axis=0)
    y_pred = np.concatenate(yhats, axis=0)
    y_persist = np.concatenate(ypersistence, axis=0)
    return y_true, y_pred, y_persist


def train_lstm_baseline(
    model: LSTMBaseline,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 20,
    patience: int = 5,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    grad_clip: float = 1.0,
    use_domain_balanced_loss: bool = True,
):
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = float("inf")
    best_state = None
    patience_count = 0
    history = {
        "train_mae": [],
        "val_mae": [],
        "val_c1": [],
        "val_c2": [],
        "train_skip_pct": [],
    }

    print("\n" + "=" * 72)
    print("  Training LSTM baseline")
    print("=" * 72)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_valid = 0
        n_skipped = 0

        pbar = tqdm(
            train_loader,
            desc=f"LSTM E{epoch:02d}/{epochs}",
            leave=False,
            ncols=100,
        )

        for x_elec, x_weat, x_time_hist, x_cal_fut, x_time_fut, y, _, campus_id in pbar:
            x_elec = x_elec.to(device)
            x_weat = x_weat.to(device)
            x_time_hist = x_time_hist.to(device)
            x_cal_fut = x_cal_fut.to(device)
            x_time_fut = x_time_fut.to(device)
            y = y.to(device)
            campus_id = campus_id.to(device)

            optimizer.zero_grad(set_to_none=True)
            y_hat = model(x_elec, x_weat, x_time_hist, x_cal_fut, x_time_fut)

            if use_domain_balanced_loss:
                loss = domain_balanced_mae_loss(y_hat, y, campus_id)
            else:
                loss = F.l1_loss(y_hat, y)

            if not torch.isfinite(loss):
                n_skipped += 1
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            total_loss += loss.item()
            n_valid += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}", "skip": n_skipped})

        train_mae = total_loss / max(n_valid, 1)
        train_skip_pct = 100.0 * n_skipped / max(n_valid + n_skipped, 1)
        val_stats = evaluate_lstm_val(model, val_loader, device)
        val_macro = val_stats["val_macro"]

        history["train_mae"].append(train_mae)
        history["val_mae"].append(val_macro)
        history["val_c1"].append(val_stats["val_c1"])
        history["val_c2"].append(val_stats["val_c2"])
        history["train_skip_pct"].append(train_skip_pct)

        print(
            f"  Epoch {epoch:2d}/{epochs} | "
            f"train_mae={train_mae:.5f} "
            f"val_macro={val_macro:.5f} "
            f"[C1={val_stats['val_c1']:.5f} C2={val_stats['val_c2']:.5f}] "
            f"skip={train_skip_pct:.1f}%",
            end="",
        )

        if val_macro < best_val:
            best_val = val_macro
            best_state = copy.deepcopy(model.state_dict())
            patience_count = 0
            print(" ← best ✓")
        else:
            patience_count += 1
            print(f" (patience {patience_count}/{patience})")
            if patience_count >= patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"\n✓ Loaded best LSTM state, val_macro={best_val:.5f}")

    return history


def inverse_y_scale(arr, y_mean: float, y_std: float):
    return arr * y_std + y_mean


@torch.no_grad()
def collect_lstm_predictions(model: LSTMBaseline, loader: DataLoader, device: torch.device, horizon: int):
    model.eval()
    ys = []
    ps = []
    pp = []
    campus_ids = []

    for x_elec, x_weat, x_time_hist, x_cal_fut, x_time_fut, y, _, campus_id in loader:
        x_elec = x_elec.to(device)
        x_weat = x_weat.to(device)
        x_time_hist = x_time_hist.to(device)
        x_cal_fut = x_cal_fut.to(device)
        x_time_fut = x_time_fut.to(device)
        y = y.to(device)

        y_hat = model(x_elec, x_weat, x_time_hist, x_cal_fut, x_time_fut)

        if x_elec.dim() == 2:
            last = x_elec[:, -1]
        elif x_elec.dim() == 3:
            last = x_elec[:, -1, 0]
        else:
            raise ValueError(f"Invalid x_elec shape: {tuple(x_elec.shape)}")

        y_persist = last.unsqueeze(1).repeat(1, horizon)
        ys.append(y.detach().cpu().numpy())
        ps.append(y_hat.detach().cpu().numpy())
        pp.append(y_persist.detach().cpu().numpy())
        campus_ids.append(campus_id.numpy())

    return {
        "y": np.concatenate(ys, axis=0),
        "pred": np.concatenate(ps, axis=0),
        "persistence": np.concatenate(pp, axis=0),
        "campus": np.concatenate(campus_ids, axis=0),
    }


def build_lstm_final_reports(
    model: LSTMBaseline,
    test_loader: DataLoader,
    device: torch.device,
    horizon: int,
    y_mean: float,
    y_std: float,
):
    pred_lstm = collect_lstm_predictions(model, test_loader, device, horizon)

    y_true_scaled = pred_lstm["y"]
    y_pred_scaled = pred_lstm["pred"]
    y_persist_scaled = pred_lstm["persistence"]

    y_true_kwh = inverse_y_scale(y_true_scaled, y_mean, y_std)
    y_pred_kwh = inverse_y_scale(y_pred_scaled, y_mean, y_std)
    y_persist_kwh = inverse_y_scale(y_persist_scaled, y_mean, y_std)

    metrics_lstm_kwh = pd.concat(
        [
            metrics_table(y_true_kwh, y_pred_kwh, prefix="LSTM_C3"),
            metrics_table(y_true_kwh, y_persist_kwh, prefix="Persistence_C3"),
        ],
        ignore_index=True,
    )
    metrics_lstm_scaled = pd.concat(
        [
            metrics_table(y_true_scaled, y_pred_scaled, prefix="LSTM_C3_global_scaled"),
            metrics_table(y_true_scaled, y_persist_scaled, prefix="Persistence_C3_global_scaled"),
        ],
        ignore_index=True,
    )

    lstm_all = metrics_lstm_kwh[
        (metrics_lstm_kwh["split"] == "LSTM_C3") & (metrics_lstm_kwh["horizon"] == "all")
    ].iloc[0]
    pers_all = metrics_lstm_kwh[
        (metrics_lstm_kwh["split"] == "Persistence_C3") & (metrics_lstm_kwh["horizon"] == "all")
    ].iloc[0]

    summary_rows = []
    for metric in ["MAE", "RMSE", "NRMSE", "sMAPE_%"]:
        lstm_val = float(lstm_all[metric])
        pers_val = float(pers_all[metric])
        improvement = (pers_val - lstm_val) / max(pers_val, 1e-12) * 100.0
        summary_rows.append(
            {
                "metric": metric,
                "LSTM_C3": lstm_val,
                "Persistence_C3": pers_val,
                "improvement_%": improvement,
            }
        )
    improvement_summary = pd.DataFrame(summary_rows)

    return {
        "pred_lstm": pred_lstm,
        "metrics_kwh": metrics_lstm_kwh,
        "metrics_scaled": metrics_lstm_scaled,
        "improvement_summary": improvement_summary,
        "y_true_kwh": y_true_kwh,
        "y_pred_kwh": y_pred_kwh,
        "y_persist_kwh": y_persist_kwh,
    }


def save_lstm_training_curve(history: dict, output_path: str | Path) -> None:
    output_path = Path(output_path)
    fig = plt.figure(figsize=(8, 4))
    plt.plot(history["train_mae"], label="train MAE")
    plt.plot(history["val_mae"], label="val macro MAE")
    plt.xlabel("Epoch")
    plt.ylabel("MAE")
    plt.title("LSTM baseline training curve")
    plt.legend()
    plt.grid(alpha=0.3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_lstm_kwh_plot(
    y_true_kwh: np.ndarray,
    y_pred_kwh: np.ndarray,
    y_persist_kwh: np.ndarray,
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    n_show = min(100, y_true_kwh.shape[0])
    h = 0
    fig = plt.figure(figsize=(12, 4))
    plt.plot(y_true_kwh[:n_show, h], label="actual t+1", linewidth=1.6)
    plt.plot(y_pred_kwh[:n_show, h], label="LSTM t+1", linestyle="--", linewidth=1.6)
    plt.plot(y_persist_kwh[:n_show, h], label="persistence t+1", linestyle=":", linewidth=1.8)
    plt.title("C3 unseen — LSTM t+1 actual vs prediction")
    plt.xlabel("sample")
    plt.ylabel("electricity consumption (kWh)")
    plt.legend()
    plt.grid(alpha=0.3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
