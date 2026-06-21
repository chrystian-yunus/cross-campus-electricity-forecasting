from __future__ import annotations

import numpy as np
import pandas as pd


def mae_np(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse_np(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def smape_np(y, p, eps=1e-6):
    return float(100 * np.mean(2 * np.abs(p - y) / (np.abs(y) + np.abs(p) + eps)))


def nrmse_np(y, p, eps=1e-6):
    return float(rmse_np(y, p) / (np.mean(np.abs(y)) + eps))


def metrics_table(y, p, prefix="model"):
    horizon_labels = [f"t+{i}" for i in range(1, y.shape[1] + 1)]
    rows = [
        {
            "split": prefix,
            "horizon": "all",
            "MAE": mae_np(y, p),
            "RMSE": rmse_np(y, p),
            "NRMSE": nrmse_np(y, p),
            "sMAPE_%": smape_np(y, p),
        }
    ]
    for h in range(y.shape[1]):
        rows.append(
            {
                "split": prefix,
                "horizon": horizon_labels[h],
                "MAE": mae_np(y[:, h], p[:, h]),
                "RMSE": rmse_np(y[:, h], p[:, h]),
                "NRMSE": nrmse_np(y[:, h], p[:, h]),
                "sMAPE_%": smape_np(y[:, h], p[:, h]),
            }
        )
    return pd.DataFrame(rows)


mae = mae_np
rmse = rmse_np
nrmse = nrmse_np
smape = smape_np
