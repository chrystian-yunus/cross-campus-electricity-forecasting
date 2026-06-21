from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cross_campus_forecasting.data.dataset import (  # noqa: E402
    build_dataloaders,
    build_datasets,
    print_loader_summary,
    sanity_check_dataloaders,
)
from cross_campus_forecasting.data.io import (  # noqa: E402
    downsample_train_campus,
    load_scaler_stats,
    load_split,
    print_split_summary,
)
from cross_campus_forecasting.models.baseline.lstm import (  # noqa: E402
    LSTMBaseline,
    infer_lstm_input_dims,
)
from cross_campus_forecasting.training.checkpoint import save_checkpoint  # noqa: E402
from cross_campus_forecasting.training.lstm_baseline import (  # noqa: E402
    build_lstm_final_reports,
    save_lstm_kwh_plot,
    save_lstm_training_curve,
    train_lstm_baseline,
)
from cross_campus_forecasting.utils.config import load_experiment_config  # noqa: E402
from cross_campus_forecasting.utils.device import resolve_device  # noqa: E402
from cross_campus_forecasting.utils.seed import set_seed  # noqa: E402


def build_runtime_config(config: dict) -> dict:
    data_cfg = config["data"]
    model_cfg = config["model"]
    exp_cfg = config["experiment"]
    return {
        "input_length": int(model_cfg["input_length"]),
        "horizon": int(model_cfg["horizon"]),
        "batch_size": int(exp_cfg["batch_size"]),
        "seed": int(exp_cfg["seed"]),
        "n_weather": int(data_cfg["n_weather"]),
        "n_cal": int(data_cfg["n_cal"]),
        "n_time": int(data_cfg["n_time"]),
    }


def load_all_splits(config: dict, runtime: dict) -> dict:
    data_cfg = config["data"]
    base_dir = Path(data_cfg["base_dir"])
    if not base_dir.is_absolute():
        base_dir = config["paths"]["root"] / base_dir

    split_data = {}
    for split in data_cfg["splits"]:
        split_data[split] = load_split(
            split=split,
            base_dir=base_dir,
            npz_prefix=data_cfg["npz_prefix"],
            input_length=runtime["input_length"],
            horizon=runtime["horizon"],
            n_weather=runtime["n_weather"],
            n_cal=runtime["n_cal"],
            n_time=runtime["n_time"],
            raw_expected_samples=data_cfg["raw_expected_samples"],
        )
        if split == "train" and data_cfg["downsample_train_c1"]:
            split_data[split] = downsample_train_campus(
                split_data[split],
                campus_id=1,
                target_n=int(data_cfg["train_c1_target"]),
                seed=int(data_cfg["downsample_seed"]),
            )
        print_split_summary(split, split_data[split])
    return split_data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment-config",
        default="configs/experiment/lstm_c1c2_to_c3_input48.yaml",
    )
    args = parser.parse_args()

    config = load_experiment_config(args.experiment_config)
    runtime = build_runtime_config(config)
    data_cfg = config["data"]
    model_cfg = config["model"]
    exp_cfg = config["experiment"]

    device = resolve_device()
    set_seed(runtime["seed"])

    print(f"Device : {device}")
    if torch.cuda.is_available():
        print(f"GPU    : {torch.cuda.get_device_name(0)}")

    split_data = load_all_splits(config, runtime)

    base_dir = Path(data_cfg["base_dir"])
    if not base_dir.is_absolute():
        base_dir = config["paths"]["root"] / base_dir
    y_mean, y_std = load_scaler_stats(base_dir, data_cfg["scaler_file"])
    print(f"\nScaler loaded from: {data_cfg['scaler_file']}")
    print(f"  y_mean = {y_mean:.6f}  y_std = {y_std:.6f}")

    datasets = build_datasets(split_data)
    loaders = build_dataloaders(
        datasets=datasets,
        batch_size=runtime["batch_size"],
        seed=runtime["seed"],
        num_workers=int(exp_cfg["num_workers"]),
        pin_memory=bool(exp_cfg["pin_memory"]),
        drop_last=bool(exp_cfg["drop_last"]),
    )
    print_loader_summary(datasets, loaders, runtime["batch_size"], runtime["input_length"])
    sanity_check_dataloaders(loaders, runtime["batch_size"])

    hist_input_dim, future_input_dim, inferred_t = infer_lstm_input_dims(
        loaders["train"],
        runtime["horizon"],
        device,
    )
    lstm_model = LSTMBaseline(
        hist_input_dim=hist_input_dim,
        future_input_dim=future_input_dim,
        horizon=runtime["horizon"],
        hidden_dim=int(model_cfg["hidden_dim"]),
        num_layers=int(model_cfg["num_layers"]),
        dropout=float(model_cfg["dropout"]),
        future_hidden=int(model_cfg["future_hidden"]),
    ).to(device)

    n_params = sum(p.numel() for p in lstm_model.parameters())
    print("\nLSTM baseline model created:")
    print(f"  T={inferred_t}")
    print(f"  H={runtime['horizon']}")
    print(f"  hist_input_dim={hist_input_dim}")
    print(f"  future_input_dim={future_input_dim}")
    print(f"  params={n_params:,}")

    history = train_lstm_baseline(
        model=lstm_model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        device=device,
        epochs=int(exp_cfg["epochs"]),
        patience=int(exp_cfg["patience"]),
        lr=float(exp_cfg["learning_rate"]),
        weight_decay=float(exp_cfg["weight_decay"]),
        grad_clip=float(exp_cfg["grad_clip"]),
        use_domain_balanced_loss=bool(exp_cfg["use_domain_balanced_loss"]),
    )

    reports = build_lstm_final_reports(
        model=lstm_model,
        test_loader=loaders["test"],
        device=device,
        horizon=runtime["horizon"],
        y_mean=y_mean,
        y_std=y_std,
    )

    output_dir = config["paths"]["output_dir"]
    exp_name = exp_cfg["experiment_name"]
    figures_dir = output_dir / "figures"
    reports_dir = output_dir / "reports"
    checkpoints_dir = output_dir / "checkpoints"

    save_lstm_training_curve(
        history,
        figures_dir / f"{exp_name}_training_curve.png",
    )
    save_lstm_kwh_plot(
        reports["y_true_kwh"],
        reports["y_pred_kwh"],
        reports["y_persist_kwh"],
        figures_dir / f"{exp_name}_c3_kwh.png",
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    reports["metrics_kwh"].to_csv(reports_dir / f"{exp_name}_metrics_kwh.csv", index=False)
    reports["metrics_scaled"].to_csv(reports_dir / f"{exp_name}_metrics_scaled.csv", index=False)
    reports["improvement_summary"].to_csv(
        reports_dir / f"{exp_name}_improvement_summary.csv",
        index=False,
    )
    with (reports_dir / f"{exp_name}_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "y_mean": y_mean,
                "y_std": y_std,
                "hist_input_dim": hist_input_dim,
                "future_input_dim": future_input_dim,
            },
            handle,
            indent=2,
        )

    checkpoint_config = {
        "model_name": model_cfg["model_name"],
        "T": inferred_t,
        "H": runtime["horizon"],
        "hist_input_dim": hist_input_dim,
        "future_input_dim": future_input_dim,
        "hidden_dim": int(model_cfg["hidden_dim"]),
        "num_layers": int(model_cfg["num_layers"]),
        "dropout": float(model_cfg["dropout"]),
        "future_hidden": int(model_cfg["future_hidden"]),
    }
    checkpoint_path = checkpoints_dir / f"{exp_name}_best.pt"
    save_checkpoint(
        model=lstm_model,
        path=checkpoint_path,
        config=checkpoint_config,
        hist_s1=history,
        hist_s2=None,
        metrics_kwh=reports["metrics_kwh"],
        metrics_scaled=reports["metrics_scaled"],
    )

    print("Final metrics - LSTM C3 unseen/original scale (kWh):")
    print(reports["metrics_kwh"])
    print("\nFinal metrics - LSTM C3 global standardized scale:")
    print(reports["metrics_scaled"])
    print("\nLSTM improvement over Persistence - C3 unseen, horizon all:")
    print(reports["improvement_summary"])
    print("\n✓ LSTM checkpoint saved to:")
    print(checkpoint_path)


if __name__ == "__main__":
    main()
