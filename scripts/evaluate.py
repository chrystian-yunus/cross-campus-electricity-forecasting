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

from cross_campus_forecasting.data.dataset import build_dataloaders, build_datasets  # noqa: E402
from cross_campus_forecasting.data.io import load_scaler_stats, load_split  # noqa: E402
from cross_campus_forecasting.models.baseline.lstm import LSTMBaseline  # noqa: E402
from cross_campus_forecasting.models.ltg.model import LTG  # noqa: E402
from cross_campus_forecasting.training.checkpoint import load_checkpoint  # noqa: E402
from cross_campus_forecasting.training.evaluator import (  # noqa: E402
    build_final_reports,
    save_kwh_prediction_plot,
    save_scaled_prediction_plot,
)
from cross_campus_forecasting.training.lstm_baseline import (  # noqa: E402
    build_lstm_final_reports,
    save_lstm_kwh_plot,
)
from cross_campus_forecasting.utils.config import load_experiment_config  # noqa: E402
from cross_campus_forecasting.utils.device import resolve_device  # noqa: E402


def build_runtime_config(config: dict) -> dict:
    data_cfg = config["data"]
    model_cfg = config["model"]
    exp_cfg = config["experiment"]
    input_length = int(model_cfg["input_length"])
    horizon = int(model_cfg["horizon"])
    n_weather = int(data_cfg["n_weather"])
    n_cal = int(data_cfg["n_cal"])
    n_time = int(data_cfg["n_time"])
    runtime = {
        "input_length": input_length,
        "horizon": horizon,
        "batch_size": int(exp_cfg["batch_size"]),
        "seed": int(exp_cfg["seed"]),
        "n_weather": n_weather,
        "n_cal": n_cal,
        "n_time": n_time,
    }
    if model_cfg["model_name"] == "ltg":
        latent_dim = int(model_cfg["latent_dim"])
        alpha = float(model_cfg["alpha"])
        split_idx = max(1, int(alpha * latent_dim))
        runtime.update(
            {
                "n_domains": int(data_cfg["n_domains"]),
                "aux_hist_dim": input_length * (n_weather + n_cal) + input_length * n_time,
                "aux_fut_dim": horizon * n_cal + horizon * n_time,
                "z_shared_dim": 2 * split_idx,
                "z_specific_dim": 2 * (latent_dim - split_idx),
            }
        )
    return runtime


def build_model(config: dict, runtime: dict) -> LTG:
    model_cfg = config["model"]
    if model_cfg["model_name"] == "lstm_baseline":
        return LSTMBaseline(
            hist_input_dim=int(model_cfg["hist_input_dim"]),
            future_input_dim=int(model_cfg["future_input_dim"]),
            horizon=runtime["horizon"],
            hidden_dim=int(model_cfg["hidden_dim"]),
            num_layers=int(model_cfg["num_layers"]),
            dropout=float(model_cfg["dropout"]),
            future_hidden=int(model_cfg["future_hidden"]),
        )
    return LTG(
        seq_len=runtime["input_length"],
        pred_len=runtime["horizon"],
        aux_hist_dim=runtime["aux_hist_dim"],
        aux_fut_dim=runtime["aux_fut_dim"],
        z_shared_dim=runtime["z_shared_dim"],
        z_specific_dim=runtime["z_specific_dim"],
        hidden_dim=int(model_cfg["hidden_dim"]),
        latent_dim=int(model_cfg["latent_dim"]),
        n_domains=runtime["n_domains"],
        alpha=float(model_cfg["alpha"]),
        kernel_size=int(model_cfg["kernel_size"]),
        dilations=list(model_cfg["tcn_dilations"]),
        lambda_reg=float(model_cfg["lambda_reg"]),
        lambda_aux=float(model_cfg["lambda_aux"]),
        encoder_type=model_cfg["encoder_type"],
        decoder_type=model_cfg["decoder_type"],
        residual_forecast=bool(model_cfg["residual_forecast"]),
        specific_dropout=float(model_cfg["specific_dropout"]),
        use_specific_in_forecast=bool(model_cfg["use_specific_in_forecast"]),
        specific_scale=float(model_cfg["specific_scale"]),
        tcn_kernel_size=int(model_cfg["tcn_kernel_size"]),
        domain_margin=float(model_cfg["domain_margin"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment-config",
        default="configs/experiment/ltg_c1c2_to_c3_input48.yaml",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
    )
    args = parser.parse_args()

    config = load_experiment_config(args.experiment_config)
    runtime = build_runtime_config(config)
    data_cfg = config["data"]
    model_cfg = config["model"]
    exp_cfg = config["experiment"]

    base_dir = Path(data_cfg["base_dir"])
    if not base_dir.is_absolute():
        base_dir = ROOT / base_dir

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

    datasets = build_datasets(split_data)
    loaders = build_dataloaders(
        datasets=datasets,
        batch_size=runtime["batch_size"],
        seed=runtime["seed"],
        num_workers=int(exp_cfg["num_workers"]),
        pin_memory=bool(exp_cfg["pin_memory"]),
        drop_last=bool(exp_cfg["drop_last"]),
    )

    device = resolve_device()
    model = build_model(config, runtime).to(device)
    checkpoint = load_checkpoint(args.checkpoint)
    model.load_state_dict(checkpoint["model_state_dict"])

    y_mean, y_std = load_scaler_stats(base_dir, data_cfg["scaler_file"])
    output_dir = config["paths"]["output_dir"]
    exp_name = exp_cfg["experiment_name"]
    reports_dir = output_dir / "reports"
    figures_dir = output_dir / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)

    if model_cfg["model_name"] == "ltg":
        reports = build_final_reports(
            model=model,
            test_loader=loaders["test"],
            device=device,
            beta_max=float(model_cfg["beta_max"]),
            horizon=runtime["horizon"],
            y_mean=y_mean,
            y_std=y_std,
        )
        reports["metrics_kwh"].to_csv(reports_dir / f"{exp_name}_eval_metrics_kwh.csv", index=False)
        reports["metrics_scaled"].to_csv(reports_dir / f"{exp_name}_eval_metrics_scaled.csv", index=False)
        with (reports_dir / f"{exp_name}_eval_summary.json").open("w", encoding="utf-8") as handle:
            json.dump({"active_units": reports["active_units"]}, handle, indent=2)

        save_scaled_prediction_plot(
            reports["pred_test"],
            reports["p_pers"],
            figures_dir / f"{exp_name}_eval_c3_scaled.png",
        )
        save_kwh_prediction_plot(
            reports["y_true_kwh"],
            reports["y_pred_kwh"],
            reports["p_pers_kwh"],
            figures_dir / f"{exp_name}_eval_c3_kwh.png",
        )
        print(reports["metrics_kwh"])
        print(reports["metrics_scaled"])
    else:
        reports = build_lstm_final_reports(
            model=model,
            test_loader=loaders["test"],
            device=device,
            horizon=runtime["horizon"],
            y_mean=y_mean,
            y_std=y_std,
        )
        reports["metrics_kwh"].to_csv(reports_dir / f"{exp_name}_eval_metrics_kwh.csv", index=False)
        reports["metrics_scaled"].to_csv(reports_dir / f"{exp_name}_eval_metrics_scaled.csv", index=False)
        reports["improvement_summary"].to_csv(
            reports_dir / f"{exp_name}_eval_improvement_summary.csv",
            index=False,
        )
        save_lstm_kwh_plot(
            reports["y_true_kwh"],
            reports["y_pred_kwh"],
            reports["y_persist_kwh"],
            figures_dir / f"{exp_name}_eval_c3_kwh.png",
        )
        print(reports["metrics_kwh"])
        print(reports["metrics_scaled"])


if __name__ == "__main__":
    main()
