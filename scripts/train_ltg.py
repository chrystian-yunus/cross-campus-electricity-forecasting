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
from cross_campus_forecasting.models.ltg.model import LTG  # noqa: E402
from cross_campus_forecasting.training.checkpoint import save_checkpoint  # noqa: E402
from cross_campus_forecasting.training.evaluator import (  # noqa: E402
    build_final_reports,
    save_kwh_prediction_plot,
    save_scaled_prediction_plot,
    save_training_curves,
)
from cross_campus_forecasting.training.loops import (  # noqa: E402
    reset_weights,
    train_stage1,
    train_stage2,
)
from cross_campus_forecasting.utils.config import load_experiment_config  # noqa: E402
from cross_campus_forecasting.utils.device import resolve_device  # noqa: E402
from cross_campus_forecasting.utils.seed import set_seed  # noqa: E402


def build_runtime_config(config: dict) -> dict:
    data_cfg = config["data"]
    model_cfg = config["model"]
    exp_cfg = config["experiment"]

    input_length = int(model_cfg["input_length"])
    horizon = int(model_cfg["horizon"])
    n_weather = int(data_cfg["n_weather"])
    n_cal = int(data_cfg["n_cal"])
    n_time = int(data_cfg["n_time"])
    latent_dim = int(model_cfg["latent_dim"])
    alpha = float(model_cfg["alpha"])
    split_idx = max(1, int(alpha * latent_dim))

    runtime = {
        "input_length": input_length,
        "horizon": horizon,
        "n_domains": int(data_cfg["n_domains"]),
        "n_weather": n_weather,
        "n_cal": n_cal,
        "n_time": n_time,
        "batch_size": int(exp_cfg["batch_size"]),
        "seed": int(exp_cfg["seed"]),
        "t_weat": input_length * (n_weather + n_cal),
        "t_time_hist": input_length * n_time,
        "t_cal_fut": horizon * n_cal,
        "t_time_fut": horizon * n_time,
        "aux_hist_dim": input_length * (n_weather + n_cal) + input_length * n_time,
        "aux_fut_dim": horizon * n_cal + horizon * n_time,
        "z_shared_dim": 2 * split_idx,
        "z_specific_dim": 2 * (latent_dim - split_idx),
        "future_step_dim": n_cal + n_time,
    }
    return runtime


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


def build_model(config: dict, runtime: dict) -> LTG:
    model_cfg = config["model"]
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
    print("  (fit on C1+C2 training only - C3 is not used for scaler fitting)")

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

    rf = 1 + (int(model_cfg["tcn_kernel_size"]) - 1) * sum(model_cfg["tcn_dilations"])
    assert rf >= runtime["input_length"], (
        f"TCN RF={rf} < T={runtime['input_length']} - add more blocks/dilation!"
    )

    print(f"\n{'-' * 62}")
    print("  Experiment : Domain Generalization C1+C2 -> C3 - patched")
    print(f"{'-' * 62}")
    print(
        f"  INPUT_LENGTH={runtime['input_length']}h, "
        f"H={runtime['horizon']}, N_DOMAINS={runtime['n_domains']}"
    )
    print(
        f"  HIDDEN_DIM={model_cfg['hidden_dim']}, "
        f"LATENT_DIM={model_cfg['latent_dim']}, ALPHA={model_cfg['alpha']}"
    )
    print(
        f"  Z_SHARED_DIM={runtime['z_shared_dim']}, "
        f"Z_SPECIFIC_DIM={runtime['z_specific_dim']}"
    )
    print(
        f"  ENCODER={model_cfg['encoder_type']}, DECODER={model_cfg['decoder_type']}, "
        f"TCN_RF={rf} ≥ T={runtime['input_length']}"
    )
    print(
        f"  USE_SPECIFIC_IN_FORECAST={model_cfg['use_specific_in_forecast']}, "
        f"SPECIFIC_SCALE={model_cfg['specific_scale']}"
    )
    print(
        f"  BETA_MAX={model_cfg['beta_max']}, LAMBDA_REG={model_cfg['lambda_reg']}, "
        f"LAMBDA_AUX={model_cfg['lambda_aux']}, MARGIN={model_cfg['domain_margin']}"
    )
    print(
        f"  LR_S1={exp_cfg['lr_s1']}, LR_S2_HEAD={exp_cfg['lr_s2_head']}, "
        f"LR_S2_ENC={exp_cfg['lr_s2_enc']}"
    )

    model = build_model(config, runtime).to(device)
    model.apply(reset_weights)
    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model patched: {n_total:,} total, {n_trainable:,} trainable")
    print(f"Stage 1: {exp_cfg['epochs_s1']} epoch, LR={exp_cfg['lr_s1']}")
    print(f"Stage 2: {exp_cfg['epochs_s2']} epoch max, patience={exp_cfg['patience']}")
    print(
        f"LR_HEAD={exp_cfg['lr_s2_head']}  "
        f"LR_ENC={exp_cfg['lr_s2_enc']}  RHO={exp_cfg['rho']}\n"
    )

    hist_s1 = train_stage1(
        model=model,
        train_ldr=loaders["train"],
        device=device,
        n_epochs=int(exp_cfg["epochs_s1"]),
        lr=float(exp_cfg["lr_s1"]),
        beta_start=float(model_cfg["beta_start"]),
        beta_max=float(model_cfg["beta_max"]),
        beta_warmup=int(model_cfg["beta_warmup"]),
        lambda_reg=float(model_cfg["lambda_reg"]),
        lambda_aux=float(model_cfg["lambda_aux"]),
        grad_clip=float(exp_cfg["grad_clip"]),
    )
    hist_s2 = train_stage2(
        model=model,
        train_ldr=loaders["train"],
        val_ldr=loaders["val"],
        device=device,
        n_epochs=int(exp_cfg["epochs_s2"]),
        patience=int(exp_cfg["patience"]),
        beta_max=float(model_cfg["beta_max"]),
        lr_s2_head=float(exp_cfg["lr_s2_head"]),
        lr_s2_enc=float(exp_cfg["lr_s2_enc"]),
        rho=float(exp_cfg["rho"]),
        grad_clip=float(exp_cfg["grad_clip"]),
    )

    reports = build_final_reports(
        model=model,
        test_loader=loaders["test"],
        device=device,
        beta_max=float(model_cfg["beta_max"]),
        horizon=runtime["horizon"],
        y_mean=y_mean,
        y_std=y_std,
    )

    output_dir = config["paths"]["output_dir"]
    exp_name = exp_cfg["experiment_name"]
    figures_dir = output_dir / "figures"
    reports_dir = output_dir / "reports"
    checkpoints_dir = output_dir / "checkpoints"

    save_training_curves(
        hist_s1,
        hist_s2,
        runtime["input_length"],
        figures_dir / f"{exp_name}_training_curves.png",
    )
    save_scaled_prediction_plot(
        reports["pred_test"],
        reports["p_pers"],
        figures_dir / f"{exp_name}_c3_scaled.png",
    )
    save_kwh_prediction_plot(
        reports["y_true_kwh"],
        reports["y_pred_kwh"],
        reports["p_pers_kwh"],
        figures_dir / f"{exp_name}_c3_kwh.png",
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    reports["metrics_kwh"].to_csv(reports_dir / f"{exp_name}_metrics_kwh.csv", index=False)
    reports["metrics_scaled"].to_csv(reports_dir / f"{exp_name}_metrics_scaled.csv", index=False)
    with (reports_dir / f"{exp_name}_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "active_units": reports["active_units"],
                "y_mean": y_mean,
                "y_std": y_std,
            },
            handle,
            indent=2,
        )

    checkpoint_config = {
        "T": runtime["input_length"],
        "H": runtime["horizon"],
        "LATENT_DIM": int(model_cfg["latent_dim"]),
        "HIDDEN_DIM": int(model_cfg["hidden_dim"]),
        "ENCODER_TYPE": model_cfg["encoder_type"],
        "DECODER_TYPE": model_cfg["decoder_type"],
        "USE_RESIDUAL_FORECAST": bool(model_cfg["residual_forecast"]),
        "USE_SPECIFIC_IN_FORECAST": bool(model_cfg["use_specific_in_forecast"]),
        "SPECIFIC_SCALE": float(model_cfg["specific_scale"]),
        "BETA_MAX": float(model_cfg["beta_max"]),
        "LAMBDA_REG": float(model_cfg["lambda_reg"]),
        "LAMBDA_AUX": float(model_cfg["lambda_aux"]),
        "RHO": float(exp_cfg["rho"]),
    }
    checkpoint_path = checkpoints_dir / f"{exp_name}_best.pt"
    save_checkpoint(
        model=model,
        path=checkpoint_path,
        config=checkpoint_config,
        hist_s1=hist_s1,
        hist_s2=hist_s2,
        metrics_kwh=reports["metrics_kwh"],
        metrics_scaled=reports["metrics_scaled"],
    )

    print("Final metrics - C3 unseen/original scale:")
    print(reports["metrics_kwh"])
    print("\nFinal metrics - C3 RevIN-normalized scale:")
    print(reports["metrics_scaled"])
    print("\nActive units on C3 after training:")
    print(f"  z_t: {reports['active_units']['z_t']}/{int(model_cfg['latent_dim'])}")
    print(f"  z_s: {reports['active_units']['z_s']}/{int(model_cfg['latent_dim'])}")
    print("\nOK Model checkpoint saved to:")
    print(checkpoint_path)


if __name__ == "__main__":
    main()
