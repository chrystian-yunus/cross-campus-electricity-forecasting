from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_ARRAY_KEYS = [
    "X_electricity",
    "X_weather",
    "X_calendar_history",
    "X_calendar_future",
    "X_time_history",
    "X_time_future",
    "Y",
]

REQUIRED_METADATA_COLUMNS = ["campus_id", "meter_id", "split"]

DEFAULT_Y_MEAN = 54.7258708185754
DEFAULT_Y_STD = 55.01332940156007


def required_split_files(base_dir: Path, npz_prefix: str, split: str) -> dict[str, Path]:
    return {
        "npz": base_dir / f"{npz_prefix}_{split}.npz",
        "metadata": base_dir / f"{npz_prefix}_{split}_metadata.csv",
    }


def validate_split_files(base_dir: Path, npz_prefix: str, split: str) -> dict[str, Path]:
    files = required_split_files(base_dir, npz_prefix, split)
    missing = [path for path in files.values() if not path.exists()]
    if missing:
        formatted = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing split files for '{split}': {formatted}")
    return files


def load_split(
    split: str,
    base_dir: str | Path,
    npz_prefix: str,
    input_length: int,
    horizon: int,
    n_weather: int,
    n_cal: int,
    n_time: int,
    raw_expected_samples: dict[str, int],
) -> dict[str, Any]:
    """Load one split from NPZ + metadata and build flat feature tensors."""
    base_dir = Path(base_dir)
    files = validate_split_files(base_dir, npz_prefix, split)

    arr = np.load(files["npz"])
    meta = pd.read_csv(files["metadata"])

    missing = [k for k in REQUIRED_ARRAY_KEYS if k not in arr]
    if missing:
        raise KeyError(f"Missing array keys in {files['npz']}: {missing}")

    for col in REQUIRED_METADATA_COLUMNS:
        if col not in meta.columns:
            raise KeyError(f"Missing metadata column '{col}' in split '{split}'")

    x_e = arr["X_electricity"].astype(np.float32)
    x_w = arr["X_weather"].astype(np.float32)
    x_ch = arr["X_calendar_history"].astype(np.float32)
    x_cf = arr["X_calendar_future"].astype(np.float32)
    x_th = arr["X_time_history"].astype(np.float32)
    x_tf = arr["X_time_future"].astype(np.float32)
    y = arr["Y"].astype(np.float32)
    n_samples = len(y)

    if x_e.shape != (n_samples, input_length, 1):
        raise ValueError(f"X_electricity [{split}] invalid shape: {x_e.shape}")
    if x_w.shape != (n_samples, input_length, n_weather):
        raise ValueError(f"X_weather [{split}] invalid shape: {x_w.shape}")
    if x_ch.shape != (n_samples, input_length, n_cal):
        raise ValueError(f"X_calendar_history [{split}] invalid shape: {x_ch.shape}")
    if x_cf.shape != (n_samples, horizon, n_cal):
        raise ValueError(f"X_calendar_future [{split}] invalid shape: {x_cf.shape}")
    if x_th.shape != (n_samples, input_length, n_time):
        raise ValueError(f"X_time_history [{split}] invalid shape: {x_th.shape}")
    if x_tf.shape != (n_samples, horizon, n_time):
        raise ValueError(f"X_time_future [{split}] invalid shape: {x_tf.shape}")
    if y.shape != (n_samples, horizon):
        raise ValueError(f"Y [{split}] invalid shape: {y.shape}")
    if len(meta) != n_samples:
        raise ValueError(f"Metadata rows [{split}] = {len(meta)} != {n_samples}")

    expected_n = raw_expected_samples[split]
    if n_samples != expected_n:
        raise ValueError(
            f"Sample count raw [{split}] invalid: got {n_samples}, expected {expected_n}"
        )

    arrays_to_check = [
        ("X_electricity", x_e),
        ("X_weather", x_w),
        ("X_cal_hist", x_ch),
        ("X_cal_fut", x_cf),
        ("X_time_hist", x_th),
        ("X_time_fut", x_tf),
        ("Y", y),
    ]
    for name, array in arrays_to_check:
        if np.isnan(array).any():
            raise ValueError(f"NaN detected in {name} [{split}]")

    campus_ids = set(meta["campus_id"].unique())
    if split in ["train", "val"]:
        if 3 in campus_ids:
            raise ValueError(f"Campus 3 must not appear in {split}")
    elif split == "test":
        if campus_ids != {3}:
            raise ValueError(f"Test split must contain only Campus 3, got: {campus_ids}")

    x_elec = x_e.squeeze(-1)
    x_weat = np.concatenate([x_w, x_ch], axis=-1).reshape(n_samples, input_length * (n_weather + n_cal))
    x_time_hist = x_th.reshape(n_samples, input_length * n_time)
    x_cal_fut = x_cf.reshape(n_samples, horizon * n_cal)
    x_time_fut = x_tf.reshape(n_samples, horizon * n_time)

    campus_to_domain = {1: 0, 2: 1, 3: -1}
    domain_id = np.array(
        [campus_to_domain.get(cid, -1) for cid in meta["campus_id"].values],
        dtype=np.int64,
    )

    return dict(
        X_electricity=x_e,
        X_weather=x_w,
        X_calendar_history=x_ch,
        X_calendar_future=x_cf,
        X_time_history=x_th,
        X_time_future=x_tf,
        X_elec=x_elec,
        X_weat=x_weat,
        X_time_hist=x_time_hist,
        X_cal_fut=x_cal_fut,
        X_time_fut=x_time_fut,
        Y=y,
        domain_id=domain_id,
        metadata=meta.reset_index(drop=True),
    )


def print_split_summary(split: str, data: dict[str, Any]) -> None:
    meta = data["metadata"]
    domain_id = data["domain_id"]
    campus_counts = meta["campus_id"].value_counts().sort_index()

    print(f"\n{'-' * 62}")
    print(f"  [{split}]  {len(data['Y']):,} total samples")
    for cid, cnt in campus_counts.items():
        did = {1: 0, 2: 1, 3: -1}[cid]
        n_bldg = meta[meta["campus_id"] == cid]["meter_id"].nunique()
        pct = 100 * cnt / len(data["Y"])
        print(
            f"    Campus {cid} (domain_id={did:>2}): {cnt:>7,} samples  "
            f"{n_bldg:>2} buildings  {pct:.1f}%"
        )

    n_seen = int((domain_id >= 0).sum())
    n_unseen = int((domain_id == -1).sum())
    print(f"  domain_id: seen={n_seen:,}  unseen(-1)={n_unseen:,}")
    print(f"  X_elec     : {data['X_elec'].shape}")
    print(f"  X_weat     : {data['X_weat'].shape}")
    print(f"  X_time_hist: {data['X_time_hist'].shape}")
    print(f"  X_cal_fut  : {data['X_cal_fut'].shape}")
    print(f"  X_time_fut : {data['X_time_fut'].shape}")
    print(f"  Y          : {data['Y'].shape}")


def downsample_train_campus(
    data: dict[str, Any],
    campus_id: int = 1,
    target_n: int = 28_124,
    seed: int = 42,
) -> dict[str, Any]:
    """Optional legacy ablation. The default patched experiment does not use this."""
    meta = data["metadata"].reset_index(drop=True)
    campus_arr = meta["campus_id"].values
    target_idx = np.where(campus_arr == campus_id)[0]
    other_idx = np.where(campus_arr != campus_id)[0]

    if len(target_idx) < target_n:
        raise ValueError(f"Campus {campus_id} only has {len(target_idx):,} samples")

    rng = np.random.default_rng(seed)
    keep_target_idx = rng.choice(target_idx, size=target_n, replace=False)
    keep_idx = rng.permutation(np.concatenate([keep_target_idx, other_idx]))

    new_data: dict[str, Any] = {}
    for key, value in data.items():
        if key == "metadata":
            new_data[key] = meta.iloc[keep_idx].reset_index(drop=True)
        elif isinstance(value, np.ndarray) and len(value) == len(meta):
            new_data[key] = value[keep_idx]
        else:
            new_data[key] = value
    return new_data


def load_scaler_stats(base_dir: str | Path, scaler_file: str) -> tuple[float, float]:
    path = Path(base_dir) / scaler_file
    if not path.exists():
        return DEFAULT_Y_MEAN, DEFAULT_Y_STD
    with path.open("r", encoding="utf-8") as handle:
        scaler = json.load(handle)
    return float(scaler["y_mean"]), float(scaler["y_std"])


def load_scaler_config(base_dir: str | Path, scaler_file: str) -> dict[str, Any]:
    path = Path(base_dir) / scaler_file
    if not path.exists():
        raise FileNotFoundError(f"Missing scaler config: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
