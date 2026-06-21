from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from .sampler import BalancedCampusBatchSampler


@dataclass
class DatasetBundle:
    split: str
    arrays: dict[str, Any]
    metadata: Any


class BuildingDataset(Dataset):
    """DG C1+C2->C3 dataset. Returns 8 items including domain_id and campus_id."""

    def __init__(self, data: dict[str, Any]):
        self.x_elec = torch.tensor(data["X_elec"], dtype=torch.float32)
        self.x_weat = torch.tensor(data["X_weat"], dtype=torch.float32)
        self.x_time_hist = torch.tensor(data["X_time_hist"], dtype=torch.float32)
        self.x_cal_fut = torch.tensor(data["X_cal_fut"], dtype=torch.float32)
        self.x_time_fut = torch.tensor(data["X_time_fut"], dtype=torch.float32)
        self.y = torch.tensor(data["Y"], dtype=torch.float32)
        self.domain_id = torch.tensor(data["domain_id"], dtype=torch.long)
        self.campus_id = torch.tensor(
            data["metadata"]["campus_id"].values,
            dtype=torch.long,
        )

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return (
            self.x_elec[idx],
            self.x_weat[idx],
            self.x_time_hist[idx],
            self.x_cal_fut[idx],
            self.x_time_fut[idx],
            self.y[idx],
            self.domain_id[idx],
            self.campus_id[idx],
        )


def build_datasets(split_data: dict[str, dict[str, Any]]) -> dict[str, BuildingDataset]:
    return {split: BuildingDataset(data) for split, data in split_data.items()}


def build_dataloaders(
    datasets: dict[str, BuildingDataset],
    batch_size: int,
    seed: int,
    num_workers: int = 2,
    pin_memory: bool = True,
    drop_last: bool = False,
) -> dict[str, DataLoader]:
    train_ds = datasets["train"]
    val_ds = datasets["val"]
    test_ds = datasets["test"]

    train_batch_sampler = BalancedCampusBatchSampler(
        train_ds,
        batch_size=batch_size,
        seed=seed,
        drop_last=drop_last,
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_batch_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    val_campus = val_ds.campus_id.numpy()
    val_c1_idx = np.where(val_campus == 1)[0].tolist()
    val_c2_idx = np.where(val_campus == 2)[0].tolist()

    val_c1_loader = DataLoader(
        Subset(val_ds, val_c1_idx),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_c2_loader = DataLoader(
        Subset(val_ds, val_c2_idx),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "val_c1": val_c1_loader,
        "val_c2": val_c2_loader,
    }


def print_loader_summary(
    datasets: dict[str, BuildingDataset],
    loaders: dict[str, DataLoader],
    batch_size: int,
    input_length: int,
) -> None:
    del batch_size
    print(f"\nPatched DataLoader (DG C1+C2->C3, input_length={input_length}h):")
    print(f"  train : {len(datasets['train']):>7,} samples → {len(loaders['train']):,} balanced batches")
    print(f"  val   : {len(datasets['val']):>7,} samples → {len(loaders['val']):,} batches")
    print(
        "          "
        f"C1 val={len(loaders['val_c1'].dataset):,}, C2 val={len(loaders['val_c2'].dataset):,}"
    )
    print(
        f"  test  : {len(datasets['test']):>7,} samples → "
        f"{len(loaders['test']):,} batches (C3 unseen)"
    )


def sanity_check_dataloaders(loaders: dict[str, DataLoader], batch_size: int) -> None:
    batch = next(iter(loaders["train"]))
    x_e, x_w, x_th, x_cf, x_tf, y_b, d_b, c_b = batch
    print("\nSanity check - one balanced training batch:")
    print(f"  x_elec      : {x_e.shape}")
    print(f"  x_weat      : {x_w.shape}")
    print(f"  x_time_hist : {x_th.shape}")
    print(f"  x_cal_fut   : {x_cf.shape}")
    print(f"  x_time_fut  : {x_tf.shape}")
    print(f"  y           : {y_b.shape}")
    print(f"  domain_id   : {d_b.shape}  unique={sorted(d_b.unique().tolist())}")
    print(f"  campus_id   : {c_b.shape}  unique={sorted(c_b.unique().tolist())}")

    n_c1 = (c_b == 1).sum().item()
    n_c2 = (c_b == 2).sum().item()
    print(f"  Balance check: {n_c1} C1 + {n_c2} C2 = {n_c1 + n_c2}")
    assert n_c1 == batch_size // 2 and n_c2 == batch_size // 2
    assert (d_b >= 0).all(), "domain_id -1 must not appear in training!"

    _, _, _, _, _, _, d_v, c_v = next(iter(loaders["val"]))
    assert set(c_v.unique().tolist()).issubset({1, 2}), "Validation must contain only C1 and C2!"
    assert (d_v >= 0).all(), "Validation domain_id must be >= 0!"

    _, _, _, _, _, _, d_t, c_t = next(iter(loaders["test"]))
    assert (c_t == 3).all(), "Test split must be entirely C3!"
    assert (d_t == -1).all(), "Test domain_id must be -1!"
