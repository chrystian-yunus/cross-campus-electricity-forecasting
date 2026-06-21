from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import torch


def save_checkpoint(
    model: torch.nn.Module,
    path: str | Path,
    config: dict[str, Any],
    hist_s1,
    hist_s2,
    metrics_kwh,
    metrics_scaled,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": config,
        "hist_s1": hist_s1,
        "hist_s2": hist_s2,
        "metrics_kwh": metrics_kwh,
        "metrics_scaled": metrics_scaled,
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    torch.save(checkpoint, path)


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    # These checkpoints are created by this repository and intentionally store
    # more than raw tensor weights, including config/history/report objects.
    return torch.load(Path(path), map_location="cpu", weights_only=False)
