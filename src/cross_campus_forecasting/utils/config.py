from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .paths import project_root


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_experiment_config(path: str | Path) -> dict[str, Any]:
    root = project_root()
    path = Path(path)
    if not path.is_absolute():
        path = root / path

    experiment = load_yaml(path)
    data_config = load_yaml(root / experiment["data_config"])
    model_config = load_yaml(root / experiment["model_config"])

    resolved = {
        "experiment": experiment,
        "data": data_config,
        "model": model_config,
        "paths": {
            "root": root,
            "output_dir": root / experiment.get("output_dir", "outputs"),
        },
    }
    return resolved
