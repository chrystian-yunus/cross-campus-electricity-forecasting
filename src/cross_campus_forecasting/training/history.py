from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TrainingHistory:
    values: dict[str, list[float]] = field(default_factory=dict)

    def append(self, name: str, value: float) -> None:
        self.values.setdefault(name, []).append(value)
