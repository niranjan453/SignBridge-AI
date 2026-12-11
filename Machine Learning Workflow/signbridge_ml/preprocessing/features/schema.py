"""Shared feature bundle and schema version for Task 7 outputs."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


FEATURE_SCHEMA_VERSION = "signbridge.multimodal.features.v1"


@dataclass
class FeatureBundle:
    values: dict[str, float | None] = field(default_factory=dict)
    eligible: dict[str, bool] = field(default_factory=dict)
    signals: dict[str, float | tuple[float, ...] | None] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    quality: dict[str, int] = field(default_factory=dict)

    def add(self, name: str, value: float | int | None, *, eligible: bool = True) -> None:
        self.eligible[name] = bool(eligible)
        if value is None:
            self.values[name] = None
            return
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError):
            self.values[name] = None
            return
        self.values[name] = numeric if numeric == numeric and abs(numeric) != float("inf") else None

    def merge(self, other: "FeatureBundle") -> None:
        overlap = self.values.keys() & other.values.keys()
        if overlap:
            raise ValueError(f"duplicate feature names: {sorted(overlap)[:3]}")
        self.values.update(other.values)
        self.eligible.update(other.eligible)
        self.signals.update(other.signals)
        for key, value in other.metadata.items():
            if key in self.metadata:
                raise ValueError(f"duplicate feature metadata key {key!r}")
            self.metadata[key] = value
        for key, value in other.quality.items():
            self.quality[key] = self.quality.get(key, 0) + int(value)
