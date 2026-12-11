"""Portable configuration and path resolution for SignBridge ML."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ML_WORKFLOW_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = ML_WORKFLOW_ROOT / "models"
DEFAULT_EVALUATION_DIR = ML_WORKFLOW_ROOT / "evaluation"


@dataclass(frozen=True)
class MLPaths:
    workflow_root: Path = ML_WORKFLOW_ROOT
    models_dir: Path = Path(os.environ.get("SIGNBRIDGE_MODELS_DIR", str(DEFAULT_MODELS_DIR)))
    data_dir: Path | None = (
        Path(os.environ["SIGNBRIDGE_DATA_DIR"]) if os.environ.get("SIGNBRIDGE_DATA_DIR") else None
    )
    mediapipe_python: Path | None = (
        Path(os.environ["SIGNBRIDGE_MEDIAPIPE_PYTHON"]) if os.environ.get("SIGNBRIDGE_MEDIAPIPE_PYTHON") else None
    )

    @property
    def task17_checkpoint(self) -> Path:
        return self.models_dir / "task17_tcn_checkpoint.npz"

    @property
    def task_b_calibrator(self) -> Path:
        return self.models_dir / "task_b_calibrator.npz"

    @property
    def task_d_prototypes(self) -> Path:
        return self.models_dir / "task_d_sign_prototypes.npz"

    def resolve_dataset_file(self, relative_path: str) -> Path | None:
        if self.data_dir is not None:
            candidate = self.data_dir / relative_path
            if candidate.is_file():
                return candidate
        # Standard local prepared datasets root if present on host
        fallback = Path("/home/akpod/datasets/signbridge/prepared") / relative_path
        return fallback if fallback.is_file() else None
