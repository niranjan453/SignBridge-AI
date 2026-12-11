"""Small deterministic HOG/nearest-centroid baseline for static sign clips."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class NearestCentroidClassifier:
    """Nearest Euclidean class centroid, with stable sorted class ordering."""

    classes_: np.ndarray | None = None
    centroids_: np.ndarray | None = None

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "NearestCentroidClassifier":
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels, dtype=str)
        if x.ndim != 2 or x.shape[0] == 0 or y.ndim != 1 or len(y) != len(x):
            raise ValueError("features must be non-empty 2D and labels must match rows")
        if not np.isfinite(x).all() or not y.any():
            raise ValueError("features and labels must be valid and finite")
        classes = np.unique(y)
        self.classes_ = classes
        self.centroids_ = np.stack([x[y == label].mean(axis=0) for label in classes])
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self.classes_ is None or self.centroids_ is None:
            raise ValueError("classifier has not been fitted")
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.centroids_.shape[1]:
            raise ValueError("features must be 2D and match the fitted feature width")
        if not np.isfinite(x).all():
            raise ValueError("features must be finite")
        distances = ((x[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(axis=2)
        return self.classes_[distances.argmin(axis=1)]

    def save(self, path: str | Path) -> None:
        if self.classes_ is None or self.centroids_ is None:
            raise ValueError("cannot save an unfitted classifier")
        np.savez_compressed(path, classes=self.classes_, centroids=self.centroids_)

    @classmethod
    def load(cls, path: str | Path) -> "NearestCentroidClassifier":
        with np.load(path, allow_pickle=False) as artifact:
            if set(artifact.files) != {"classes", "centroids"}:
                raise ValueError("invalid centroid artifact fields")
            classes = artifact["classes"].astype(str)
            centroids = np.asarray(artifact["centroids"], dtype=np.float64)
        if (classes.ndim != 1 or len(classes) == 0 or len(np.unique(classes)) != len(classes)
                or centroids.ndim != 2 or centroids.shape[0] != len(classes)
                or centroids.shape[1] == 0 or not np.isfinite(centroids).all()):
            raise ValueError("invalid centroid artifact contents")
        return cls(classes_=classes, centroids_=centroids)
