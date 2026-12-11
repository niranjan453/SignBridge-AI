"""Validated 24-bin hand and upper-body features for bounded video classification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np


BIN_COUNT = 24
MAX_INTERPOLATION_GAP_MS = 200
EPSILON = 1e-6

HAND_CHANNELS = tuple(
    [f"{side}.hand_local.{point}.{axis}" for side in ("left", "right")
     for point in range(21) for axis in ("x", "y")]
    + [f"{side}.wrist_body.{axis}" for side in ("left", "right") for axis in ("x", "y")]
)
BODY_CHANNELS = tuple(
    f"pose.body_relative.{joint}.{axis}"
    for joint in ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist")
    for axis in ("x", "y")
)
CHANNEL_NAMES = HAND_CHANNELS + BODY_CHANNELS
FEATURE_DIM = len(CHANNEL_NAMES)


def select_frame_indices(frame_count: int, bins: int = BIN_COUNT) -> np.ndarray:
    """Select deterministic, evenly spaced source frames; ties choose the earlier frame."""
    if frame_count < bins or bins < 2:
        raise ValueError("frame_count must be at least bins, and bins must be >= 2")
    positions = np.linspace(0.0, frame_count - 1, bins, dtype=np.float64)
    indices = np.ceil(positions - 0.5).astype(np.int64)
    if len(np.unique(indices)) != bins or indices[0] != 0 or indices[-1] != frame_count - 1:
        raise ValueError("uniform sampling did not produce unique endpoint-inclusive indices")
    return indices


def _valid_xy(value: tuple[float | None, float | None] | None) -> np.ndarray | None:
    if value is None:
        return None
    xy = np.asarray(value, dtype=np.float64)
    if xy.shape != (2,) or not np.isfinite(xy).all() or np.any(xy < 0.0) or np.any(xy > 1.0):
        return None
    return xy


def frame_features(
    hands: Mapping[str, np.ndarray | None],
    pose_xy: Mapping[str, tuple[float | None, float | None] | None],
) -> tuple[np.ndarray, np.ndarray]:
    """Build 100 stable channels and masks from normalized hand/pose coordinates.

    Hand arrays are 21x2 image-normalized XY landmarks. Each hand is represented
    relative to its wrist and palm width, plus its wrist relative to shoulder
    center/width. Pose points use image-normalized XY and require valid shoulders
    and visibility to be screened by the caller.
    """
    values = np.full(FEATURE_DIM, np.nan, dtype=np.float32)
    mask = np.zeros(FEATURE_DIM, dtype=np.bool_)
    offset = 0

    left_shoulder = _valid_xy(pose_xy.get("left_shoulder"))
    right_shoulder = _valid_xy(pose_xy.get("right_shoulder"))
    shoulder_center = shoulder_width = None
    if left_shoulder is not None and right_shoulder is not None:
        shoulder_center = (left_shoulder + right_shoulder) / 2.0
        shoulder_width = float(np.linalg.norm(left_shoulder - right_shoulder))
        if shoulder_width <= EPSILON:
            shoulder_center = shoulder_width = None

    for side in ("left", "right"):
        raw = hands.get(side)
        points = None if raw is None else np.asarray(raw, dtype=np.float64)
        if points is not None and points.shape != (21, 2):
            raise ValueError(f"{side} hand must have exactly 21 XY points")
        valid_points = (
            np.isfinite(points).all(axis=1)
            & (points >= 0.0).all(axis=1)
            & (points <= 1.0).all(axis=1)
        ) if points is not None else np.zeros(21, dtype=np.bool_)
        palm_scale = None
        if points is not None and valid_points[0] and valid_points[5] and valid_points[17]:
            palm_scale = float(np.linalg.norm(points[5] - points[17]))
            if palm_scale <= EPSILON:
                palm_scale = None
        if points is not None and palm_scale is not None and valid_points[0]:
            local = (points - points[0]) / palm_scale
            local_valid = valid_points & np.isfinite(local).all(axis=1)
            for i in range(21):
                if local_valid[i]:
                    values[offset + i * 2:offset + i * 2 + 2] = local[i].astype(np.float32)
                    mask[offset + i * 2:offset + i * 2 + 2] = True
        offset += 42
        if (points is not None and valid_points[0] and shoulder_center is not None
                and shoulder_width is not None):
            wrist_relative = (points[0] - shoulder_center) / shoulder_width
            values[offset:offset + 2] = wrist_relative.astype(np.float32)
            mask[offset:offset + 2] = True
        offset += 2

    body_start = offset
    if shoulder_center is not None and shoulder_width is not None:
        for joint in ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist"):
            xy = _valid_xy(pose_xy.get(joint))
            if xy is not None:
                relative = (xy - shoulder_center) / shoulder_width
                values[offset:offset + 2] = relative.astype(np.float32)
                mask[offset:offset + 2] = True
            offset += 2
    else:
        offset += 12
    if offset != FEATURE_DIM or body_start != len(HAND_CHANNELS):
        raise AssertionError("feature channel layout drifted")
    return values, mask


@dataclass
class MaskedNearestCentroid:
    """Train-only median imputation/scaling followed by Euclidean centroids."""

    classes_: np.ndarray | None = None
    medians_: np.ndarray | None = None
    means_: np.ndarray | None = None
    scales_: np.ndarray | None = None
    centroids_: np.ndarray | None = None

    def _transform(self, values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.classes_ is None or self.medians_ is None or self.means_ is None or self.scales_ is None:
            raise ValueError("classifier has not been fitted")
        x = np.asarray(values, dtype=np.float64)
        m = np.asarray(mask, dtype=np.bool_)
        if x.ndim != 2 or m.shape != x.shape or x.shape[1] != len(self.medians_):
            raise ValueError("values/mask dimensions do not match fitted feature width")
        if np.any(m & ~np.isfinite(x)):
            raise ValueError("valid features must be finite")
        usable = m.any(axis=1)
        filled = np.where(m, x, self.medians_[None, :])
        scaled = (filled - self.means_[None, :]) / self.scales_[None, :]
        return np.concatenate((scaled, m.astype(np.float64)), axis=1), usable

    def fit(self, values: np.ndarray, mask: np.ndarray, labels: np.ndarray) -> "MaskedNearestCentroid":
        x = np.asarray(values, dtype=np.float64)
        m = np.asarray(mask, dtype=np.bool_)
        y = np.asarray(labels, dtype=str)
        if (x.ndim != 2 or x.shape[0] == 0 or m.shape != x.shape
                or y.ndim != 1 or len(y) != len(x) or x.shape[1] == 0):
            raise ValueError("non-empty 2D values/mask and matching labels are required")
        if np.any(m & ~np.isfinite(x)) or not y.any():
            raise ValueError("valid features and labels must be finite and non-empty")
        usable = m.any(axis=1)
        if not usable.all():
            x, m, y = x[usable], m[usable], y[usable]
        if len(np.unique(y)) < 2:
            raise ValueError("training requires at least two represented classes")
        medians = np.zeros(x.shape[1], dtype=np.float64)
        for j in range(x.shape[1]):
            observed = x[m[:, j], j]
            if len(observed):
                medians[j] = np.median(observed)
        filled = np.where(m, x, medians[None, :])
        means = filled.mean(axis=0)
        scales = filled.std(axis=0)
        scales[~np.isfinite(scales) | (scales < EPSILON)] = 1.0
        transformed = np.concatenate(((filled - means) / scales, m.astype(np.float64)), axis=1)
        classes = np.unique(y)
        centroids = np.stack([transformed[y == label].mean(axis=0) for label in classes])
        self.classes_, self.medians_, self.means_, self.scales_, self.centroids_ = classes, medians, means, scales, centroids
        return self

    def predict(self, values: np.ndarray, mask: np.ndarray) -> list[str | None]:
        transformed, usable = self._transform(values, mask)
        if self.centroids_ is None or self.classes_ is None:
            raise ValueError("classifier has not been fitted")
        predictions: list[str | None] = [None] * len(transformed)
        if usable.any():
            x = transformed[usable]
            distances = ((x[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(axis=2)
            predicted = self.classes_[distances.argmin(axis=1)].tolist()
            for i, value in zip(np.flatnonzero(usable), predicted, strict=True):
                predictions[int(i)] = value
        return predictions

    def save(self, path: str | Path) -> None:
        if any(v is None for v in (self.classes_, self.medians_, self.means_, self.scales_, self.centroids_)):
            raise ValueError("cannot save an unfitted classifier")
        np.savez_compressed(path, classes=self.classes_, medians=self.medians_, means=self.means_,
                            scales=self.scales_, centroids=self.centroids_)

    @classmethod
    def load(cls, path: str | Path) -> "MaskedNearestCentroid":
        with np.load(path, allow_pickle=False) as saved:
            if set(saved.files) != {"classes", "medians", "means", "scales", "centroids"}:
                raise ValueError("invalid temporal classifier artifact fields")
            model = cls(*(np.asarray(saved[key]) for key in ("classes", "medians", "means", "scales", "centroids")))
        if (model.classes_.ndim != 1 or len(np.unique(model.classes_)) != len(model.classes_)
                or model.medians_.ndim != 1 or model.means_.shape != model.medians_.shape
                or model.scales_.shape != model.medians_.shape or model.centroids_.shape != (len(model.classes_), 2*len(model.medians_))
                or not all(np.isfinite(v).all() for v in (model.medians_, model.means_, model.scales_, model.centroids_))):
            raise ValueError("invalid temporal classifier artifact contents")
        return model


def validate_partition_hashes(rows: list[dict[str, str]]) -> None:
    """Reject an exact-content hash or split group assigned to multiple partitions."""
    by_hash: dict[str, set[str]] = {}
    by_group: dict[str, set[str]] = {}
    for row in rows:
        by_hash.setdefault(row["sha256"], set()).add(row["split"])
        by_group.setdefault(row["split_group_id"], set()).add(row["split"])
    if any(len(splits) > 1 for splits in (*by_hash.values(), *by_group.values())):
        raise ValueError("duplicate content group crosses dataset partitions")
