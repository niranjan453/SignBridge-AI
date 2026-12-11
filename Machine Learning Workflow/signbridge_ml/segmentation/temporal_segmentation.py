"""Unsupervised temporal forecasting and candidate-boundary utilities.

The outputs describe feature change/forecast novelty only; they are not gloss
or linguistic sign boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TemporalSequence:
    video_uid: str
    split: str
    frame_indices: np.ndarray
    timestamps_ms: np.ndarray
    values: np.ndarray
    valid: np.ndarray

    def validate(self) -> None:
        indices = np.asarray(self.frame_indices)
        timestamps = np.asarray(self.timestamps_ms)
        values = np.asarray(self.values)
        valid = np.asarray(self.valid, dtype=np.bool_)
        if not self.video_uid or self.split not in {"train", "validation", "test"}:
            raise ValueError("sequence requires a video UID and known split")
        if (indices.ndim != 1 or timestamps.shape != indices.shape or values.ndim != 2
                or valid.shape != values.shape or len(indices) != len(values)):
            raise ValueError("sequence frame, timestamp, value, and mask dimensions disagree")
        if len(indices) < 2 or not np.isfinite(timestamps).all():
            raise ValueError("sequence must contain at least two frames with finite timestamps")
        if np.any(np.diff(indices) <= 0) or np.any(np.diff(timestamps) <= 0):
            raise ValueError("frame indices and timestamps must be strictly increasing")
        if np.any(valid & ~np.isfinite(values)):
            raise ValueError("valid sequence feature values must be finite")


@dataclass(frozen=True)
class TemporalPredictor:
    feature_names: tuple[str, ...]
    means: np.ndarray
    scales: np.ndarray
    weights: np.ndarray
    alpha: float

    def transformed(self, values: np.ndarray, valid: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        valid = np.asarray(valid, dtype=np.bool_)
        if values.ndim != 2 or values.shape != valid.shape or values.shape[1] != len(self.means):
            raise ValueError("temporal values/mask do not match the fitted feature schema")
        if np.any(valid & ~np.isfinite(values)):
            raise ValueError("valid temporal features must be finite")
        normalized = np.where(valid, (values - self.means) / self.scales, 0.0)
        return np.concatenate((normalized, valid.astype(np.float64)), axis=1)

    def predict_next(self, values: np.ndarray, valid: np.ndarray) -> np.ndarray:
        current = self.transformed(values, valid)
        design = np.column_stack((current, np.ones(len(current))))
        return design @ self.weights


def select_temporal_features(
    sequences: list[TemporalSequence],
    feature_names: np.ndarray | tuple[str, ...],
    *,
    max_features: int = 16,
    minimum_coverage: float = 0.5,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Select high-coverage, varying Task 7 temporal channels using train only."""
    if not sequences or any(sequence.split != "train" for sequence in sequences):
        raise ValueError("feature selection accepts training sequences only")
    names = np.asarray(feature_names, dtype=str)
    width = sequences[0].values.shape[1]
    if names.shape != (width,) or max_features < 1 or not 0 < minimum_coverage <= 1:
        raise ValueError("feature names and selection limits do not match the sequence schema")
    candidates = np.flatnonzero(np.char.startswith(names, "temporal."))
    if not len(candidates):
        raise ValueError("feature schema has no timestamp-aware temporal channels")
    values = np.concatenate([sequence.values for sequence in sequences], axis=0)
    valid = np.concatenate([sequence.valid for sequence in sequences], axis=0)
    coverage = valid[:, candidates].mean(axis=0)
    variance = np.asarray([
        np.var(values[valid[:, column], column], dtype=np.float64)
        if valid[:, column].any() else 0.0
        for column in candidates
    ])
    eligible = np.flatnonzero((coverage >= minimum_coverage) & np.isfinite(variance) & (variance > 1e-12))
    if len(eligible) < 2:
        raise ValueError("too few sufficiently observed, nonconstant temporal channels in training")
    order = sorted(
        eligible.tolist(),
        key=lambda i: (-float(coverage[i]), -float(variance[i]), str(names[candidates[i]])),
    )[:max_features]
    selected = candidates[np.asarray(order, dtype=np.int64)]
    return selected, tuple(names[selected].tolist())


def fit_temporal_predictor(
    sequences: list[TemporalSequence],
    selected_indices: np.ndarray,
    selected_names: tuple[str, ...],
    *,
    alpha: float = 1.0,
    maximum_gap_ms: int = 200,
) -> tuple[TemporalPredictor, np.ndarray]:
    """Fit a masked one-step ridge predictor on train transitions only."""
    if not sequences or any(sequence.split != "train" for sequence in sequences):
        raise ValueError("predictor fitting accepts training sequences only")
    if alpha <= 0 or maximum_gap_ms <= 0:
        raise ValueError("ridge alpha and maximum temporal gap must be positive")
    selected = np.asarray(selected_indices, dtype=np.int64)
    if selected.ndim != 1 or len(selected) != len(selected_names) or len(selected) < 2:
        raise ValueError("selected feature indices and names must be aligned")
    raw = np.concatenate([sequence.values[:, selected] for sequence in sequences], axis=0).astype(np.float64)
    mask = np.concatenate([sequence.valid[:, selected] for sequence in sequences], axis=0)
    means = np.zeros(len(selected), dtype=np.float64)
    scales = np.ones(len(selected), dtype=np.float64)
    for column in range(len(selected)):
        observed = raw[mask[:, column], column]
        if len(observed) < 2:
            raise ValueError("selected training feature has insufficient observations")
        means[column] = observed.mean()
        scale = observed.std()
        scales[column] = scale if np.isfinite(scale) and scale > 1e-8 else 1.0

    # Build adjacent-frame training pairs within each video; never bridge gaps.
    predictors = []
    targets = []
    target_masks = []
    offset = 0
    for sequence in sequences:
        count = len(sequence.frame_indices)
        local_values = raw[offset:offset + count]
        local_mask = mask[offset:offset + count]
        offset += count
        if count < 2:
            continue
        delta = np.diff(sequence.timestamps_ms)
        pair_indices = np.flatnonzero((delta > 0) & (delta <= maximum_gap_ms))
        if not len(pair_indices):
            continue
        normalized = np.where(local_mask, (local_values - means) / scales, 0.0)
        predictors.append(np.concatenate((normalized[pair_indices], local_mask[pair_indices].astype(float)), axis=1))
        targets.append(normalized[pair_indices + 1])
        target_masks.append(local_mask[pair_indices + 1])
    if not predictors:
        raise ValueError("training videos contain no valid adjacent-frame transitions")
    x = np.concatenate(predictors, axis=0)
    y = np.concatenate(targets, axis=0)
    y_mask = np.concatenate(target_masks, axis=0)
    design = np.column_stack((x, np.ones(len(x))))
    penalty = np.eye(design.shape[1], dtype=np.float64) * alpha
    penalty[-1, -1] = 0.0
    weights = np.zeros((design.shape[1], y.shape[1]), dtype=np.float64)
    for column in range(y.shape[1]):
        observed = y_mask[:, column]
        if observed.sum() < design.shape[1]:
            raise ValueError(f"insufficient train transitions for {selected_names[column]}")
        lhs = design[observed].T @ design[observed] + penalty
        rhs = design[observed].T @ y[observed, column]
        weights[:, column] = np.linalg.solve(lhs, rhs)
    return TemporalPredictor(selected_names, means, scales, weights, alpha), y_mask


def sequence_scores(
    sequence: TemporalSequence,
    predictor: TemporalPredictor,
    selected_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return forecast-residual and direct-change scores aligned to frames."""
    indices = np.asarray(selected_indices, dtype=np.int64)
    values = sequence.values[:, indices].astype(np.float64)
    valid = sequence.valid[:, indices]
    normalized = np.where(valid, (values - predictor.means) / predictor.scales, 0.0)
    predictions = predictor.predict_next(values[:-1], valid[:-1])
    residual_valid = valid[1:]
    residual_counts = residual_valid.sum(axis=1)
    residual = np.full(len(values), np.nan, dtype=np.float64)
    use = residual_counts > 0
    residual[1:][use] = np.sqrt(
        (np.where(residual_valid, predictions - normalized[1:], 0.0) ** 2).sum(axis=1)[use]
        / residual_counts[use]
    )

    paired = valid[1:] & valid[:-1]
    paired_counts = paired.sum(axis=1)
    change = np.full(len(values), np.nan, dtype=np.float64)
    use = paired_counts > 0
    delta = np.where(paired, normalized[1:] - normalized[:-1], 0.0)
    change[1:][use] = np.sqrt((delta ** 2).sum(axis=1)[use] / paired_counts[use])
    return residual, change


def fit_threshold(scores: np.ndarray, quantile: float = 0.95) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    finite = scores[np.isfinite(scores)]
    if not len(finite) or not 0.5 <= quantile < 1:
        raise ValueError("threshold requires finite training scores and quantile in [0.5, 1)")
    return float(np.quantile(finite, quantile))


def detect_boundaries(
    scores: np.ndarray,
    threshold: float,
    minimum_gap_frames: int = 3,
) -> list[int]:
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not np.isfinite(threshold) or minimum_gap_frames < 1:
        raise ValueError("invalid boundary scores, threshold, or minimum gap")
    peaks = []
    for index in range(1, len(scores)):
        score = scores[index]
        if not np.isfinite(score) or score < threshold:
            continue
        before = scores[index - 1]
        after = scores[index + 1] if index + 1 < len(scores) else -np.inf
        if (not np.isfinite(before) or score >= before) and (not np.isfinite(after) or score >= after):
            peaks.append(index)
    accepted: list[int] = []
    for index in sorted(peaks, key=lambda i: (-scores[i], i)):
        if all(abs(index - prior) >= minimum_gap_frames for prior in accepted):
            accepted.append(index)
    return sorted(accepted)


def segment_intervals(sequence: TemporalSequence, boundaries: list[int]) -> list[dict[str, int]]:
    if any(index <= 0 or index >= len(sequence.frame_indices) for index in boundaries):
        raise ValueError("boundaries must identify a noninitial frame in the sequence")
    if boundaries != sorted(set(boundaries)):
        raise ValueError("boundaries must be sorted and unique")
    starts = [0, *boundaries]
    stops = [*boundaries, len(sequence.frame_indices)]
    return [
        {
            "start_frame_index": int(sequence.frame_indices[start]),
            "end_frame_index_inclusive": int(sequence.frame_indices[stop - 1]),
            "start_timestamp_ms": int(sequence.timestamps_ms[start]),
            "end_timestamp_ms": int(sequence.timestamps_ms[stop - 1]),
            "frame_count": int(stop - start),
            "duration_ms": int(sequence.timestamps_ms[stop - 1] - sequence.timestamps_ms[start]),
        }
        for start, stop in zip(starts, stops, strict=True)
    ]


def one_to_one_boundary_matches(left: list[int], right: list[int], tolerance_frames: int = 2) -> int:
    """Count unique cross-method matches; one boundary cannot match twice."""
    if tolerance_frames < 0:
        raise ValueError("boundary match tolerance must be nonnegative")
    available = set(right)
    matches = 0
    for index in sorted(left):
        candidates = [candidate for candidate in available if abs(index - candidate) <= tolerance_frames]
        if candidates:
            selected = min(candidates, key=lambda candidate: (abs(index - candidate), candidate))
            available.remove(selected)
            matches += 1
    return matches
