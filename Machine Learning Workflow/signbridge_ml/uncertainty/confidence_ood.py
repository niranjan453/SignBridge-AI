"""Task B: Confidence calibration, OOD detection, and unknown-sign abstention.

Operates on the frozen Task 17 MaskAwareTCN without modifying its weights.
Uses temperature scaling on logits and diagonal Mahalanobis distance in the
64-dimensional latent space (`feat = [h_mean, h_max]`) fitted on train only.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from signbridge_ml.recognition.task17_tcn import EPSILON, MaskAwareTCN

RecognitionStatus = Literal[
    "recognized",
    "ambiguous",
    "unknown_ood",
    "insufficient_observation",
    "no_sign",
]


class CalibratedCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    calibrated_probability: float = Field(ge=0.0, le=1.0)


class UncertainRecognitionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: RecognitionStatus
    abstained: bool
    predicted_label: str | None = None
    calibrated_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    is_calibrated: bool = True
    margin: float | None = Field(default=None, ge=0.0, le=1.0)
    normalized_entropy: float | None = Field(default=None, ge=0.0, le=1.0)
    ood_distance: float | None = Field(default=None, ge=0.0)
    usable_bins: int = Field(ge=0, le=24)
    hand_coverage_pct: float = Field(ge=0.0, le=100.0)
    pose_coverage_pct: float = Field(ge=0.0, le=100.0)
    face_coverage_pct: float = Field(ge=0.0, le=100.0)
    candidates: list[CalibratedCandidate] = Field(default_factory=list)
    reason: str


def softmax_with_temperature(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = max(float(temperature), 1e-3)
    scaled = logits / t
    shift = scaled - scaled.max(axis=1, keepdims=True)
    exp_l = np.exp(shift)
    return exp_l / exp_l.sum(axis=1, keepdims=True)


def compute_ece(probs: np.ndarray, y_idx: np.ndarray, n_bins: int = 10) -> float:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == y_idx).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_idx)
    if n == 0:
        return 0.0
    for low, high in zip(bins[:-1], bins[1:]):
        if high == 1.0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences >= low) & (confidences < high)
        count = int(in_bin.sum())
        if count > 0:
            acc = float(correct[in_bin].mean())
            conf = float(confidences[in_bin].mean())
            ece += (count / n) * abs(acc - conf)
    return float(ece)


def compute_brier(probs: np.ndarray, y_idx: np.ndarray) -> float:
    n, k = probs.shape
    if n == 0:
        return 0.0
    one_hot = np.zeros((n, k), dtype=np.float64)
    one_hot[np.arange(n), y_idx] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_nll(probs: np.ndarray, y_idx: np.ndarray) -> float:
    if len(y_idx) == 0:
        return 0.0
    return float(-np.log(np.maximum(probs[np.arange(len(y_idx)), y_idx], 1e-12)).mean())


def fit_temperature(logits: np.ndarray, y_idx: np.ndarray) -> float:
    """Grid + golden-section search for optimal temperature T > 0 minimizing NLL."""
    grid = np.linspace(0.3, 5.0, 95)
    best_t = 1.0
    best_nll = float("inf")
    for t in grid:
        nll = compute_nll(softmax_with_temperature(logits, float(t)), y_idx)
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    # Local refinement
    fine = np.linspace(max(0.1, best_t - 0.15), best_t + 0.15, 61)
    for t in fine:
        nll = compute_nll(softmax_with_temperature(logits, float(t)), y_idx)
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 4)


def binary_auroc_auprc(y_true_ood: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Compute AUROC and AUPRC where y_true_ood=1 is OOD and higher score = more OOD."""
    y = np.asarray(y_true_ood, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5, 0.5
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    tpr = tp / n_pos
    fpr = fp / n_neg
    tpr_ext = np.concatenate(([0.0], tpr))
    fpr_ext = np.concatenate(([0.0], fpr))
    auroc = float(np.trapezoid(tpr_ext, fpr_ext))

    precisions = tp / np.maximum(tp + fp, 1)
    recalls = tpr
    auprc = float(np.sum((recalls - np.concatenate(([0.0], recalls[:-1]))) * precisions))
    return auroc, auprc


@dataclass
class ConfidenceOODDetector:
    """Calibrated confidence + latent-space Mahalanobis OOD detector for MaskAwareTCN."""

    model: MaskAwareTCN
    temperature: float
    class_centroids: np.ndarray  # (K, 2H)
    latent_var: np.ndarray  # (2H,)
    ood_distance_threshold: float
    confidence_threshold: float = 0.50
    margin_threshold: float = 0.08
    min_usable_bins: int = 4
    min_hand_coverage_pct: float = 4.0

    @classmethod
    def fit(
        cls,
        model: MaskAwareTCN,
        train_values: np.ndarray,
        train_mask: np.ndarray,
        train_labels: np.ndarray,
        val_logits: np.ndarray,
        val_y_idx: np.ndarray,
        *,
        ood_quantile: float = 0.95,
        confidence_threshold: float = 0.50,
        margin_threshold: float = 0.08,
    ) -> "ConfidenceOODDetector":
        x_tr = model._preprocess(train_values, train_mask)
        _, cache_tr = model._forward(x_tr, np.asarray(train_mask, dtype=np.bool_))
        feat_tr = cache_tr["feat"]  # (N_tr, 2H)
        y_str = np.asarray(train_labels, dtype=str)
        classes = model.classes_
        k_num = len(classes)
        centroids = np.zeros((k_num, feat_tr.shape[1]), dtype=np.float64)
        residuals = []
        for idx, lbl in enumerate(classes):
            rows = feat_tr[y_str == str(lbl)]
            if len(rows):
                centroids[idx] = rows.mean(axis=0)
                residuals.append(rows - centroids[idx])
        all_res = np.concatenate(residuals, axis=0) if residuals else feat_tr
        latent_var = np.maximum(all_res.var(axis=0), 1e-4)

        temperature = fit_temperature(val_logits, val_y_idx)

        # Set OOD distance threshold from train distance quantile (no test leakage)
        tr_dists = cls._mahalanobis_min_distance(feat_tr, centroids, latent_var)
        ood_thresh = float(np.quantile(tr_dists, ood_quantile))

        return cls(
            model=model,
            temperature=temperature,
            class_centroids=centroids,
            latent_var=latent_var,
            ood_distance_threshold=round(ood_thresh, 4),
            confidence_threshold=confidence_threshold,
            margin_threshold=margin_threshold,
        )

    @staticmethod
    def _mahalanobis_min_distance(
        feat: np.ndarray, centroids: np.ndarray, latent_var: np.ndarray
    ) -> np.ndarray:
        # feat: (N, D), centroids: (K, D) -> (N,)
        diff = feat[:, None, :] - centroids[None, :, :]
        dist_sq = np.sum((diff ** 2) / latent_var[None, None, :], axis=2)
        return np.sqrt(np.min(dist_sq, axis=1) / max(feat.shape[1], 1))

    def score_batch(
        self, values: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (logits, calibrated_probs, ood_distances) for a batch."""
        m = np.asarray(mask, dtype=np.bool_)
        x_seq = self.model._preprocess(values, m)
        logits, cache = self.model._forward(x_seq, m)
        probs = softmax_with_temperature(logits, self.temperature)
        dists = self._mahalanobis_min_distance(cache["feat"], self.class_centroids, self.latent_var)
        return logits, probs, dists

    def predict_one(
        self, values: np.ndarray, mask: np.ndarray, *, top_k: int = 3
    ) -> UncertainRecognitionResult:
        arr_v = np.asarray(values, dtype=np.float64)
        arr_m = np.asarray(mask, dtype=np.bool_)
        if arr_v.ndim == 2:
            arr_v = arr_v[None, :, :]
            arr_m = arr_m[None, :, :]

        usable_bins = int(arr_m[0].any(axis=1).sum())
        hand_cov = round(float(arr_m[0, :, :88].mean() * 100.0), 2)
        pose_cov = round(float(arr_m[0, :, 88:100].mean() * 100.0), 2)
        face_cov = round(float(arr_m[0, :, 100:106].mean() * 100.0), 2)

        if usable_bins == 0 or (hand_cov == 0.0 and pose_cov == 0.0 and face_cov == 0.0):
            return UncertainRecognitionResult(
                status="no_sign",
                abstained=True,
                predicted_label=None,
                calibrated_confidence=None,
                usable_bins=usable_bins,
                hand_coverage_pct=hand_cov,
                pose_coverage_pct=pose_cov,
                face_coverage_pct=face_cov,
                reason="No usable hand, pose, or face landmarks detected.",
            )

        if usable_bins < self.min_usable_bins or hand_cov < self.min_hand_coverage_pct:
            return UncertainRecognitionResult(
                status="insufficient_observation",
                abstained=True,
                predicted_label=None,
                calibrated_confidence=None,
                usable_bins=usable_bins,
                hand_coverage_pct=hand_cov,
                pose_coverage_pct=pose_cov,
                face_coverage_pct=face_cov,
                reason=(
                    f"Insufficient signing evidence (usable_bins={usable_bins}/{self.min_usable_bins}, "
                    f"hand_coverage={hand_cov:.1f}% < {self.min_hand_coverage_pct:.1f}%)."
                ),
            )

        _, probs_batch, dists_batch = self.score_batch(arr_v, arr_m)
        probs = probs_batch[0]
        ood_dist = float(dists_batch[0])

        order = np.argsort(-probs)[: max(1, min(top_k, len(probs)))]
        candidates = [
            CalibratedCandidate(
                label=str(self.model.classes_[int(i)]),
                calibrated_probability=round(float(probs[int(i)]), 4),
            )
            for i in order
        ]
        top_prob = float(probs[int(order[0])])
        second_prob = float(probs[int(order[1])]) if len(order) > 1 else 0.0
        margin = round(top_prob - second_prob, 4)
        entropy = float(-np.sum(probs * np.log(np.maximum(probs, EPSILON))))
        norm_entropy = round(entropy / max(np.log(len(probs)), EPSILON), 4)

        if ood_dist > self.ood_distance_threshold:
            return UncertainRecognitionResult(
                status="unknown_ood",
                abstained=True,
                predicted_label=None,
                calibrated_confidence=round(top_prob, 4),
                margin=margin,
                normalized_entropy=norm_entropy,
                ood_distance=round(ood_dist, 4),
                usable_bins=usable_bins,
                hand_coverage_pct=hand_cov,
                pose_coverage_pct=pose_cov,
                face_coverage_pct=face_cov,
                candidates=candidates,
                reason=(
                    f"Feature-space distance ({ood_dist:.3f}) exceeds OOD threshold "
                    f"({self.ood_distance_threshold:.3f}); abstaining as unknown sign."
                ),
            )

        if top_prob < self.confidence_threshold or margin < self.margin_threshold:
            return UncertainRecognitionResult(
                status="ambiguous",
                abstained=True,
                predicted_label=None,
                calibrated_confidence=round(top_prob, 4),
                margin=margin,
                normalized_entropy=norm_entropy,
                ood_distance=round(ood_dist, 4),
                usable_bins=usable_bins,
                hand_coverage_pct=hand_cov,
                pose_coverage_pct=pose_cov,
                face_coverage_pct=face_cov,
                candidates=candidates,
                reason=(
                    f"Ambiguous prediction (calibrated_conf={top_prob:.3f}, margin={margin:.3f}); "
                    "candidate options preserved without asserting a single sign."
                ),
            )

        return UncertainRecognitionResult(
            status="recognized",
            abstained=False,
            predicted_label=candidates[0].label,
            calibrated_confidence=round(top_prob, 4),
            margin=margin,
            normalized_entropy=norm_entropy,
            ood_distance=round(ood_dist, 4),
            usable_bins=usable_bins,
            hand_coverage_pct=hand_cov,
            pose_coverage_pct=pose_cov,
            face_coverage_pct=face_cov,
            candidates=candidates,
            reason="Calibrated in-distribution sign prediction.",
        )

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            temperature=np.array([self.temperature]),
            class_centroids=self.class_centroids,
            latent_var=self.latent_var,
            ood_distance_threshold=np.array([self.ood_distance_threshold]),
            confidence_threshold=np.array([self.confidence_threshold]),
            margin_threshold=np.array([self.margin_threshold]),
            min_usable_bins=np.array([self.min_usable_bins]),
            min_hand_coverage_pct=np.array([self.min_hand_coverage_pct]),
        )

    @classmethod
    def load(cls, path: str | Path, model: MaskAwareTCN) -> "ConfidenceOODDetector":
        with np.load(path, allow_pickle=False) as d:
            return cls(
                model=model,
                temperature=float(d["temperature"][0]),
                class_centroids=d["class_centroids"].copy(),
                latent_var=d["latent_var"].copy(),
                ood_distance_threshold=float(d["ood_distance_threshold"][0]),
                confidence_threshold=float(d["confidence_threshold"][0]),
                margin_threshold=float(d["margin_threshold"][0]),
                min_usable_bins=int(d["min_usable_bins"][0]),
                min_hand_coverage_pct=float(d["min_hand_coverage_pct"][0]),
            )
