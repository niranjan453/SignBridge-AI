#!/usr/bin/env python3
"""Evaluate Task B: Confidence calibration, OOD detection, and selective risk."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from app.recognition.confidence_ood import (
    ConfidenceOODDetector,
    binary_auroc_auprc,
    compute_brier,
    compute_ece,
    compute_nll,
    softmax_with_temperature,
)
from app.recognition.experimental.task17_tcn import MaskAwareTCN

TEMPORAL_NPZ = Path("/home/akpod/datasets/signbridge/task11_recovery/task10_features/amrita_temporal_features.npz")
FACE_NPZ = Path("/home/akpod/datasets/signbridge/task11_recovery/face_features/amrita_face_features.npz")
CHECKPOINT = Path("reports/task17_sequence_aware_recognition/task17_tcn_checkpoint.npz")
OUT_DIR = Path("reports/final_ml_completion")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = MaskAwareTCN.load(CHECKPOINT)
    t_npz = np.load(TEMPORAL_NPZ, allow_pickle=False)
    f_npz = np.load(FACE_NPZ, allow_pickle=False)

    values = np.concatenate((t_npz["sequence_values"], f_npz["values"]), axis=2)
    mask = np.concatenate((t_npz["sequence_mask"], f_npz["masks"]), axis=2)
    splits = t_npz["splits"]
    labels = t_npz["labels"]

    # Strictly use train + validation only; test partition remains untouched.
    tr_idx = splits == "train"
    va_idx = splits == "validation"

    x_tr, m_tr, y_tr = values[tr_idx], mask[tr_idx], labels[tr_idx]
    x_va, m_va, y_va = values[va_idx], mask[va_idx], labels[va_idx]

    class_to_idx = {str(c): i for i, c in enumerate(model.classes_)}
    y_va_idx = np.array([class_to_idx[str(lbl)] for lbl in y_va], dtype=np.int64)

    x_va_seq = model._preprocess(x_va, m_va)
    va_logits, _ = model._forward(x_va_seq, np.asarray(m_va, dtype=np.bool_))

    detector = ConfidenceOODDetector.fit(
        model, x_tr, m_tr, y_tr, va_logits, y_va_idx,
        ood_quantile=0.95, confidence_threshold=0.50, margin_threshold=0.08,
    )
    detector.save(OUT_DIR / "task_b_calibrator.npz")

    # Calibration metrics (before vs after temperature scaling)
    probs_uncal = softmax_with_temperature(va_logits, 1.0)
    _, probs_cal, va_dists = detector.score_batch(x_va, m_va)

    cal_metrics = {
        "validation_samples": int(len(y_va)),
        "temperature": detector.temperature,
        "uncalibrated": {
            "accuracy": round(float((probs_uncal.argmax(1) == y_va_idx).mean()), 4),
            "ece_10bin": round(compute_ece(probs_uncal, y_va_idx), 4),
            "brier": round(compute_brier(probs_uncal, y_va_idx), 4),
            "nll": round(compute_nll(probs_uncal, y_va_idx), 4),
        },
        "calibrated": {
            "accuracy": round(float((probs_cal.argmax(1) == y_va_idx).mean()), 4),
            "ece_10bin": round(compute_ece(probs_cal, y_va_idx), 4),
            "brier": round(compute_brier(probs_cal, y_va_idx), 4),
            "nll": round(compute_nll(probs_cal, y_va_idx), 4),
        },
    }

    # Selective prediction (coverage vs risk on validation)
    coverage_rows = []
    for conf_t in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8):
        accepted = probs_cal.max(axis=1) >= conf_t
        cov = float(accepted.mean())
        acc = float((probs_cal[accepted].argmax(1) == y_va_idx[accepted]).mean()) if accepted.any() else 1.0
        coverage_rows.append({
            "confidence_threshold": conf_t,
            "coverage": round(cov, 4),
            "accepted_count": int(accepted.sum()),
            "selective_accuracy": round(acc, 4),
            "selective_risk": round(1.0 - acc, 4),
        })

    # OOD benchmarks (synthetic structural OOD vs validation ID)
    rng = np.random.default_rng(20261211)
    n_va = len(x_va)
    # 1. Gaussian noise matched to train stats
    noise_v = rng.normal(model.means_[None, None, :], model.scales_[None, None, :], size=x_va.shape).astype(np.float32)
    noise_m = m_va.copy()
    # 2. Temporally & channel-permuted kinematics
    perm_v = x_va.copy()
    perm_m = m_va.copy()
    for i in range(n_va):
        t_perm = rng.permutation(24)
        perm_v[i] = perm_v[i, t_perm, :]
        perm_m[i] = perm_m[i, t_perm, :]
    # 3. Hand-dropped (pose + face only)
    nohand_v = x_va.copy()
    nohand_m = m_va.copy()
    nohand_v[:, :, :88] = np.nan
    nohand_m[:, :, :88] = False

    ood_results = {}
    for name, ov, om in (
        ("gaussian_noise_ood", noise_v, noise_m),
        ("temporal_shuffled_ood", perm_v, perm_m),
        ("hand_dropped_ood", nohand_v, nohand_m),
    ):
        _, o_probs, o_dists = detector.score_batch(ov, om)
        y_ood = np.concatenate((np.zeros(n_va, dtype=np.int64), np.ones(n_va, dtype=np.int64)))
        dist_scores = np.concatenate((va_dists, o_dists))
        neg_conf_scores = np.concatenate((1.0 - probs_cal.max(1), 1.0 - o_probs.max(1)))
        d_auroc, d_auprc = binary_auroc_auprc(y_ood, dist_scores)
        c_auroc, c_auprc = binary_auroc_auprc(y_ood, neg_conf_scores)

        # Evaluate full predict_one abstention on both ID and OOD
        id_abst = sum(detector.predict_one(x_va[i], m_va[i]).abstained for i in range(n_va)) / n_va
        ood_abst = sum(detector.predict_one(ov[i], om[i]).abstained for i in range(n_va)) / n_va
        ood_results[name] = {
            "distance_auroc": round(d_auroc, 4),
            "distance_auprc": round(d_auprc, 4),
            "neg_conf_auroc": round(c_auroc, 4),
            "neg_conf_auprc": round(c_auprc, 4),
            "id_false_rejection_rate": round(id_abst, 4),
            "ood_abstention_rate": round(ood_abst, 4),
            "ood_false_acceptance_rate": round(1.0 - ood_abst, 4),
        }

    with (OUT_DIR / "task_b_coverage_risk.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(coverage_rows[0].keys()))
        writer.writeheader()
        writer.writerows(coverage_rows)

    summary = {
        "calibration": cal_metrics,
        "ood_distance_threshold": detector.ood_distance_threshold,
        "ood_benchmarks": ood_results,
    }
    (OUT_DIR / "task_b_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
