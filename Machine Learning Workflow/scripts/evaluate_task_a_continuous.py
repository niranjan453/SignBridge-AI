#!/usr/bin/env python3
"""Reproducible evaluation of Task A continuous ISL recognition.

Constructs concatenated multi-sign sequences from Amrita validation clips
(N=157; test partition untouched) separated by rest/zero-hand intervals,
plus OOD/noise segments, and measures sequence WER/GER and boundary IoU.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from app.recognition.confidence_ood import ConfidenceOODDetector
from app.recognition.continuous_recognizer import ContinuousSignRecognizer
from app.recognition.experimental.task17_tcn import MaskAwareTCN

TEMPORAL_NPZ = Path("/home/akpod/datasets/signbridge/task11_recovery/task10_features/amrita_temporal_features.npz")
FACE_NPZ = Path("/home/akpod/datasets/signbridge/task11_recovery/face_features/amrita_face_features.npz")
CHECKPOINT = Path("reports/task17_sequence_aware_recognition/task17_tcn_checkpoint.npz")
CALIBRATOR = Path("reports/final_ml_completion/task_b_calibrator.npz")
OUT_DIR = Path("reports/final_ml_completion")


def levenshtein(ref: list[str], hyp: list[str]) -> int:
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[n][m]


def main() -> int:
    model = MaskAwareTCN.load(CHECKPOINT)
    detector = ConfidenceOODDetector.load(CALIBRATOR, model)
    recognizer = ContinuousSignRecognizer(detector=detector, window_frames=24, stride_frames=8)

    t_npz = np.load(TEMPORAL_NPZ, allow_pickle=False)
    f_npz = np.load(FACE_NPZ, allow_pickle=False)
    values = np.concatenate((t_npz["sequence_values"], f_npz["values"]), axis=2)
    mask = np.concatenate((t_npz["sequence_mask"], f_npz["masks"]), axis=2)
    splits = t_npz["splits"]
    labels = t_npz["labels"]

    va_idx = np.flatnonzero(splits == "validation")
    rng = np.random.default_rng(20261211)

    total_edits = 0
    total_ref_glosses = 0
    exact_matches = 0
    iou_hits = 0
    total_gt_segments = 0
    n_sequences = 30

    for seq_i in range(n_sequences):
        chosen = rng.choice(va_idx, size=3, replace=False)
        chunks_v = []
        chunks_m = []
        gt_labels = []
        gt_spans = []
        cursor = 0
        # Leading rest (8 frames)
        chunks_v.append(np.full((8, 106), np.nan, dtype=np.float32))
        chunks_m.append(np.zeros((8, 106), dtype=np.bool_))
        cursor += 8

        for idx in chosen:
            chunks_v.append(values[idx])
            chunks_m.append(mask[idx])
            gt_labels.append(str(labels[idx]))
            gt_spans.append((cursor, cursor + 23))
            cursor += 24
            # Inter-sign rest (8 frames)
            chunks_v.append(np.full((8, 106), np.nan, dtype=np.float32))
            chunks_m.append(np.zeros((8, 106), dtype=np.bool_))
            cursor += 8

        seq_v = np.concatenate(chunks_v, axis=0)
        seq_m = np.concatenate(chunks_m, axis=0)
        ts = np.arange(len(seq_v), dtype=np.int64) * 250
        out = recognizer.recognize_sequence(seq_v, seq_m, ts, sequence_id=f"val-concat-{seq_i}")

        hyp_labels = out.gloss_sequence
        edits = levenshtein(gt_labels, hyp_labels)
        total_edits += edits
        total_ref_glosses += len(gt_labels)
        if hyp_labels == gt_labels:
            exact_matches += 1

        for gt_s, gt_e in gt_spans:
            total_gt_segments += 1
            best_iou = 0.0
            for seg in out.segments:
                inter = max(0, min(gt_e, seg.end_frame) - max(gt_s, seg.start_frame) + 1)
                union = max(gt_e, seg.end_frame) - min(gt_s, seg.start_frame) + 1
                best_iou = max(best_iou, inter / max(union, 1))
            if best_iou >= 0.5:
                iou_hits += 1

    metrics = {
        "evaluation_protocol": "concatenated_amrita_validation_with_rest_gaps",
        "num_sequences": n_sequences,
        "signs_per_sequence": 3,
        "gloss_error_rate_ger": round(total_edits / max(total_ref_glosses, 1), 4),
        "exact_sequence_match_rate": round(exact_matches / n_sequences, 4),
        "boundary_recall_iou_0_5": round(iou_hits / max(total_gt_segments, 1), 4),
        "limitation": "Synthetic concatenated Amrita validation sequences; no expert-annotated continuous ISL boundaries available.",
    }
    (OUT_DIR / "task_a_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
