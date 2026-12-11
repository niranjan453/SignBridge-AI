# Task A — Continuous ISL Sign Recognition Report

**Status:** **COMPLETE WITH LIMITATIONS** (activity-gated sliding-window sequence recognizer implemented and tested on concatenated Amrita validation sequences; expert-annotated continuous ISL temporal boundaries remain unavailable due to Task 19 pilot blockage).
**Module:** [continuous_recognizer.py](../../signbridge_ml/recognition/continuous_recognizer.py)
**Evaluation Script:** [evaluate_task_a_continuous.py](../../scripts/evaluate_task_a_continuous.py)
**Metrics:** [task_a_metrics.json](../../evaluation/task_a_metrics.json)
**Tests:** [test_task_a_continuous.py](../../tests/test_consolidated_ml.py) (`2 passed` in `0.05s`)

---

## 1. Architecture Justification

- **Compute & Model Constraints:** The main environment runs pure NumPy without PyTorch; the frozen Task 17 `MaskAwareTCN` expects `(24, 106)` feature+mask windows.
- **Pipeline (`ContinuousSignRecognizer`):**
  1. **Activity Gating:** Identifies active signing intervals using hand-presence channels (`0..87`) with 1–2 frame dropout smoothing and rest-gap splitting (`min_rest_gap_frames=4`, `min_active_frames=6`).
  2. **Variable-Length Windowing:** Slides `24`-frame windows (stride `8`) over active intervals and deterministically resamples shorter intervals to `24` bins.
  3. **Task B Uncertainty Integration:** Each window is scored by `ConfidenceOODDetector`; `no_sign` and `insufficient_observation` windows are suppressed, while `unknown_ood` and `ambiguous` windows are emitted explicitly as `unknown`/`ambiguous` segments rather than forced into a known class.
  4. **CTC-Style Collapse:** Merges adjacent/overlapping identical recognized glosses and outputs ordered `ContinuousSignSegment` items with `start_frame`, `end_frame`, `start_ms`, `end_ms`, `calibrated_confidence`, and `to_linguistic_sequence()` bridge to Task C.

---

## 2. Reproducible Sequence Evaluation (Concatenated Amrita Validation, `N=30`)

*Note: Evaluated on 30 synthetic 3-sign sequences constructed from Amrita `validation` clips (`N=157`, `test` untouched) separated by 8-frame rest gaps.*

| Metric | Value |
|---|---:|
| Gloss Error Rate (GER) | `0.3444` |
| Exact Sequence Match Rate | `0.2000` |
| Boundary Recall (`IoU >= 0.5`) | `0.6111` |

---

## 3. Limitations

- `is_boundary_linguistically_validated` is explicitly `False`: no expert-annotated continuous ISL temporal boundaries exist in the repository.
- Coarticulation/sign-transition dynamics between real continuous signs are not captured by concatenated isolated clips.
