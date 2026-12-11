# Task B — Confidence Calibration, Uncertainty & Unknown-Sign Rejection Report

**Status:** **COMPLETE WITH LIMITATIONS** (calibrator & OOD gates verified on Amrita `validation` and synthetic structural OOD benchmarks; real-world non-vocabulary OOD clips remain unavailable because Task 19 pilot collection was blocked).
**Module:** [confidence_ood.py](../../signbridge_ml/uncertainty/confidence_ood.py)
**Artifact:** [task_b_calibrator.npz](../../models/task_b_calibrator.npz)
**Evaluation Script:** [evaluate_task_b_confidence_ood.py](../../scripts/evaluate_task_b_confidence_ood.py)
**Tests:** [test_task_b_confidence_ood.py](../../tests/test_consolidated_ml.py) (`3 passed` in `0.05s`)

---

## 1. Architecture & Uncertainty Contract

`ConfidenceOODDetector` wraps the frozen Task 17 `MaskAwareTCN` without modifying its weights or 106-channel schema:
1. **Observation Sufficiency Gates:** Rejects `no_sign` (`usable_bins == 0`) and `insufficient_observation` (`usable_bins < 4` or `hand_coverage_pct < 4.0%`).
2. **Temperature Scaling:** Fits scalar $T = 0.855$ on `validation` logits (with `test` partition `N=138` completely untouched).
3. **Latent Mahalanobis Distance Gate:** Computes diagonal Mahalanobis distance to the 49 class centroids in the 64-dim latent space (`feat = [h_mean, h_max]`) fitted on `train` only (`95%` quantile threshold $= 1.4431$).
4. **Calibrated Confidence & Margin Gate:** Abstains as `ambiguous` when calibrated confidence $< 0.50$ or top-1 vs top-2 margin $< 0.08$, returning `predicted_label = None` and preserving top-k candidates.

---

## 2. Calibration Metrics (Amrita SLR `validation`, `N=157`)

| Metric | Uncalibrated ($T=1.0$) | Temperature-Scaled ($T=0.855$) |
|---|---:|---:|
| Accuracy | `0.7389` | `0.7389` |
| ECE (10 bins) | `0.0953` | `0.0943` |
| Brier Score | `0.3948` | `0.3791` |
| NLL | `1.1834` | `1.1676` |

### Coverage vs Selective Risk (`task_b_coverage_risk.csv`)

| Confidence Threshold | Coverage | Accepted | Selective Accuracy | Selective Risk |
|---:|---:|---:|---:|---:|
| `0.00` | `1.0000` | `157` | `0.7389` | `0.2611` |
| `0.35` | `0.9490` | `149` | `0.7450` | `0.2550` |
| `0.50` | `0.7580` | `119` | `0.8571` | `0.1429` |
| `0.65` | `0.5924` | `93` | `0.8925` | `0.1075` |
| `0.80` | `0.4013` | `63` | `0.9048` | `0.0952` |

---

## 3. OOD & Unknown-Sign Rejection Benchmarks

| Benchmark (`N=157` ID vs `157` OOD) | Distance AUROC | Neg-Conf AUROC | Neg-Conf AUPRC | ID FRR | OOD Abstention | OOD FAR |
|---|---:|---:|---:|---:|---:|---:|
| `gaussian_noise_ood` | `0.2598` | `0.9456` | `0.9452` | `0.2866` | `0.9363` | `0.0637` |
| `temporal_shuffled_ood` | `0.5235` | `0.6853` | `0.7007` | `0.2866` | `0.5223` | `0.4777` |
| `hand_dropped_ood` | `0.8505` | `0.8206` | `0.8431` | `0.2866` | `1.0000` | `0.0000` |

**Key Negative Finding:** Latent Mahalanobis distance alone performs poorly on Gaussian noise (`AUROC = 0.2598`) because ReLU + average pooling shrinks zero-mean noise activations toward the origin, whereas calibrated negative confidence achieves `AUROC = 0.9456`. Combining observation-coverage gates, Mahalanobis distance, and calibrated confidence/margin thresholds achieves `93.63%` abstention on noise and `100.0%` abstention on hand-dropped inputs.
