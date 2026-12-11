# Task 17 — Sequence-Aware Recognition Architecture, Temporal Modeling & Missing-Modality Robustness

**Overall Verdict: PASS WITH LIMITATIONS** — **Option B: Promising but limited** (not production-approved).
A lightweight pure-NumPy `MaskAwareTCN` (`23,569` parameters, `180.9 KB` checkpoint, `0.304 ms/clip` CPU inference) improved Amrita SLR validation accuracy from `0.3822` (frozen Task 11 `MaskedNearestCentroid`) to `0.7389` (`+35.67` pp) and validation macro F1 from `0.3625` to `0.7190` (`+0.3565`), while reducing zero-recall classes from `15` to `3`. However, `train` accuracy is `0.9615` (indicating overfitting on `675` clips), and Amrita SLR lacks signer IDs, so signer-independent generalization remains **unverified**.

## 1. Architecture Selection & Implementation

- **Compute stack:** `/home/akpod/.venvs/signbridge-ai` (`numpy 2.5.5`; `torch`, `sklearn`, `scipy` absent).
- **Selected architecture ([task17_tcn.py](../../signbridge_ml/recognition/task17_tcn.py)):** `MaskAwareTCN` — 1D temporal convolution (`kernel_size=3`, `hidden_dim=32`, `ReLU`) over `(N, 24, 212)` (train-standardized `106` channels + `106` binary observation masks), followed by mask-weighted temporal average pooling + max pooling and an L2-regularized linear head (`49` classes).
- **Isolation:** Experimental module only; not wired into `app/main.py`, `app/realtime.py`, or Task 11/12 frozen paths.

## 2. Baseline Comparison & Ablations (Amrita SLR `train=675`, `validation=157`, `49` classes; `test=138` excluded)

| Model / Ablation | Channels | Params | Val Accuracy | Val Macro F1 | Zero-Recall Classes |
|---|---:|---:|---:|---:|---:|
| Frozen Task 11 `MaskedNearestCentroid` | 106 | — | 0.3822 | 0.3625 | 15 |
| `MaskAwareTCN` (`hand_only`) | 88 | 20,113 | 0.7134 | 0.6864 | 4 |
| `MaskAwareTCN` (`hand_plus_pose`) | 100 | 22,417 | **0.7580** | **0.7335** | 4 |
| `MaskAwareTCN` (`hand_plus_face`) | 94 | 21,265 | 0.6688 | 0.6417 | 7 |
| `MaskAwareTCN` (`full_multimodal_106`) | 106 | 23,569 | 0.7389 | 0.7190 | **3** |

## 3. Independent Verification, Regressions & Safety

- **Independent CSV verification:** `validation_predictions.csv` (`157` rows) independently verified `acc = 0.7389`.
- **Regressions:** `tests/test_task17_sequence_aware.py tests/test_task11_streaming.py tests/test_asgi_lifecycle.py` → **17 passed**, `exit_code=0`, `9.574 s` (`/tmp/task17-runs/tests/20261211T131653_2a65d8aefe.{json,log}`).
- **Safety:** Branch `main`, HEAD `eb8ae94f40721f70f7780f79cdd276ff67867e06`, `.git.zip` SHA-256 `fd2e559d83dafc572ccdd710234371c15a7b870fff6fcedb0658fadb31c5047a` unchanged; frozen Task 11 model and datasets untouched.

## 4. Recommended Next Milestone

Collect signer-ID-tracked, expert-verified ISL clips to evaluate signer-independent generalization before any production integration.
