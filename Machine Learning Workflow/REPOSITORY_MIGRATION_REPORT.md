# Repository Migration Report — Machine Learning Workflow Consolidation

**Date:** 2026-12-11
**Branch / HEAD:** `main` (`eb8ae94f40721f70f7780f79cdd276ff67867e06`)

---

## 1. Migration Strategy & Safety

To make the ML contribution independently stageable under `Machine Learning Workflow/` **without** breaking the existing FastAPI backend (`app/main.py`) or modifying/deleting protected Tasks 1–19 historical artifacts (`reports/`, `app/`, `tests/`), all ML source modules, checkpoints, dataset schemas, evaluation records, and reports were consolidated into `Machine Learning Workflow/` with self-contained `signbridge_ml.*` package imports and portable `MLPaths` configuration.

---

## 2. Source-to-Destination Migration Map

| Original Location | Consolidated Location (`Machine Learning Workflow/`) |
|---|---|
| `app/recognition/experimental/task17_tcn.py` | `signbridge_ml/recognition/task17_tcn.py` |
| `app/recognition/temporal_baseline.py`, `static_baseline.py`, `task11_fusion.py` | `signbridge_ml/recognition/` |
| `app/recognition/continuous_recognizer.py` | `signbridge_ml/recognition/continuous_recognizer.py` |
| `app/recognition/confidence_ood.py` | `signbridge_ml/uncertainty/confidence_ood.py` |
| `app/recognition/temporal_segmentation.py` | `signbridge_ml/segmentation/temporal_segmentation.py` |
| `app/recognition/linguistic_processing.py`, `isl_translator.py` | `signbridge_ml/translation/` |
| `app/recognition/text_to_isl.py`, `speech_to_isl.py` | `signbridge_ml/generation/` |
| `app/recognition/ml_service.py` | `signbridge_ml/api/runtime.py` |
| `app/landmarks.py`, `faces.py`, `pose.py`, `vision.py`, `synchronization.py` | `signbridge_ml/perception/` |
| `app/features/*.py` | `signbridge_ml/preprocessing/features/` |
| `app/dataset_validation.py`, `app/recognition/label_audit.py`, `signbridge_dataset_schema.json` | `signbridge_ml/datasets/` |
| `task17_tcn_checkpoint.npz`, `task_b_calibrator.npz`, `task_d_sign_prototypes.npz` | `models/` (+ `MANIFEST.json`) |
| `reports/final_ml_completion/*.json,*.csv`, `reports/task17_*/*.csv` | `evaluation/` |
| `reports/final_ml_completion/*.md`, Task 17/18/19 reports | `docs/` |

---

## 3. Files Intentionally Left Outside `Machine Learning Workflow/`

- `app/main.py`, `app/auth.py`, `app/translations.py`, `app/realtime.py`, `app/adapters.py`, `app/pipeline.py`, `app/config.py`, `app/db.py`, `app/models.py`, `app/schemas.py`, `app/media.py`, `app/body_limits.py`, `app/errors.py`, `app/limits.py` — Backend application & FastAPI routes (retained at root so backend & existing ASGI/WebSocket tests remain intact).
- Historical `reports/`, `scripts/`, `tools/`, `tests/`, `.git.zip` — Preserved intact per repository protection rules.

---

## 4. Protected Artifact & Test Verification

- `.git.zip` SHA-256: `fd2e559d83dafc572ccdd710234371c15a7b870fff6fcedb0658fadb31c5047a` (unchanged)
- `task17_tcn_checkpoint.npz` SHA-256: `b49a10050ce0fbd17580293787835b9ef10dae1c0d7834424e60fac3f104003b` (unchanged)
- Consolidated ML suite (`Machine Learning Workflow/tests`): `5 passed`
- Full root suite (`tests/`): `187 passed, 3 skipped`
- MediaPipe isolated suite: `73 passed, 3 skipped`
