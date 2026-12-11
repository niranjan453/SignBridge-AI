# SignBridge AI — Machine Learning Workflow

Self-contained machine learning package (`signbridge_ml`), frozen model checkpoints, evaluation records, and documentation for **SignBridge AI** (Indian Sign Language recognition, uncertainty/OOD rejection, ISL-to-English translation, Text-to-ISL generation, and Speech-to-ISL generation).

## Directory Overview

- `signbridge_ml/core/` — Portable configuration (`MLPaths`) and SHA-256 verification.
- `signbridge_ml/perception/` — Hand, face, pose landmark extraction & temporal synchronization.
- `signbridge_ml/preprocessing/features/` — 106-channel spatiotemporal feature extraction.
- `signbridge_ml/recognition/` — Task 17 `MaskAwareTCN`, Task 10/11 baselines, and Task A `ContinuousSignRecognizer`.
- `signbridge_ml/segmentation/` — Unsupervised temporal forecast-novelty segmentation.
- `signbridge_ml/uncertainty/` — Task B `ConfidenceOODDetector` (temperature scaling + Mahalanobis OOD + abstention).
- `signbridge_ml/translation/` — Task C `ISLToEnglishTranslator` + conservative ISLVT phrase lookup.
- `signbridge_ml/generation/` — Task D `EnglishToISLGenerator` + Task E `SpeechToISLPipeline`.
- `signbridge_ml/api/` — Authoritative `SignBridgeMLRuntime` facade for backend integration.
- `signbridge_ml/datasets/` — Dataset schema, validation, and label audit utilities.
- `models/` — Frozen checkpoints (`task17_tcn_checkpoint.npz`, `task_b_calibrator.npz`, `task_d_sign_prototypes.npz`) and `MANIFEST.json`.
- `evaluation/` — Benchmark metrics JSON/CSV records.
- `tests/` — Self-contained unit and integration tests for `signbridge_ml`.
- `docs/` — Historical (Tasks 17–19) and final ML completion reports.

## Quick Start

```bash
PYTHONPATH="Machine Learning Workflow" /home/akpod/.venvs/signbridge-ai/bin/python -B -m pytest "Machine Learning Workflow/tests" -v
```

### Environment Variables (Optional)

- `SIGNBRIDGE_MODELS_DIR`: Override path to `models/` (defaults to `Machine Learning Workflow/models/`).
- `SIGNBRIDGE_DATA_DIR`: Override path to prepared dataset CSVs (`isl_csltr/`, `islvt/`).
- `SIGNBRIDGE_MEDIAPIPE_PYTHON`: Path to isolated MediaPipe Python interpreter for raw video landmark extraction.
