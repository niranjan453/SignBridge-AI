# Initial ML Baseline Audit — SignBridge AI

**Date:** 2026-12-11
**Repository:** `/home/akpod/projects/SignBridge-AI`
**Branch / HEAD:** `main` (`eb8ae94f40721f70f7780f79cdd276ff67867e06`)
**Protected Checksums:**
- `.git.zip`: `fd2e559d83dafc572ccdd710234371c15a7b870fff6fcedb0658fadb31c5047a`
- `reports/task17_sequence_aware_recognition/task17_tcn_checkpoint.npz`: `b49a10050ce0fbd17580293787835b9ef10dae1c0d7834424e60fac3f104003b`

---

## 1. Environment & Dependency Audit

| Environment | Path | Key Packages | Limitations |
|---|---|---|---|
| Main Python | `/home/akpod/.venvs/signbridge-ai` | Python `3.12.3`, `numpy 2.5.5`, `opencv-python-headless 4.14.0.94`, `matplotlib 3.11.2`, `pillow 12.3.0`, `fastapi 0.165.0`, `pydantic 2.14.4` | No `mediapipe`, `torch`, `scipy`, `sklearn`, `whisper`, or `vosk`. Must remain unmodified. |
| Isolated MediaPipe | `/home/akpod/.venvs/signbridge-mediapipe-validation` | `mediapipe 1.2.3`, `cv2 5.1.0`, `numpy 2.5.5` | Isolated from main venv due to OpenCV dependency constraints. |

---

## 2. Component-by-Component Baseline Classification

| Component | Status | Evidence / Location |
|---|---|---|
| Hand, face, pose landmark extraction & tracking | **Existing and verified** | `app/landmarks.py`, `app/faces.py`, `app/pose.py`, `app/vision.py` (MediaPipe assets on disk under `/home/akpod/datasets/signbridge/`) |
| 24-bin x 106-channel multimodal feature pipeline | **Existing and verified** | `app/features/`, `scripts/extract_task10_temporal_features.py`, `scripts/extract_task11_face_features.py` |
| Task 11 frozen `MaskedNearestCentroid` + streaming adapter | **Existing and verified** | `app/recognition/temporal_baseline.py`, `app/recognition/task11_streaming.py` (`38.22%` val acc on Amrita SLR; `confidence=None`) |
| Task 17 `MaskAwareTCN` (49-class isolated sign model) | **Existing and verified** | `app/recognition/experimental/task17_tcn.py`, `task17_tcn_checkpoint.npz` (`73.89%` val acc, `71.90%` val macro F1; pure NumPy) |
| Exploratory temporal segmentation | **Existing but incomplete** | `app/recognition/temporal_segmentation.py` (unsupervised ridge forecast novelty only; no gloss decoding or boundary validation) |
| Conservative phrase lookup (`GlossPhraseCatalogue`) | **Existing but incomplete** | `app/recognition/linguistic_processing.py` (exact ISLVT catalogue match only; no ISL grammar translation or `isl_csltr` evaluation) |
| Dataset validation & split tooling | **Existing and verified** | `app/dataset_validation.py`, `/home/akpod/datasets/signbridge/prepared/` (`amrita_slr`, `isl_csltr` 102 sentences / 672 videos, `islvt` 78 pairs) |
| Task B: Confidence calibration & OOD/unknown-sign rejection | **Missing** | `MaskAwareTCN` outputs uncalibrated softmax; no temperature scaling, ECE/Brier, distance OOD, or abstention threshold |
| Task A: Continuous ISL sign recognition | **Missing** | No sliding-window / sequence-decoding continuous pipeline producing ordered glosses with timestamps & unknown handling |
| Task C: Natural ISL-to-English translation | **Missing** | No gloss-to-English grammatical reconstruction, retrieval+rule/context translation, or BLEU/chrF evaluation |
| Task D: English Text-to-ISL generation | **Missing** | `MockLanguageProcessor.to_sign` only splits words; no English-to-ISL SOV grammar, gloss dictionary, or skeletal visual rendering |
| Task E: Speech-to-ISL generation | **Missing / Blocked (ASR weights)** | `MockSpeechRecognizer` is a stub; no offline ASR (`whisper`/`vosk`) installed in main venv; shared pipeline & audio contract needed |
| Signer-independent real-world pilot dataset | **Blocked by unavailable data** | Task 19 pilot collection was **BLOCKED** (`0` real participants, `0` expert temporal annotations) |

---

## 3. Dependency-Ordered Execution Plan

1. **Task B (Confidence, Calibration & Unknown-Sign Rejection)** — Calibrate `MaskAwareTCN` on Amrita `train`/`validation` (leaving `test` untouched) and build distance + entropy/margin OOD rejection & abstention.
2. **Task A (Continuous ISL Sign Recognition)** — Build continuous multi-sign sequence recognition over sliding 24-bin windows with activity/rest gating, CTC/greedy deduplication, timestamps, and Task B unknown/ambiguous rejection.
3. **Task C (Natural ISL-to-English Translation)** — Build gloss-to-English linguistic translator with `isl_csltr` + `islvt` parallel data, uncertainty preservation, and BLEU/chrF evaluation on held-out `isl_csltr` splits.
4. **Task D (English Text-to-ISL Generation)** — Build English-to-ISL grammatical converter (SOV, topic-comment, WH-final, negation, non-manual signals) + 2D skeletal pose-sequence generator & renderer.
5. **Task E (Speech-to-ISL Generation)** — Build speech transcription contract + pluggable ASR adapter (honestly reporting missing offline ASR weights) wired into Task D's shared Text-to-ISL pipeline.
6. **ML-Backend Integration Contract & Final Report** — Deliver `app/recognition/ml_service.py` unified facade, `ML_BACKEND_INTEGRATION_CONTRACT.md`, and `FINAL_ML_COMPLETION_REPORT.md`.
