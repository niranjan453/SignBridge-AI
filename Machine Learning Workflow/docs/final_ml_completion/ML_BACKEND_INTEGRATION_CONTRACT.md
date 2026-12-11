# ML-Backend Integration Contract — SignBridge AI

**Facade Module:** [ml_service.py](../../signbridge_ml/api/runtime.py) (`SignBridgeMLRuntime`)
**Runtime Version:** `task21-ml-1.0`
**Model Baseline:** Frozen Task 17 `MaskAwareTCN` (`b49a10050ce0fbd17580293787835b9ef10dae1c0d7834424e60fac3f104003b`) + Task B `ConfidenceOODDetector` (`T = 0.855`)

---

## 1. Initialization & Readiness Check

```python
from app.recognition.ml_service import SignBridgeMLRuntime
runtime = SignBridgeMLRuntime.from_local_artifacts()
status = runtime.readiness()  # MLReadinessStatus
```

- Verifies `task17_tcn_checkpoint.npz` SHA-256 before loading; fails closed if missing or mismatched.
- Loads `task_b_calibrator.npz` and `task_d_sign_prototypes.npz`.
- `readiness()` returns `checkpoint_sha256_verified`, `calibrator_loaded`, `continuous_recognizer_ready`, `translator_ready`, `text_to_isl_ready`, `asr_available`, `lexicon_size`, and `prototype_classes`.

---

## 2. Input & Feature Requirements

- **106 Feature Channels + 106 Observation-Mask Channels:**
  - `0..87`: Hand landmarks/geometry (`h0`, `h1`, inter-hand).
  - `88..99`: Upper-body pose channels.
  - `100..105`: Face geometry channels.
- **MediaPipe Extraction Boundary:** Because `/home/akpod/.venvs/signbridge-ai` does not contain `mediapipe`, video landmark extraction must run in `/home/akpod/.venvs/signbridge-mediapipe-validation` (via an isolated bounded worker) and pass `(T, 106)` float32 arrays + `(T, 106)` bool masks to `SignBridgeMLRuntime`.

---

## 3. Core Methods & Request/Response Contracts

1. **Isolated Sign (`recognize_isolated_features(values_24x106, mask_24x106)`):**
   - Returns `UncertainRecognitionResult`: `status` (`recognized | ambiguous | unknown_ood | insufficient_observation | no_sign`), `abstained`, `predicted_label` (`None` when abstained), `calibrated_confidence`, `is_calibrated=True`, `margin`, `ood_distance`, `candidates`.
2. **Continuous Signing (`recognize_continuous_features(values_Tx106, mask_Tx106, timestamps_ms)`):**
   - Returns `ContinuousRecognitionOutput`: `segments` (`index`, `status`, `gloss`, `start_frame`, `end_frame`, `start_ms`, `end_ms`, `calibrated_confidence`), `gloss_sequence`, `has_unknown_or_ambiguous`, `is_boundary_linguistically_validated=False`.
   - Call `.to_linguistic_sequence()` to produce `RecognitionSequence` for translation.
3. **ISL-to-English (`translate_isl_to_english(sequence, non_manual=None)`):**
   - Returns `ISLTranslationOutput`: `translation_method`, `english_text`, `recognition_confidence`, `translation_confidence`, `uncertainty_preserved`, `unknown_count`, `missing_count`, `warnings`.
4. **Text-to-ISL (`generate_isl_from_text(english_text)`):**
   - Returns `TextToISLOutput`: `isl_gloss_sequence`, `non_manual_marker`, `tokens`, `unsupported_vocabulary`, `lexicon_coverage_ratio`, `prototype_coverage_ratio`.
5. **Speech-to-ISL (`generate_isl_from_speech(wav_source, language="en-IN")`):**
   - Returns `SpeechToISLOutput`: `status` (`completed | low_confidence_transcript | empty_audio | asr_unavailable | invalid_audio`), `audio`, `transcript_text`, `transcript_confidence`, `isl_generation`, `latency_ms`.

---

## 4. Resource & Performance Envelope (CPU-only)

- `MaskAwareTCN` + `ConfidenceOODDetector`: `~0.3 ms/clip` CPU inference, `< 1 MB` checkpoint+calibrator memory.
- Text-to-ISL & Speech-to-ISL pipeline (excluding external ASR): `~0.1 ms` per utterance.
- No GPU acceleration is required or claimed.
