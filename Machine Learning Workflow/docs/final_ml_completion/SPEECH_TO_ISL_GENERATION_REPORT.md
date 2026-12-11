# Task E — Speech-to-ISL Generation Report

**Status:** **COMPLETE WITH LIMITATIONS** (WAV validation, silence/clipping detection, pluggable ASR interface, low-confidence handling, and shared Task D Text-to-ISL integration implemented and tested; offline ASR model weights such as Whisper/Vosk are not installed in the frozen main Python environment).
**Module:** [speech_to_isl.py](../../signbridge_ml/generation/speech_to_isl.py)
**Metrics:** [task_d_e_metrics.json](../../evaluation/task_d_e_metrics.json)
**Tests:** [test_task_d_e_generation.py](../../tests/test_consolidated_ml.py)

---

## 1. Architecture & Shared Pipeline

`SpeechToISLPipeline` directly reuses Task D's `EnglishToISLGenerator`:
1. **Audio Validation (`validate_wav_bytes`):** Validates PCM WAV headers, sample rate, duration, RMS amplitude, silence (`rms < 0.005` → `empty_audio`), and clipping (`peak >= 0.99`).
2. **Pluggable ASR Boundary (`SpeechTranscriber`):** Uses `UnavailableSpeechTranscriber` by default in the frozen environment (returning `status="asr_unavailable"` rather than faking a transcript), and accepts any Whisper/Vosk/cloud `SpeechTranscriber` implementation.
3. **Confidence & Error Handling:** Transcripts below `min_transcript_confidence = 0.60` return `status="low_confidence_transcript"` with explicit warnings alongside the generated ISL gloss sequence.

---

## 2. Measured Performance & Behavior

- Default environment status on valid WAV: `asr_unavailable` (fail-closed, zero fabricated transcripts).
- Silent WAV status: `empty_audio`.
- Injected ASR (`"Where is the water?"`, conf `0.91`) → `"WATER WHERE"` (`wh_question`), pipeline latency `0.101 ms` (excluding external ASR compute).
