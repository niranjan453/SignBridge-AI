# ML-Backend API Integration Guide

## 1. Initializing the Runtime

```python
import sys
sys.path.insert(0, "Machine Learning Workflow")

from signbridge_ml.api.runtime import SignBridgeMLRuntime

runtime = SignBridgeMLRuntime.from_local_artifacts()
status = runtime.readiness()
# status.checkpoint_sha256_verified -> True
# status.asr_available -> False (unless a SpeechTranscriber is injected)
```

## 2. Isolated & Continuous Recognition

```python
# Isolated 24-bin x 106-channel clip
iso = runtime.recognize_isolated_features(values_24x106, mask_24x106)
if iso.abstained:
    # iso.status in {"no_sign", "insufficient_observation", "unknown_ood", "ambiguous"}
    # iso.predicted_label is None
    pass

# Continuous variable-length (T, 106) sequence
cont = runtime.recognize_continuous_features(values_Tx106, mask_Tx106, timestamps_ms)
translation = runtime.translate_isl_to_english(cont.to_linguistic_sequence("en-IN"))
```

## 3. Text-to-ISL & Speech-to-ISL

```python
isl = runtime.generate_isl_from_text("Mother cooks food")
# isl.isl_gloss_sequence == ["MOTHER", "FOOD", "COOK"]
# isl.unsupported_vocabulary -> explicitly lists OOV words

speech_out = runtime.generate_isl_from_speech(wav_bytes, language="en-IN")
# speech_out.status == "asr_unavailable" unless a SpeechTranscriber is configured
```
