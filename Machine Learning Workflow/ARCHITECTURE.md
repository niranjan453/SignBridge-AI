# SignBridge ML Architecture

## 1. End-to-End Data Flow

```text
Video / Camera Frames
   │ (Isolated MediaPipe venv -> (T, 106) float32 + (T, 106) bool mask)
   ▼
[perception/ & preprocessing/features/]
   │
   ├──► Isolated Sign (24, 106) ──► [recognition/task17_tcn.py] ──► [uncertainty/confidence_ood.py]
   │                                                                   └─► UncertainRecognitionResult
   └──► Continuous Sequence (T, 106) ──► [recognition/continuous_recognizer.py]
                                           └─► ContinuousRecognitionOutput
                                                 └─► .to_linguistic_sequence()
                                                       ▼
                                            [translation/isl_translator.py]
                                                       └─► ISLTranslationOutput

English Text ──► [generation/text_to_isl.py] ──► TextToISLOutput (+ 24-bin skeletal prototypes)
                       ▲
Speech WAV ────► [generation/speech_to_isl.py] ──► SpeechToISLOutput
```

## 2. Ownership Boundaries

- **ML (`Machine Learning Workflow/`):** Feature schemas, preprocessing, frozen model loading, calibration/OOD abstention, continuous decoding, ISL-to-English translation, Text/Speech-to-ISL generation, and `SignBridgeMLRuntime`.
- **Backend (`app/main.py`, `app/auth.py`, `app/translations.py`, `app/realtime.py`):** REST/WebSocket transport, authentication, session management, upload limits, and calling `SignBridgeMLRuntime`.
- **Frontend:** UI presentation and user interaction.
