# Component Dependencies

| Module | Depends On | Depended On By |
|---|---|---|
| `core/config.py`, `core/checksums.py` | Standard library only | `api/runtime.py` |
| `recognition/task17_tcn.py` | `numpy` | `uncertainty/confidence_ood.py`, `api/runtime.py` |
| `uncertainty/confidence_ood.py` | `numpy`, `pydantic`, `recognition/task17_tcn.py` | `recognition/continuous_recognizer.py`, `api/runtime.py` |
| `translation/linguistic_processing.py` | `pydantic` | `recognition/continuous_recognizer.py`, `translation/isl_translator.py`, `api/runtime.py` |
| `recognition/continuous_recognizer.py` | `numpy`, `pydantic`, `uncertainty/confidence_ood.py`, `translation/linguistic_processing.py` | `api/runtime.py` |
| `translation/isl_translator.py` | `pydantic`, `translation/linguistic_processing.py` | `api/runtime.py` |
| `generation/text_to_isl.py` | `numpy`, `cv2`, `pydantic` | `generation/speech_to_isl.py`, `api/runtime.py` |
| `generation/speech_to_isl.py` | `numpy`, `pydantic`, `wave`, `generation/text_to_isl.py` | `api/runtime.py` |
| `api/runtime.py` | All ML domain modules + `core/` | Backend integration / `tests/` |

Zero circular dependencies exist across any module.
