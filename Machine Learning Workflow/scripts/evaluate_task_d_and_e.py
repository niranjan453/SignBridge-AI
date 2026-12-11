#!/usr/bin/env python3
"""Evaluate Task D (Text-to-ISL) and Task E (Speech-to-ISL) pipelines."""
from __future__ import annotations

import csv
import io
import json
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from app.recognition.isl_translator import compute_bleu1, compute_chrf
from app.recognition.speech_to_isl import SpeechToISLPipeline, TranscriptionResult
from app.recognition.text_to_isl import (
    EnglishToISLGenerator,
    SignPrototypeLibrary,
    load_isl_lexicon,
)

TEMPORAL_NPZ = Path("/home/akpod/datasets/signbridge/task11_recovery/task10_features/amrita_temporal_features.npz")
FACE_NPZ = Path("/home/akpod/datasets/signbridge/task11_recovery/face_features/amrita_face_features.npz")
CSLTR_WORDS = Path("/home/akpod/datasets/signbridge/prepared/isl_csltr/word_label_mapping.csv")
CSLTR_SENTENCES = Path("/home/akpod/datasets/signbridge/prepared/isl_csltr/sentence_label_mapping.csv")
ISLVT_INDEX = Path("/home/akpod/datasets/signbridge/prepared/islvt/retrieval_index.csv")
OUT_DIR = Path("reports/final_ml_completion")


def _make_sine_wav(freq: float = 440.0, duration_s: float = 0.5, sr: int = 16000) -> bytes:
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    pcm = (0.3 * np.sin(2 * np.pi * freq * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class _BenchmarkTranscriber:
    def __init__(self, text: str, conf: float) -> None:
        self._text = text
        self._conf = conf

    def transcribe_wav(self, wav_bytes: bytes, *, language: str = "en-IN") -> TranscriptionResult:
        del wav_bytes, language
        return TranscriptionResult(text=self._text, confidence=self._conf, engine_name="injected-test-asr")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    protos = SignPrototypeLibrary.from_amrita_train(TEMPORAL_NPZ, FACE_NPZ)
    proto_path = OUT_DIR / "task_d_sign_prototypes.npz"
    protos.save(proto_path)

    lexicon = load_isl_lexicon(
        csltr_words=CSLTR_WORDS,
        csltr_sentences=CSLTR_SENTENCES,
        islvt_index=ISLVT_INDEX,
        amrita_labels=list(protos._map.keys()),
    )
    generator = EnglishToISLGenerator(lexicon=lexicon, prototypes=protos)

    rows = list(csv.DictReader(CSLTR_SENTENCES.open(encoding="utf-8-sig")))
    heldout = [r for i, r in enumerate(rows) if i % 10 >= 7]
    refs = [r["gloss"] for r in heldout]
    hyps = [generator.generate(r["original_label"]).isl_gloss_string for r in heldout]

    # Render preview frames for a supported Amrita sign sentence
    demo_out = generator.generate("Mother cooks food")
    preview_frames = generator.render_preview_frames(generator.generate("cow water"))

    # Task E latency + fail-closed check
    wav = _make_sine_wav()
    unavail_pipe = SpeechToISLPipeline(generator=generator)
    unavail_res = unavail_pipe.process_wav(wav)

    inj_pipe = SpeechToISLPipeline(generator=generator, transcriber=_BenchmarkTranscriber("Where is the water?", 0.91))
    inj_res = inj_pipe.process_wav(wav)

    metrics = {
        "task_d": {
            "lexicon_size": len(lexicon),
            "amrita_prototype_classes": len(protos._map),
            "heldout_eval_size": len(heldout),
            "heldout_gloss_bleu1": compute_bleu1(refs, hyps),
            "heldout_gloss_chrf": compute_chrf(refs, hyps),
            "demo_mother_cooks_food": demo_out.isl_gloss_string,
            "rendered_preview_frame_count": len(preview_frames),
        },
        "task_e": {
            "default_asr_status": unavail_res.status,
            "injected_asr_status": inj_res.status,
            "injected_isl_gloss": inj_res.isl_generation.isl_gloss_string if inj_res.isl_generation else None,
            "injected_non_manual": inj_res.isl_generation.non_manual_marker if inj_res.isl_generation else None,
            "end_to_end_latency_ms": inj_res.latency_ms,
        },
    }
    (OUT_DIR / "task_d_e_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
