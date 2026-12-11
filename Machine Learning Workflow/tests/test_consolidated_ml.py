"""Self-contained tests for the consolidated Machine Learning Workflow package."""
from __future__ import annotations

import io
import json
import wave

import numpy as np
import pytest

from signbridge_ml.api.runtime import SignBridgeMLRuntime
from signbridge_ml.core.checksums import verify_file_sha256
from signbridge_ml.core.config import MLPaths
from signbridge_ml.generation.speech_to_isl import TranscriptionResult
from signbridge_ml.perception.vision import VisionProcessor
from signbridge_ml.preprocessing.features.schema import FeatureBundle
from signbridge_ml.recognition.static_baseline import NearestCentroidClassifier
from signbridge_ml.recognition.temporal_baseline import MaskedNearestCentroid
from signbridge_ml.segmentation.temporal_segmentation import TemporalSequence
from signbridge_ml.translation.isl_translator import NonManualSignals
from signbridge_ml.translation.linguistic_processing import (
    RecognitionSequence,
    SignCandidate,
    SignObservation,
)


def _wav_bytes(amplitude: float = 0.25, duration_s: float = 0.25, sr: int = 16000) -> bytes:
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    pcm = (amplitude * np.sin(2 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_package_imports_and_model_manifest():
    paths = MLPaths()
    manifest = json.loads((paths.models_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    for fname, meta in manifest.items():
        verify_file_sha256(paths.models_dir / fname, meta["sha256"])

    assert VisionProcessor is not None
    assert NearestCentroidClassifier is not None
    assert MaskedNearestCentroid is not None
    assert TemporalSequence is not None
    bundle = FeatureBundle()
    bundle.add("test.feature", 1.0)
    assert bundle.values["test.feature"] == 1.0


def test_runtime_initialization_and_checksum_failure(tmp_path):
    runtime = SignBridgeMLRuntime.from_local_artifacts()
    status = runtime.readiness()
    assert status.checkpoint_sha256_verified is True
    assert status.calibrator_loaded is True
    assert status.continuous_recognizer_ready is True
    assert status.translator_ready is True
    assert status.text_to_isl_ready is True
    assert status.prototype_classes == 49

    bad_dir = tmp_path / "models"
    bad_dir.mkdir()
    (bad_dir / "task17_tcn_checkpoint.npz").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum mismatch"):
        SignBridgeMLRuntime.from_local_artifacts(paths=MLPaths(models_dir=bad_dir))


def test_isolated_uncertainty_and_ood_abstention():
    runtime = SignBridgeMLRuntime.from_local_artifacts()
    empty_v = np.full((24, 106), np.nan, dtype=np.float32)
    empty_m = np.zeros((24, 106), dtype=np.bool_)
    res_empty = runtime.recognize_isolated_features(empty_v, empty_m)
    assert res_empty.status == "no_sign"
    assert res_empty.abstained is True
    assert res_empty.predicted_label is None

    rng = np.random.default_rng(42)
    noise_v = rng.normal(0.0, 1.0, size=(24, 106)).astype(np.float32)
    noise_m = np.ones((24, 106), dtype=np.bool_)
    res_noise = runtime.recognize_isolated_features(noise_v, noise_m)
    assert res_noise.abstained is True
    assert res_noise.predicted_label is None


def test_continuous_and_translation_end_to_end():
    runtime = SignBridgeMLRuntime.from_local_artifacts()
    rng = np.random.default_rng(7)
    noise_v = rng.normal(0.0, 1.0, size=(30, 106)).astype(np.float32)
    noise_m = np.ones((30, 106), dtype=np.bool_)
    cont = runtime.recognize_continuous_features(noise_v, noise_m, sequence_id="ml-test-1")
    assert cont.gloss_sequence == []
    assert cont.is_boundary_linguistically_validated is False

    seq = RecognitionSequence(
        sequence_id="ml-tr-1",
        target_language="en-IN",
        observations=[
            SignObservation(index=0, status="recognized", candidates=[SignCandidate(token="MOTHER", confidence=0.9)]),
            SignObservation(index=1, status="recognized", candidates=[SignCandidate(token="FOOD", confidence=0.9)]),
            SignObservation(index=2, status="recognized", candidates=[SignCandidate(token="COOK", confidence=0.9)]),
        ],
    )
    tr = runtime.translate_isl_to_english(seq, non_manual=NonManualSignals())
    assert tr.english_text == "Mother cooks food."


def test_text_and_speech_to_isl_generation():
    runtime = SignBridgeMLRuntime.from_local_artifacts()
    gen = runtime.generate_isl_from_text("How are you?")
    assert gen.isl_gloss_sequence == ["YOU", "HOW"]
    assert gen.non_manual_marker == "wh_question"

    frames = runtime.text_to_isl.render_preview_frames(runtime.generate_isl_from_text("cow"))
    assert len(frames) == 3

    sp_unavail = runtime.generate_isl_from_speech(_wav_bytes())
    assert sp_unavail.status == "asr_unavailable"

    class StubASR:
        def transcribe_wav(self, wav_bytes: bytes, *, language: str = "en-IN") -> TranscriptionResult:
            return TranscriptionResult(text="Where is the water?", confidence=0.92, engine_name="stub-asr")

    rt_asr = SignBridgeMLRuntime.from_local_artifacts(transcriber=StubASR())
    sp_ok = rt_asr.generate_isl_from_speech(_wav_bytes())
    assert sp_ok.status == "completed"
    assert sp_ok.isl_generation is not None
    assert sp_ok.isl_generation.isl_gloss_sequence == ["WATER", "WHERE"]
