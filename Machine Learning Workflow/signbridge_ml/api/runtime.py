"""Authoritative ML-to-Backend integration facade for SignBridge AI."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from signbridge_ml.core.checksums import verify_file_sha256
from signbridge_ml.core.config import MLPaths
from signbridge_ml.generation.speech_to_isl import SpeechToISLOutput, SpeechToISLPipeline, SpeechTranscriber
from signbridge_ml.generation.text_to_isl import (
    EnglishToISLGenerator,
    SignPrototypeLibrary,
    TextToISLOutput,
    load_isl_lexicon,
)
from signbridge_ml.recognition.continuous_recognizer import ContinuousRecognitionOutput, ContinuousSignRecognizer
from signbridge_ml.recognition.experimental_alias import MaskAwareTCN
from signbridge_ml.translation.isl_translator import ISLToEnglishTranslator, ISLTranslationOutput, NonManualSignals
from signbridge_ml.translation.linguistic_processing import RecognitionSequence
from signbridge_ml.uncertainty.confidence_ood import ConfidenceOODDetector, UncertainRecognitionResult

TASK17_CHECKPOINT_SHA256 = "b49a10050ce0fbd17580293787835b9ef10dae1c0d7834424e60fac3f104003b"


class MLReadinessStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ml_runtime_version: str = "1.0.0"
    model_name: str = "task17-maskaware-tcn"
    checkpoint_sha256_verified: bool
    calibrator_loaded: bool
    continuous_recognizer_ready: bool
    translator_ready: bool
    text_to_isl_ready: bool
    asr_available: bool
    lexicon_size: int
    prototype_classes: int


@dataclass
class SignBridgeMLRuntime:
    detector: ConfidenceOODDetector
    continuous: ContinuousSignRecognizer
    translator: ISLToEnglishTranslator
    text_to_isl: EnglishToISLGenerator
    speech_to_isl: SpeechToISLPipeline
    checkpoint_verified: bool
    asr_available: bool = False

    @classmethod
    def from_local_artifacts(
        cls,
        *,
        paths: MLPaths | None = None,
        transcriber: SpeechTranscriber | None = None,
    ) -> "SignBridgeMLRuntime":
        cfg = paths or MLPaths()
        verify_file_sha256(cfg.task17_checkpoint, TASK17_CHECKPOINT_SHA256)
        if not cfg.task_b_calibrator.is_file():
            raise FileNotFoundError(f"Task B calibrator not found: {cfg.task_b_calibrator}")

        model = MaskAwareTCN.load(cfg.task17_checkpoint)
        detector = ConfidenceOODDetector.load(cfg.task_b_calibrator, model)
        continuous = ContinuousSignRecognizer(detector=detector)

        csltr_sent = cfg.resolve_dataset_file("isl_csltr/sentence_label_mapping.csv")
        csltr_words = cfg.resolve_dataset_file("isl_csltr/word_label_mapping.csv")
        islvt_idx = cfg.resolve_dataset_file("islvt/retrieval_index.csv")

        translator = ISLToEnglishTranslator.from_datasets(
            isl_csltr_mapping=csltr_sent,
            islvt_index=islvt_idx,
        )
        protos = SignPrototypeLibrary.load(cfg.task_d_prototypes) if cfg.task_d_prototypes.is_file() else None
        lexicon = load_isl_lexicon(
            csltr_words=csltr_words,
            csltr_sentences=csltr_sent,
            islvt_index=islvt_idx,
            amrita_labels=[str(c) for c in (model.classes_ if model.classes_ is not None else [])],
        )
        text_to_isl = EnglishToISLGenerator(lexicon=lexicon, prototypes=protos)
        speech_to_isl = SpeechToISLPipeline(generator=text_to_isl, transcriber=transcriber)

        return cls(
            detector=detector,
            continuous=continuous,
            translator=translator,
            text_to_isl=text_to_isl,
            speech_to_isl=speech_to_isl,
            checkpoint_verified=True,
            asr_available=transcriber is not None,
        )

    def readiness(self) -> MLReadinessStatus:
        proto_count = len(self.text_to_isl.prototypes._map) if self.text_to_isl.prototypes else 0
        return MLReadinessStatus(
            checkpoint_sha256_verified=self.checkpoint_verified,
            calibrator_loaded=True,
            continuous_recognizer_ready=True,
            translator_ready=True,
            text_to_isl_ready=True,
            asr_available=self.asr_available,
            lexicon_size=len(self.text_to_isl.lexicon),
            prototype_classes=proto_count,
        )

    def recognize_isolated_features(self, values: np.ndarray, mask: np.ndarray) -> UncertainRecognitionResult:
        return self.detector.predict_one(values, mask)

    def recognize_continuous_features(
        self,
        values: np.ndarray,
        mask: np.ndarray,
        timestamps_ms: np.ndarray | None = None,
        *,
        sequence_id: str = "continuous-seq",
    ) -> ContinuousRecognitionOutput:
        return self.continuous.recognize_sequence(values, mask, timestamps_ms, sequence_id=sequence_id)

    def translate_isl_to_english(
        self, sequence: RecognitionSequence, *, non_manual: NonManualSignals | None = None
    ) -> ISLTranslationOutput:
        return self.translator.translate(sequence, non_manual=non_manual)

    def generate_isl_from_text(self, english_text: str) -> TextToISLOutput:
        return self.text_to_isl.generate(english_text)

    def generate_isl_from_speech(self, wav_source: bytes | Path, *, language: str = "en-IN") -> SpeechToISLOutput:
        return self.speech_to_isl.process_wav(wav_source, language=language)
