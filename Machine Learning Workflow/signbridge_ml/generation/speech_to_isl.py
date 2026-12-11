"""Task E: Speech-to-ISL generation reusing Task D's English-to-ISL pipeline.

Validates WAV audio headers and signal quality (duration, silence/clipping),
runs a pluggable SpeechTranscriber (explicitly reporting unavailable offline
ASR weights when none is configured), and passes validated transcripts into
Task D's EnglishToISLGenerator.
"""
from __future__ import annotations

import io
import time
import wave
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from signbridge_ml.generation.text_to_isl import EnglishToISLGenerator, TextToISLOutput


class TranscriptionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    language: str = "en-IN"
    engine_name: str


class SpeechTranscriber(Protocol):
    def transcribe_wav(self, wav_bytes: bytes, *, language: str = "en-IN") -> TranscriptionResult: ...


class OfflineASRUnavailableError(RuntimeError):
    """Raised when no offline ASR engine (e.g., Whisper/Vosk) is installed."""


class UnavailableSpeechTranscriber:
    """Fail-closed default when no offline ASR model is installed in the environment."""

    def transcribe_wav(self, wav_bytes: bytes, *, language: str = "en-IN") -> TranscriptionResult:
        del wav_bytes, language
        raise OfflineASRUnavailableError(
            "No offline ASR engine (Whisper/Vosk) is installed in the frozen Python environment."
        )


class AudioValidationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_rate_hz: int = Field(gt=0)
    channels: int = Field(ge=1)
    duration_seconds: float = Field(ge=0.0)
    rms_amplitude: float = Field(ge=0.0)
    is_silent: bool
    is_clipped: bool


class SpeechToISLOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["completed", "low_confidence_transcript", "empty_audio", "asr_unavailable", "invalid_audio"]
    audio: AudioValidationSummary | None = None
    transcript_text: str | None = None
    transcript_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    asr_engine: str | None = None
    isl_generation: TextToISLOutput | None = None
    latency_ms: float = Field(ge=0.0)
    warnings: list[str] = Field(default_factory=list)


def validate_wav_bytes(wav_bytes: bytes) -> AudioValidationSummary:
    if len(wav_bytes) < 44:
        raise ValueError("WAV payload too short")
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
    except wave.Error as exc:
        raise ValueError(f"Invalid WAV stream: {exc}") from exc

    if sample_rate <= 0 or channels <= 0 or sample_width not in (1, 2, 4):
        raise ValueError("Unsupported WAV PCM format")

    duration = n_frames / float(sample_rate)
    if n_frames == 0 or not raw:
        return AudioValidationSummary(
            sample_rate_hz=sample_rate,
            channels=channels,
            duration_seconds=0.0,
            rms_amplitude=0.0,
            is_silent=True,
            is_clipped=False,
        )

    if sample_width == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0

    rms = float(np.sqrt(np.mean(samples ** 2))) if len(samples) else 0.0
    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    return AudioValidationSummary(
        sample_rate_hz=sample_rate,
        channels=channels,
        duration_seconds=round(duration, 3),
        rms_amplitude=round(rms, 5),
        is_silent=rms < 0.005,
        is_clipped=peak >= 0.99,
    )


class SpeechToISLPipeline:
    """Speech-to-ISL pipeline sharing Task D's EnglishToISLGenerator."""

    def __init__(
        self,
        generator: EnglishToISLGenerator,
        transcriber: SpeechTranscriber | None = None,
        *,
        min_transcript_confidence: float = 0.60,
    ) -> None:
        self.generator = generator
        self.transcriber: SpeechTranscriber = transcriber or UnavailableSpeechTranscriber()
        self.min_transcript_confidence = min_transcript_confidence

    def process_wav(self, wav_source: bytes | Path, *, language: str = "en-IN") -> SpeechToISLOutput:
        t0 = time.perf_counter()
        raw = wav_source.read_bytes() if isinstance(wav_source, Path) else wav_source
        try:
            audio = validate_wav_bytes(raw)
        except ValueError as exc:
            return SpeechToISLOutput(
                status="invalid_audio",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                warnings=[str(exc)],
            )

        if audio.duration_seconds <= 0.0 or audio.is_silent:
            return SpeechToISLOutput(
                status="empty_audio",
                audio=audio,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                warnings=["Audio contains silence or zero duration; no speech to transcribe."],
            )

        warnings: list[str] = []
        if audio.is_clipped:
            warnings.append("Audio clipping detected; transcription accuracy may be degraded.")

        try:
            tr = self.transcriber.transcribe_wav(raw, language=language)
        except OfflineASRUnavailableError as exc:
            return SpeechToISLOutput(
                status="asr_unavailable",
                audio=audio,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                warnings=[*warnings, str(exc)],
            )

        cleaned = " ".join(tr.text.strip().split())
        if not cleaned:
            return SpeechToISLOutput(
                status="empty_audio",
                audio=audio,
                transcript_text="",
                transcript_confidence=tr.confidence,
                asr_engine=tr.engine_name,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                warnings=[*warnings, "ASR returned an empty transcript."],
            )

        if tr.confidence < self.min_transcript_confidence:
            return SpeechToISLOutput(
                status="low_confidence_transcript",
                audio=audio,
                transcript_text=cleaned,
                transcript_confidence=tr.confidence,
                asr_engine=tr.engine_name,
                isl_generation=self.generator.generate(cleaned),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                warnings=[
                    *warnings,
                    f"Transcript confidence ({tr.confidence:.2f}) below threshold ({self.min_transcript_confidence:.2f}); "
                    "verify speech input before trusting generated signs.",
                ],
            )

        isl_out = self.generator.generate(cleaned)
        warnings.extend(isl_out.warnings)
        return SpeechToISLOutput(
            status="completed",
            audio=audio,
            transcript_text=cleaned,
            transcript_confidence=tr.confidence,
            asr_engine=tr.engine_name,
            isl_generation=isl_out,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            warnings=warnings,
        )
