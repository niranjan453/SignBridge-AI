"""Task A: Continuous ISL sign recognition over variable-length 106-channel sequences.

Combines hand-presence + kinematic activity gating with sliding-window
Task 17 MaskAwareTCN + Task B ConfidenceOODDetector decoding and CTC-style
blank/duplicate collapse.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from signbridge_ml.uncertainty.confidence_ood import CalibratedCandidate, ConfidenceOODDetector
from signbridge_ml.translation.linguistic_processing import (
    RecognitionSequence,
    SignCandidate,
    SignObservation,
)


class ContinuousSignSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    status: Literal["recognized", "unknown", "ambiguous"]
    gloss: str | None = None
    calibrated_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    candidates: list[CalibratedCandidate] = Field(default_factory=list)


class ContinuousRecognitionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sequence_id: str
    total_frames: int = Field(ge=0)
    duration_ms: int = Field(ge=0)
    active_frame_ratio: float = Field(ge=0.0, le=1.0)
    segments: list[ContinuousSignSegment] = Field(default_factory=list)
    gloss_sequence: list[str] = Field(default_factory=list)
    has_unknown_or_ambiguous: bool = False
    is_boundary_linguistically_validated: bool = False

    def to_linguistic_sequence(
        self, target_language: Literal["en", "en-IN", "mr", "mr-IN"] = "en-IN", context_hint: str | None = None
    ) -> RecognitionSequence:
        observations: list[SignObservation] = []
        for seg in self.segments:
            if seg.status == "recognized" and seg.gloss is not None:
                cands = [
                    SignCandidate(token=c.label, confidence=c.calibrated_probability)
                    for c in (seg.candidates or [CalibratedCandidate(label=seg.gloss, calibrated_probability=seg.calibrated_confidence or 0.5)])
                ]
                observations.append(
                    SignObservation(
                        index=seg.index,
                        status="recognized",
                        candidates=cands,
                        start_ms=seg.start_ms,
                        end_ms=seg.end_ms,
                        start_frame=seg.start_frame,
                        end_frame=seg.end_frame,
                    )
                )
            else:
                observations.append(
                    SignObservation(
                        index=seg.index,
                        status="unknown",
                        candidates=[],
                        start_ms=seg.start_ms,
                        end_ms=seg.end_ms,
                        start_frame=seg.start_frame,
                        end_frame=seg.end_frame,
                    )
                )
        return RecognitionSequence(
            sequence_id=self.sequence_id,
            target_language=target_language,
            observations=observations,
            context_hint=context_hint,
        )


def resample_to_24_bins(values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically resample a (L, 106) variable-length slice to (24, 106)."""
    length = len(values)
    if length == 24:
        return values.astype(np.float32, copy=False), mask.astype(np.bool_, copy=False)
    if length == 0:
        return np.full((24, 106), np.nan, dtype=np.float32), np.zeros((24, 106), dtype=np.bool_)
    indices = np.linspace(0, length - 1, 24).round().astype(np.int64)
    return values[indices].astype(np.float32, copy=False), mask[indices].astype(np.bool_, copy=False)


@dataclass
class ContinuousSignRecognizer:
    """Activity-gated sliding-window continuous ISL recognizer."""

    detector: ConfidenceOODDetector
    window_frames: int = 24
    stride_frames: int = 8
    min_active_frames: int = 6
    min_rest_gap_frames: int = 4

    def _activity_mask(self, values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Identify frames with active hand presence (channels 0..87)."""
        hand_present = mask[:, :88].any(axis=1)
        if len(hand_present) < 3:
            return hand_present
        # Fill short 1-2 frame tracker dropouts inside active signing
        smoothed = hand_present.copy()
        for i in range(1, len(smoothed) - 1):
            if smoothed[i - 1] and smoothed[i + 1]:
                smoothed[i] = True
        return smoothed

    def _active_intervals(self, active: np.ndarray) -> list[tuple[int, int]]:
        intervals: list[tuple[int, int]] = []
        n = len(active)
        i = 0
        while i < n:
            if not active[i]:
                i += 1
                continue
            start = i
            gap = 0
            end = i
            j = i + 1
            while j < n:
                if active[j]:
                    end = j
                    gap = 0
                else:
                    gap += 1
                    if gap >= self.min_rest_gap_frames:
                        break
                j += 1
            if end - start + 1 >= self.min_active_frames:
                intervals.append((start, end + 1))
            i = j + 1
        return intervals

    def recognize_sequence(
        self,
        values: np.ndarray,
        mask: np.ndarray,
        timestamps_ms: np.ndarray | None = None,
        *,
        sequence_id: str = "continuous-seq",
    ) -> ContinuousRecognitionOutput:
        arr_v = np.asarray(values, dtype=np.float32)
        arr_m = np.asarray(mask, dtype=np.bool_)
        if arr_v.ndim != 2 or arr_v.shape[1] != 106 or arr_m.shape != arr_v.shape:
            raise ValueError(f"Expected (T, 106) values and mask, got {arr_v.shape}")

        total_frames = len(arr_v)
        if total_frames == 0:
            return ContinuousRecognitionOutput(
                sequence_id=sequence_id,
                total_frames=0,
                duration_ms=0,
                active_frame_ratio=0.0,
            )

        if timestamps_ms is None:
            ts = np.arange(total_frames, dtype=np.int64) * 250  # 4 fps nominal default
        else:
            ts = np.asarray(timestamps_ms, dtype=np.int64)
            if ts.shape != (total_frames,):
                raise ValueError("timestamps_ms length must match frame count")

        active = self._activity_mask(arr_v, arr_m)
        active_ratio = round(float(active.mean()), 4)
        intervals = self._active_intervals(active)

        raw_windows: list[tuple[int, int, str, str | None, float | None, list[CalibratedCandidate]]] = []
        for iv_start, iv_end in intervals:
            iv_len = iv_end - iv_start
            if iv_len <= self.window_frames:
                win_starts = [iv_start]
            else:
                win_starts = list(range(iv_start, iv_end - self.window_frames + 1, self.stride_frames))
                if win_starts[-1] + self.window_frames < iv_end:
                    win_starts.append(iv_end - self.window_frames)

            for ws in win_starts:
                we = min(ws + self.window_frames, iv_end)
                v_bin, m_bin = resample_to_24_bins(arr_v[ws:we], arr_m[ws:we])
                pred = self.detector.predict_one(v_bin, m_bin)
                if pred.status == "recognized" and pred.predicted_label is not None:
                    raw_windows.append((ws, we - 1, "recognized", pred.predicted_label, pred.calibrated_confidence, pred.candidates))
                elif pred.status in ("unknown_ood", "ambiguous"):
                    st = "unknown" if pred.status == "unknown_ood" else "ambiguous"
                    raw_windows.append((ws, we - 1, st, None, pred.calibrated_confidence, pred.candidates))

        # CTC-style collapse of consecutive identical recognized glosses or consecutive unknown/ambiguous blanks
        segments: list[ContinuousSignSegment] = []
        for ws, we_inc, st, gloss, conf, cands in raw_windows:
            if segments:
                prev = segments[-1]
                same_recognized = st == "recognized" and prev.status == "recognized" and prev.gloss == gloss
                same_non_rec = st != "recognized" and prev.status == st
                # Merge if overlapping/adjacent within one stride
                if (same_recognized or same_non_rec) and ws <= prev.end_frame + self.stride_frames:
                    prev.end_frame = max(prev.end_frame, we_inc)
                    prev.end_ms = int(ts[prev.end_frame])
                    if conf is not None and (prev.calibrated_confidence is None or conf > prev.calibrated_confidence):
                        prev.calibrated_confidence = conf
                        prev.candidates = cands
                    continue
            segments.append(
                ContinuousSignSegment(
                    index=len(segments),
                    status=st,  # type: ignore[arg-type]
                    gloss=gloss,
                    calibrated_confidence=conf,
                    start_frame=ws,
                    end_frame=we_inc,
                    start_ms=int(ts[ws]),
                    end_ms=int(ts[we_inc]),
                    candidates=cands,
                )
            )

        gloss_seq = [s.gloss for s in segments if s.status == "recognized" and s.gloss is not None]
        has_unk = any(s.status in ("unknown", "ambiguous") for s in segments)
        return ContinuousRecognitionOutput(
            sequence_id=sequence_id,
            total_frames=total_frames,
            duration_ms=int(ts[-1] - ts[0]) if total_frames > 1 else 0,
            active_frame_ratio=active_ratio,
            segments=segments,
            gloss_sequence=gloss_seq,
            has_unknown_or_ambiguous=has_unk,
            is_boundary_linguistically_validated=False,
        )
