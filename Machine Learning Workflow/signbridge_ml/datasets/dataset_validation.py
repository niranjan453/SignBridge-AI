"""Signer-aware ISL dataset schema, quality validation, and split verification (Task 18)."""
from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from pathlib import Path
from typing import Literal

import cv2
from pydantic import BaseModel, ConfigDict, Field, model_validator

AnnotationState = Literal[
    "VERIFIED",
    "PROVISIONAL",
    "AMBIGUOUS",
    "UNRECOGNIZABLE",
    "NOT_VISIBLE",
    "NOT_APPLICABLE",
    "NEEDS_REVIEW",
]
ConsentStatus = Literal["ACTIVE", "WITHDRAWN", "EXPIRED", "PENDING"]
RecordingType = Literal[
    "isolated_sign",
    "multi_sign_sequence",
    "continuous_signing",
    "conversational_signing",
    "calibration_neutral",
]
SplitName = Literal["train", "validation", "test"]


class Participant(BaseModel):
    model_config = ConfigDict(extra="forbid")

    participant_id: str = Field(min_length=1, max_length=64)
    consent_record_id: str = Field(min_length=1, max_length=64)
    consent_status: ConsentStatus
    consent_timestamp: str = Field(min_length=1)
    permitted_research_uses: list[str] = Field(min_length=1)
    permitted_storage_and_retention: str = Field(min_length=1)
    withdrawal_status: bool = False
    is_adult_verified: bool = True
    dominant_hand: Literal["left", "right", "ambidextrous", "unknown"] = "unknown"


class RecordingSession(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1, max_length=64)
    participant_id: str = Field(min_length=1, max_length=64)
    recording_date: str = Field(min_length=1)
    recording_environment: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    camera_position: str = Field(min_length=1)
    camera_resolution: str = Field(min_length=1)
    frame_rate: float = Field(gt=0)
    lighting_conditions: str = Field(min_length=1)
    background_conditions: str = Field(min_length=1)
    recording_device: str = Field(min_length=1)
    recording_protocol_version: str = Field(min_length=1)


class Recording(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recording_id: str = Field(min_length=1, max_length=64)
    session_id: str = Field(min_length=1, max_length=64)
    file_path: str = Field(min_length=1)
    recording_type: RecordingType
    language_variant: str = "ISL-unknown"
    duration: float = Field(gt=0)
    frame_count: int = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    frame_rate: float = Field(gt=0)
    checksum: str = Field(min_length=64, max_length=64)
    recording_quality_status: AnnotationState = "PROVISIONAL"
    annotation_status: AnnotationState = "NEEDS_REVIEW"


class SignGlossAnnotation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    annotation_id: str = Field(min_length=1, max_length=64)
    recording_id: str = Field(min_length=1, max_length=64)
    gloss_id: str = Field(min_length=1, max_length=64)
    gloss_text: str = Field(min_length=1)
    normalized_gloss: str = Field(min_length=1)
    start_time: float = Field(ge=0)
    end_time: float = Field(ge=0)
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    annotation_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    annotator_id: str = Field(min_length=1)
    verification_status: AnnotationState = "PROVISIONAL"
    disagreement_status: bool = False
    allows_overlap: bool = False

    @model_validator(mode="after")
    def check_bounds(self) -> "SignGlossAnnotation":
        if self.start_time > self.end_time:
            raise ValueError("start_time must be <= end_time")
        if self.start_frame > self.end_frame:
            raise ValueError("start_frame must be <= end_frame")
        return self


class NonManualAnnotation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    annotation_id: str = Field(min_length=1, max_length=64)
    recording_id: str = Field(min_length=1, max_length=64)
    facial_expression: str = "unannotated"
    eyebrow_movement: str = "unannotated"
    eye_gaze: str = "unannotated"
    head_movement: str = "unannotated"
    mouth_patterns: str = "unannotated"
    body_posture: str = "unannotated"
    shoulder_movement: str = "unannotated"
    spatial_references: str = "unannotated"
    verification_status: AnnotationState = "NEEDS_REVIEW"


class SentenceAnnotation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sentence_id: str = Field(min_length=1, max_length=64)
    recording_id: str = Field(min_length=1, max_length=64)
    gloss_sequence: list[str]
    isl_interpretation: str = "unannotated"
    natural_language_translation: str = "unannotated"
    translation_language: str = "en"
    annotator_id: str = Field(min_length=1)
    verification_status: AnnotationState = "NEEDS_REVIEW"
    alternative_interpretations: list[str] = Field(default_factory=list)
    ambiguity_notes: str | None = None


class DatasetManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    is_synthetic: bool = False
    participants: list[Participant] = Field(default_factory=list)
    sessions: list[RecordingSession] = Field(default_factory=list)
    recordings: list[Recording] = Field(default_factory=list)
    gloss_annotations: list[SignGlossAnnotation] = Field(default_factory=list)
    non_manual_annotations: list[NonManualAnnotation] = Field(default_factory=list)
    sentence_annotations: list[SentenceAnnotation] = Field(default_factory=list)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_video_file(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Recording file does not exist: {path}")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Corrupt or unreadable video file: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, frame = cap.read()
        if not ok or frame is None or width <= 0 or height <= 0 or fps <= 0 or frame_count <= 0:
            raise ValueError(f"Invalid video stream or zero-duration video: {path}")
        return {
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": frame_count,
            "duration": frame_count / fps,
            "sha256": sha256_file(path),
        }
    finally:
        cap.release()


def validate_manifest(
    manifest: DatasetManifest,
    *,
    root_dir: Path | None = None,
    verify_videos: bool = False,
) -> list[str]:
    """Validate referential integrity, consent, duplicates, annotations, and optional video files."""
    errors: list[str] = []
    participants = {p.participant_id: p for p in manifest.participants}
    sessions = {s.session_id: s for s in manifest.sessions}
    recordings = {r.recording_id: r for r in manifest.recordings}

    for p in manifest.participants:
        if p.consent_status != "ACTIVE" or p.withdrawal_status:
            errors.append(f"Participant {p.participant_id} does not have active non-withdrawn consent")
        if not p.is_adult_verified:
            errors.append(f"Participant {p.participant_id} is not adult-verified")

    for s in manifest.sessions:
        if s.participant_id not in participants:
            errors.append(f"Session {s.session_id} references missing participant {s.participant_id}")

    seen_checksums: dict[str, str] = {}
    for r in manifest.recordings:
        if r.session_id not in sessions:
            errors.append(f"Recording {r.recording_id} references missing session {r.session_id}")
        if r.checksum in seen_checksums:
            errors.append(
                f"Duplicate checksum {r.checksum} for recording {r.recording_id} "
                f"(already seen in {seen_checksums[r.checksum]})"
            )
        else:
            seen_checksums[r.checksum] = r.recording_id
        if verify_videos:
            vpath = (root_dir / r.file_path) if root_dir is not None else Path(r.file_path)
            try:
                info = inspect_video_file(vpath)
                if info["sha256"] != r.checksum:
                    errors.append(f"Checksum mismatch for recording {r.recording_id}")
            except Exception as exc:
                errors.append(f"Video inspection failed for {r.recording_id}: {exc}")

    by_rec: dict[str, list[SignGlossAnnotation]] = defaultdict(list)
    for ann in manifest.gloss_annotations:
        rec = recordings.get(ann.recording_id)
        if rec is None:
            errors.append(f"Gloss annotation {ann.annotation_id} references missing recording {ann.recording_id}")
            continue
        if ann.end_time > rec.duration + 1e-6:
            errors.append(f"Gloss annotation {ann.annotation_id} end_time {ann.end_time} exceeds duration {rec.duration}")
        if ann.end_frame >= rec.frame_count:
            errors.append(
                f"Gloss annotation {ann.annotation_id} end_frame {ann.end_frame} >= frame_count {rec.frame_count}"
            )
        by_rec[ann.recording_id].append(ann)

    for rec_id, anns in by_rec.items():
        prev_end = -1.0
        for ann in anns:
            if not ann.allows_overlap and ann.start_time < prev_end:
                errors.append(
                    f"Overlapping or out-of-order gloss annotation {ann.annotation_id} "
                    f"in recording {rec_id} without allows_overlap=True"
                )
            prev_end = max(prev_end, ann.end_time)

    return errors


def generate_signer_independent_split(
    manifest: DatasetManifest,
    *,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> dict[str, object]:
    """Deterministically partition recordings by participant_id with zero signer overlap."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")
    sessions = {s.session_id: s for s in manifest.sessions}
    rec_to_participant: dict[str, str] = {}
    for r in manifest.recordings:
        sess = sessions.get(r.session_id)
        if sess is None:
            raise ValueError(f"Recording {r.recording_id} missing session {r.session_id}")
        rec_to_participant[r.recording_id] = sess.participant_id

    participants = sorted(set(rec_to_participant.values()))
    if len(participants) < 3:
        raise ValueError(f"Insufficient participants ({len(participants)} < 3) for 3-way signer-independent split")

    rng = random.Random(seed)
    shuffled = list(participants)
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = max(1, round(n_total * ratios[0]))
    n_val = max(1, round(n_total * ratios[1]))
    if n_train + n_val >= n_total:
        n_train = max(1, n_total - 2)
        n_val = 1

    p_map: dict[str, SplitName] = {}
    for idx, pid in enumerate(shuffled):
        if idx < n_train:
            p_map[pid] = "train"
        elif idx < n_train + n_val:
            p_map[pid] = "validation"
        else:
            p_map[pid] = "test"

    assignments = {r.recording_id: p_map[rec_to_participant[r.recording_id]] for r in manifest.recordings}
    all_glosses = {a.normalized_gloss for a in manifest.gloss_annotations if a.verification_status != "UNRECOGNIZABLE"}
    glosses_by_split: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    for a in manifest.gloss_annotations:
        if a.recording_id in assignments and a.verification_status != "UNRECOGNIZABLE":
            glosses_by_split[assignments[a.recording_id]].add(a.normalized_gloss)
    missing_classes = {sp: sorted(all_glosses - glosses_by_split[sp]) for sp in ("train", "validation", "test")}

    return {
        "seed": seed,
        "assignments": assignments,
        "participant_splits": p_map,
        "missing_classes_by_split": missing_classes,
    }


def validate_signer_independent_split(manifest: DatasetManifest, assignments: dict[str, SplitName]) -> list[str]:
    """Verify zero participant, session, and duplicate-checksum overlap across splits."""
    errors: list[str] = []
    sessions = {s.session_id: s for s in manifest.sessions}
    p_splits: dict[str, set[str]] = defaultdict(set)
    s_splits: dict[str, set[str]] = defaultdict(set)
    c_splits: dict[str, set[str]] = defaultdict(set)

    for r in manifest.recordings:
        sp = assignments.get(r.recording_id)
        if sp is None:
            errors.append(f"Recording {r.recording_id} has no split assignment")
            continue
        sess = sessions.get(r.session_id)
        if sess is None:
            errors.append(f"Recording {r.recording_id} missing session {r.session_id}")
            continue
        p_splits[sess.participant_id].add(sp)
        s_splits[sess.session_id].add(sp)
        c_splits[r.checksum].add(sp)

    for pid, sps in p_splits.items():
        if len(sps) > 1:
            errors.append(f"Signer overlap detected: participant {pid} appears in {sorted(sps)}")
    for sid, sps in s_splits.items():
        if len(sps) > 1:
            errors.append(f"Session overlap detected: session {sid} appears in {sorted(sps)}")
    for chk, sps in c_splits.items():
        if len(sps) > 1:
            errors.append(f"Duplicate recording checksum {chk} crosses splits {sorted(sps)}")
    return errors
