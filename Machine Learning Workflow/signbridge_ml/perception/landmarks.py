import logging
from dataclasses import dataclass
from itertools import permutations
from math import hypot
from pathlib import Path
from threading import Lock
from typing import Literal, Protocol

from numpy.typing import NDArray
from pydantic import BaseModel, Field

log = logging.getLogger("uvicorn.error")


class Landmark(BaseModel):
    x: float = Field(allow_inf_nan=False)
    y: float = Field(allow_inf_nan=False)
    z: float = Field(allow_inf_nan=False)


class Hand(BaseModel):
    points: tuple[Landmark, ...] = Field(min_length=21, max_length=21)
    handedness: str | None = None
    score: float | None = Field(default=None, ge=0, le=1)
    track_id: int | None = None
    track_status: Literal["new", "tracked"] | None = None


class HandTrackObservation(BaseModel):
    track_id: int
    sequence: int
    timestamp_ms: int
    handedness: str | None = None
    points: tuple[Landmark, ...] | None = None
    score: float | None = Field(default=None, ge=0, le=1)
    status: Literal["new", "tracked", "missing", "lost"]


@dataclass(frozen=True)
class LandmarkResult:
    status: Literal["disabled", "unavailable", "ok"]
    hands: tuple[Hand, ...] = ()
    tracks: tuple[HandTrackObservation, ...] = ()


class HandExtractor(Protocol):
    def extract(self, rgb: NDArray) -> LandmarkResult: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class NoLandmarks:
    status: Literal["disabled", "unavailable"] = "disabled"

    def extract(self, rgb: NDArray) -> LandmarkResult:
        return LandmarkResult(self.status)

    def close(self) -> None:
        pass


class MediaPipeHands:
    def __init__(self, module, detector) -> None:
        self._module = module
        self._detector = detector
        self._lock = Lock()

    @classmethod
    def open(cls, path: Path, detection: float, presence: float) -> "MediaPipeHands":
        import mediapipe as mp

        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path), delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=detection,
            min_hand_presence_confidence=presence,
        )
        return cls(mp, vision.HandLandmarker.create_from_options(options))

    def extract(self, rgb: NDArray) -> LandmarkResult:
        try:
            if (getattr(rgb, "ndim", None) != 3 or rgb.shape[2] != 3
                    or getattr(getattr(rgb, "dtype", None), "name", None) != "uint8" or not rgb.size):
                return LandmarkResult("unavailable")
            image = self._module.Image(image_format=self._module.ImageFormat.SRGB, data=rgb)
            with self._lock:
                result = self._detector.detect(image)
            hands = []
            for index, points in enumerate(result.hand_landmarks[:2]):
                categories = result.handedness[index] if index < len(result.handedness) else []
                category = categories[0] if categories else None
                hands.append(Hand(
                    points=tuple(Landmark(x=p.x, y=p.y, z=p.z) for p in points),
                    handedness=category.category_name if category else None,
                    score=category.score if category else None,
                ))
            return LandmarkResult("ok", tuple(hands))
        except Exception as exc:
            log.warning("signbridge_landmarks_failed error_type=%s", type(exc).__name__)
            return LandmarkResult("unavailable")

    def close(self) -> None:
        with self._lock:
            self._detector.close()


@dataclass
class _Track:
    track_id: int
    hand: Hand
    timestamp_ms: int
    missed: int = 0
    previous_hand: Hand | None = None
    previous_timestamp_ms: int | None = None


class HandTracker:
    """Small, session-local landmark association tracker for at most two hands."""

    def __init__(self, timeout_ms: int = 600, max_gap_ms: int = 1000) -> None:
        if timeout_ms <= 0 or max_gap_ms < timeout_ms:
            raise ValueError("tracking gaps must be positive and max_gap_ms >= timeout_ms")
        self.timeout_ms = timeout_ms
        self.max_gap_ms = max_gap_ms
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1
        self._last_timestamp: int | None = None
        self._last_sequence: int | None = None

    @staticmethod
    def _cost(track: _Track, current: Hand, timestamp_ms: int) -> float:
        previous = track.hand.points[0]
        predicted_x, predicted_y = previous.x, previous.y
        if track.previous_hand is not None and track.previous_timestamp_ms is not None:
            previous_timestamp = track.previous_timestamp_ms
            interval = track.timestamp_ms - previous_timestamp
            horizon = timestamp_ms - track.timestamp_ms
            if interval > 0:
                old = track.previous_hand.points[0]
                ratio = min(horizon / interval, 2.0)
                predicted_x += (previous.x - old.x) * ratio
                predicted_y += (previous.y - old.y) * ratio
        current_wrist = current.points[0]
        distance = hypot(predicted_x - current_wrist.x, predicted_y - current_wrist.y)
        # Handedness is a weak cue; wrist continuity remains the main signal.
        if track.hand.handedness and current.handedness and track.hand.handedness != current.handedness:
            distance += 0.12
        return distance

    def reset(self) -> None:
        self._tracks.clear()
        self._last_timestamp = None
        self._last_sequence = None

    def update(self, result: LandmarkResult, sequence: int, timestamp_ms: int) -> LandmarkResult:
        if sequence < 0 or timestamp_ms < 0:
            raise ValueError("sequence and timestamp must be non-negative")
        reset_hands: tuple[tuple[int, Hand], ...] = ()
        if self._last_timestamp is not None and (
            timestamp_ms <= self._last_timestamp or timestamp_ms - self._last_timestamp > self.max_gap_ms
            or sequence <= self._last_sequence
        ):
            reset_hands = tuple((track_id, track.hand) for track_id, track in self._tracks.items())
            self._tracks.clear()
        self._last_timestamp = timestamp_ms
        self._last_sequence = sequence
        reset_observations = tuple(HandTrackObservation(
            track_id=track_id, sequence=sequence, timestamp_ms=timestamp_ms,
            handedness=hand.handedness, score=hand.score, status="lost",
        ) for track_id, hand in reset_hands)
        if result.status != "ok":
            return LandmarkResult(result.status, result.hands, reset_observations)

        hands = result.hands[:2]
        expired_tracks = {
            track_id for track_id, track in self._tracks.items()
            if timestamp_ms - track.timestamp_ms > self.timeout_ms
        }
        expired_hands = {track_id: self._tracks[track_id].hand for track_id in expired_tracks}
        for track_id in expired_tracks:
            self._tracks.pop(track_id, None)
        track_ids = sorted(self._tracks)
        best: tuple[float, tuple[int, ...]] = (float("inf"), ())
        for count in range(min(len(track_ids), len(hands)) + 1):
            for chosen_tracks in permutations(track_ids, count):
                for chosen_hands in permutations(range(len(hands)), count):
                    costs = [self._cost(self._tracks[tid], hands[index], timestamp_ms)
                             for tid, index in zip(chosen_tracks, chosen_hands)]
                    if any(cost > 0.35 for cost in costs):
                        continue
                    assignment = tuple(zip(chosen_tracks, chosen_hands))
                    total = sum(costs) + (len(hands) - count) * 0.36
                    if total < best[0]:
                        best = total, assignment

        assigned = dict(best[1])
        observations: list[HandTrackObservation] = list(reset_observations)
        updated: list[Hand] = []
        for index, hand in enumerate(hands):
            track_id = next((tid for tid, hand_index in assigned.items() if hand_index == index), None)
            status: Literal["new", "tracked"]
            if track_id is None:
                if len(self._tracks) >= 2:
                    candidates = [tid for tid in self._tracks if tid not in assigned]
                    evicted = min(candidates, key=lambda tid: self._tracks[tid].timestamp_ms)
                    old = self._tracks.pop(evicted)
                    observations.append(HandTrackObservation(
                        track_id=evicted, sequence=sequence, timestamp_ms=timestamp_ms,
                        handedness=old.hand.handedness, score=old.hand.score, status="lost",
                    ))
                track_id, status = self._next_id, "new"
                self._next_id += 1
            else:
                status = "tracked"
            tracked_hand = hand.model_copy(update={"track_id": track_id, "track_status": status})
            updated.append(tracked_hand)
            previous_track = self._tracks.get(track_id)
            self._tracks[track_id] = _Track(
                track_id, tracked_hand, timestamp_ms, 0,
                previous_track.hand if previous_track else None,
                previous_track.timestamp_ms if previous_track else None,
            )
            observations.append(HandTrackObservation(
                track_id=track_id, sequence=sequence, timestamp_ms=timestamp_ms,
                handedness=hand.handedness, points=hand.points, score=hand.score, status=status,
            ))

        for track_id in track_ids:
            if track_id in assigned or track_id not in self._tracks:
                continue
            track = self._tracks[track_id]
            track.missed += 1
            elapsed = timestamp_ms - track.timestamp_ms
            is_expired = elapsed > self.timeout_ms
            observations.append(HandTrackObservation(
                track_id=track_id, sequence=sequence, timestamp_ms=timestamp_ms,
                handedness=track.hand.handedness, points=None, score=track.hand.score,
                status="lost" if is_expired else "missing",
            ))
            if is_expired:
                self._tracks.pop(track_id, None)

        for track_id in sorted(expired_tracks):
            observations.append(HandTrackObservation(
                track_id=track_id, sequence=sequence, timestamp_ms=timestamp_ms,
                handedness=expired_hands[track_id].handedness,
                score=expired_hands[track_id].score, status="lost",
            ))

        return LandmarkResult("ok", tuple(updated), tuple(observations))


def load_landmarks(model_path: Path | None, detection: float, presence: float) -> HandExtractor:
    if model_path is None:
        return NoLandmarks()
    try:
        return MediaPipeHands.open(model_path, detection, presence)
    except Exception as exc:
        log.warning("signbridge_landmarks_unavailable error_type=%s", type(exc).__name__)
        return NoLandmarks("unavailable")
