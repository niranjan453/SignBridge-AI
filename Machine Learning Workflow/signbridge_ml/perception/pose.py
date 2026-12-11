"""MediaPipe pose landmarks, geometric features, and temporary clip-local tracks.

Pose coordinates are measurements, not sign labels or signer identities.
Image-normalized landmarks and model world landmarks stay in separate fields.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, replace
from math import acos, atan2, degrees, hypot, isfinite, sqrt
from pathlib import Path
from threading import Lock
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

log = logging.getLogger("uvicorn.error")
POSE_LANDMARKER_SHA256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

POSE_LANDMARK_NAMES = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner",
    "right_eye", "right_eye_outer", "left_ear", "right_ear", "mouth_left",
    "mouth_right", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index",
    "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_foot_index", "right_foot_index",
)
UPPER_BODY_NAMES = (
    "nose", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
)
_UPPER_TRACK_INDICES = (0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24)


@dataclass(frozen=True)
class PoseLandmark:
    """One model point: normalized image coords, derived pixels, separate world coords."""

    index: int
    name: str
    image_x: float | None
    image_y: float | None
    image_z: float | None
    pixel_x: float | None
    pixel_y: float | None
    visibility: float | None
    presence: float | None
    world_x_m: float | None
    world_y_m: float | None
    world_z_m: float | None
    valid: bool
    in_frame: bool


@dataclass(frozen=True)
class PoseTrackObservation:
    track_id: int
    sequence: int
    timestamp_ms: int
    status: Literal["new", "tracked", "reappeared", "missing", "lost"]
    bbox_normalized: tuple[float, float, float, float] | None


@dataclass(frozen=True)
class PoseDetection:
    landmarks: tuple[PoseLandmark, ...]
    image_width: int
    image_height: int
    bbox_normalized: tuple[float, float, float, float] | None
    quality: dict[str, int | float | bool | None]
    track_id: int | None = None
    track_status: Literal["new", "tracked", "reappeared"] | None = None
    geometry: dict[str, float | bool | None] | None = None
    movement: dict[str, float | bool | None] | None = None


@dataclass(frozen=True)
class PoseResult:
    status: Literal["disabled", "unavailable", "ok"]
    poses: tuple[PoseDetection, ...] = ()
    tracks: tuple[PoseTrackObservation, ...] = ()


class PoseExtractor(Protocol):
    def extract(self, rgb: NDArray) -> PoseResult: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class NoPoseLandmarks:
    status: Literal["disabled", "unavailable"] = "disabled"

    def extract(self, rgb: NDArray) -> PoseResult:
        return PoseResult(self.status)

    def close(self) -> None:
        pass


def _finite_float(value: object) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if isfinite(parsed) else None


class MediaPipePoseLandmarker:
    """CPU Pose Landmarker in IMAGE mode; temporal association is in PoseTracker."""

    def __init__(self, module, detector) -> None:
        self._module = module
        self._detector = detector
        self._lock = Lock()

    @classmethod
    def open(cls, path: Path, detection: float = 0.5, presence: float = 0.5,
             tracking: float = 0.5, num_poses: int = 1) -> "MediaPipePoseLandmarker":
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Pose Landmarker asset missing or empty: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != POSE_LANDMARKER_SHA256:
            raise ValueError(f"Unexpected Pose Landmarker asset SHA-256: {digest}")
        import mediapipe as mp

        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(path), delegate=mp.tasks.BaseOptions.Delegate.CPU,
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_poses=num_poses,
            min_pose_detection_confidence=detection,
            min_pose_presence_confidence=presence,
            min_tracking_confidence=tracking,
            output_segmentation_masks=False,
        )
        return cls(mp, mp.tasks.vision.PoseLandmarker.create_from_options(options))

    def extract(self, rgb: NDArray) -> PoseResult:
        if (getattr(rgb, "ndim", None) != 3 or rgb.shape[2] != 3
                or getattr(getattr(rgb, "dtype", None), "name", None) != "uint8" or not rgb.size):
            return PoseResult("unavailable")
        height, width = rgb.shape[:2]
        try:
            image = self._module.Image(
                image_format=self._module.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb),
            )
            with self._lock:
                result = self._detector.detect(image)
            world_poses = result.pose_world_landmarks or []
            detections = []
            for pose_index, raw_landmarks in enumerate(result.pose_landmarks or []):
                raw_world = world_poses[pose_index] if pose_index < len(world_poses) else ()
                landmarks = []
                for index, raw in enumerate(raw_landmarks):
                    x, y, z = (_finite_float(getattr(raw, key, None)) for key in ("x", "y", "z"))
                    visibility = _finite_float(getattr(raw, "visibility", None))
                    presence = _finite_float(getattr(raw, "presence", None))
                    world = raw_world[index] if index < len(raw_world) else None
                    wx, wy, wz = (
                        _finite_float(getattr(world, key, None)) if world is not None else None
                        for key in ("x", "y", "z")
                    )
                    valid = x is not None and y is not None and z is not None
                    in_frame = bool(valid and 0 <= x <= 1 and 0 <= y <= 1)
                    landmarks.append(PoseLandmark(
                        index=index,
                        name=POSE_LANDMARK_NAMES[index] if index < len(POSE_LANDMARK_NAMES) else f"landmark_{index}",
                        image_x=x, image_y=y, image_z=z,
                        pixel_x=x * width if x is not None else None,
                        pixel_y=y * height if y is not None else None,
                        visibility=visibility, presence=presence,
                        world_x_m=wx, world_y_m=wy, world_z_m=wz,
                        valid=valid, in_frame=in_frame,
                    ))
                valid_points = [p for p in landmarks if p.valid]
                upper_points = [landmarks[i] for i in _UPPER_TRACK_INDICES if i < len(landmarks) and landmarks[i].valid]
                bbox_points = upper_points if len(upper_points) >= 2 else valid_points
                bbox = None
                if bbox_points:
                    xs = [p.image_x for p in bbox_points if p.image_x is not None]
                    ys = [p.image_y for p in bbox_points if p.image_y is not None]
                    if xs and ys:
                        bbox = (min(xs), min(ys), max(xs), max(ys))
                visible = [p.visibility for p in landmarks if p.visibility is not None]
                invalid_visibility = sum(value < 0 or value > 1 for value in visible)
                presence_values = [p.presence for p in landmarks if p.presence is not None]
                invalid_presence = sum(value < 0 or value > 1 for value in presence_values)
                detections.append(PoseDetection(
                    landmarks=tuple(landmarks), image_width=width, image_height=height,
                    bbox_normalized=bbox,
                    quality={
                        "landmark_count": len(landmarks),
                        "expected_landmark_count": len(landmarks) == 33,
                        "finite_landmark_count": len(valid_points),
                        "invalid_landmark_count": len(landmarks) - len(valid_points),
                        "in_frame_landmark_count": sum(p.in_frame for p in landmarks),
                        "visibility_available_count": len(visible),
                        "invalid_visibility_count": invalid_visibility,
                        "invalid_presence_count": invalid_presence,
                        "mean_visibility": sum(visible) / len(visible) if visible else None,
                        "low_visibility_count": sum(value < 0.5 for value in visible),
                        "bbox_available": bbox is not None,
                        "pose_index": pose_index,
                    },
                ))
            return PoseResult("ok", tuple(detections))
        except Exception as exc:
            log.warning("signbridge_pose_landmarks_failed error_type=%s", type(exc).__name__)
            return PoseResult("unavailable")

    def close(self) -> None:
        with self._lock:
            self._detector.close()


def _usable(pose: PoseDetection, name: str, min_visibility: float) -> PoseLandmark | None:
    by_name = {point.name: point for point in pose.landmarks}
    point = by_name.get(name)
    if point is None or not point.valid:
        return None
    if point.visibility is None or not 0 <= point.visibility <= 1 or point.visibility < min_visibility:
        return None
    if point.presence is not None and (not 0 <= point.presence <= 1 or point.presence < min_visibility):
        return None
    return point


def _dist2(a: PoseLandmark | None, b: PoseLandmark | None) -> float | None:
    if a is None or b is None or a.pixel_x is None or a.pixel_y is None or b.pixel_x is None or b.pixel_y is None:
        return None
    return hypot(a.pixel_x - b.pixel_x, a.pixel_y - b.pixel_y)


def _dist3(a: PoseLandmark | None, b: PoseLandmark | None) -> float | None:
    if a is None or b is None:
        return None
    av = (a.world_x_m, a.world_y_m, a.world_z_m)
    bv = (b.world_x_m, b.world_y_m, b.world_z_m)
    if any(v is None for v in (*av, *bv)):
        return None
    return sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(av, bv)))


def _angle2(a: PoseLandmark | None, b: PoseLandmark | None, c: PoseLandmark | None) -> float | None:
    if any(point is None for point in (a, b, c)):
        return None
    assert a is not None and b is not None and c is not None
    if any(point.pixel_x is None or point.pixel_y is None for point in (a, b, c)):
        return None
    va = (a.pixel_x - b.pixel_x, a.pixel_y - b.pixel_y)
    vc = (c.pixel_x - b.pixel_x, c.pixel_y - b.pixel_y)
    la, lc = hypot(*va), hypot(*vc)
    if la <= 1e-9 or lc <= 1e-9:
        return None
    cosine = max(-1.0, min(1.0, (va[0] * vc[0] + va[1] * vc[1]) / (la * lc)))
    return degrees(acos(cosine))


def _angle3(a: PoseLandmark | None, b: PoseLandmark | None, c: PoseLandmark | None) -> float | None:
    if any(point is None for point in (a, b, c)):
        return None
    assert a is not None and b is not None and c is not None
    av = (a.world_x_m, a.world_y_m, a.world_z_m)
    bv = (b.world_x_m, b.world_y_m, b.world_z_m)
    cv = (c.world_x_m, c.world_y_m, c.world_z_m)
    if any(value is None for value in (*av, *bv, *cv)):
        return None
    va = tuple(float(x) - float(y) for x, y in zip(av, bv))
    vc = tuple(float(x) - float(y) for x, y in zip(cv, bv))
    la, lc = sqrt(sum(v * v for v in va)), sqrt(sum(v * v for v in vc))
    if la <= 1e-9 or lc <= 1e-9:
        return None
    cosine = max(-1.0, min(1.0, sum(x * y for x, y in zip(va, vc)) / (la * lc)))
    return degrees(acos(cosine))


def pose_geometric_features(pose: PoseDetection, min_visibility: float = 0.5) -> dict[str, float | bool | None]:
    """Scale-relative 2D geometry plus explicitly separate model-world measurements."""
    points = {name: _usable(pose, name, min_visibility) for name in POSE_LANDMARK_NAMES}
    left_shoulder, right_shoulder = points["left_shoulder"], points["right_shoulder"]
    left_hip, right_hip = points["left_hip"], points["right_hip"]
    shoulder_width = _dist2(left_shoulder, right_shoulder)
    diag = hypot(pose.image_width, pose.image_height)
    shoulder_mid = None
    if left_shoulder and right_shoulder and left_shoulder.pixel_x is not None and right_shoulder.pixel_x is not None:
        shoulder_mid = (
            (left_shoulder.pixel_x + right_shoulder.pixel_x) / 2,
            (left_shoulder.pixel_y + right_shoulder.pixel_y) / 2,
        )
    hip_mid = None
    if left_hip and right_hip and left_hip.pixel_x is not None and right_hip.pixel_x is not None:
        hip_mid = ((left_hip.pixel_x + right_hip.pixel_x) / 2,
                   (left_hip.pixel_y + right_hip.pixel_y) / 2)

    def ratio(distance: float | None) -> float | None:
        return distance / shoulder_width if distance is not None and shoulder_width and shoulder_width > 1e-6 else None

    def midpoint_world(a: PoseLandmark | None, b: PoseLandmark | None) -> tuple[float, float, float] | None:
        if a is None or b is None:
            return None
        av = (a.world_x_m, a.world_y_m, a.world_z_m)
        bv = (b.world_x_m, b.world_y_m, b.world_z_m)
        if any(v is None for v in (*av, *bv)):
            return None
        return tuple((float(x) + float(y)) / 2 for x, y in zip(av, bv))

    shoulder_world = midpoint_world(left_shoulder, right_shoulder)
    hip_world = midpoint_world(left_hip, right_hip)
    shoulder_line = None
    if left_shoulder and right_shoulder and left_shoulder.pixel_x is not None and right_shoulder.pixel_x is not None:
        shoulder_line = degrees(atan2(
            right_shoulder.pixel_y - left_shoulder.pixel_y,
            right_shoulder.pixel_x - left_shoulder.pixel_x,
        ))
    torso_inclination = None
    if shoulder_mid and hip_mid:
        torso_inclination = degrees(atan2(
            hip_mid[0] - shoulder_mid[0], hip_mid[1] - shoulder_mid[1],
        ))

    features: dict[str, float | bool | None] = {
        "min_visibility_threshold": min_visibility,
        "shoulder_midpoint_image_x": shoulder_mid[0] / pose.image_width if shoulder_mid else None,
        "shoulder_midpoint_image_y": shoulder_mid[1] / pose.image_height if shoulder_mid else None,
        "shoulder_width_px": shoulder_width,
        "shoulder_width_image_diagonal_fraction": shoulder_width / diag if shoulder_width is not None and diag else None,
        "shoulder_line_orientation_image_degrees": shoulder_line,
        "shoulder_height_difference_image_fraction": (
            (right_shoulder.pixel_y - left_shoulder.pixel_y) / pose.image_height
            if left_shoulder and right_shoulder and left_shoulder.pixel_y is not None and right_shoulder.pixel_y is not None else None
        ),
        "torso_length_image_px": hypot(hip_mid[0] - shoulder_mid[0], hip_mid[1] - shoulder_mid[1])
        if shoulder_mid and hip_mid else None,
        "torso_inclination_image_degrees": torso_inclination,
        "torso_center_x_image": ((shoulder_mid[0] + hip_mid[0]) / 2 / pose.image_width) if shoulder_mid and hip_mid else None,
        "torso_center_y_image": ((shoulder_mid[1] + hip_mid[1]) / 2 / pose.image_height) if shoulder_mid and hip_mid else None,
        "shoulder_width_world_m": _dist3(left_shoulder, right_shoulder),
        "torso_length_world_m": (
            sqrt(sum((x - y) ** 2 for x, y in zip(shoulder_world, hip_world)))
            if shoulder_world and hip_world else None
        ),
        "shoulder_pair_valid": shoulder_width is not None and shoulder_width > 0,
        "torso_pair_valid": shoulder_mid is not None and hip_mid is not None,
    }
    for side in ("left", "right"):
        shoulder, elbow, wrist = points[f"{side}_shoulder"], points[f"{side}_elbow"], points[f"{side}_wrist"]
        upper = _dist2(shoulder, elbow)
        forearm = _dist2(elbow, wrist)
        features[f"{side}_upper_arm_px"] = upper
        features[f"{side}_forearm_px"] = forearm
        features[f"{side}_upper_arm_shoulder_width_ratio"] = ratio(upper)
        features[f"{side}_forearm_shoulder_width_ratio"] = ratio(forearm)
        features[f"{side}_elbow_angle_image_degrees"] = _angle2(shoulder, elbow, wrist)
        features[f"{side}_upper_arm_world_m"] = _dist3(shoulder, elbow)
        features[f"{side}_forearm_world_m"] = _dist3(elbow, wrist)
        features[f"{side}_elbow_angle_world_degrees"] = _angle3(shoulder, elbow, wrist)
    nose = points["nose"]
    features["head_to_shoulder_x_shoulder_width"] = (
        (nose.pixel_x - shoulder_mid[0]) / shoulder_width
        if nose and nose.pixel_x is not None and shoulder_mid and shoulder_width and shoulder_width > 1e-6 else None
    )
    features["head_to_shoulder_y_shoulder_width"] = (
        (nose.pixel_y - shoulder_mid[1]) / shoulder_width
        if nose and nose.pixel_y is not None and shoulder_mid and shoulder_width and shoulder_width > 1e-6 else None
    )
    for name in UPPER_BODY_NAMES:
        point = points[name]
        features[f"{name}_body_relative_x_shoulder_width"] = (
            (point.pixel_x - shoulder_mid[0]) / shoulder_width
            if point and point.pixel_x is not None and shoulder_mid and shoulder_width and shoulder_width > 1e-6 else None
        )
        features[f"{name}_body_relative_y_shoulder_width"] = (
            (point.pixel_y - shoulder_mid[1]) / shoulder_width
            if point and point.pixel_y is not None and shoulder_mid and shoulder_width and shoulder_width > 1e-6 else None
        )
    features["upper_body_feature_valid"] = shoulder_width is not None and shoulder_width > 1e-6
    return features


def pose_movement_features(current: PoseDetection, previous: PoseDetection | None,
                           delta_timestamp_ms: int | None) -> dict[str, float | bool | None]:
    """Per-track 2D displacement divided by current shoulder width; no sign semantics."""
    output: dict[str, float | bool | None] = {"delta_timestamp_ms": delta_timestamp_ms}
    for name in ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist"):
        output[f"{name}_displacement_shoulder_width"] = None
        output[f"{name}_velocity_shoulder_width_per_second"] = None
    output["shoulder_midpoint_displacement_shoulder_width"] = None
    output["torso_center_displacement_shoulder_width"] = None
    if previous is None or delta_timestamp_ms is None or delta_timestamp_ms <= 0:
        output["movement_valid"] = False
        return output
    scale = (current.geometry or {}).get("shoulder_width_px")
    scale = float(scale) if scale is not None and float(scale) > 1e-6 else None
    if scale is None:
        output["movement_valid"] = False
        return output
    previous_points = {name: _usable(previous, name, 0.5) for name in POSE_LANDMARK_NAMES}
    current_points = {name: _usable(current, name, 0.5) for name in POSE_LANDMARK_NAMES}
    valid_count = 0
    for name in ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist"):
        a, b = previous_points.get(name), current_points.get(name)
        distance = _dist2(a, b)
        if distance is not None:
            normalized = distance / scale
            output[f"{name}_displacement_shoulder_width"] = normalized
            output[f"{name}_velocity_shoulder_width_per_second"] = normalized / (delta_timestamp_ms / 1000)
            valid_count += 1
    def midpoint(points: dict[str, PoseLandmark], a: str, b: str) -> tuple[float, float] | None:
        left, right = points.get(a), points.get(b)
        if (left is None or right is None or not left.valid or not right.valid
                or left.pixel_x is None or right.pixel_x is None
                or left.pixel_y is None or right.pixel_y is None):
            return None
        return ((left.pixel_x + right.pixel_x) / 2, (left.pixel_y + right.pixel_y) / 2)
    for key, pair_a, pair_b in (
        ("shoulder_midpoint_displacement_shoulder_width", ("left_shoulder", "right_shoulder"), ("left_shoulder", "right_shoulder")),
        ("torso_center_displacement_shoulder_width", ("left_shoulder", "right_shoulder"), ("left_hip", "right_hip")),
    ):
        prev_mid = midpoint(previous_points, *pair_a)
        curr_mid = midpoint(current_points, *pair_b)
        if prev_mid is not None and curr_mid is not None:
            displacement = hypot(curr_mid[0] - prev_mid[0], curr_mid[1] - prev_mid[1]) / scale
            output[key] = displacement
            valid_count += 1
    output["movement_valid"] = valid_count > 0
    return output


@dataclass
class _PoseTrack:
    track_id: int
    pose: PoseDetection
    timestamp_ms: int
    missed: int = 0


class PoseTracker:
    """Greedy within-video bbox tracker; IDs never identify a real signer."""

    def __init__(self, timeout_ms: int = 1000, max_gap_ms: int = 1500) -> None:
        if timeout_ms <= 0 or max_gap_ms < timeout_ms:
            raise ValueError("pose tracking max gap must be >= positive timeout")
        self.timeout_ms = timeout_ms
        self.max_gap_ms = max_gap_ms
        self._tracks: dict[int, _PoseTrack] = {}
        self._next_id = 1
        self._last_timestamp: int | None = None
        self._last_sequence: int | None = None

    @staticmethod
    def _cost(a: PoseDetection, b: PoseDetection) -> float:
        if a.bbox_normalized is None or b.bbox_normalized is None:
            return 1.0
        ax0, ay0, ax1, ay1 = a.bbox_normalized
        bx0, by0, bx1, by1 = b.bbox_normalized
        inter = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(0.0, min(ay1, by1) - max(ay0, by0))
        area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
        area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
        union = area_a + area_b - inter
        iou = inter / union if union > 0 else 0.0
        center_a = ((ax0 + ax1) / 2, (ay0 + ay1) / 2)
        center_b = ((bx0 + bx1) / 2, (by0 + by1) / 2)
        return hypot(center_a[0] - center_b[0], center_a[1] - center_b[1]) + 0.15 * (1 - iou)

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self._last_timestamp = None
        self._last_sequence = None

    def update(self, result: PoseResult, sequence: int, timestamp_ms: int) -> PoseResult:
        if sequence < 0 or timestamp_ms < 0:
            raise ValueError("sequence and timestamp must be non-negative")
        events: list[PoseTrackObservation] = []
        if self._last_timestamp is not None and (
            timestamp_ms <= self._last_timestamp or sequence <= self._last_sequence
            or timestamp_ms - self._last_timestamp > self.max_gap_ms
        ):
            for track_id, track in self._tracks.items():
                events.append(PoseTrackObservation(track_id, sequence, timestamp_ms, "lost", track.pose.bbox_normalized))
            self._tracks.clear()
        self._last_timestamp, self._last_sequence = timestamp_ms, sequence
        expired = [track_id for track_id, track in self._tracks.items()
                   if timestamp_ms - track.timestamp_ms > self.timeout_ms]
        for track_id in expired:
            track = self._tracks.pop(track_id)
            events.append(PoseTrackObservation(track_id, sequence, timestamp_ms, "lost", track.pose.bbox_normalized))
        previous_ids = set(self._tracks)
        candidates = sorted(
            (self._cost(track.pose, pose), track_id, pose_index)
            for track_id, track in self._tracks.items()
            for pose_index, pose in enumerate(result.poses)
        )
        assigned_tracks: set[int] = set()
        assigned_poses: set[int] = set()
        mapping: dict[int, int] = {}
        for cost, track_id, pose_index in candidates:
            if cost > 0.45 or track_id in assigned_tracks or pose_index in assigned_poses:
                continue
            assigned_tracks.add(track_id)
            assigned_poses.add(pose_index)
            mapping[pose_index] = track_id

        poses = []
        for pose_index, pose in enumerate(result.poses if result.status == "ok" else ()):
            track_id = mapping.get(pose_index)
            previous = self._tracks.get(track_id) if track_id is not None else None
            status: Literal["new", "tracked", "reappeared"]
            if track_id is None:
                track_id, status = self._next_id, "new"
                self._next_id += 1
            else:
                status = "reappeared" if previous and previous.missed else "tracked"
            geometry = pose.geometry or pose_geometric_features(pose)
            tracked = replace(pose, track_id=track_id, track_status=status, geometry=geometry)
            delta = timestamp_ms - previous.timestamp_ms if previous is not None else None
            movement = pose_movement_features(tracked, previous.pose if previous else None, delta)
            tracked = replace(tracked, movement=movement)
            self._tracks[track_id] = _PoseTrack(track_id, tracked, timestamp_ms)
            poses.append(tracked)
            events.append(PoseTrackObservation(track_id, sequence, timestamp_ms, status, pose.bbox_normalized))

        for track_id in previous_ids:
            if track_id in assigned_tracks or track_id in mapping.values():
                continue
            track = self._tracks[track_id]
            status = "lost" if timestamp_ms - track.timestamp_ms > self.timeout_ms else "missing"
            events.append(PoseTrackObservation(track_id, sequence, timestamp_ms, status, None))
            if status == "lost":
                self._tracks.pop(track_id, None)
            else:
                track.missed += 1
        return PoseResult(result.status, tuple(poses), tuple(events))


def load_pose_landmarks(path: Path | None, detection: float = 0.5, presence: float = 0.5,
                        tracking: float = 0.5, num_poses: int = 1) -> PoseExtractor:
    if path is None:
        return NoPoseLandmarks()
    try:
        return MediaPipePoseLandmarker.open(path, detection, presence, tracking, num_poses)
    except Exception as exc:
        log.warning("signbridge_pose_landmarks_unavailable error_type=%s", type(exc).__name__)
        return NoPoseLandmarks("unavailable")
