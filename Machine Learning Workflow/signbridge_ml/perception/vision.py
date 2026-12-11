from dataclasses import dataclass, field, replace
from io import BytesIO
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError

from signbridge_ml.perception.landmarks import HandExtractor, HandTracker, LandmarkResult, NoLandmarks
from signbridge_ml.perception.faces import FaceExtractor, FaceLandmarkResult, FaceTracker, NoFaceLandmarks
from signbridge_ml.perception.pose import NoPoseLandmarks, PoseExtractor, PoseResult, PoseTracker, pose_geometric_features


MAX_FRAME_BYTES = 64 * 1024


class InvalidVisionInput(Exception):
    pass


@dataclass(frozen=True)
class CameraFrame:
    data: bytes
    content_type: str
    sequence: int
    timestamp_ms: int
    source_id: str | None = None


@dataclass(frozen=True)
class ModelInput:
    max_side: int = 224
    color: Literal["rgb", "bgr"] = "rgb"
    normalize: bool = True
    rotation: Literal[0, 90, 180, 270] = 0


@dataclass(frozen=True)
class PreparedFrame:
    pixels: NDArray
    sequence: int
    timestamp_ms: int
    source_width: int
    source_height: int
    model_input: ModelInput
    landmarks: LandmarkResult
    preprocessing_ms: float
    landmark_ms: float
    faces: FaceLandmarkResult = field(default_factory=lambda: FaceLandmarkResult("disabled"))
    face_landmark_ms: float = 0.0
    poses: PoseResult = field(default_factory=lambda: PoseResult("disabled"))
    pose_landmark_ms: float = 0.0
    source_id: str | None = None

    @property
    def width(self) -> int:
        return self.pixels.shape[1]

    @property
    def height(self) -> int:
        return self.pixels.shape[0]


@dataclass(frozen=True)
class VideoMetadata:
    fps: float
    frame_count: int
    duration_seconds: float


@dataclass(frozen=True)
class SignInput:
    frames: tuple[PreparedFrame, ...]
    video: VideoMetadata | None = None

    @property
    def latest(self) -> PreparedFrame:
        return self.frames[-1]


@dataclass(frozen=True)
class VisionProcessor:
    model_input: ModelInput = field(default_factory=ModelInput)
    landmarks: HandExtractor = field(default_factory=NoLandmarks)
    max_pixels: int = 2_073_600
    max_video_frames: int = 240
    max_video_seconds: float = 15
    max_video_samples: int = 12
    sample_fps: float = 4
    max_video_bytes: int = 10 * 1024 * 1024
    hand_tracking_timeout_ms: int = 600
    hand_tracking_max_gap_ms: int = 1000
    face_tracking_timeout_ms: int = 1000
    face_tracking_max_gap_ms: int = 1500
    face_landmarks: FaceExtractor = field(default_factory=NoFaceLandmarks)
    pose_landmarks: PoseExtractor = field(default_factory=NoPoseLandmarks)
    pose_tracking_timeout_ms: int = 1000
    pose_tracking_max_gap_ms: int = 1500

    def validate_dimensions(self, width: int, height: int) -> None:
        if min(width, height) < 16 or max(width, height) > 4096 or width * height > self.max_pixels:
            raise InvalidVisionInput("Image or video dimensions exceed processing limits")

    def prepare(
        self, bgr: NDArray, sequence: int, timestamp_ms: int, started: float,
        source_id: str | None = None,
    ) -> PreparedFrame:
        height, width = bgr.shape[:2]
        self.validate_dimensions(width, height)
        source_width, source_height = width, height
        rotation = self.model_input.rotation
        if rotation:
            bgr = cv2.rotate(bgr, {
                90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE,
            }[rotation])
        height, width = bgr.shape[:2]
        scale = min(1, self.model_input.max_side / max(height, width))
        if scale < 1:
            bgr = cv2.resize(bgr, (max(1, round(width * scale)), max(1, round(height * scale))),
                             interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pixels = rgb if self.model_input.color == "rgb" else bgr
        if self.model_input.normalize:
            pixels = pixels.astype(np.float32)
            pixels *= 1 / 255
        pixels.setflags(write=False)
        before_hands = perf_counter()
        hands = self.landmarks.extract(rgb)
        after_hands = perf_counter()
        faces = self.face_landmarks.extract(rgb)
        after_faces = perf_counter()
        poses = self.pose_landmarks.extract(rgb)
        poses = PoseResult(poses.status, tuple(
            replace(pose, geometry=pose.geometry or pose_geometric_features(pose))
            for pose in poses.poses
        ), poses.tracks)
        return PreparedFrame(
            pixels, sequence, timestamp_ms, source_width, source_height,
            self.model_input, hands, (before_hands - started) * 1000, (after_hands - before_hands) * 1000,
            faces, (after_faces - after_hands) * 1000,
            poses, (perf_counter() - after_faces) * 1000, source_id,
        )

    def image(self, frame: CameraFrame) -> PreparedFrame:
        started = perf_counter()
        if not 0 < len(frame.data) <= MAX_FRAME_BYTES:
            raise InvalidVisionInput("Camera frame exceeds the size limit or is empty")
        expected = {"image/jpeg": "JPEG", "image/png": "PNG"}.get(frame.content_type)
        if expected is None:
            raise InvalidVisionInput("Unsupported image format")
        if expected == "JPEG" and not frame.data.endswith(b"\xff\xd9"):
            raise InvalidVisionInput("Corrupted camera frame")
        try:
            with Image.open(BytesIO(frame.data), formats=[expected]) as header:
                self.validate_dimensions(*header.size)
                header.verify()
            image = cv2.imdecode(np.frombuffer(frame.data, dtype=np.uint8),
                                 cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        except (UnidentifiedImageError, Image.DecompressionBombError, SyntaxError, OSError, ValueError, cv2.error):
            raise InvalidVisionInput("Corrupted camera frame") from None
        if image is None:
            raise InvalidVisionInput("Corrupted camera frame")
        return self.prepare(image, frame.sequence, frame.timestamp_ms, started, frame.source_id)

    def video(self, path: Path, deadline: float, source_id: str | None = None) -> SignInput:
        if path.suffix not in {".mp4", ".webm"} or not 0 < path.stat().st_size <= self.max_video_bytes:
            raise InvalidVisionInput("Unsupported video format or size")
        try:
            return self._read_video(path, deadline, source_id or path.stem)
        except cv2.error:
            raise InvalidVisionInput("Invalid video or unsupported codec") from None

    def _read_video(self, path: Path, deadline: float, source_id: str | None = None) -> SignInput:
        if perf_counter() >= deadline:
            raise TimeoutError
        capture = cv2.VideoCapture()
        try:
            opened = capture.open(str(path), cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 1500,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, 1500,
                cv2.CAP_PROP_N_THREADS, 1,
            ])
            if not opened:
                raise InvalidVisionInput("Invalid video or unsupported codec")
            capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
            fps = capture.get(cv2.CAP_PROP_FPS)
            count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
            height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
            if not all(isfinite(value) for value in (fps, count, width, height)) or not 0 < fps <= 120:
                raise InvalidVisionInput("Invalid video metadata")
            self.validate_dimensions(int(width), int(height))
            if count > self.max_video_frames:
                raise InvalidVisionInput("Video frame count exceeds processing limits")

            frames = []
            next_sample = 0.0
            step = max(1 / self.sample_fps, 1 / fps)
            frame_count = 0
            first_position_ms = None
            previous_position_ms = None
            previous_seconds = None
            use_presentation_timestamps = True
            while True:
                started = perf_counter()
                if started >= deadline:
                    raise TimeoutError
                ok, frame = capture.read()
                if not ok:
                    break
                self.validate_dimensions(frame.shape[1], frame.shape[0])

                position_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                timestamp_valid = isfinite(position_ms) and position_ms >= 0
                if previous_position_ms is not None:
                    timestamp_valid = timestamp_valid and position_ms > previous_position_ms
                if use_presentation_timestamps and timestamp_valid:
                    if first_position_ms is None:
                        first_position_ms = position_ms
                    seconds = (position_ms - first_position_ms) / 1000
                    previous_position_ms = position_ms
                else:
                    # Some backends report a missing or repeated position. Fall back to
                    # nominal-FPS timing and keep the sequence strictly ordered.
                    use_presentation_timestamps = False
                    seconds = frame_count / fps
                    if previous_seconds is not None:
                        seconds = max(seconds, previous_seconds + 1 / fps)

                if frame_count >= self.max_video_frames or seconds >= self.max_video_seconds:
                    raise InvalidVisionInput("Video duration or frame count exceeds processing limits")
                if len(frames) < self.max_video_samples and seconds + 1e-9 >= next_sample:
                    frames.append(self.prepare(frame, frame_count, round(seconds * 1000), started, source_id))
                    next_sample += step
                    while next_sample <= seconds + 1e-9:
                        next_sample += step
                previous_seconds = seconds
                frame_count += 1
            if not frames or count > frame_count:
                raise InvalidVisionInput("Video is empty, corrupted, or uses an unsupported codec")
            duration_seconds = previous_seconds + 1 / fps
            if duration_seconds > self.max_video_seconds + 1e-9:
                raise InvalidVisionInput("Video duration exceeds processing limits")
            tracker = HandTracker(self.hand_tracking_timeout_ms, self.hand_tracking_max_gap_ms)
            face_tracker = FaceTracker(self.face_tracking_timeout_ms, self.face_tracking_max_gap_ms)
            pose_tracker = PoseTracker(self.pose_tracking_timeout_ms, self.pose_tracking_max_gap_ms)
            frames = [
                PreparedFrame(
                    frame.pixels, frame.sequence, frame.timestamp_ms, frame.source_width, frame.source_height,
                    frame.model_input,
                    tracker.update(frame.landmarks, frame.sequence, frame.timestamp_ms),
                    frame.preprocessing_ms, frame.landmark_ms,
                    face_tracker.update(frame.faces, frame.sequence, frame.timestamp_ms), frame.face_landmark_ms,
                    pose_tracker.update(frame.poses, frame.sequence, frame.timestamp_ms), frame.pose_landmark_ms,
                    frame.source_id,
                )
                for frame in frames
            ]
            return SignInput(tuple(frames), VideoMetadata(fps, frame_count, duration_seconds))
        finally:
            capture.release()
