"""Face landmarks, short-lived within-video association, and geometry features.

No identity embeddings or person recognition are produced. MediaPipe Face Landmarker
uses stateless image inference here; `FaceTracker` assigns temporary clip-local IDs.
"""
from __future__ import annotations

import logging
import hashlib
from dataclasses import dataclass, replace
from itertools import combinations
from math import atan2, degrees, hypot, isfinite, sqrt
from pathlib import Path
from threading import Lock
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

log = logging.getLogger("uvicorn.error")
FACE_LANDMARKER_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"

# MediaPipe Face Landmarks Connections indices (468-point mesh topology).
FACE_REGIONS: dict[str, frozenset[int]] = {
    "left_eye": frozenset([249,263,362,373,374,380,381,382,384,385,386,387,388,390,398,466]),
    "right_eye": frozenset([7,33,133,144,145,153,154,155,157,158,159,160,161,163,173,246]),
    "left_eyebrow": frozenset([276,282,283,285,293,295,296,300,334,336]),
    "right_eyebrow": frozenset([46,52,53,55,63,65,66,70,105,107]),
    "lips": frozenset([0,13,14,17,37,39,40,61,78,80,81,82,84,87,88,91,95,146,178,181,185,191,267,269,270,291,308,310,311,312,314,317,318,321,324,375,402,405,409,415]),
    "face_oval": frozenset([10,21,54,58,67,93,103,109,127,132,136,148,149,150,152,162,172,176,234,251,284,288,297,323,332,338,356,361,365,377,378,379,389,397,400,454]),
    "nose": frozenset([1,2,4,5,6,19,45,48,64,94,97,98,115,168,195,197,220,275,278,294,326,327,344,440]),
}

@dataclass(frozen=True)
class FacePoint:
    index: int
    x: float                         # raw normalized model x; never clipped
    y: float                         # raw normalized model y; never clipped
    z: float                         # model-relative z, retained as returned
    pixel_x: float                   # x * inference image width
    pixel_y: float                   # y * inference image height
    regions: tuple[str, ...] = ()

@dataclass(frozen=True)
class FaceTrackObservation:
    track_id: int
    sequence: int
    timestamp_ms: int
    status: Literal["new", "tracked", "reappeared", "missing", "lost"]
    bbox: tuple[float, float, float, float] | None

@dataclass(frozen=True)
class FaceDetection:
    bbox: tuple[float, float, float, float]  # pixel left, top, right, bottom; raw, unclipped
    bbox_normalized: tuple[float, float, float, float]
    landmarks: tuple[FacePoint, ...]
    image_width: int
    image_height: int
    detection_confidence: float | None = None # FaceLandmarker Python result does not expose it
    quality: dict[str, float | int | bool | None] | None = None
    transform_matrix: tuple[tuple[float, ...], ...] | None = None
    head_rotation_degrees: tuple[float, float, float] | None = None # approximate model-frame Euler angles
    track_id: int | None = None
    track_status: Literal["new", "tracked", "reappeared"] | None = None

@dataclass(frozen=True)
class FaceLandmarkResult:
    status: Literal["disabled", "unavailable", "ok"]
    faces: tuple[FaceDetection, ...] = ()
    tracks: tuple[FaceTrackObservation, ...] = ()

class FaceExtractor(Protocol):
    def extract(self, rgb: NDArray) -> FaceLandmarkResult: ...
    def close(self) -> None: ...

@dataclass(frozen=True)
class NoFaceLandmarks:
    status: Literal["disabled", "unavailable"] = "disabled"
    def extract(self, rgb: NDArray) -> FaceLandmarkResult:
        return FaceLandmarkResult(self.status)
    def close(self) -> None:
        pass

class MediaPipeFaceLandmarker:
    """CPU Face Landmarker adapter. Confidence is null because Tasks omits scores."""
    def __init__(self, module, detector) -> None:
        self._module, self._detector, self._lock = module, detector, Lock()

    @classmethod
    def open(cls, path: Path, detection: float = .5, presence: float = .5,
             tracking: float = .5, num_faces: int = 5) -> "MediaPipeFaceLandmarker":
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Face Landmarker asset missing or empty: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != FACE_LANDMARKER_SHA256:
            raise ValueError(f"Unexpected Face Landmarker asset SHA-256: {digest}")
        import mediapipe as mp
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path), delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=num_faces,
            min_face_detection_confidence=detection,
            min_face_presence_confidence=presence,
            min_tracking_confidence=tracking,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )
        return cls(mp, mp.tasks.vision.FaceLandmarker.create_from_options(options))

    @staticmethod
    def _rotation(matrix: np.ndarray) -> tuple[float, float, float] | None:
        if matrix.shape[0] < 3 or matrix.shape[1] < 3 or not np.isfinite(matrix).all():
            return None
        # Approximate ZYX Euler decomposition of the model's canonical-to-face matrix.
        r = matrix[:3, :3].astype(float)
        sy = sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0])
        singular = sy < 1e-8
        if not singular:
            x = atan2(r[2, 1], r[2, 2]); y = atan2(-r[2, 0], sy); z = atan2(r[1, 0], r[0, 0])
        else:
            x = atan2(-r[1, 2], r[1, 1]); y = atan2(-r[2, 0], sy); z = 0.0
        vals = tuple(degrees(v) for v in (x, y, z))
        return vals if all(isfinite(v) for v in vals) else None

    def extract(self, rgb: NDArray) -> FaceLandmarkResult:
        if (getattr(rgb, "ndim", None) != 3 or rgb.shape[2] != 3
                or getattr(getattr(rgb, "dtype", None), "name", None) != "uint8" or not rgb.size):
            return FaceLandmarkResult("unavailable")
        height, width = rgb.shape[:2]
        try:
            image = self._module.Image(image_format=self._module.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            with self._lock:
                result = self._detector.detect(image)
            faces = []
            matrices = result.facial_transformation_matrixes or []
            for face_index, raw in enumerate(result.face_landmarks):
                points = []
                for index, point in enumerate(raw):
                    x, y, z = float(point.x), float(point.y), float(point.z)
                    regions = tuple(name for name, ids in FACE_REGIONS.items() if index in ids)
                    points.append(FacePoint(index, x, y, z, x * width, y * height, regions))
                if not points:
                    continue
                finite_count = sum(all(isfinite(v) for v in (p.x,p.y,p.z)) for p in points)
                in_frame_count = sum(0 <= p.x <= 1 and 0 <= p.y <= 1 for p in points)
                xs, ys = [p.x for p in points if isfinite(p.x)], [p.y for p in points if isfinite(p.y)]
                if not xs or not ys:
                    continue
                normalized = (min(xs), min(ys), max(xs), max(ys))
                bbox = tuple(v * (width if i % 2 == 0 else height) for i,v in enumerate(normalized))
                matrix = np.asarray(matrices[face_index], dtype=float) if face_index < len(matrices) else None
                faces.append(FaceDetection(
                    bbox=bbox, bbox_normalized=normalized, landmarks=tuple(points),
                    image_width=width, image_height=height, detection_confidence=None,
                    quality={"landmark_count":len(points),"finite_fraction":finite_count/max(len(points),1),
                             "in_frame_fraction":in_frame_count/max(len(points),1),
                             "bbox_area_fraction":max(0.0,normalized[2]-normalized[0])*max(0.0,normalized[3]-normalized[1]),
                             "expected_mesh_count":len(points)==478},
                    transform_matrix=tuple(tuple(float(v) for v in row) for row in matrix) if matrix is not None else None,
                    head_rotation_degrees=self._rotation(matrix) if matrix is not None else None,
                ))
            return FaceLandmarkResult("ok", tuple(faces))
        except Exception as exc:
            log.warning("signbridge_face_landmarks_failed error_type=%s", type(exc).__name__)
            return FaceLandmarkResult("unavailable")

    def close(self) -> None:
        with self._lock:
            self._detector.close()

@dataclass
class _FaceTrack:
    track_id: int
    face: FaceDetection
    timestamp_ms: int
    missed: int = 0

class FaceTracker:
    """Greedy bbox-centre/IoU association; IDs are local to a single video/session."""
    def __init__(self, timeout_ms: int = 1000, max_gap_ms: int = 1500) -> None:
        if timeout_ms <= 0 or max_gap_ms < timeout_ms:
            raise ValueError("face tracking max gap must be >= positive timeout")
        self.timeout_ms, self.max_gap_ms = timeout_ms, max_gap_ms
        self._tracks: dict[int,_FaceTrack] = {}; self._next_id = 1
        self._last_timestamp: int | None = None; self._last_sequence: int | None = None

    @staticmethod
    def _center(face: FaceDetection) -> tuple[float,float]:
        x0,y0,x1,y1=face.bbox_normalized; return (x0+x1)/2,(y0+y1)/2

    @staticmethod
    def _cost(a: FaceDetection,b: FaceDetection) -> float:
        ax0,ay0,ax1,ay1=a.bbox_normalized; bx0,by0,bx1,by1=b.bbox_normalized
        iw=max(0.,min(ax1,bx1)-max(ax0,bx0)); ih=max(0.,min(ay1,by1)-max(ay0,by0)); inter=iw*ih
        area_a=max(0.,ax1-ax0)*max(0.,ay1-ay0); area_b=max(0.,bx1-bx0)*max(0.,by1-by0)
        union=area_a+area_b-inter; iou=inter/union if union else 0.
        ca,cb=FaceTracker._center(a),FaceTracker._center(b); dist=hypot(ca[0]-cb[0],ca[1]-cb[1])
        return dist + .15*(1-iou)

    def reset(self) -> None:
        self._tracks.clear(); self._last_timestamp=None; self._last_sequence=None; self._next_id=1

    def update(self,result:FaceLandmarkResult,sequence:int,timestamp_ms:int)->FaceLandmarkResult:
        if sequence<0 or timestamp_ms<0: raise ValueError("sequence and timestamp must be non-negative")
        events=[]; lost=[]
        if self._last_timestamp is not None and (timestamp_ms<=self._last_timestamp or sequence<=self._last_sequence or timestamp_ms-self._last_timestamp>self.max_gap_ms):
            lost=[(tid,t.face) for tid,t in self._tracks.items()]; self._tracks.clear()
        self._last_timestamp,self._last_sequence=timestamp_ms,sequence
        events.extend(FaceTrackObservation(tid,sequence,timestamp_ms,"lost",f.bbox) for tid,f in lost)
        expired=[tid for tid,t in self._tracks.items() if timestamp_ms-t.timestamp_ms>self.timeout_ms]
        for tid in expired:
            track=self._tracks.pop(tid);events.append(FaceTrackObservation(tid,sequence,timestamp_ms,"lost",track.face.bbox))
        previous_track_ids=set(self._tracks)
        observed_faces = result.faces if result.status == "ok" else ()
        candidates=sorted((self._cost(t.face,f),tid,idx) for tid,t in self._tracks.items() for idx,f in enumerate(observed_faces))
        assigned_tracks=set(); assigned_faces=set(); mapping={}
        for cost,tid,idx in candidates:
            if cost>.45 or tid in assigned_tracks or idx in assigned_faces: continue
            assigned_tracks.add(tid);assigned_faces.add(idx);mapping[idx]=tid
        updated=[]
        for idx,face in enumerate(observed_faces):
            tid=mapping.get(idx)
            old_track=self._tracks.get(tid) if tid is not None else None
            status=("reappeared" if old_track and old_track.missed else "tracked") if tid is not None else "new"
            if tid is None: tid=self._next_id;self._next_id+=1
            tracked=replace(face,track_id=tid,track_status=status);updated.append(tracked)
            self._tracks[tid]=_FaceTrack(tid,tracked,timestamp_ms)
            events.append(FaceTrackObservation(tid,sequence,timestamp_ms,status,tracked.bbox))
        for tid in previous_track_ids:
            if tid in assigned_tracks or tid in mapping.values(): continue
            track=self._tracks[tid]
            status="lost" if timestamp_ms-track.timestamp_ms>self.timeout_ms else "missing"
            events.append(FaceTrackObservation(tid,sequence,timestamp_ms,status,None))
            if status=="lost": self._tracks.pop(tid,None)
            else: track.missed += 1
        return FaceLandmarkResult(result.status,tuple(updated),tuple(events))

def geometric_features(face: FaceDetection) -> dict[str, float | bool | None]:
    """Face-relative mouth/eye/brow distances; these are not linguistic labels."""
    pts={p.index:p for p in face.landmarks}
    def dist(i:int,j:int)->float|None:
        if i not in pts or j not in pts:return None
        a,b=pts[i],pts[j]
        if not all(isfinite(v) for v in (a.x,a.y,b.x,b.y)):return None
        return hypot(a.x-b.x,a.y-b.y)
    fw=max(face.bbox_normalized[2]-face.bbox_normalized[0],1e-9);fh=max(face.bbox_normalized[3]-face.bbox_normalized[1],1e-9)
    mouth_w=dist(61,291); mouth_open=dist(13,14)
    right_eye_w=dist(33,133); left_eye_w=dist(362,263)
    right_eye_v=[v for v in (dist(159,145),dist(158,153)) if v is not None]
    left_eye_v=[v for v in (dist(386,374),dist(385,380)) if v is not None]
    brow_r=[pts[i].y for i in FACE_REGIONS['right_eyebrow'] if i in pts and isfinite(pts[i].y)]
    eye_r=[pts[i].y for i in FACE_REGIONS['right_eye'] if i in pts and isfinite(pts[i].y)]
    brow_l=[pts[i].y for i in FACE_REGIONS['left_eyebrow'] if i in pts and isfinite(pts[i].y)]
    eye_l=[pts[i].y for i in FACE_REGIONS['left_eye'] if i in pts and isfinite(pts[i].y)]
    def mean(xs):return sum(xs)/len(xs) if xs else None
    return {
      "mouth_width_face_ratio":mouth_w/fw if mouth_w is not None else None,
      "mouth_height_face_ratio":mouth_open/fh if mouth_open is not None else None,
      "mouth_aspect_ratio":mouth_open/mouth_w if mouth_w else None,
      "mouth_opening_valid":mouth_open is not None and mouth_w is not None and mouth_w>0,
      "right_eye_aperture_ratio":mean(right_eye_v)/right_eye_w if right_eye_v and right_eye_w else None,
      "left_eye_aperture_ratio":mean(left_eye_v)/left_eye_w if left_eye_v and left_eye_w else None,
      "right_eyebrow_eye_gap_face_ratio":abs(mean(eye_r)-mean(brow_r))/fh if brow_r and eye_r else None,
      "left_eyebrow_eye_gap_face_ratio":abs(mean(eye_l)-mean(brow_l))/fh if brow_l and eye_l else None,
      "feature_valid":mouth_w is not None and mouth_open is not None,
    }

def load_face_landmarks(path:Path|None,detection:float=.5,presence:float=.5,tracking:float=.5,num_faces:int=5)->FaceExtractor:
    if path is None:return NoFaceLandmarks()
    try:return MediaPipeFaceLandmarker.open(path,detection,presence,tracking,num_faces)
    except Exception as exc:
        log.warning("signbridge_face_landmarks_unavailable error_type=%s",type(exc).__name__)
        return NoFaceLandmarks("unavailable")
