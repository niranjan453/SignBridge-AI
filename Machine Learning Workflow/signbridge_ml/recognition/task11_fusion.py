"""Fixed Task 11 modality views and provenance checks for Amrita fusion."""
from __future__ import annotations

import numpy as np

HAND_LOCAL_INDICES = np.asarray(list(range(0, 42)) + list(range(44, 86)), dtype=np.int64)
POSE_INDICES = np.arange(88, 100, dtype=np.int64)
TASK10_WRIST_BODY_INDICES = np.asarray([42, 43, 86, 87], dtype=np.int64)
FACE_CHANNELS = 6


def validate_aligned_modalities(base: dict[str, np.ndarray], face: dict[str, np.ndarray]) -> None:
    """Fail closed unless feature rows share exact sample, split, hash, and bin identity."""
    required = ("sample_ids", "labels", "splits", "sha256", "frame_indices")
    if any(key not in base or key not in face for key in required):
        raise ValueError("both modality artifacts must carry sample, label, split, hash and frame indices")
    for key in required:
        if not np.array_equal(np.asarray(base[key]), np.asarray(face[key])):
            raise ValueError(f"Task 10 and face modality artifacts disagree on {key}")
    if np.asarray(base["sample_ids"]).ndim != 1 or len(set(np.asarray(base["sample_ids"]).astype(str).tolist())) != len(base["sample_ids"]):
        raise ValueError("sample IDs must be unique one-dimensional values")
    if np.asarray(base["frame_indices"]).ndim != 2 or np.any(np.diff(base["frame_indices"], axis=1) <= 0):
        raise ValueError("source frame indices must be strictly increasing for each clip")


def build_modality_views(
    hand_pose_values: np.ndarray,
    hand_pose_mask: np.ndarray,
    face_values: np.ndarray,
    face_mask: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return the frozen temporal ablations, flattened in time-major order."""
    hp = np.asarray(hand_pose_values, dtype=np.float64)
    hm = np.asarray(hand_pose_mask, dtype=np.bool_)
    fv = np.asarray(face_values, dtype=np.float64)
    fm = np.asarray(face_mask, dtype=np.bool_)
    if hp.ndim != 3 or hp.shape[1:] != (24, 100) or hm.shape != hp.shape:
        raise ValueError("hand/pose input must have shape (samples, 24, 100) with matching mask")
    if fv.shape != (len(hp), 24, FACE_CHANNELS) or fm.shape != fv.shape:
        raise ValueError("face input must have shape (samples, 24, 6) with matching mask")
    if np.any(hm & ~np.isfinite(hp)) or np.any(fm & ~np.isfinite(fv)):
        raise ValueError("valid modality values must be finite")
    if np.any(np.isfinite(hp) & ~hm) or np.any(np.isfinite(fv) & ~fm):
        raise ValueError("masked modality values must remain NaN")

    hand_values = hp[:, :, HAND_LOCAL_INDICES]
    hand_mask = hm[:, :, HAND_LOCAL_INDICES]
    pose_values = hp[:, :, POSE_INDICES]
    pose_mask = hm[:, :, POSE_INDICES]
    hand_pose_values = np.concatenate((hand_values, pose_values), axis=2)
    hand_pose_mask = np.concatenate((hand_mask, pose_mask), axis=2)
    task10_face_values = np.concatenate((hp, fv), axis=2)
    task10_face_mask = np.concatenate((hm, fm), axis=2)
    hand_face_values = np.concatenate((hand_values, fv), axis=2)
    hand_face_mask = np.concatenate((hand_mask, fm), axis=2)
    pose_face_values = np.concatenate((pose_values, fv), axis=2)
    pose_face_mask = np.concatenate((pose_mask, fm), axis=2)

    present = fm.any(axis=2, keepdims=True).astype(np.float64)
    present_mask = np.ones(present.shape, dtype=np.bool_)
    blocks = {
        "hand_local": (hand_values, hand_mask),
        "upper_body_pose": (pose_values, pose_mask),
        "face_geometry": (fv, fm),
        "face_presence_only": (present, present_mask),
        "hand_plus_pose": (hand_pose_values, hand_pose_mask),
        "hand_plus_face": (hand_face_values, hand_face_mask),
        "pose_plus_face": (pose_face_values, pose_face_mask),
        "task10_hand_pose": (hp, hm),
        "task10_hand_pose_plus_face": (task10_face_values, task10_face_mask),
    }
    return {
        name: (values.reshape(len(values), -1), mask.reshape(len(mask), -1))
        for name, (values, mask) in blocks.items()
    }
