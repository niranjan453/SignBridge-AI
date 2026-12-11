"""Frame-aligned envelopes for independent hand, face, and pose streams.

The module uses only the Python standard library. Native component records are kept
intact under their component key; synchronization never transforms landmarks.
"""
from __future__ import annotations

from collections import defaultdict
from math import isfinite
from typing import Any, Iterable, Mapping

SCHEMA_VERSION = "signbridge.temporal-observation.v1"
COMPONENTS = ("hand", "face", "pose")
MISSING = {"detected", "not_detected", "not_processed", "processing_failed",
           "invalid_observation", "temporally_unmatched"}


def _identity(row: Mapping[str, Any]) -> tuple[str, str | None, int]:
    uid = row.get("video_uid", row.get("uid", row.get("source_id")))
    index = row.get("source_frame_index", row.get("frame_index", row.get("sequence")))
    session = row.get("session_id")
    if not isinstance(uid, str) or not uid:
        raise ValueError("video_uid/uid/source_id must be a non-empty string")
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError("source frame index must be a non-negative integer")
    return uid, session, index


def _timestamp(row: Mapping[str, Any]) -> float:
    value = row.get("source_timestamp_ms", row.get("timestamp_ms"))
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
        raise ValueError("timestamp_ms must be a finite, non-negative source timestamp")
    unit = row.get("timestamp_unit", "ms")
    if unit != "ms":
        raise ValueError(f"unsupported timestamp unit {unit!r}; convert explicitly before synchronization")
    return float(value)


def _component_state(component: str, row: Mapping[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return {"state": "not_processed", "observations": [], "source_frame_index": None,
                "source_timestamp_ms": None, "timestamp_delta_ms": None}
    if component == "hand":
        observations = row.get("hands", [])
        raw_status = row.get("landmark_status", "ok")
    elif component == "face":
        observations = row.get("faces", [])
        raw_status = row.get("face_status", "ok")
    else:
        observations = row.get("poses", [])
        raw_status = row.get("pose_status", "ok")
    error = row.get("error")
    if error or raw_status in {"unavailable", "failed", "processing_failed"}:
        state = "processing_failed"
    elif raw_status in {"disabled", "not_processed", "skipped"}:
        state = "not_processed"
    elif row.get("invalid_observation"):
        state = "invalid_observation"
    elif observations:
        state = "detected"
    else:
        state = "not_detected"
    return {"state": state, "observations": observations, "source_frame_index": _identity(row)[2],
            "source_timestamp_ms": _timestamp(row), "timestamp_delta_ms": 0.0,
            "native_status": raw_status, "error": error}


def synchronize_by_frame(streams: Mapping[str, Iterable[Mapping[str, Any]]], *,
                         timestamp_tolerance_ms: float = 1.0) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Exact join by (video/session UID, source frame index); return records and anomalies.

    The tolerance only validates source timestamp equality. It does not affect joining.
    A maximum 1 ms difference accommodates integer rounding in the existing millisecond
    source timestamps; callers can tighten it to zero when their decoder guarantees it.
    """
    if timestamp_tolerance_ms < 0 or not isfinite(timestamp_tolerance_ms):
        raise ValueError("timestamp_tolerance_ms must be finite and non-negative")
    unknown = set(streams) - set(COMPONENTS)
    if unknown:
        raise ValueError(f"unknown components: {sorted(unknown)}")
    grouped: dict[tuple[str, str | None, int], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    times: dict[tuple[str, str | None, int], dict[str, float]] = defaultdict(dict)
    dimensions: dict[tuple[str, str | None, int], dict[str, tuple[Any, Any]]] = defaultdict(dict)
    anomalies: list[dict[str, Any]] = []
    source_counts = defaultdict(int)
    for component, records in streams.items():
        for ordinal, row in enumerate(records):
            key = _identity(row)
            source_counts[component] += 1
            ts = _timestamp(row)
            if component in grouped[key]:
                anomalies.append({"type": "duplicate_component_observation", "component": component,
                                  "video_uid": key[0], "session_id": key[1], "frame_index": key[2],
                                  "input_ordinal": ordinal})
                continue
            grouped[key][component] = row
            times[key][component] = ts
            width = row.get("image_width", row.get("source_width"))
            height = row.get("image_height", row.get("source_height"))
            if width is not None or height is not None:
                dimensions[key][component] = (width, height)
    records_out = []
    for key, members in grouped.items():
        ts_values = times[key]
        reference = next(iter(ts_values.values()))
        ts_delta = max(ts_values.values()) - min(ts_values.values())
        if ts_delta > timestamp_tolerance_ms:
            anomalies.append({"type": "timestamp_mismatch", "video_uid": key[0], "session_id": key[1],
                              "frame_index": key[2], "timestamps_ms": dict(ts_values),
                              "delta_ms": ts_delta})
        dims = dimensions[key]
        if len(set(dims.values())) > 1:
            anomalies.append({"type": "image_dimension_mismatch", "video_uid": key[0],
                              "session_id": key[1], "frame_index": key[2], "dimensions": dict(dims)})
        reference_row = next(iter(members.values()))
        envelope = {"schema_version": SCHEMA_VERSION, "video_uid": key[0], "session_id": key[1],
                    "source_frame_index": key[2], "source_timestamp_ms": reference,
                    "timestamp_unit": "ms", "image_width": reference_row.get("image_width", reference_row.get("source_width")),
                    "image_height": reference_row.get("image_height", reference_row.get("source_height")),
                    "source_fps": reference_row.get("source_fps"),
                    "sampling": reference_row.get("sampling"), "components": {},
                    "synchronization": {"mode": "exact_frame", "status": "exact" if ts_delta <= timestamp_tolerance_ms else "timestamp_mismatch",
                                        "source_observations": len(members), "timestamp_delta_ms": ts_delta}}
        for component in COMPONENTS:
            state = _component_state(component, members.get(component))
            if component in members:
                state["timestamp_delta_ms"] = times[key][component] - reference
            envelope["components"][component] = state
        records_out.append(envelope)
    records_out.sort(key=lambda r: (r["video_uid"], r["session_id"] or "", r["source_frame_index"]))
    return records_out, anomalies


def synchronize_by_timestamp(streams: Mapping[str, Iterable[Mapping[str, Any]]], *,
                             tolerance_ms: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Future asynchronous-stream interface; matches greedily and marks every join approximate.

    Tolerance is required from the caller because current project streams share exact
    frame identity and do not justify a production asynchronous tolerance.
    """
    if tolerance_ms <= 0 or not isfinite(tolerance_ms):
        raise ValueError("an explicit positive tolerance_ms is required")
    # Timestamp association is explicitly an experimental caller-configured mode. Pick
    # seed records, then consume at most one closest candidate from each other stream.
    normalized = {c: list(rows) for c, rows in streams.items()}
    all_rows = [(c, row) for c, rows in normalized.items() for row in rows]
    seeds = sorted(all_rows, key=lambda item: (_identity(item[1])[0], _timestamp(item[1]), item[0]))
    used: set[tuple[str, int]] = set()
    groups = []
    for seed_component, seed in seeds:
        seed_id = (seed_component, id(seed))
        if seed_id in used:
            continue
        uid, session, _ = _identity(seed)
        seed_ts = _timestamp(seed)
        group = {seed_component: seed}
        used.add(seed_id)
        deltas = {seed_component: 0.0}
        for component, rows in normalized.items():
            if component == seed_component:
                continue
            candidates = [(abs(_timestamp(row) - seed_ts), idx, row) for idx, row in enumerate(rows)
                          if (component, id(row)) not in used and _identity(row)[:2] == (uid, session)]
            if candidates:
                delta, _, candidate = min(candidates, key=lambda item: (item[0], _identity(item[2])[2]))
                if delta <= tolerance_ms:
                    group[component] = candidate
                    deltas[component] = _timestamp(candidate) - seed_ts
                    used.add((component, id(candidate)))
        # Build directly: frame indices may differ, which is the reason this mode exists.
        components = {c: _component_state(c, group.get(c)) for c in COMPONENTS}
        for c, delta in deltas.items():
            components[c]["timestamp_delta_ms"] = delta
        groups.append({"schema_version": SCHEMA_VERSION, "video_uid": uid,
                       "session_id": session, "source_frame_index": _identity(seed)[2],
                       "source_timestamp_ms": seed_ts, "timestamp_unit": "ms",
                       "image_width": seed.get("image_width", seed.get("source_width")),
                       "image_height": seed.get("image_height", seed.get("source_height")),
                       "source_fps": seed.get("source_fps"), "sampling": seed.get("sampling"),
                       "components": components,
                       "synchronization": {"mode": "approximate_timestamp", "status": "approximate",
                                           "tolerance_ms": tolerance_ms,
                                           "source_observations": len(group), "timestamp_deltas_ms": deltas}})
    groups.sort(key=lambda r: (r["video_uid"], r["session_id"] or "", r["source_timestamp_ms"]))
    return groups, []


def build_video_sequence(records: Iterable[Mapping[str, Any]], *,
                         gap_threshold_ms: float = 1000.0) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Sort a video/session sequence while reporting source ordering and timestamp anomalies."""
    if gap_threshold_ms <= 0 or not isfinite(gap_threshold_ms):
        raise ValueError("gap_threshold_ms must be finite and positive")
    original = list(records)
    if not original:
        return [], []
    ids = {_identity(row)[:2] for row in original}
    if len(ids) != 1:
        raise ValueError("sequence cannot mix videos or sessions")
    anomalies: list[dict[str, Any]] = []
    seen = set()
    last_index = last_ts = None
    for ordinal, row in enumerate(original):
        frame = _identity(row)[2]
        try:
            ts = _timestamp(row)
        except (TypeError, ValueError) as exc:
            anomalies.append({"type": "invalid_timestamp", "frame_index": frame,
                              "input_ordinal": ordinal, "detail": str(exc)})
            ts = None
        if frame in seen:
            anomalies.append({"type": "duplicate_frame", "frame_index": frame, "input_ordinal": ordinal})
        if last_index is not None and frame <= last_index:
            anomalies.append({"type": "out_of_order_frame", "frame_index": frame,
                              "previous_frame_index": last_index, "input_ordinal": ordinal})
        if ts is not None and last_ts is not None and ts <= last_ts:
            anomalies.append({"type": "non_monotonic_timestamp", "timestamp_ms": ts,
                              "previous_timestamp_ms": last_ts, "input_ordinal": ordinal})
        if ts is not None and last_ts is not None and ts - last_ts > gap_threshold_ms:
            anomalies.append({"type": "timestamp_gap", "gap_ms": ts - last_ts,
                              "input_ordinal": ordinal})
        seen.add(frame)
        last_index = frame
        if ts is not None:
            last_ts = ts
    def ordering_key(row: Mapping[str, Any]) -> tuple[int, float]:
        try:
            return _identity(row)[2], _timestamp(row)
        except (TypeError, ValueError):
            return _identity(row)[2], float("inf")
    ordered = sorted(original, key=ordering_key)
    return [dict(r) for r in ordered], anomalies


def validate_synchronized_sequence(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return validation diagnostics without mutating input records."""
    sequence, anomalies = build_video_sequence(records)
    for record in sequence:
        if record.get("schema_version") != SCHEMA_VERSION:
            anomalies.append({"type": "unsupported_schema", "schema_version": record.get("schema_version")})
        for name, value in record.get("components", {}).items():
            if name not in COMPONENTS or value.get("state") not in MISSING:
                anomalies.append({"type": "invalid_component_state", "component": name,
                                  "state": value.get("state")})
    return anomalies
