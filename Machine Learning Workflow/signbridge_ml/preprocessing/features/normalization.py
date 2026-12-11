"""Numerically safe geometry helpers; raw detector coordinates are never clipped."""
from __future__ import annotations

from math import acos, atan2, degrees, hypot, isfinite, pi, sqrt
from typing import Iterable, Sequence


EPSILON = 1e-9


def finite_float(value) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if isfinite(result) else None


def point(values: Sequence, dimensions: int = 3) -> tuple[float, ...] | None:
    if len(values) < dimensions:
        return None
    parsed = tuple(finite_float(values[i]) for i in range(dimensions))
    return parsed if all(value is not None for value in parsed) else None


def distance(a: Sequence[float] | None, b: Sequence[float] | None, dimensions: int = 2) -> float | None:
    if a is None or b is None or len(a) < dimensions or len(b) < dimensions:
        return None
    if any(not isfinite(float(x)) for x in (*a[:dimensions], *b[:dimensions])):
        return None
    values = tuple(float(a[i]) - float(b[i]) for i in range(dimensions))
    result = sqrt(sum(value * value for value in values))
    return result if isfinite(result) else None


def joint_angle(a: Sequence[float] | None, b: Sequence[float] | None,
                c: Sequence[float] | None, dimensions: int = 2) -> float | None:
    """Interior angle at B, in radians; degenerate vectors return None."""
    if any(value is None for value in (a, b, c)):
        return None
    if any(len(value) < dimensions for value in (a, b, c)):
        return None
    if any(not isfinite(float(value[i])) for value in (a,b,c) for i in range(dimensions)):
        return None
    u = tuple(float(a[i]) - float(b[i]) for i in range(dimensions))
    v = tuple(float(c[i]) - float(b[i]) for i in range(dimensions))
    nu, nv = sqrt(sum(x * x for x in u)), sqrt(sum(x * x for x in v))
    if nu <= EPSILON or nv <= EPSILON:
        return None
    cosine = sum(x * y for x, y in zip(u, v)) / (nu * nv)
    cosine = max(-1.0, min(1.0, cosine))
    value = acos(cosine)
    return value if isfinite(value) else None


def angle_degrees(a: Sequence[float] | None, b: Sequence[float] | None,
                  c: Sequence[float] | None, dimensions: int = 2) -> float | None:
    angle = joint_angle(a, b, c, dimensions)
    return degrees(angle) if angle is not None else None


def polygon_area(points: Sequence[Sequence[float] | None]) -> float | None:
    if len(points) < 3 or any(p is None or len(p) < 2 for p in points):
        return None
    area2 = sum(float(points[i][0]) * float(points[(i + 1) % len(points)][1])
                - float(points[(i + 1) % len(points)][0]) * float(points[i][1])
                for i in range(len(points)))
    result = abs(area2) / 2.0
    return result if isfinite(result) else None


def wrapped_angle_delta(current: float, previous: float) -> float:
    """Smallest signed angular change in [-pi, pi)."""
    return (current - previous + pi) % (2 * pi) - pi


def mean_finite(values: Iterable[float | None]) -> float | None:
    finite = [float(v) for v in values if v is not None and isfinite(float(v))]
    return sum(finite) / len(finite) if finite else None


def relative_xy(point_xy: Sequence[float] | None, center_xy: Sequence[float] | None,
                scale: float | None) -> tuple[float | None, float | None]:
    if point_xy is None or center_xy is None or scale is None or scale <= EPSILON:
        return None, None
    return ((float(point_xy[0]) - float(center_xy[0])) / scale,
            (float(point_xy[1]) - float(center_xy[1])) / scale)
