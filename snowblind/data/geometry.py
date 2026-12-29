"""Rigid transforms, yaw-only boxes and Novatel poses; T_A_B maps points from B to A."""

from __future__ import annotations

import math

import numpy as np
from pyproj import Transformer


def wrap_yaw(yaw: float) -> float:
    """Wrap an angle in radians to [-pi, pi)."""
    return float((yaw + math.pi) % (2.0 * math.pi) - math.pi)


def compose(T_A_B: np.ndarray, T_B_C: np.ndarray) -> np.ndarray:
    """Compose two transforms: T_A_C = T_A_B @ T_B_C."""
    return np.asarray(T_A_B, dtype=np.float64) @ np.asarray(T_B_C, dtype=np.float64)


def invert(T_A_B: np.ndarray) -> np.ndarray:
    """Invert a rigid 4x4 transform exactly (R^T, -R^T t)."""
    T = np.asarray(T_A_B, dtype=np.float64)
    rotation = T[:3, :3]
    inverted = np.eye(4)
    inverted[:3, :3] = rotation.T
    inverted[:3, 3] = -rotation.T @ T[:3, 3]
    return inverted


def transform_points(T_A_B: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Transform an (N, 3) array of points from frame B to frame A."""
    T = np.asarray(T_A_B, dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return pts @ T[:3, :3].T + T[:3, 3]


def yaw_of(T_A_B: np.ndarray) -> float:
    """Return z-twist yaw, which stays anti-symmetric under inversion with roll/pitch."""
    T = np.asarray(T_A_B, dtype=np.float64)
    return wrap_yaw(math.atan2(T[1, 0] - T[0, 1], T[0, 0] + T[1, 1]))


def transform_box(
    T_A_B: np.ndarray, center: np.ndarray, yaw: float
) -> tuple[np.ndarray, float]:
    """Transform a yaw-only box center and heading; box axes stay horizontal."""
    T = np.asarray(T_A_B, dtype=np.float64)
    center_A = transform_points(T, np.asarray(center, dtype=np.float64))[0]
    return center_A, wrap_yaw(float(yaw) + yaw_of(T))


def box_corners(center: np.ndarray, size: np.ndarray, yaw: float) -> np.ndarray:
    """Eight corners of a geometric-centre (length, width, height) yaw-only box."""
    length, width, height = (float(value) for value in size)
    local = np.array(
        [
            [x, y, z]
            for x in (-length / 2.0, length / 2.0)
            for y in (-width / 2.0, width / 2.0)
            for z in (-height / 2.0, height / 2.0)
        ],
        dtype=np.float64,
    )
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
    rotation = np.array(
        [[cos_yaw, -sin_yaw, 0.0], [sin_yaw, cos_yaw, 0.0], [0.0, 0.0, 1.0]]
    )
    return local @ rotation.T + np.asarray(center, dtype=np.float64).reshape(1, 3)


_UTM_TRANSFORMERS: dict[int, Transformer] = {}


def _utm_transformer(lat: float, lon: float) -> Transformer:
    # UTM zone from longitude; matches the devkit's utm.from_latlon recipe.
    zone = int((lon + 180.0) // 6.0) + 1
    epsg = (32600 if lat >= 0.0 else 32700) + zone
    if epsg not in _UTM_TRANSFORMERS:
        _UTM_TRANSFORMERS[epsg] = Transformer.from_crs(
            "EPSG:4326", f"EPSG:{epsg}", always_xy=True
        )
    return _UTM_TRANSFORMERS[epsg]


def _utm_xy(lat: float, lon: float) -> tuple[float, float]:
    transformer = _utm_transformer(lat, lon)
    east, north = transformer.transform(lon, lat)
    return east, north


def novatel_to_pose(
    fix: np.ndarray | list | tuple[str, ...],
    origin: tuple[float, float, float] | None = None,
    T_imu_lidar: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, tuple[float, float, float]]:
    """Convert one Novatel INSPVAX row to T_enu_imu, T_enu_lidar and enu_origin.

    Height is altitude + undulation and yaw is -azimuth; T_enu_lidar is None without T_imu_lidar.
    """
    values = [float(v) for v in fix]
    lat, lon, altitude, undulation = values[0], values[1], values[2], values[3]
    roll_deg, pitch_deg, azimuth_deg = values[7], values[8], values[9]
    height = altitude + undulation

    if origin is None:
        origin = (lat, lon, height)
    origin_lat, origin_lon, origin_height = origin

    east, north = _utm_xy(lat, lon)
    origin_east, origin_north = _utm_xy(origin_lat, origin_lon)

    roll = math.radians(roll_deg)
    pitch = math.radians(pitch_deg)
    yaw = -math.radians(azimuth_deg)
    c_phi, s_phi = math.cos(roll), math.sin(roll)
    c_theta, s_theta = math.cos(pitch), math.sin(pitch)
    c_psi, s_psi = math.cos(yaw), math.sin(yaw)

    # T_locallevel_body from the CADC devkit (Novatel APN-037), ENU <- IMU.
    T_enu_imu = np.array(
        [
            [
                c_psi * c_phi - s_psi * s_theta * s_phi,
                -s_psi * c_theta,
                c_psi * s_phi + s_psi * s_theta * c_phi,
                east - origin_east,
            ],
            [
                s_psi * c_phi + c_psi * s_theta * s_phi,
                c_psi * c_theta,
                s_psi * s_phi - c_psi * s_theta * c_phi,
                north - origin_north,
            ],
            [-c_theta * s_phi, s_theta, c_theta * c_phi, height - origin_height],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    T_enu_lidar = None
    if T_imu_lidar is not None:
        T_enu_lidar = compose(T_enu_imu, T_imu_lidar)
    return T_enu_imu, T_enu_lidar, origin


def regular_clock_ns(arrival_ns: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Measurement times on the regular 20 Hz clock for arrival-stamped rows.

    Position steps mark dropped ticks; quantile regression on the lower arrival envelope sets
    the period and offset, since arrival = measurement + non-negative delay.
    """
    times = np.asarray(arrival_ns, dtype=np.int64)
    n_rows = len(times)
    if n_rows < 2:
        return times.copy()
    relative = (times - times[0]) / 1e9
    # Already regular input (e.g. 2019 drives): leave it untouched.
    fit = np.polyfit(np.arange(n_rows), relative, 1)
    if np.max(np.abs(relative - np.polyval(fit, np.arange(n_rows)))) < 0.03:
        return times.copy()

    positions = np.asarray(xy, dtype=np.float64)
    gaps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    ticks = np.ones(len(gaps), dtype=np.int64)
    for g in range(len(gaps)):
        left = gaps[max(0, g - 4) : g]
        right = gaps[g + 1 : min(len(gaps), g + 5)]
        parts = [part for part in (left, right) if len(part)]
        expected = float(np.mean([np.median(part) for part in parts]))
        if expected <= 0.015 or gaps[g] <= 1.5 * expected or gaps[g] - expected <= 0.04:
            continue
        # A step several times the local median means that many dropped 20 Hz rows.
        ticks[g] = min(10, max(1, int(round(gaps[g] / expected))))
    index = np.concatenate([[0], np.cumsum(ticks)]).astype(np.float64)

    # Iterated quantile regression on the leading 15% of residuals.
    coeff = np.polyfit(index, relative, 1)
    for _ in range(25):
        residual = relative - coeff[0] * index - coeff[1]
        leading = residual <= np.quantile(residual, 0.15)
        updated = np.polyfit(index[leading], relative[leading], 1)
        if np.allclose(updated, coeff, atol=1e-13, rtol=0.0):
            coeff = updated
            break
        coeff = updated
    period, offset = (float(coeff[0]), float(coeff[1]))
    # Shift the fitted line to the earliest arrival so delays are non-negative.
    offset += float(np.min(relative - period * index - offset))
    measured = times[0] + np.rint((offset + period * index) * 1e9).astype(np.int64)
    return measured.astype(np.int64)


def novatel_pose_series(
    query_ns: np.ndarray,
    measure_ns: np.ndarray,
    fixes: np.ndarray,
    origin: tuple[float, float, float],
    T_imu_lidar: np.ndarray,
) -> np.ndarray:
    """Interpolated T_enu_lidar at query_ns (position linear, angles shortest).

    Fix columns follow the raw Novatel row layout: 0,1 lat/lon, 2 altitude, 3 undulation,
    7 roll, 8 pitch, 9 azimuth.
    """
    times = np.asarray(measure_ns, dtype=np.int64)
    values = np.asarray(fixes, dtype=np.float64)
    queries = np.atleast_1d(np.asarray(query_ns, dtype=np.int64))
    right = np.clip(np.searchsorted(times, queries), 1, len(times) - 1)
    lo = right - 1
    span = (times[right] - times[lo]).astype(np.float64)
    safe_span = np.where(span > 0, span, 1.0)
    fraction = np.where(span > 0, (queries - times[lo]) / safe_span, 0.0)
    fraction = np.clip(fraction, 0.0, 1.0)
    interpolated = values[lo].copy()
    for field in (0, 1, 2, 3, 7, 8):
        interpolated[:, field] = values[lo, field] + fraction * (
            values[right, field] - values[lo, field]
        )
    delta = (values[right, 9] - values[lo, 9] + 180.0) % 360.0 - 180.0
    interpolated[:, 9] = values[lo, 9] + fraction * delta
    poses = np.empty((len(queries), 4, 4), dtype=np.float64)
    for i, fix in enumerate(interpolated):
        poses[i] = novatel_to_pose(fix, origin, T_imu_lidar)[1]
    return poses
