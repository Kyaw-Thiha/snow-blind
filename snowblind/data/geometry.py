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
