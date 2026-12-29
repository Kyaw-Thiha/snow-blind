import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from snowblind.data.geometry import (
    compose,
    invert,
    novatel_to_pose,
    transform_box,
    transform_points,
    wrap_yaw,
    yaw_of,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
NOVATEL_DIR = FIXTURES / "cadc/2019_02_27/0027/labeled/novatel/data"
EXTRINSICS = FIXTURES / "cadc/2019_02_27/calib/extrinsics.yaml"

# Pyproj-checked UTM 17N offsets for fixture Novatel rows 0, 1, 2, origin = row 0.
EXPECTED_ENU_OFFSETS = [
    (0.0, 0.0, 0.0),
    (1.4080790771404281, 0.2989845909178257, -0.03500000000002501),
    (2.7737901161890477, 0.5831661596894264, -0.07600000000002183),
]
EXPECTED_ORIGIN = (43.4652734447, -80.5219693318, 291.5120018311)


def _rotation_zyx(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cz, sz = math.cos(yaw), math.sin(yaw)
    cy, sy = math.cos(pitch), math.sin(pitch)
    cx, sx = math.cos(roll), math.sin(roll)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    return rz @ ry @ rx


def test_compose_invert_identity():
    T = np.eye(4)
    T[:3, :3] = _rotation_zyx(2.7, -0.3, 0.2)
    T[:3, 3] = [12.5, -3.25, 0.75]

    for product in (compose(T, invert(T)), compose(invert(T), T)):
        assert np.allclose(product, np.eye(4), atol=1e-12)

    points = np.array([[1.0, 2.0, 3.0], [-4.0, 0.5, -1.5]])
    back = transform_points(invert(T), transform_points(T, points))
    assert np.allclose(back, points, atol=1e-12)


def test_box_lidar_to_enu_and_back():
    T_enu_lidar = np.eye(4)
    T_enu_lidar[:3, :3] = _rotation_zyx(2.9, 0.12, -0.08)
    T_enu_lidar[:3, 3] = [5.0, -7.0, 1.2]

    center_lidar = np.array([3.2, -1.4, 0.5])
    yaw_lidar = wrap_yaw(-2.95)

    center_enu, yaw_enu = transform_box(T_enu_lidar, center_lidar, yaw_lidar)
    assert abs(yaw_enu) <= math.pi
    assert -math.pi <= yaw_enu < math.pi
    assert np.allclose(transform_points(T_enu_lidar, center_lidar), center_enu)

    center_back, yaw_back = transform_box(invert(T_enu_lidar), center_enu, yaw_enu)
    assert np.linalg.norm(center_back - center_lidar) < 1e-3
    assert abs(wrap_yaw(yaw_back - yaw_lidar)) < 1e-6

    assert wrap_yaw(math.pi) == -math.pi
    assert -math.pi <= wrap_yaw(-math.pi - 0.1) < math.pi


def test_novatel_fixture_to_enu():
    fixes = [
        (NOVATEL_DIR / f"{i:010d}.txt").read_text().split() for i in range(3)
    ]
    extrinsics = yaml.safe_load(EXTRINSICS.read_text())
    T_imu_lidar = invert(np.array(extrinsics["T_LIDAR_GPSIMU"], dtype=np.float64))

    origin = None
    for fix, expected_offset in zip(fixes, EXPECTED_ENU_OFFSETS):
        T_enu_imu, T_enu_lidar, origin = novatel_to_pose(
            fix, origin=origin, T_imu_lidar=T_imu_lidar
        )
        assert np.allclose(T_enu_imu[:3, 3], expected_offset, atol=1e-2)
        assert np.allclose(
            T_enu_lidar, compose(T_enu_imu, T_imu_lidar), atol=1e-12
        )

        # Novatel azimuth is clockwise from north, so yaw = -azimuth.
        expected_heading = wrap_yaw(-math.radians(float(fix[9])))
        assert abs(wrap_yaw(yaw_of(T_enu_imu) - expected_heading)) < 2e-3

        # Lidar x forward aligns with the direction of travel (yaw ~ +12 deg).
        assert abs(wrap_yaw(yaw_of(T_enu_lidar) - math.radians(11.3))) < 0.02

    assert np.allclose(origin, EXPECTED_ORIGIN, atol=1e-9)

    # Pure-yaw row with zero roll/pitch matches -azimuth exactly.
    flat_fix = [43.0, -80.0, 300.0, -36.0, 0.01, 0.01, 0.02, 0.0, 0.0, 90.0]
    T_enu_imu, T_enu_lidar, _ = novatel_to_pose(flat_fix)
    assert T_enu_lidar is None
    assert yaw_of(T_enu_imu) == pytest.approx(-math.pi / 2, abs=1e-12)
