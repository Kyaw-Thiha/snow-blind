"""Torch-free per-frame BEVFusion input view built from Snowblind records."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from snowblind.data.geometry import compose, invert, wrap_yaw
from snowblind.data.records import Box, DriveInfo, Frame

# CADC lidar ground sits at z ~ -2.2 m; nuScenes LIDAR_TOP sits at -1.84 m.
CADC_GROUND_Z = -2.2
NUSCENES_GROUND_Z = -1.84
GROUND_Z_SHIFT = NUSCENES_GROUND_Z - CADC_GROUND_Z
INTENSITY_SCALE = 255.0  # CADC intensity is k/255; nuScenes lidar intensity is 0..255
# Measured OS2-64 beam centres on clear K-Radar drives 5, 9, 18 (degrees, low to high);
# uneven spacing (-10.54 to +10.70) replaces the nominal -11.25..+11.25 FOV.
OS2_ROW_CENTRES_DEG = (
    -10.54, -10.24, -9.91, -9.58, -9.26, -8.96, -8.62, -8.28,
    -7.98, -7.66, -7.32, -7.06, -6.74, -6.39, -6.06, -5.72,
    -5.40, -5.02, -4.69, -4.36, -4.01, -3.68, -3.36, -3.04,
    -2.69, -2.36, -2.01, -1.68, -1.34, -1.02, -0.66, -0.34,
    0.00, 0.34, 0.71, 1.04, 1.40, 1.74, 2.09, 2.47,
    2.81, 3.16, 3.52, 3.86, 4.20, 4.54, 4.92, 5.25,
    5.61, 5.93, 6.28, 6.63, 6.97, 7.31, 7.68, 8.02,
    8.36, 8.68, 9.04, 9.38, 9.72, 10.04, 10.38, 10.70,
)
OS2_ROWS = len(OS2_ROW_CENTRES_DEG)
_OS2_ROW_MIDPOINTS_DEG = (
    np.asarray(OS2_ROW_CENTRES_DEG[:-1], dtype=np.float32)
    + np.asarray(OS2_ROW_CENTRES_DEG[1:], dtype=np.float32)
) / 2.0
NUM_SWEEPS = 4
NUM_CAMERAS = 8
# CADC lidar is x forward, y left; nuScenes LIDAR_TOP is x right, y forward.
LIDAR_Y_FORWARD_ROTATION = np.array(
    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
)


@dataclass
class Sweep:
    """One previous lidar sweep aligned into the current lidar frame."""

    frame_idx: int
    timestamp_ns: int
    lidar_path: str
    T_lidar_now_lidar_past: np.ndarray  # 4x4 past lidar -> current lidar


@dataclass
class CameraView:
    """One of the eight camera views with intrinsics and lidar extrinsics."""

    name: str
    path: str
    image_width: int
    image_height: int
    camera_matrix: np.ndarray  # 3x3 pixel intrinsics K
    distortion_coefficients: np.ndarray
    T_cam_lidar: np.ndarray  # 4x4 lidar -> camera


@dataclass
class BEVFusionFrame:
    """Everything the BEVFusion data loader needs for one labeled frame."""

    drive_id: str
    frame_idx: int
    timestamp_ns: int
    lidar_path: str
    sweeps: list[Sweep] = field(default_factory=list)  # oldest to newest
    cameras: list[CameraView] = field(default_factory=list)
    boxes: list[Box] = field(default_factory=list)
    T_enu_lidar: np.ndarray | None = None
    box_vel_enu: list[np.ndarray] = field(default_factory=list)  # per box, m/s
    box_vel_lidar: list[np.ndarray] = field(default_factory=list)  # per box, m/s


def build_view(
    drive: DriveInfo,
    labeled_frame: Frame,
    raw_frames: Sequence[Frame],
    num_sweeps: int = 9,
) -> BEVFusionFrame:
    """Build the BEVFusion view for one labeled frame from raw frames."""
    ordered = sorted(raw_frames, key=lambda frame: frame.timestamp_ns)
    positions = {
        frame.timestamp_ns: pos for pos, frame in enumerate(ordered)
    }
    if labeled_frame.timestamp_ns not in positions:
        raise ValueError(
            f"labeled frame timestamp {labeled_frame.timestamp_ns} not in raw frames"
        )
    current_pos = positions[labeled_frame.timestamp_ns]
    T_lidar_now_enu = invert(labeled_frame.T_enu_lidar)

    sweeps = [
        Sweep(
            frame_idx=past.frame_idx,
            timestamp_ns=past.timestamp_ns,
            lidar_path=past.lidar_path,
            T_lidar_now_lidar_past=compose(T_lidar_now_enu, past.T_enu_lidar),
        )
        for past in ordered[max(0, current_pos - num_sweeps):current_pos]
    ]

    if len(labeled_frame.camera_paths) != len(drive.calib.cameras):
        raise ValueError(
            f"expected {len(drive.calib.cameras)} camera paths, "
            f"got {len(labeled_frame.camera_paths)}"
        )
    cameras = [
        CameraView(
            name=cam.name,
            path=path,
            image_width=cam.image_width,
            image_height=cam.image_height,
            camera_matrix=cam.camera_matrix,
            distortion_coefficients=cam.distortion_coefficients,
            T_cam_lidar=cam.T_cam_lidar,
        )
        for cam, path in zip(drive.calib.cameras, labeled_frame.camera_paths)
    ]

    return BEVFusionFrame(
        drive_id=labeled_frame.drive_id,
        frame_idx=labeled_frame.frame_idx,
        timestamp_ns=labeled_frame.timestamp_ns,
        lidar_path=labeled_frame.lidar_path,
        sweeps=sweeps,
        cameras=cameras,
        boxes=list(labeled_frame.boxes),
        T_enu_lidar=labeled_frame.T_enu_lidar,
    )


def build_views(
    drive: DriveInfo,
    raw_frames: Sequence[Frame],
    labeled_frames: Sequence[Frame],
    num_sweeps: int = 9,
) -> list[BEVFusionFrame]:
    """Build one BEVFusion view per labeled frame using the shared raw list."""
    views = [
        build_view(drive, frame, raw_frames, num_sweeps=num_sweeps)
        for frame in sorted(labeled_frames, key=lambda frame: frame.timestamp_ns)
    ]
    add_gt_velocity(views)
    return views


def add_gt_velocity(views: Sequence[BEVFusionFrame]) -> None:
    """Attach finite-difference GT track velocities (ENU and lidar) to every box."""
    ordered = sorted(views, key=lambda view: view.timestamp_ns)
    observations: dict[str, list[tuple[int, int, int, np.ndarray]]] = {}
    for view_pos, view in enumerate(ordered):
        view.box_vel_enu = [np.zeros(2, dtype=np.float32) for _ in view.boxes]
        view.box_vel_lidar = [np.zeros(2, dtype=np.float32) for _ in view.boxes]
        for box_pos, box in enumerate(view.boxes):
            observations.setdefault(box.track_id, []).append(
                (view.timestamp_ns, view_pos, box_pos,
                 np.asarray(box.center_enu[:2], dtype=np.float64))
            )
    for track in observations.values():
        track.sort(key=lambda item: item[0])
        for pos, (stamp, view_pos, box_pos, xy) in enumerate(track):
            if len(track) == 1:
                velocity = np.zeros(2, dtype=np.float64)
            elif pos == 0:
                velocity = (track[1][3] - xy) / ((track[1][0] - stamp) * 1e-9)
            elif pos == len(track) - 1:
                velocity = (xy - track[pos - 1][3]) / ((stamp - track[pos - 1][0]) * 1e-9)
            else:
                velocity = (track[pos + 1][3] - track[pos - 1][3]) / (
                    (track[pos + 1][0] - track[pos - 1][0]) * 1e-9
                )
            view = ordered[view_pos]
            view.box_vel_enu[box_pos] = velocity.astype(np.float32)
            if view.T_enu_lidar is not None:
                rotated = np.asarray(view.T_enu_lidar, dtype=np.float64)[:3, :3].T @ np.array(
                    [velocity[0], velocity[1], 0.0], dtype=np.float64
                )
                view.box_vel_lidar[box_pos] = rotated[:2].astype(np.float32)


# Falling snow near the car returns zero intensity; the z limit keeps the ground.
NEAR_SNOW_RADIUS_M = 20.0
NEAR_SNOW_MIN_Z = -1.7


def near_snow_mask(points: np.ndarray) -> np.ndarray:
    """Zero-intensity points near the car and above ground, for (N, 4) CADC lidar points."""
    return (
        (points[:, 3] == 0)
        & (np.hypot(points[:, 0], points[:, 1]) <= NEAR_SNOW_RADIUS_M)
        & (points[:, 2] > NEAR_SNOW_MIN_Z)
    )


def os2_row_from_elevation(elevation: np.ndarray) -> np.ndarray:
    """Nearest measured OS2-64 row index for each elevation in degrees."""
    row = np.searchsorted(_OS2_ROW_MIDPOINTS_DEG, np.asarray(elevation, dtype=np.float32))
    return np.clip(row, 0, OS2_ROWS - 1)


def os2_row_index(points: np.ndarray) -> np.ndarray:
    """Nearest measured OS2-64 row index for each (N, 4) lidar point."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 4)
    elevation = np.degrees(np.arctan2(pts[:, 2], np.hypot(pts[:, 0], pts[:, 1])))
    return os2_row_from_elevation(elevation)


def row_mask(points: np.ndarray, row_step: int = 1) -> np.ndarray:
    """True for points in every row_step-th measured OS2-64 elevation row."""
    if row_step < 1:
        raise ValueError(f"row_step must be at least 1, got {row_step}")
    if row_step == 1:
        return np.ones(len(points), dtype=bool)
    row = os2_row_index(points)
    return row % int(row_step) == 0


def lidar_point_features(
    points: np.ndarray,
    z_shift: float = GROUND_Z_SHIFT,
    intensity_scale: float = INTENSITY_SCALE,
    intensity_max: float | None = None,
    time_offset_s: float = 0.0,
    y_forward: bool = False,
) -> np.ndarray:
    """CADC (N, 4) xyz+intensity -> BEVFusion (N, 5) nuScenes lidar features."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 4)
    features = np.empty((len(pts), 5), dtype=np.float32)
    features[:, :3] = pts[:, :3]
    if y_forward:
        features[:, :2] = pts[:, :2] @ LIDAR_Y_FORWARD_ROTATION[:2, :2].T.astype(np.float32)
    features[:, 2] += np.float32(z_shift)
    features[:, 3] = pts[:, 3] * np.float32(intensity_scale)
    if intensity_max is not None:
        np.minimum(features[:, 3], np.float32(intensity_max), out=features[:, 3])
    features[:, 4] = np.float32(time_offset_s)  # ring index is replaced by sweep time offset
    return features


def box_to_lidar(
    box: Box,
    z_shift: float = GROUND_Z_SHIFT,
    vel_lidar: np.ndarray | None = None,
    y_forward: bool = False,
) -> np.ndarray:
    """Box (geometric centre, l/w/h, yaw) -> LiDARInstance3DBoxes row (9,), bottom centre."""
    center = np.array(box.center_lidar, dtype=np.float64).reshape(3)
    length, width, height = (float(value) for value in box.size)
    velocity = (
        np.zeros(2, dtype=np.float32)
        if vel_lidar is None
        else np.asarray(vel_lidar, dtype=np.float32).reshape(2)
    )
    yaw = wrap_yaw(float(box.yaw_lidar))
    if y_forward:
        center[:2] = LIDAR_Y_FORWARD_ROTATION[:2, :2] @ center[:2]
        yaw = wrap_yaw(yaw + np.pi / 2.0)
        velocity = (LIDAR_Y_FORWARD_ROTATION[:2, :2] @ velocity).astype(np.float32)
    return np.array(
        [
            center[0],
            center[1],
            center[2] - height / 2.0 + z_shift,
            length,
            width,
            height,
            yaw,
            velocity[0],
            velocity[1],
        ],
        dtype=np.float32,
    )


def lidar_to_box(
    lidar_box: np.ndarray, z_shift: float = GROUND_Z_SHIFT, y_forward: bool = False
) -> tuple[np.ndarray, np.ndarray, float]:
    """LiDARInstance3DBoxes row (x, y, z_bottom, l, w, h, yaw, ...) -> (center, size, yaw)."""
    row = np.asarray(lidar_box, dtype=np.float64).reshape(-1)
    length, width, height = (float(value) for value in row[3:6])
    center = np.array(
        [row[0], row[1], row[2] + height / 2.0 - z_shift], dtype=np.float64
    )
    yaw = wrap_yaw(float(row[6]))
    if y_forward:
        center[:2] = LIDAR_Y_FORWARD_ROTATION[:2, :2].T @ center[:2]
        yaw = wrap_yaw(yaw - np.pi / 2.0)
    return center, np.array([length, width, height], dtype=np.float32), yaw


def lidar_box_rows(view: BEVFusionFrame, y_forward: bool = False) -> np.ndarray:
    """All annotated boxes of a view as LiDARInstance3DBoxes rows (N, 9), velocity included."""
    if not view.boxes:
        return np.zeros((0, 9), dtype=np.float32)
    velocities = view.box_vel_lidar or [None] * len(view.boxes)
    return np.stack(
        [
            box_to_lidar(box, vel_lidar=velocity, y_forward=y_forward)
            for box, velocity in zip(view.boxes, velocities)
        ]
    )
