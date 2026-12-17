"""Torch-free per-frame BEVFusion input view built from Snowblind records.

Labeled frames take sweeps and poses from the time-ordered raw lidar stream.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from snowblind.data.geometry import compose, invert
from snowblind.data.records import Box, DriveInfo, Frame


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
    )


def build_views(
    drive: DriveInfo,
    raw_frames: Sequence[Frame],
    labeled_frames: Sequence[Frame],
    num_sweeps: int = 9,
) -> list[BEVFusionFrame]:
    """Build one BEVFusion view per labeled frame using the shared raw list."""
    return [
        build_view(drive, frame, raw_frames, num_sweeps=num_sweeps)
        for frame in sorted(labeled_frames, key=lambda frame: frame.timestamp_ns)
    ]
