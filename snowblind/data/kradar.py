"""Load downloaded K-Radar drives (os2-64 lidar) into DriveInfo and Frame records.

Labels are at the lidar's 10 Hz, so the "labeled" and "raw" parts hold the same frames.
Drives load from labels and poses alone, so tracking and forecasting still work after the
lidar is deleted. There are no cameras, GPS or map. ENU here means a local frame that
starts at the first pose.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from snowblind.data.cadc import _load_drive_stats
from snowblind.data.classes import internal_class, load_classes
from snowblind.data.geometry import transform_box
from snowblind.data.records import Box, Calib, DriveInfo, Frame

DATASET = "kradar"
# Drive 47 pauses for 33 s; tracks and forecasts must not be joined across that.
MAX_GAP_NS = 1_000_000_000
# Sweeps older than this are dropped, for drive 47's hole.
MAX_SWEEP_AGE_NS = 600_000_000
# K-Radar's poses come from lidar odometry and drift, so this is looser than CADC's 0.25 m.
STATIONARY_SPREAD_M = 1.0


def marker(root: Path, drive_id: str) -> Path:
    """Pose file, which the download script fetches after the drive's labels."""
    return Path(root) / DATASET / "poses" / f"gt_{int(drive_id):02d}.txt"


def drive_length(root: Path, drive_id: str) -> int:
    return sum(1 for _ in (Path(root) / DATASET / "labels" / drive_id).glob("*.txt"))


def _points_in_box(points: np.ndarray, center: np.ndarray, size: np.ndarray, yaw: float) -> int:
    near = points[np.abs(points[:, :2] - center[:2]).max(axis=1) < size[:2].max()]
    offset = near[:, :3] - center
    c, s = math.cos(yaw), math.sin(yaw)
    local = np.stack(
        [offset[:, 0] * c + offset[:, 1] * s, offset[:, 1] * c - offset[:, 0] * s, offset[:, 2]], 1
    )
    return int((np.abs(local) <= size / 2).all(axis=1).sum())


def load_drive(
    root: str | Path, dataset: str, drive_id: str, part: str = "labeled", stats: Any = None
) -> tuple[DriveInfo, list[Frame]]:
    """Load one drive from root/kradar; both parts return every labelled frame.

    points_count is -1 for boxes whose lidar file isn't on disk.
    """
    if part not in ("labeled", "raw"):
        raise ValueError(f"unknown part {part!r}")
    root = Path(root)
    base = root / DATASET
    classes = load_classes()
    entry = _load_drive_stats(dataset, drive_id, stats)
    info = DriveInfo(
        dataset=dataset,
        drive_id=drive_id,
        split=entry.get("split", "test"),
        snowfall_level=None,
        road_snow_cover=None,
        enu_origin=np.zeros(3),
        calib=Calib(cameras=[], T_imu_lidar=np.eye(4)),
        paired_drive_ids=[],
    )
    poses = np.loadtxt(base / "poses" / f"gt_{int(drive_id):02d}.txt").reshape(-1, 3, 4)
    label_files = sorted((base / "labels" / drive_id).glob("*.txt"))
    if len(poses) != len(label_files):
        raise ValueError(f"{drive_id}: {len(poses)} poses for {len(label_files)} label files")

    frames: list[Frame] = []
    centers: dict[str, list[np.ndarray]] = {}
    segment, previous = 0, None
    for index, path in enumerate(label_files):
        header, *rows = path.read_text().splitlines()
        # Header: "* idx(tesseract_os2-64_...)=00006_00001_..., timestamp=1647650394.531374413"
        number = int(header.split("=")[1].split("_")[1])
        seconds, fraction = header.split("timestamp=")[1].strip().split(".")
        timestamp = int(seconds) * 1_000_000_000 + int(fraction.ljust(9, "0")[:9])
        if previous is not None and timestamp - previous > MAX_GAP_NS:
            segment += 1
        previous = timestamp
        lidar = base / drive_id / "os2-64" / f"{number:05d}.bin"
        points = (
            np.fromfile(lidar, dtype=np.float32).reshape(-1, 4) if lidar.is_file() else None
        )
        T = np.eye(4)
        T[:3] = poses[index]
        boxes, seen = [], set()
        for row_index, row in enumerate(rows):
            fields = [value.strip() for value in row.split(",")]
            # "*", visibility, track id, class, x, y, z, yaw in degrees, HALF length, width, height
            label = fields[3]
            x, y, z, yaw, *half = map(float, fields[4:11])
            center, size = np.array([x, y, z]), 2 * np.array(half)
            yaw = math.remainder(math.radians(yaw), 2 * math.pi)
            center_enu, yaw_enu = transform_box(T, center, yaw)
            track = f"{fields[2]}_{segment}"
            # Id -1 means "no identity"; a repeated id would also merge two objects.
            if fields[2] == "-1" or track in seen:
                track = f"noid_{index}_{row_index}"
            seen.add(track)
            cls = internal_class(label, classes)
            boxes.append(Box(
                track_id=track, cls=cls, raw_label=label, center_lidar=center, size=size,
                yaw_lidar=yaw, center_enu=center_enu, yaw_enu=yaw_enu, stationary=False,
                points_count=-1 if points is None else _points_in_box(points, center, size, yaw),
            ))
            centers.setdefault(track, []).append(center_enu)
        frames.append(Frame(
            drive_id=drive_id, frame_idx=index, timestamp_ns=timestamp, is_labeled=True,
            labeled_idx=index, T_enu_lidar=T, lidar_path=lidar.relative_to(root).as_posix(),
            camera_paths=[], boxes=boxes,
        ))
    still = {
        track: bool(np.linalg.norm(np.array(xyz)[:, :2] - xyz[0][:2], axis=1).max()
                    < STATIONARY_SPREAD_M)
        for track, xyz in centers.items()
    }
    for frame in frames:
        for box in frame.boxes:
            box.stationary = still[box.track_id]
    return info, frames
