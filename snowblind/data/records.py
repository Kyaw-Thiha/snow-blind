"""Drive, frame and box records plus their Parquet shard tables.

T_A_B maps B to A; yaw in radians in [-pi, pi); metres; integer ns; paths relative to dataset root.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


@dataclass
class CameraCalib:
    """Per-camera intrinsics and lidar-to-camera extrinsic."""

    name: str  # e.g. "00 camera_F"
    image_width: int
    image_height: int
    camera_matrix: np.ndarray  # 3x3 pixel intrinsics K
    distortion_coefficients: np.ndarray  # plumb_bob [k1, k2, p1, p2, k3]
    T_cam_lidar: np.ndarray  # 4x4 lidar -> camera


@dataclass
class Calib:
    """Drive calibration: cameras (empty when there are none) and the lidar-to-IMU extrinsic."""

    cameras: list[CameraCalib]
    T_imu_lidar: np.ndarray  # 4x4 lidar -> IMU


@dataclass
class DriveInfo:
    """Per-drive metadata and calibration."""

    dataset: str  # "cadc", "cadc_clear" or "kradar"
    drive_id: str  # "YYYY_MM_DD/NNNN" for CADC, drive number for K-Radar
    split: str  # e.g. "train", "val", "test"
    snowfall_level: int | None  # 0..4, None if unknown
    road_snow_cover: str | None  # "Covered" or "None"
    enu_origin: np.ndarray  # (lat_deg, lon_deg, ellipsoidal_height_m)
    calib: Calib
    paired_drive_ids: list[str]  # CADC <-> CADC-clear pairs


@dataclass
class Box:
    """One annotated object in a frame, in lidar and drive-ENU frames."""

    track_id: str  # CADC uuid, CADC-clear "<date>/<seq>-<n>" or K-Radar "<id>_<segment>"
    cls: str  # internal class or "ignore"
    raw_label: str  # original 3d_ann.json label string
    center_lidar: np.ndarray  # (x, y, z) metres in lidar frame
    size: np.ndarray  # (l, w, h) metres: length along heading, width, height
    yaw_lidar: float  # radians about lidar +z
    center_enu: np.ndarray  # (x, y, z) metres in drive ENU frame
    yaw_enu: float  # radians about ENU +z
    stationary: bool
    points_count: int


@dataclass
class Frame:
    """One lidar frame, raw or labeled, with optional aligned boxes."""

    drive_id: str
    frame_idx: int  # raw index within the source sequence
    timestamp_ns: int
    is_labeled: bool
    labeled_idx: int | None  # index into labeled data / 3d_ann.json, if labeled
    T_enu_lidar: np.ndarray  # 4x4 lidar -> ENU
    lidar_path: str  # relative to the dataset root
    camera_paths: list[str]  # paths relative to root; empty without cameras
    boxes: list[Box] = field(default_factory=list)


_MAT4 = pa.list_(pa.float64(), 16)
_VEC3 = pa.list_(pa.float64(), 3)
_MAT3 = pa.list_(pa.float64(), 9)
_DOUBLE_LIST = pa.list_(pa.float64())

_CAMERA_STRUCT = pa.struct(
    [
        ("name", pa.string()),
        ("image_width", pa.int32()),
        ("image_height", pa.int32()),
        ("camera_matrix", _MAT3),
        ("distortion_coefficients", _DOUBLE_LIST),
        ("T_cam_lidar", _MAT4),
    ]
)
_CALIB_STRUCT = pa.struct(
    [
        ("cameras", pa.list_(_CAMERA_STRUCT)),
        ("T_imu_lidar", _MAT4),
    ]
)

DRIVES_SCHEMA = pa.schema(
    [
        ("dataset", pa.string()),
        ("drive_id", pa.string()),
        ("split", pa.string()),
        ("snowfall_level", pa.int8()),
        ("road_snow_cover", pa.string()),
        ("enu_origin", _VEC3),
        ("calib", _CALIB_STRUCT),
        ("paired_drive_ids", pa.list_(pa.string())),
    ]
)

FRAMES_SCHEMA = pa.schema(
    [
        ("drive_id", pa.string()),
        ("frame_idx", pa.int64()),
        ("timestamp_ns", pa.int64()),
        ("is_labeled", pa.bool_()),
        ("labeled_idx", pa.int64()),
        ("T_enu_lidar", _MAT4),
        ("lidar_path", pa.string()),
        ("camera_paths", pa.list_(pa.string())),
    ]
)

BOXES_SCHEMA = pa.schema(
    [
        ("drive_id", pa.string()),
        ("frame_idx", pa.int64()),
        ("track_id", pa.string()),
        ("cls", pa.string()),
        ("raw_label", pa.string()),
        ("center_lidar", _VEC3),
        ("size", _VEC3),
        ("yaw_lidar", pa.float64()),
        ("center_enu", _VEC3),
        ("yaw_enu", pa.float64()),
        ("stationary", pa.bool_()),
        ("points_count", pa.int32()),
    ]
)


def _flatten(array: np.ndarray) -> list[float]:
    return np.asarray(array, dtype=np.float64).ravel().tolist()


def _matrix(flat: list[float], shape: tuple[int, ...]) -> np.ndarray:
    return np.asarray(flat, dtype=np.float64).reshape(shape)


def _drive_row(drive: DriveInfo) -> dict:
    cameras = [
        {
            "name": cam.name,
            "image_width": cam.image_width,
            "image_height": cam.image_height,
            "camera_matrix": _flatten(cam.camera_matrix),
            "distortion_coefficients": _flatten(cam.distortion_coefficients),
            "T_cam_lidar": _flatten(cam.T_cam_lidar),
        }
        for cam in drive.calib.cameras
    ]
    return {
        "dataset": drive.dataset,
        "drive_id": drive.drive_id,
        "split": drive.split,
        "snowfall_level": drive.snowfall_level,
        "road_snow_cover": drive.road_snow_cover,
        "enu_origin": _flatten(drive.enu_origin),
        "calib": {
            "cameras": cameras,
            "T_imu_lidar": _flatten(drive.calib.T_imu_lidar),
        },
        "paired_drive_ids": list(drive.paired_drive_ids),
    }


def _frame_row(frame: Frame) -> dict:
    return {
        "drive_id": frame.drive_id,
        "frame_idx": frame.frame_idx,
        "timestamp_ns": frame.timestamp_ns,
        "is_labeled": frame.is_labeled,
        "labeled_idx": frame.labeled_idx,
        "T_enu_lidar": _flatten(frame.T_enu_lidar),
        "lidar_path": frame.lidar_path,
        "camera_paths": list(frame.camera_paths),
    }


def _box_row(drive_id: str, frame_idx: int, box: Box) -> dict:
    return {
        "drive_id": drive_id,
        "frame_idx": frame_idx,
        "track_id": box.track_id,
        "cls": box.cls,
        "raw_label": box.raw_label,
        "center_lidar": _flatten(box.center_lidar),
        "size": _flatten(box.size),
        "yaw_lidar": box.yaw_lidar,
        "center_enu": _flatten(box.center_enu),
        "yaw_enu": box.yaw_enu,
        "stationary": box.stationary,
        "points_count": box.points_count,
    }


def write_tables(
    out_dir: str | Path, drives: Sequence[DriveInfo], frames: Sequence[Frame]
) -> None:
    """Write drives.parquet, frames.parquet and boxes.parquet into out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    box_rows = [
        _box_row(frame.drive_id, frame.frame_idx, box)
        for frame in frames
        for box in frame.boxes
    ]
    tables = {
        "drives.parquet": pa.Table.from_pylist(
            [_drive_row(d) for d in drives], schema=DRIVES_SCHEMA
        ),
        "frames.parquet": pa.Table.from_pylist(
            [_frame_row(f) for f in frames], schema=FRAMES_SCHEMA
        ),
        "boxes.parquet": pa.Table.from_pylist(box_rows, schema=BOXES_SCHEMA),
    }
    for name, table in tables.items():
        pq.write_table(table, out / name)


def read_tables(out_dir: str | Path) -> tuple[list[DriveInfo], list[Frame]]:
    """Read the three shard tables from out_dir and reattach boxes to frames."""
    src = Path(out_dir)
    drive_rows = pq.read_table(src / "drives.parquet").to_pylist()
    frame_rows = pq.read_table(src / "frames.parquet").to_pylist()
    box_rows = pq.read_table(src / "boxes.parquet").to_pylist()

    drives = []
    for row in drive_rows:
        calib_row = row["calib"]
        cameras = [
            CameraCalib(
                name=cam["name"],
                image_width=cam["image_width"],
                image_height=cam["image_height"],
                camera_matrix=_matrix(cam["camera_matrix"], (3, 3)),
                distortion_coefficients=np.asarray(
                    cam["distortion_coefficients"], dtype=np.float64
                ),
                T_cam_lidar=_matrix(cam["T_cam_lidar"], (4, 4)),
            )
            for cam in calib_row["cameras"]
        ]
        drives.append(
            DriveInfo(
                dataset=row["dataset"],
                drive_id=row["drive_id"],
                split=row["split"],
                snowfall_level=row["snowfall_level"],
                road_snow_cover=row["road_snow_cover"],
                enu_origin=_matrix(row["enu_origin"], (3,)),
                calib=Calib(
                    cameras=cameras,
                    T_imu_lidar=_matrix(calib_row["T_imu_lidar"], (4, 4)),
                ),
                paired_drive_ids=list(row["paired_drive_ids"]),
            )
        )

    boxes_by_frame: dict[tuple[str, int], list[Box]] = {}
    for row in box_rows:
        box = Box(
            track_id=row["track_id"],
            cls=row["cls"],
            raw_label=row["raw_label"],
            center_lidar=_matrix(row["center_lidar"], (3,)),
            size=_matrix(row["size"], (3,)),
            yaw_lidar=row["yaw_lidar"],
            center_enu=_matrix(row["center_enu"], (3,)),
            yaw_enu=row["yaw_enu"],
            stationary=row["stationary"],
            points_count=row["points_count"],
        )
        key = (row["drive_id"], row["frame_idx"])
        boxes_by_frame.setdefault(key, []).append(box)

    frames = [
        Frame(
            drive_id=row["drive_id"],
            frame_idx=row["frame_idx"],
            timestamp_ns=row["timestamp_ns"],
            is_labeled=row["is_labeled"],
            labeled_idx=row["labeled_idx"],
            T_enu_lidar=_matrix(row["T_enu_lidar"], (4, 4)),
            lidar_path=row["lidar_path"],
            camera_paths=list(row["camera_paths"]),
            boxes=boxes_by_frame.get((row["drive_id"], row["frame_idx"]), []),
        )
        for row in frame_rows
    ]
    return drives, frames
