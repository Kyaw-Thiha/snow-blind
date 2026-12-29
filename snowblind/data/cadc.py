"""Load extracted CADC / CADC-clear drives into DriveInfo and Frame records."""

from __future__ import annotations

import calendar
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from snowblind.data.classes import internal_class, load_classes
from snowblind.data.geometry import invert, novatel_to_pose, regular_clock_ns, transform_box
from snowblind.data.records import Box, Calib, CameraCalib, DriveInfo, Frame
from snowblind.data.splits import load_split_entries

MAX_MATCH_OFFSET_NS = 50_000_000

_CALIB_CACHE: dict[str, Calib] = {}


def _parse_timestamp(line: str) -> int:
    stamp, _, fraction = line.strip().partition(".")
    base = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    return calendar.timegm(base.timetuple()) * 1_000_000_000 + int(
        fraction.ljust(9, "0")[:9]
    )


def _read_timestamps(path: Path) -> np.ndarray:
    stamps = [_parse_timestamp(line) for line in path.read_text().splitlines() if line.strip()]
    timestamps = np.asarray(stamps, dtype=np.int64)
    if len(timestamps) > 1 and (np.diff(timestamps) <= 0).any():
        raise ValueError(f"timestamps are not strictly increasing: {path}")
    return timestamps


def _load_calib(calib_dir: Path) -> Calib:
    key = str(calib_dir.resolve())
    if key in _CALIB_CACHE:
        return _CALIB_CACHE[key]
    extrinsics = yaml.safe_load((calib_dir / "extrinsics.yaml").read_text())
    cameras = []
    for index in range(8):
        meta = yaml.safe_load((calib_dir / f"{index:02d}.yaml").read_text())
        distortion = np.asarray(
            meta["distortion_coefficients"]["data"], dtype=np.float64
        ).ravel()
        # Cameras 04 and 06 list four plumb_bob coefficients; k3 is zero.
        if distortion.size < 5:
            distortion = np.pad(distortion, (0, 5 - distortion.size))
        # Use the direct T_LIDAR_CAMxx set as the devkit does: the anchor-composed
        # chain holds a second estimate that differs by up to 2.8 deg and 0.31 m.
        T_cam_lidar = invert(
            np.asarray(extrinsics[f"T_LIDAR_CAM{index:02d}"], dtype=np.float64)
        )
        cameras.append(
            CameraCalib(
                name=meta["camera_name"],
                image_width=int(meta["image_width"]),
                image_height=int(meta["image_height"]),
                camera_matrix=np.asarray(
                    meta["camera_matrix"]["data"], dtype=np.float64
                ).reshape(3, 3),
                distortion_coefficients=distortion,
                T_cam_lidar=T_cam_lidar,
            )
        )
    # T_LIDAR_GPSIMU maps IMU -> lidar, so its inverse is lidar -> IMU.
    T_imu_lidar = invert(np.asarray(extrinsics["T_LIDAR_GPSIMU"], dtype=np.float64))
    calib = Calib(cameras=cameras, T_imu_lidar=T_imu_lidar)
    _CALIB_CACHE[key] = calib
    return calib


def _load_drive_stats(dataset: str, drive_id: str, stats: Any) -> dict[str, Any]:
    if stats is None:
        return load_split_entries(dataset).get(drive_id, {})
    if isinstance(stats, dict):
        config = stats
    else:
        path = Path(stats)
        config = yaml.safe_load(path.read_text()) if path.is_file() else {}
    return (config or {}).get("drives", {}).get(drive_id, {}) or {}


def _novatel_source(drive_dir: Path) -> Path:
    # Raw novatel (~20 Hz) has a row near every raw frame and is used for the whole
    # drive; labeled novatel only covers labeled frames, so it is the fallback.
    for part in ("raw", "labeled"):
        folder = drive_dir / part / "novatel"
        if (folder / "timestamps.txt").is_file():
            return folder
    raise FileNotFoundError(f"no novatel folder under {drive_dir}")


def _read_novatel(folder: Path) -> tuple[np.ndarray, list[list[float]]]:
    timestamps = _read_timestamps(folder / "timestamps.txt")
    fixes = [
        [float(value) for value in (folder / "data" / f"{index:010d}.txt").read_text().split()]
        for index in range(len(timestamps))
    ]
    return timestamps, fixes


def match_labeled_to_raw(
    labeled_ns: np.ndarray,
    raw_ns: np.ndarray,
    max_offset_ns: int = MAX_MATCH_OFFSET_NS,
) -> list[int]:
    """Map each labeled timestamp to its nearest raw frame index within max_offset_ns."""
    labeled_ns = np.asarray(labeled_ns, dtype=np.int64)
    raw_ns = np.asarray(raw_ns, dtype=np.int64)
    if len(raw_ns) == 0:
        raise ValueError("no raw timestamps to match against")
    positions = np.searchsorted(raw_ns, labeled_ns)
    left = np.clip(positions - 1, 0, len(raw_ns) - 1)
    right = np.clip(positions, 0, len(raw_ns) - 1)
    nearest = np.where(
        np.abs(labeled_ns - raw_ns[left]) <= np.abs(raw_ns[right] - labeled_ns),
        left,
        right,
    )
    offsets = np.abs(raw_ns[nearest] - labeled_ns)
    if (offsets > max_offset_ns).any():
        raise ValueError(
            f"labeled frame has no raw frame within {max_offset_ns} ns "
            f"(max offset {int(offsets.max())} ns)"
        )
    if len(nearest) > 1 and (np.diff(nearest) <= 0).any():
        raise ValueError("raw-to-labeled frame mapping is not strictly increasing")
    return nearest.tolist()


def _relative(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def _labeled_camera_paths(root: Path, drive_dir: Path, index: int) -> list[str]:
    paths = []
    for camera in range(8):
        folder = drive_dir / "labeled" / f"image_{camera:02d}" / "data"
        candidates = sorted(folder.glob(f"{index:010d}.*"))
        chosen = next(
            (path for path in candidates if path.suffix == ".png"),
            candidates[0] if candidates else folder / f"{index:010d}.png",
        )
        paths.append(_relative(root, chosen))
    return paths


class _RawCameraTable:
    """Per-camera raw image timestamps, resolved by timestamp within each camera folder."""

    def __init__(self, root: Path, drive_dir: Path):
        self.root = root
        self.cameras: list[tuple[np.ndarray, list[Path]]] | None = None
        tables = []
        for camera in range(8):
            folder = drive_dir / "raw" / f"image_{camera:02d}"
            stamp_file = folder / "timestamps.txt"
            if not stamp_file.is_file():
                return
            stamps = _read_timestamps(stamp_file)
            files = [
                folder / "data" / f"{index:010d}.png"
                for index in range(len(stamps))
            ]
            if not all(path.is_file() for path in files):
                return
            tables.append((stamps, files))
        self.cameras = tables

    def paths_at(self, timestamp_ns: int) -> list[str]:
        if self.cameras is None:
            return []
        paths = []
        for stamps, files in self.cameras:
            index = int(np.argmin(np.abs(stamps - timestamp_ns)))
            if abs(int(stamps[index]) - timestamp_ns) > MAX_MATCH_OFFSET_NS:
                return []
            paths.append(_relative(self.root, files[index]))
        return paths


def _boxes_from_cuboids(
    cuboids: list[dict[str, Any]],
    T_enu_lidar: np.ndarray,
    classes: dict[str, Any],
    track_enu: dict[str, list[np.ndarray]],
    fallback_stationary: list[Box],
) -> list[Box]:
    boxes = []
    for cuboid in cuboids:
        position = cuboid["position"]
        dimensions = cuboid["dimensions"]
        center = np.array(
            [position["x"], position["y"], position["z"]], dtype=np.float64
        )
        # dimensions are (width, length, height); Box.size is (length, width, height).
        size = np.array(
            [dimensions["y"], dimensions["x"], dimensions["z"]], dtype=np.float64
        )
        yaw = float(cuboid["yaw"])
        center_enu, yaw_enu = transform_box(T_enu_lidar, center, yaw)
        stationary = cuboid.get("stationary")
        box = Box(
            track_id=str(cuboid["uuid"]),
            cls=internal_class(cuboid["label"], classes),
            raw_label=cuboid["label"],
            center_lidar=center,
            size=size,
            yaw_lidar=yaw,
            center_enu=center_enu,
            yaw_enu=yaw_enu,
            stationary=bool(stationary) if stationary is not None else True,
            points_count=int(cuboid.get("points_count", 0)),
        )
        if stationary is None:
            fallback_stationary.append(box)
        track_enu.setdefault(box.track_id, []).append(center_enu)
        boxes.append(box)
    return boxes


def _resolve_fallback_stationary(
    fallback_stationary: list[Box], track_enu: dict[str, list[np.ndarray]]
) -> None:
    # With no stationary flag in the annotation, a track is stationary when its
    # ENU centers stay within 0.25 m of the first observed center.
    for box in fallback_stationary:
        centers = np.asarray(track_enu[box.track_id])
        spread = float(np.linalg.norm(centers - centers[0], axis=1).max())
        box.stationary = spread < 0.25


def load_drive(
    root: str | Path,
    dataset: str,
    drive_id: str,
    part: str = "labeled",
    stats: Any = None,
) -> tuple[DriveInfo, list[Frame]]:
    """Load one drive part from root/<dataset>/<drive_id>.

    part="labeled" returns labeled frames; part="raw" returns every raw lidar frame in order.
    """
    if part not in ("labeled", "raw"):
        raise ValueError(f"unknown part {part!r}")
    root = Path(root)
    drive_dir = root / dataset / drive_id
    if not drive_dir.is_dir():
        raise FileNotFoundError(f"drive directory not found: {drive_dir}")
    date = drive_id.split("/")[0]
    calib = _load_calib(root / dataset / date / "calib")

    entry = _load_drive_stats(dataset, drive_id, stats)
    info = DriveInfo(
        dataset=dataset,
        drive_id=drive_id,
        split=entry.get("split"),
        snowfall_level=entry.get("snowfall_level"),
        road_snow_cover=entry.get("road_snow_cover"),
        enu_origin=np.zeros(3),  # filled below once the first fix is known
        calib=calib,
        paired_drive_ids=list(entry.get("paired_drive_ids") or []),
    )

    nov_source = _novatel_source(drive_dir)
    nov_ts, nov_fixes = _read_novatel(nov_source)
    origin = novatel_to_pose(nov_fixes[0], None, None)[2]
    info.enu_origin = np.asarray(origin, dtype=np.float64)
    pose_ts = nov_ts
    if nov_source.parent.name == "raw":
        # Raw novatel timestamps are arrival times; recover the 20 Hz measurement clock.
        xy = np.array(
            [novatel_to_pose(fix, origin, None)[0][:2, 3] for fix in nov_fixes],
            dtype=np.float64,
        )
        pose_ts = regular_clock_ns(nov_ts, xy)

    pose_cache: dict[int, np.ndarray] = {}

    def pose_at(timestamp_ns: int) -> np.ndarray:
        if timestamp_ns in pose_cache:
            return pose_cache[timestamp_ns]
        right = int(np.searchsorted(pose_ts, timestamp_ns))
        if right < len(pose_ts) and int(pose_ts[right]) == timestamp_ns:
            fix = nov_fixes[right]
        elif right == 0 or right >= len(pose_ts):
            fix = nov_fixes[0 if right == 0 else -1]
        else:
            left = right - 1
            span = int(pose_ts[right]) - int(pose_ts[left])
            fraction = (timestamp_ns - int(pose_ts[left])) / span
            # Raw novatel is ~20 Hz; interpolate at the frame timestamp rather than
            # snapping to the nearest row (up to 25 ms / ~0.4 m error at 15 m/s).
            a, b = nov_fixes[left], nov_fixes[right]
            fix = list(a)
            for field in (0, 1, 2, 3, 7, 8):
                fix[field] = a[field] + fraction * (b[field] - a[field])
            # Azimuth wraps at 360 degrees; interpolate the shortest angle delta.
            delta = (b[9] - a[9] + 180.0) % 360.0 - 180.0
            fix[9] = a[9] + fraction * delta
        pose = novatel_to_pose(fix, origin, calib.T_imu_lidar)[1]
        pose_cache[timestamp_ns] = pose
        return pose

    classes = load_classes()
    ann_path = drive_dir / "3d_ann.json"
    annotations = json.loads(ann_path.read_text()) if ann_path.is_file() else []
    track_enu: dict[str, list[np.ndarray]] = {}
    fallback_stationary: list[Box] = []

    labeled_dir = drive_dir / "labeled"
    labeled_file = labeled_dir / "lidar_points" / "timestamps.txt"
    labeled_timestamps = (
        _read_timestamps(labeled_file) if labeled_file.is_file() else None
    )

    frames: list[Frame] = []
    if part == "labeled":
        if labeled_timestamps is None:
            raise FileNotFoundError(f"labeled lidar timestamps not found: {labeled_file}")
        for index, timestamp in enumerate(labeled_timestamps):
            entry_ann = annotations[index] if index < len(annotations) else {}
            cuboids = entry_ann.get("cuboids", [])
            annotated = len(cuboids) > 0
            T_enu_lidar = pose_at(int(timestamp))
            boxes = (
                _boxes_from_cuboids(
                    cuboids, T_enu_lidar, classes, track_enu, fallback_stationary
                )
                if annotated
                else []
            )
            frames.append(
                Frame(
                    drive_id=drive_id,
                    frame_idx=index,
                    timestamp_ns=int(timestamp),
                    is_labeled=annotated,
                    labeled_idx=index if annotated else None,
                    T_enu_lidar=T_enu_lidar,
                    lidar_path=_relative(
                        root,
                        labeled_dir / "lidar_points" / "data" / f"{index:010d}.bin",
                    ),
                    camera_paths=_labeled_camera_paths(root, drive_dir, index),
                    boxes=boxes,
                )
            )
    else:
        raw_dir = drive_dir / "raw"
        corrected_dir = raw_dir / "lidar_points_corrected"
        raw_timestamps = _read_timestamps(corrected_dir / "timestamps.txt")
        matched_raw: dict[int, int] = {}
        if labeled_timestamps is not None:
            for labeled_index, raw_index in enumerate(
                match_labeled_to_raw(labeled_timestamps, raw_timestamps)
            ):
                matched_raw[raw_index] = labeled_index
        cameras = _RawCameraTable(root, drive_dir)
        for index, timestamp in enumerate(raw_timestamps):
            labeled_index = matched_raw.get(index)
            annotated = False
            boxes: list[Box] = []
            if labeled_index is not None and labeled_index < len(annotations):
                cuboids = annotations[labeled_index].get("cuboids", [])
                annotated = len(cuboids) > 0
                if annotated:
                    T_enu_lidar = pose_at(int(timestamp))
                    boxes = _boxes_from_cuboids(
                        cuboids, T_enu_lidar, classes, track_enu, fallback_stationary
                    )
            frames.append(
                Frame(
                    drive_id=drive_id,
                    frame_idx=index,
                    timestamp_ns=int(timestamp),
                    is_labeled=annotated,
                    labeled_idx=labeled_index if annotated else None,
                    T_enu_lidar=pose_at(int(timestamp)),
                    lidar_path=_relative(
                        root, corrected_dir / "data" / f"{index:010d}.bin"
                    ),
                    camera_paths=cameras.paths_at(int(timestamp)),
                    boxes=boxes,
                )
            )

    _resolve_fallback_stationary(fallback_stationary, track_enu)
    return info, frames
