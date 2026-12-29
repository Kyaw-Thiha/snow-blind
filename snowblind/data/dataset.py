"""Reader for one dataset split, backed by original archives or unpacked shards.

Iteration and indexing yield frames of the selected part; paths are relative to the dataset root.
"""

from __future__ import annotations

import json
import warnings
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from snowblind.data import cadc, kradar, shards
from snowblind.data.geometry import (
    compose,
    invert,
    novatel_pose_series,
    regular_clock_ns,
    transform_box,
)
from snowblind.data.records import DriveInfo, Frame, read_tables
from snowblind.data.splits import load_split_entries

DATASETS = ("cadc", "cadc_clear", "kradar")
SPLITS = ("test", "train", "val", None)
PARTS = ("labeled", "raw")
_SHARD_PART = {"labeled": "labeled", "raw": "raw_lidar"}


@dataclass
class Sweep:
    """Previous raw lidar sweep aligned into the current frame."""

    frame: Frame
    T_lidar_now_lidar_past: np.ndarray  # 4x4 past lidar -> current lidar


@dataclass
class ProcessedFrame:
    """Processed labeled frame with its previous raw lidar sweeps."""

    frame: Frame
    sweeps: list[Sweep]


def select_processed_frames(
    frames: Sequence[Frame], dataset: str, rate_hz: float = 3.0
) -> list[Frame]:
    """Labeled frames at stack rate; CADC-clear picks the nearest frame to a 3 Hz grid."""
    ordered = sorted(frames, key=lambda frame: frame.timestamp_ns)
    if dataset == kradar.DATASET:
        # K-Radar labels run at 10 Hz; the stack uses every third frame.
        return ordered[::3]
    if dataset != "cadc_clear" or len(ordered) < 2:
        return ordered
    stamps = np.asarray([frame.timestamp_ns for frame in ordered], dtype=np.int64)
    step_ns = int(round(1e9 / rate_hz))
    chosen: list[int] = []
    for grid_ns in range(int(stamps[0]), int(stamps[-1]) + 1, step_ns):
        index = int(np.searchsorted(stamps, grid_ns))
        if index == len(stamps):
            index = len(stamps) - 1
        elif index > 0 and grid_ns - stamps[index - 1] <= stamps[index] - grid_ns:
            index -= 1
        if not chosen or chosen[-1] != index:
            chosen.append(index)
    return [ordered[index] for index in chosen]


_MISSING_POSES_WARNED: set[tuple[str, str, str]] = set()


def _repose_frame_tables(
    root: Path, dataset: str, drive_id: str, info: DriveInfo, frames: list[Frame]
) -> list[Frame]:
    """Recompute frame and box ENU poses from raw_poses on the regular measurement clock."""
    poses_file = root / shards.records_dir(dataset, drive_id, "raw_poses") / "poses.parquet"
    if not poses_file.is_file():
        # Warn once per drive, not on every load.
        key = (str(root.resolve()), dataset, drive_id)
        if key not in _MISSING_POSES_WARNED:
            _MISSING_POSES_WARNED.add(key)
            warnings.warn(
                f"{dataset}/{drive_id}: raw_poses table missing; keeping stored arrival-time poses",
                RuntimeWarning,
                stacklevel=2,
            )
        return frames
    rows = pq.read_table(poses_file).to_pylist()
    arrival = np.array([row["timestamp_ns"] for row in rows], dtype=np.int64)
    raw_poses = np.array([row["T_enu_lidar"] for row in rows], dtype=np.float64).reshape(
        -1, 4, 4
    )
    measure = regular_clock_ns(arrival, raw_poses[:, :2, 3])
    fixes = np.array(
        [
            [
                row["lat"], row["lon"], row["altitude"], row["undulation"],
                0.0, 0.0, 0.0, row["roll"], row["pitch"], row["azimuth"],
            ]
            for row in rows
        ],
        dtype=np.float64,
    )
    queries = np.array([frame.timestamp_ns for frame in frames], dtype=np.int64)
    transforms = novatel_pose_series(
        queries, measure, fixes, tuple(info.enu_origin), info.calib.T_imu_lidar
    )
    for frame, transform in zip(frames, transforms):
        frame.T_enu_lidar = transform
        for box in frame.boxes:
            box.center_enu, box.yaw_enu = transform_box(
                transform, box.center_lidar, box.yaw_lidar
            )
    return frames


class SnowblindDataset:
    """Reader for one dataset split, whether in archive layout or unpacked shards."""

    def __init__(
        self, root: str | Path, dataset: str, split: str | None, part: str = "labeled"
    ):
        if dataset not in DATASETS:
            raise ValueError(f"unknown dataset {dataset!r}; expected one of {DATASETS}")
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
        if part not in PARTS:
            raise ValueError(f"unknown part {part!r}; expected one of {PARTS}")
        self.root = Path(root)
        self.dataset = dataset
        self.split = split
        self.part = part
        self._entries = load_split_entries(dataset)
        self._drives = sorted(
            drive_id
            for drive_id, entry in self._entries.items()
            if (split is None or entry["split"] == split)
            and (
                self._shard_complete(drive_id, part)
                or self._original_marker(drive_id, part).is_file()
            )
        )
        if not self._drives:
            raise FileNotFoundError(
                f"no {part} drives for split {split!r} of {dataset} found under {self.root}"
            )
        self._records: dict[tuple[str, str], tuple[DriveInfo, list[Frame]]] = {}
        self._raw_stamps: dict[str, list[int]] = {}
        self._offsets: list[int] | None = None

    def _shard_dir(self, drive_id: str, part: str) -> Path:
        return self.root / shards.records_dir(self.dataset, drive_id, _SHARD_PART[part])

    def _shard_complete(self, drive_id: str, part: str) -> bool:
        rec = self._shard_dir(drive_id, part)
        manifest_file = rec / "manifest.json"
        if not manifest_file.is_file():
            return False
        try:
            tables = json.loads(manifest_file.read_text()).get("tables", [])
        except (OSError, ValueError):
            return False
        # unpack_shard writes manifest.json last, so it marks a complete unpack.
        needed = {"drives.parquet", "frames.parquet", *tables}
        return all((rec / name).is_file() for name in needed)

    def _original_marker(self, drive_id: str, part: str) -> Path:
        if self.dataset == kradar.DATASET:
            return kradar.marker(self.root, drive_id)
        drive_dir = self.root / self.dataset / drive_id
        if part == "labeled":
            return drive_dir / "labeled" / "lidar_points" / "timestamps.txt"
        return drive_dir / "raw" / "lidar_points_corrected" / "timestamps.txt"

    def _load(self, drive_id: str, part: str) -> tuple[DriveInfo, list[Frame]]:
        key = (drive_id, part)
        if key in self._records:
            return self._records[key]
        if self._shard_complete(drive_id, part):
            drive_rows, frames = read_tables(self._shard_dir(drive_id, part))
            info = next((d for d in drive_rows if d.drive_id == drive_id), None)
            if info is None:
                raise ValueError(
                    f"{self.dataset}/{drive_id}: shard tables have no drive row"
                )
            frames = _repose_frame_tables(self.root, self.dataset, drive_id, info, list(frames))
        elif self._original_marker(drive_id, part).is_file():
            loader = kradar if self.dataset == kradar.DATASET else cadc
            info, frames = loader.load_drive(self.root, self.dataset, drive_id, part=part)
        else:
            raise FileNotFoundError(
                f"{self.dataset}/{drive_id}: no {part} records under {self.root} "
                f"(looked for unpacked shard tables in {self._shard_dir(drive_id, part)} "
                f"and original layout in {self.root / self.dataset / drive_id})"
            )
        # Unpacked shards carry the old split and metadata; the split file is authoritative.
        entry = self._entries.get(drive_id)
        if entry is not None:
            info.split = entry["split"]
            info.snowfall_level = entry["snowfall_level"]
            info.road_snow_cover = entry["road_snow_cover"]
            info.paired_drive_ids = list(entry["paired_drive_ids"])
        frames = sorted(frames, key=lambda frame: frame.timestamp_ns)
        self._records[key] = (info, frames)
        return info, frames

    def _drive_length(self, drive_id: str, part: str) -> int:
        if self._shard_complete(drive_id, part):
            frames_file = self._shard_dir(drive_id, part) / "frames.parquet"
            return pq.read_metadata(frames_file).num_rows
        if self.dataset == kradar.DATASET:
            return kradar.drive_length(self.root, drive_id)
        lines = self._original_marker(drive_id, part).read_text().splitlines()
        return sum(1 for line in lines if line.strip())

    def _ensure_offsets(self) -> list[int]:
        if self._offsets is None:
            offsets = [0]
            for drive_id in self._drives:
                offsets.append(offsets[-1] + self._drive_length(drive_id, self.part))
            self._offsets = offsets
        return self._offsets

    def _check_drive(self, drive_id: str) -> None:
        if drive_id not in self._drives:
            raise KeyError(
                f"{self.dataset}/{drive_id} has no {self.part} records in split "
                f"{self.split!r} under {self.root}"
            )

    def __len__(self) -> int:
        return self._ensure_offsets()[-1]

    def __getitem__(self, index: int) -> Frame:
        offsets = self._ensure_offsets()
        total = offsets[-1]
        if index < 0:
            index += total
        if not 0 <= index < total:
            raise IndexError(index)
        drive_pos = int(np.searchsorted(offsets, index, side="right")) - 1
        drive_id = self._drives[drive_pos]
        _, frames = self._load(drive_id, self.part)
        return frames[index - offsets[drive_pos]]

    def __iter__(self):
        for drive_id in self._drives:
            _, frames = self._load(drive_id, self.part)
            yield from frames

    def drives(self) -> list[str]:
        """Drive ids of the split present under root for the selected part."""
        return list(self._drives)

    def drive_info(self, drive_id: str) -> DriveInfo:
        self._check_drive(drive_id)
        info, _ = self._load(drive_id, self.part)
        return info

    def frames(self, drive_id: str) -> list[Frame]:
        """All frames of the drive for the selected part, in time order."""
        self._check_drive(drive_id)
        _, frames = self._load(drive_id, self.part)
        return list(frames)

    def sweeps(self, frame: Frame, n: int) -> list[Frame]:
        """The previous n raw frames of the drive by timestamp, oldest first."""
        if n < 0:
            raise ValueError(f"sweep size must be non-negative, got {n}")
        _, raw = self._load(frame.drive_id, "raw")
        if frame.drive_id not in self._raw_stamps:
            self._raw_stamps[frame.drive_id] = [f.timestamp_ns for f in raw]
        stop = bisect_left(self._raw_stamps[frame.drive_id], frame.timestamp_ns)
        return raw[max(0, stop - n) : stop]

    def processed_frames(self, drive_id: str, num_sweeps: int = 4) -> list[ProcessedFrame]:
        """Processed labeled frames with their previous raw lidar sweeps."""
        frames = select_processed_frames(self.frames(drive_id), self.dataset)
        processed = []
        for frame in frames:
            T_now_past = invert(frame.T_enu_lidar)
            sweeps = [
                sweep
                for sweep in self.sweeps(frame, num_sweeps)
                if self.dataset != kradar.DATASET
                or frame.timestamp_ns - sweep.timestamp_ns <= kradar.MAX_SWEEP_AGE_NS
            ]
            processed.append(
                ProcessedFrame(
                    frame=frame,
                    sweeps=[Sweep(sweep, compose(T_now_past, sweep.T_enu_lidar)) for sweep in sweeps],
                )
            )
        return processed

    def labeled_to_raw(self, drive_id: str) -> list[Frame]:
        """Raw Frame aligned to each labeled-part frame of the drive by timestamp."""
        self._check_drive(drive_id)
        _, labeled = self._load(drive_id, "labeled")
        _, raw = self._load(drive_id, "raw")
        if drive_id not in self._raw_stamps:
            self._raw_stamps[drive_id] = [f.timestamp_ns for f in raw]
        matched = cadc.match_labeled_to_raw(
            np.asarray([frame.timestamp_ns for frame in labeled], dtype=np.int64),
            np.asarray(self._raw_stamps[drive_id], dtype=np.int64),
        )
        return [raw[index] for index in matched]

    def load_lidar(self, frame: Frame) -> np.ndarray:
        """Load the frame lidar scan as float32 (N, 4) [x, y, z, intensity]."""
        path = self.root / frame.lidar_path
        if not path.is_file():
            raise FileNotFoundError(f"lidar file not found: {path}")
        return np.fromfile(path, dtype=np.float32).reshape(-1, 4)

    def load_image(self, frame: Frame, cam: int) -> np.ndarray:
        """Load camera `cam` of the frame as RGB uint8 (H, W, 3)."""
        if not 0 <= cam < len(frame.camera_paths):
            raise IndexError(
                f"{self.dataset}/{frame.drive_id}: frame has no camera {cam} path"
            )
        path = self.root / frame.camera_paths[cam]
        if not path.is_file():
            raise FileNotFoundError(f"camera image not found: {path}")
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"))
