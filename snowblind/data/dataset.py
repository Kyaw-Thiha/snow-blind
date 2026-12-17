"""Reader for one dataset split, backed by original archives or unpacked shards.

Iteration and indexing yield frames of the selected part; paths are relative to the dataset root.
"""

from __future__ import annotations

import json
from bisect import bisect_left
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml
from PIL import Image

from snowblind.data import cadc, shards
from snowblind.data.records import DriveInfo, Frame, read_tables

DATASETS = ("cadc", "cadc_clear")
SPLITS = ("test", "train", "val", None)
PARTS = ("labeled", "raw")
_SHARD_PART = {"labeled": "labeled", "raw": "raw_lidar"}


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
        split_file = cadc.DEFAULT_SPLITS_DIR / f"{dataset}.yaml"
        if not split_file.is_file():
            raise FileNotFoundError(f"split file not found: {split_file}")
        entries = (yaml.safe_load(split_file.read_text()) or {}).get("drives", {})
        self._drives = sorted(
            drive_id
            for drive_id, entry in entries.items()
            if (split is None or entry.get("split") == split)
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
        elif self._original_marker(drive_id, part).is_file():
            info, frames = cadc.load_drive(self.root, self.dataset, drive_id, part=part)
        else:
            raise FileNotFoundError(
                f"{self.dataset}/{drive_id}: no {part} records under {self.root} "
                f"(looked for unpacked shard tables in {self._shard_dir(drive_id, part)} "
                f"and original layout in {self.root / self.dataset / drive_id})"
            )
        frames = sorted(frames, key=lambda frame: frame.timestamp_ns)
        self._records[key] = (info, frames)
        return info, frames

    def _drive_length(self, drive_id: str, part: str) -> int:
        if self._shard_complete(drive_id, part):
            frames_file = self._shard_dir(drive_id, part) / "frames.parquet"
            return pq.read_metadata(frames_file).num_rows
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
        """Load camera `cam` (0-7) of the frame as RGB uint8 (H, W, 3)."""
        if not 0 <= cam < len(frame.camera_paths):
            raise IndexError(
                f"{self.dataset}/{frame.drive_id}: frame has no camera {cam} path"
            )
        path = self.root / frame.camera_paths[cam]
        if not path.is_file():
            raise FileNotFoundError(f"camera image not found: {path}")
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"))
