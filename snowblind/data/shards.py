"""Per-drive shard packing and unpacking for the R2 working set.

Each uncompressed tar holds dataset-root-relative files, Parquet tables and a sha256 manifest.
"""

from __future__ import annotations

import calendar
import hashlib
import io
import json
import tarfile
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from snowblind.data.geometry import novatel_to_pose
from snowblind.data.records import DriveInfo, Frame, write_tables

R2_PREFIX = "snowblind/v1"
PARTS = ("labeled", "raw_lidar", "raw_poses")
RECORDS_ROOT = "_records"
MANIFEST_VERSION = 1
CAMERA_JPEG_QUALITY = 90
CAMERA_LONG_SIDE = 1024
_MAT4 = pa.list_(pa.float64(), 16)

POSES_SCHEMA = pa.schema(
    [
        ("timestamp_ns", pa.int64()),
        ("lat", pa.float64()),
        ("lon", pa.float64()),
        ("altitude", pa.float64()),
        ("undulation", pa.float64()),
        ("roll", pa.float64()),
        ("pitch", pa.float64()),
        ("azimuth", pa.float64()),
        ("ins_status", pa.int32()),
        ("position_type", pa.int32()),
        ("T_enu_imu", _MAT4),
        ("T_enu_lidar", _MAT4),
    ]
)


def shard_key(dataset: str, part: str, drive_id: str) -> str:
    """R2 key of the tar for one drive and part."""
    return f"{R2_PREFIX}/{dataset}/{part}/{drive_id}.tar"


def manifest_key(dataset: str, part: str, drive_id: str) -> str:
    """R2 key of the per-shard manifest JSON."""
    return f"{R2_PREFIX}/manifest/{dataset}/{part}/{drive_id}.json"


def records_dir(dataset: str, drive_id: str, part: str) -> str:
    """Dataset-root-relative directory holding a shard's tables and manifest."""
    return f"{RECORDS_ROOT}/{dataset}/{drive_id}/{part}"


def manifest_path(dataset: str, drive_id: str, part: str) -> str:
    return f"{records_dir(dataset, drive_id, part)}/manifest.json"


def _shard_camera_path(path: str) -> str:
    return Path(path).with_suffix(".jpg").as_posix() if path.lower().endswith(".png") else path


def _write_camera_jpeg(src: Path, dst: Path) -> None:
    with Image.open(src) as image:
        image = image.convert("RGB")
        width, height = image.size
        # Real frames are 1280 px wide; small fixtures are left at their size.
        scale = min(1.0, CAMERA_LONG_SIDE / max(width, height))
        if scale < 1.0:
            size = (round(width * scale), round(height * scale))
            image = image.resize(size, Image.Resampling.LANCZOS)
        dst.parent.mkdir(parents=True, exist_ok=True)
        image.save(dst, format="JPEG", quality=CAMERA_JPEG_QUALITY)


class _HashingReader:
    """File wrapper that hashes and counts bytes as tarfile reads them."""

    def __init__(self, handle):
        self._handle = handle
        self.sha256 = hashlib.sha256()
        self.size = 0

    def read(self, size: int = -1) -> bytes:
        chunk = self._handle.read(size)
        self.sha256.update(chunk)
        self.size += len(chunk)
        return chunk


def _add_member(tar: tarfile.TarFile, name: str, fileobj, size: int) -> dict:
    info = tarfile.TarInfo(name)
    info.size = size
    info.mtime = 0
    info.mode = 0o644
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    reader = _HashingReader(fileobj)
    tar.addfile(info, reader)
    if reader.size != size:
        raise IOError(f"{name}: expected {size} bytes, read {reader.size}")
    return {"path": name, "size": size, "sha256": reader.sha256.hexdigest()}


def pack_shard(
    root: str | Path,
    dataset: str,
    drive_id: str,
    part: str,
    out_path: str | Path,
    drives: Sequence[DriveInfo],
    frames: Sequence[Frame] | None = None,
    poses: pa.Table | None = None,
) -> dict:
    """Pack one drive and part into a tar shard at out_path; return manifest and tar hash."""
    if part not in PARTS:
        raise ValueError(f"unknown part {part!r}; expected one of {PARTS}")
    root = Path(root)
    out = Path(out_path)
    camera_sources: dict[str, Path] = {}
    if frames is not None:
        # raw_lidar shards carry no images, so their frames have no camera paths.
        if part == "labeled":
            rewritten = []
            for frame in frames:
                members = []
                for path in frame.camera_paths:
                    member = _shard_camera_path(path)
                    source = root / path
                    if not source.is_file() and (root / member).is_file():
                        source = root / member
                    camera_sources[member] = source
                    members.append(member)
                rewritten.append(replace(frame, camera_paths=members))
            frames = rewritten
        else:
            frames = [replace(f, camera_paths=[]) for f in frames]

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        records = records_dir(dataset, drive_id, part)
        table_dir = stage / "tables"
        tables = []
        if part == "raw_poses":
            if poses is None:
                raise ValueError("raw_poses shard requires poses")
            write_tables(table_dir, drives, [])
            pq.write_table(poses, table_dir / "poses.parquet")
            tables = ["drives.parquet", "poses.parquet"]
        else:
            if frames is None:
                raise ValueError(f"{part} shard requires frames")
            write_tables(table_dir, drives, frames)
            tables = ["drives.parquet", "frames.parquet", "boxes.parquet"]

        # Collect members as (member path, source file, kind); table members come first.
        actions: list[tuple[str, Path, str]] = [
            (f"{records}/{name}", table_dir / name, "table") for name in tables
        ]
        lidar_paths = {frame.lidar_path for frame in frames or []}
        for rel in sorted(lidar_paths):
            src = root / rel
            if not src.is_file():
                raise FileNotFoundError(src)
            actions.append((rel, src, "lidar"))
        for member, src in sorted(camera_sources.items()):
            # Missing camera folders are left as table paths without files.
            if not src.is_file():
                continue
            if src.suffix.lower() == ".png":
                staged = stage / "cams" / member
                _write_camera_jpeg(src, staged)
                actions.append((member, staged, "camera"))
            else:
                actions.append((member, src, "camera"))
        actions.sort(key=lambda action: (action[2] != "table", action[0]))

        manifest_name = manifest_path(dataset, drive_id, part)
        manifest = {
            "version": MANIFEST_VERSION,
            "dataset": dataset,
            "drive_id": drive_id,
            "part": part,
            "tar_key": shard_key(dataset, part, drive_id),
            "records_dir": records,
            "tables": tables,
            "members": [],
        }

        out.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out, "w") as tar:
            for name, src, _kind in actions:
                with open(src, "rb") as handle:
                    manifest["members"].append(
                        _add_member(tar, name, handle, src.stat().st_size)
                    )
            payload = json.dumps(manifest, indent=1, sort_keys=False).encode()
            _add_member(tar, manifest_name, io.BytesIO(payload), len(payload))

    digest = hashlib.sha256()
    with open(out, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return {
        "manifest": manifest,
        "path": str(out),
        "size": out.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def _checked_relpath(path: str) -> Path:
    rel = Path(path)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"unsafe shard member path: {path!r}")
    return rel


def read_manifest(shard_path: str | Path) -> dict:
    """Read the manifest member of a shard without extracting the data."""
    with tarfile.open(shard_path, "r") as tar:
        for member in tar.getmembers():
            if member.name.startswith(f"{RECORDS_ROOT}/") and member.name.endswith("/manifest.json"):
                return json.loads(tar.extractfile(member).read().decode())
    raise ValueError(f"{shard_path}: no manifest member")


def unpack_shard(shard_path: str | Path, dest_root: str | Path, verify: bool = True) -> dict:
    """Extract a shard under dest_root (a dataset root), checking manifest sizes and sha256."""
    dest = Path(dest_root)
    with tarfile.open(shard_path, "r") as tar:
        members = {m.name: m for m in tar.getmembers() if m.isfile()}
        manifests = [
            name
            for name in members
            if name.startswith(f"{RECORDS_ROOT}/") and name.endswith("/manifest.json")
        ]
        if len(manifests) != 1:
            raise ValueError(f"{shard_path}: expected one manifest member")
        manifest_name = manifests[0]
        manifest_bytes = tar.extractfile(members[manifest_name]).read()
        manifest = json.loads(manifest_bytes.decode())

        entries = manifest["members"]
        entry_by_path = {entry["path"]: entry for entry in entries}
        expected = set(entry_by_path) | {manifest_name}
        if verify and set(members) != expected:
            missing = sorted(expected - set(members))
            extra = sorted(set(members) - expected)
            raise ValueError(f"{shard_path}: member mismatch missing={missing} extra={extra}")

        for entry in entries:
            name = entry["path"]
            rel = _checked_relpath(name)
            if name not in members:
                raise ValueError(f"{shard_path}: missing member {name}")
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            size = 0
            source = tar.extractfile(members[name])
            with open(target, "wb") as handle:
                while chunk := source.read(1 << 20):
                    digest.update(chunk)
                    size += len(chunk)
                    handle.write(chunk)
            if verify and (size != entry["size"] or digest.hexdigest() != entry["sha256"]):
                raise ValueError(f"{shard_path}: checksum mismatch for {name}")

        manifest_target = dest / _checked_relpath(manifest_name)
        manifest_target.parent.mkdir(parents=True, exist_ok=True)
        manifest_target.write_bytes(manifest_bytes)
    return manifest


def _timestamp_ns(text: str) -> int:
    # timestamps.txt is "YYYY-MM-DD HH:MM:SS.nnnnnnnnn" on a UTC-like clock.
    integer, fraction = text.strip().split(".")
    seconds = calendar.timegm(time.strptime(integer, "%Y-%m-%d %H:%M:%S"))
    return seconds * 1_000_000_000 + int(fraction.ljust(9, "0")[:9])


def novatel_poses(
    root: str | Path,
    dataset: str,
    drive_id: str,
    origin: Sequence[float],
    T_imu_lidar,
) -> pa.Table:
    """Convert every raw Novatel row of a drive to ENU poses (pose table)."""
    raw = Path(root) / dataset / drive_id / "raw" / "novatel"
    lines = (raw / "timestamps.txt").read_text().splitlines()
    timestamps = [_timestamp_ns(line) for line in lines if line.strip()]
    files = sorted((raw / "data").glob("*.txt"))
    if len(files) != len(timestamps):
        raise ValueError(f"{raw}: {len(files)} data files vs {len(timestamps)} timestamps")
    origin_tuple = tuple(float(v) for v in origin)
    rows = []
    for timestamp_ns, path in zip(timestamps, files):
        values = path.read_text().split()
        T_enu_imu, T_enu_lidar, _ = novatel_to_pose(
            values, origin=origin_tuple, T_imu_lidar=T_imu_lidar
        )
        rows.append(
            {
                "timestamp_ns": timestamp_ns,
                "lat": float(values[0]),
                "lon": float(values[1]),
                "altitude": float(values[2]),
                "undulation": float(values[3]),
                "roll": float(values[7]),
                "pitch": float(values[8]),
                "azimuth": float(values[9]),
                "ins_status": int(float(values[13])),
                "position_type": int(float(values[14])),
                "T_enu_imu": T_enu_imu.ravel().tolist(),
                "T_enu_lidar": T_enu_lidar.ravel().tolist(),
            }
        )
    return pa.Table.from_pylist(rows, schema=POSES_SCHEMA)
