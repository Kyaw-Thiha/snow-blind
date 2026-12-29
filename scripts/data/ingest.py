"""Stream CADC/CADC-clear drives from wiselab, pack shards and upload to R2.

Resumable per shard via manifest objects; `--merge-manifest` collects them into manifest.jsonl.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from snowblind.data import shards  # noqa: E402
from snowblind.data.r2 import R2Client  # noqa: E402
from snowblind.data.splits import load_split_entries  # noqa: E402

CONFIG_PATH = REPO_ROOT / "configs" / "data" / "cadc.yaml"
MERGED_MANIFEST_KEY = f"{shards.R2_PREFIX}/manifest.jsonl"
_BLOCK_SIZE = 4 * 1024 * 1024

_local = threading.local()


def _bump_download(n: int) -> None:
    _local.downloaded = getattr(_local, "downloaded", 0) + n


def _downloaded() -> int:
    return getattr(_local, "downloaded", 0)


class _CountingReader:
    """Read wrapper that counts compressed bytes pulled from the network."""

    def __init__(self, reader):
        self._reader = reader

    def read(self, size: int = -1) -> bytes:
        data = self._reader.read(size)
        _bump_download(len(data))
        return data


class _HTTPRangeFile(io.RawIOBase):
    """Seekable read-only view of an HTTP URL using ranged GETs."""

    def __init__(self, url: str, block_size: int = _BLOCK_SIZE, cache_blocks: int = 8):
        self.url = url
        self.block_size = block_size
        self.cache_blocks = cache_blocks
        self.size = _remote_size(url)
        self.pos = 0
        self._blocks: dict[int, bytes] = {}
        self._order: list[int] = []

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"bad whence {whence}")
        return self.pos

    def _block(self, index: int) -> bytes:
        if index in self._blocks:
            return self._blocks[index]
        start = index * self.block_size
        end = min(self.size, start + self.block_size) - 1
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={start}-{end}"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            status = getattr(response, "status", None)
            data = response.read()
        # A 200 is only usable for a request that covered the whole small file.
        if status != 206 and not (status == 200 and self.size <= self.block_size):
            raise RuntimeError(f"server ignored Range for {self.url} (status {status})")
        self._blocks[index] = data
        _bump_download(len(data))
        self._order.append(index)
        while len(self._order) > self.cache_blocks:
            self._blocks.pop(self._order.pop(0), None)
        return data

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = self.size - self.pos
        if size == 0 or self.pos >= self.size:
            return b""
        size = min(size, self.size - self.pos)
        chunks = []
        remaining = size
        while remaining > 0:
            index, offset = divmod(self.pos, self.block_size)
            block = self._block(index)
            take = min(remaining, len(block) - offset)
            chunks.append(block[offset : offset + take])
            self.pos += take
            remaining -= take
        return b"".join(chunks)


def _remote_size(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            length = response.headers.get("Content-Length")
            if length is not None:
                return int(length)
    except (urllib.error.HTTPError, urllib.error.URLError):
        pass
    request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        # Content-Range: bytes 0-0/12345
        return int(response.headers["Content-Range"].rsplit("/", 1)[1])


def _safe_join(dest: Path, member: str) -> Path:
    rel = Path(member)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"unsafe archive member {member!r}")
    return dest / rel


def _copy_stream(src, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as handle:
        shutil.copyfileobj(src, handle, 1 << 20)


def _extract_zip(url: str, dest: Path, wanted) -> None:
    with _HTTPRangeFile(url) as remote:
        with zipfile.ZipFile(remote) as archive:
            for info in archive.infolist():
                if info.is_dir() or not wanted(info.filename):
                    continue
                with archive.open(info) as source:
                    _copy_stream(source, _safe_join(dest, info.filename))


def _stream_tar_zst(url: str, consume) -> None:
    """Stream tar.zst members to consume(member, source) until it returns True."""
    import zstandard

    with urllib.request.urlopen(url, timeout=120) as response:
        reader = zstandard.ZstdDecompressor().stream_reader(_CountingReader(response))
        # Stream members in archive order without seeking.
        with tarfile.open(fileobj=reader, mode="r|") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                if consume(member, archive.extractfile(member)):
                    return


def _extract_tar_zst(url: str, dest: Path, wanted) -> None:
    def save(member, source) -> bool:
        if not wanted(member.name):
            return False
        target = _safe_join(dest, member.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as handle:
            shutil.copyfileobj(source, handle, 1 << 20)
        return False

    _stream_tar_zst(url, save)


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response:
        with open(dest, "wb") as handle:
            shutil.copyfileobj(response, handle, 1 << 20)
    _bump_download(dest.stat().st_size)


def _archive_url(base: str, dataset: str, drive_id: str, kind: str) -> str:
    date, sequence = drive_id.split("/", 1)
    if dataset == "cadc":
        names = {
            "calib": f"{date}/calib.zip",
            "ann": f"{date}/{sequence}/3d_ann.json",
            "labeled": f"{date}/{sequence}/labeled.zip",
            "raw": f"{date}/{sequence}/raw.zip",
        }
    else:
        names = {
            "calib": f"{date}/calib.tar.zst",
            "ann": f"{date}/{sequence}/3d_ann.json",
            "labeled": f"{date}/{sequence}/labeled.tar.zst",
            "raw": f"{date}/{sequence}/raw.tar.zst",
        }
    return base.rstrip("/") + "/" + names[kind]


def _is_image_dir(name: str) -> bool:
    return name.startswith("labeled/") and name.split("/")[1] in {
        f"image_{i:02d}" for i in range(8)
    }


def _labeled_wanted(name: str, timestamps_only: bool = False) -> bool:
    if name.endswith("/timestamps.txt"):
        return name.startswith("labeled/") and (
            _is_image_dir(name) or name.startswith(("labeled/lidar_points/", "labeled/novatel/"))
        )
    if timestamps_only:
        return False
    return (
        name.startswith("labeled/lidar_points/")
        or name.startswith("labeled/novatel/")
        or _is_image_dir(name)
    )


def _raw_wanted(name: str, lidar_data: bool, lidar_timestamps: bool) -> bool:
    if name.startswith("raw/novatel/"):
        return True
    if name.startswith("raw/lidar_points_corrected/"):
        if name.endswith("/timestamps.txt"):
            return lidar_timestamps
        return lidar_data
    return False


def _extract_archive(url: str, dataset: str, dest: Path, wanted) -> None:
    if dataset == "cadc":
        _extract_zip(url, dest, wanted)
    else:
        _extract_tar_zst(url, dest, wanted)


def _drive_parts(entry: dict) -> list[str]:
    parts = ["labeled"]
    if entry.get("include_raw"):
        parts += ["raw_lidar", "raw_poses"]
    return parts


def _extract_drive_tree(
    tmp_root: Path, config: dict, entry: dict, parts: list[str]
) -> Path:
    """Extract the D4 files needed for the pending parts plus raw/novatel into tmp_root."""
    dataset = entry["dataset"]
    drive_id = entry["drive_id"]
    date, sequence = drive_id.split("/", 1)
    base = config["urls"][dataset]
    drive_root = tmp_root / dataset / date / sequence
    if not (tmp_root / dataset / date / "calib").exists():
        calib_url = _archive_url(base, dataset, drive_id, "calib")
        _extract_archive(
            calib_url, dataset, tmp_root / dataset / date, lambda name: name.startswith("calib/")
        )

    ann_url = _archive_url(base, dataset, drive_id, "ann")
    _download(ann_url, drive_root / "3d_ann.json")

    labeled_url = _archive_url(base, dataset, drive_id, "labeled")
    # Raw parts only need the labeled timestamps to map raw frames to labeled ones.
    timestamps_only = "labeled" not in parts
    _extract_archive(
        labeled_url,
        dataset,
        drive_root,
        lambda name: _labeled_wanted(name, timestamps_only),
    )
    # Every shard of a drive must share raw/novatel poses and origin.
    raw_url = _archive_url(base, dataset, drive_id, "raw")
    _extract_archive(
        raw_url,
        dataset,
        drive_root,
        lambda name: _raw_wanted(
            name,
            lidar_data="raw_lidar" in parts,
            lidar_timestamps="raw_lidar" in parts or "raw_poses" in parts,
        ),
    )
    novatel_dir = drive_root / "raw" / "novatel"
    if (
        not (novatel_dir / "timestamps.txt").is_file()
        or not (novatel_dir / "data").is_dir()
        or not any((novatel_dir / "data").iterdir())
    ):
        raise FileNotFoundError(
            f"{dataset}/{drive_id}: raw/novatel missing from temp tree {novatel_dir}"
        )
    return tmp_root


def _process_drive(
    entry: dict,
    parts: list[str],
    config: dict,
    tmp_base: Path,
    client: R2Client,
) -> list[dict]:
    from snowblind.data import cadc

    dataset = entry["dataset"]
    drive_id = entry["drive_id"]
    pending = [
        part
        for part in parts
        if not client.exists(shards.manifest_key(dataset, part, drive_id))
    ]
    if not pending:
        print(f"[skip] {dataset}/{drive_id}: all shards already in R2", flush=True)
        return []

    _local.downloaded = 0
    started = time.perf_counter()
    upload_bytes = 0
    upload_seconds = 0.0
    work = tmp_base / f"{dataset}-{drive_id.replace('/', '-')}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    uploaded = []
    try:
        root = _extract_drive_tree(work, config, entry, pending)
        loaded: dict[str, tuple] = {}

        def load(part: str):
            if part not in loaded:
                loaded[part] = cadc.load_drive(
                    root, dataset, drive_id, part="raw" if part != "labeled" else "labeled"
                )
            return loaded[part]

        for part in pending:
            tar_path = work / f"{part}.tar"
            if part == "raw_poses":
                drive, _ = load("raw_lidar")
                poses = shards.novatel_poses(
                    root,
                    dataset,
                    drive_id,
                    drive.enu_origin,
                    drive.calib.T_imu_lidar,
                )
                packed = shards.pack_shard(
                    root, dataset, drive_id, part, tar_path, [drive], poses=poses
                )
            else:
                drive, frames = load(part)
                packed = shards.pack_shard(
                    root, dataset, drive_id, part, tar_path, [drive], frames=frames
                )
            tar_key = shards.shard_key(dataset, part, drive_id)
            manifest = dict(packed["manifest"])
            manifest["tar_size"] = packed["size"]
            manifest["tar_sha256"] = packed["sha256"]
            upload_started = time.perf_counter()
            client.upload_file(tar_path, tar_key)
            client.put_json(manifest, shards.manifest_key(dataset, part, drive_id))
            upload_seconds += time.perf_counter() - upload_started
            upload_bytes += packed["size"]
            tar_path.unlink()
            uploaded.append(manifest)
            print(
                f"[done] {dataset}/{drive_id} {part}: "
                f"{len(manifest['members'])} members, {packed['size']} bytes",
                flush=True,
            )
    finally:
        shutil.rmtree(work, ignore_errors=True)
    wall = time.perf_counter() - started
    downloaded = _downloaded()
    print(
        f"[stats] {dataset}/{drive_id}: wall={wall:.1f}s downloaded={downloaded} B "
        f"({downloaded / 1e6 / max(wall, 1e-9):.1f} MB/s) uploaded={upload_bytes} B "
        f"({upload_bytes / 1e6 / max(upload_seconds, 1e-9):.1f} MB/s upload)",
        flush=True,
    )
    return uploaded


def _merge_manifest(client: R2Client) -> int:
    keys = sorted(client.list(f"{shards.R2_PREFIX}/manifest/"))
    keys = [key for key in keys if key.endswith(".json")]
    lines = []
    for key in keys:
        manifest = client.get_json(key)
        compact = {k: v for k, v in manifest.items() if k != "members"}
        compact["manifest_key"] = key
        compact["member_count"] = len(manifest.get("members", []))
        lines.append(json.dumps(compact, sort_keys=True))
    client.upload_bytes(
        ("\n".join(lines) + ("\n" if lines else "")).encode(),
        MERGED_MANIFEST_KEY,
        content_type="application/jsonl",
    )
    print(f"merged {len(lines)} shard manifests into {MERGED_MANIFEST_KEY}")
    return len(lines)


def _select_entries(config: dict, args) -> list[dict]:
    entries = config["dev_subset"]
    if args.all:
        entries = []
        for dataset in ("cadc", "cadc_clear"):
            entries += [
                {"dataset": dataset, "drive_id": drive_id, "include_raw": True}
                for drive_id in sorted(load_split_entries(dataset))
            ]
    if args.drive:
        by_id = {entry["drive_id"]: entry for entry in entries}
        selected = []
        for spec in args.drive:
            # Accept "drive_id" (dev_subset lookup) or "dataset:drive_id" (all parts).
            if ":" in spec:
                dataset, drive_id = spec.split(":", 1)
            else:
                dataset, drive_id = None, spec
            entry = by_id.get(drive_id)
            if entry is not None and (dataset is None or entry["dataset"] == dataset):
                selected.append(entry)
            else:
                selected.append(
                    {"dataset": dataset or "cadc", "drive_id": drive_id, "include_raw": True}
                )
        entries = selected
    if args.limit is not None:
        entries = entries[: args.limit]
    return entries


def _dry_run(entries: list[dict], config: dict, client: R2Client | None) -> None:
    for entry in entries:
        dataset = entry["dataset"]
        drive_id = entry["drive_id"]
        base = config["urls"][dataset]
        parts = _drive_parts(entry)
        print(f"{dataset} {drive_id} (include_raw={bool(entry.get('include_raw'))})")
        print(f"  parts: {', '.join(parts)}")
        total = 0
        for kind in ("calib", "ann", "labeled") + (("raw",) if entry.get("include_raw") else ()):
            url = _archive_url(base, dataset, drive_id, kind)
            try:
                size = _remote_size(url)
                size_text = f"{size:,} B"
                total += size
            except Exception as error:  # report unreachable sizes instead of failing the plan
                size_text = f"unavailable ({error})"
            keep = {
                "calib": "calib/",
                "ann": "3d_ann.json",
                "labeled": "labeled/{lidar_points,novatel,image_00..07} (lidar .bin as is, PNG -> JPEG q90 1024 px in shard)",
                "raw": "raw/{lidar_points_corrected,novatel} only (no raw images)",
            }[kind]
            print(f"  {kind:8s} {size_text:>18s}  {url}")
            print(f"           keep: {keep}")
        print(f"  source total: {total:,} B")
        if client is not None:
            for part in parts:
                key = shards.manifest_key(dataset, part, drive_id)
                status = "done (skip)" if client.exists(key) else "pending"
                print(f"  r2 {part:9s}: {status}  [{key}]")
    print("dry run: no downloads, no uploads")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="print plan and sizes only")
    parser.add_argument("--drive", action="append", default=[], help="drive_id YYYY_MM_DD/NNNN")
    parser.add_argument(
        "--all", action="store_true", help="every drive in configs/data/splits for both datasets"
    )
    parser.add_argument("--limit", type=int, default=None, help="first N dev_subset drives")
    parser.add_argument(
        "--max-on-disk", type=int, default=2, help="max drives extracted locally at once"
    )
    parser.add_argument(
        "--tmp-dir",
        default=None,
        help="temp dir (default: <dataset root>/_ingest_tmp)",
    )
    parser.add_argument(
        "--merge-manifest", action="store_true", help="merge per-shard manifests into manifest.jsonl"
    )
    args = parser.parse_args()

    with open(CONFIG_PATH) as handle:
        config = yaml.safe_load(handle)

    client = None
    try:
        client = R2Client()
    except Exception as error:
        if not args.dry_run:
            raise
        print(f"warning: R2 not checked: {error}")

    if args.merge_manifest:
        if client is None:
            raise SystemExit("R2 client unavailable")
        _merge_manifest(client)
        return 0

    entries = _select_entries(config, args)
    if args.dry_run:
        _dry_run(entries, config, client)
        return 0

    env_name = config.get("dataset_root_env")
    dataset_root = Path(
        os.environ.get(env_name, config["dataset_root"]) if env_name else config["dataset_root"]
    )
    tmp_base = Path(args.tmp_dir) if args.tmp_dir else dataset_root / "_ingest_tmp"
    tmp_base.mkdir(parents=True, exist_ok=True)
    if client is None:
        raise SystemExit("R2 client unavailable")

    failures = 0
    with ThreadPoolExecutor(max_workers=max(1, args.max_on_disk)) as pool:
        futures = {
            pool.submit(
                _process_drive,
                entry,
                _drive_parts(entry),
                config,
                tmp_base,
                client,
            ): entry
            for entry in entries
        }
        for future, entry in futures.items():
            try:
                future.result()
            except Exception as error:
                failures += 1
                print(
                    f"[failed] {entry['dataset']}/{entry['drive_id']}: {error}",
                    flush=True,
                )
    if failures:
        return 1
    _merge_manifest(client)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
