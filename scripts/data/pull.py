"""Download shards from R2 and unpack them into a dataset root.

Skips unpacked shards, downloads in parallel, and verifies each tar against its manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import yaml
from botocore.exceptions import ClientError

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from snowblind.data import shards  # noqa: E402
from snowblind.data.r2 import R2Client  # noqa: E402

SPLITS_DIR = REPO_ROOT / "configs" / "data" / "splits"


def _list_values(values: list[str] | None) -> list[str]:
    items: list[str] = []
    for value in values or []:
        items.extend(part.strip() for part in value.split(",") if part.strip())
    return list(dict.fromkeys(items))


def _select_drives(dataset: str, split: str | None, drives_arg: list[str] | None):
    split_file = SPLITS_DIR / f"{dataset}.yaml"
    if not split_file.is_file():
        raise FileNotFoundError(f"split file not found: {split_file}")
    entries = (yaml.safe_load(split_file.read_text()) or {}).get("drives", {})
    requested = _list_values(drives_arg)
    if requested:
        unknown = [drive_id for drive_id in requested if drive_id not in entries]
        if unknown:
            raise ValueError(f"unknown {dataset} drive ids: {', '.join(unknown)}")
        wrong_split = [
            drive_id
            for drive_id in requested
            if split is not None and entries[drive_id].get("split") != split
        ]
        if wrong_split:
            raise ValueError(
                f"drives not in split {split!r}: {', '.join(wrong_split)}"
            )
        return sorted(requested)
    return sorted(
        drive_id
        for drive_id, entry in entries.items()
        if split is None or entry.get("split") == split
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _already_unpacked(
    dest: Path, dataset: str, drive_id: str, part: str
) -> bool:
    manifest_file = dest / shards.manifest_path(dataset, drive_id, part)
    if not manifest_file.is_file():
        return False
    try:
        manifest = json.loads(manifest_file.read_text())
    except (OSError, ValueError):
        return False
    if (
        manifest.get("dataset") != dataset
        or manifest.get("drive_id") != drive_id
        or manifest.get("part") != part
    ):
        return False
    # Check members too, so a deleted file is repaired rather than skipped.
    for member in manifest.get("members", []):
        path = dest / member["path"]
        if not path.is_file() or path.stat().st_size != member["size"]:
            return False
    return True


def _download_batch(
    client: R2Client,
    keys: list[str],
    work: Path,
    workers: int,
    task_info: dict[str, tuple[str, str]],
    download_seconds: dict[str, float],
) -> float:
    original_download = client.download_file

    def timed_download(key: str, path: str | Path) -> Path:
        started = time.perf_counter()
        result = original_download(key, path)
        elapsed = time.perf_counter() - started
        download_seconds[key] = elapsed
        size = Path(path).stat().st_size
        drive_id, part = task_info[key]
        mb_per_s = size / 1e6 / max(elapsed, 1e-9)
        print(
            f"[download] {drive_id} {part}: {size / 1e6:.1f} MB in "
            f"{elapsed:.1f}s ({mb_per_s:.1f} MB/s)",
            flush=True,
        )
        return result

    client.download_file = timed_download
    started = time.perf_counter()
    try:
        client.download_many(keys, work, workers=workers)
    finally:
        client.download_file = original_download
    return time.perf_counter() - started


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("cadc", "cadc_clear"))
    parser.add_argument("--split", default=None, choices=("test", "train", "val"))
    parser.add_argument(
        "--parts",
        nargs="+",
        default=None,
        help=f"comma or space separated subset of {', '.join(shards.PARTS)}",
    )
    parser.add_argument(
        "--drives",
        nargs="+",
        default=None,
        help="drive ids YYYY_MM_DD/NNNN (space or comma separated)",
    )
    parser.add_argument("--dest", required=True, help="dataset root to unpack into")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if args.workers < 1:
        print("error: --workers must be at least 1", file=sys.stderr)
        return 2
    parts = _list_values(args.parts) or list(shards.PARTS)
    bad_parts = [part for part in parts if part not in shards.PARTS]
    if bad_parts:
        print(
            f"error: unknown parts {', '.join(bad_parts)}; "
            f"expected {', '.join(shards.PARTS)}",
            file=sys.stderr,
        )
        return 2
    parts = [part for part in shards.PARTS if part in parts]
    try:
        drives = _select_drives(args.dataset, args.split, args.drives)
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if not drives:
        print("error: no drives selected", file=sys.stderr)
        return 1

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    tasks = [(drive_id, part) for drive_id in drives for part in parts]
    pending: list[tuple[str, str]] = []
    skipped = 0
    for drive_id, part in tasks:
        if _already_unpacked(dest, args.dataset, drive_id, part):
            print(f"[skip] {drive_id} {part}: already unpacked", flush=True)
            skipped += 1
        else:
            pending.append((drive_id, part))
    if not pending:
        print(f"all {len(tasks)} shards already unpacked")
        return 0

    try:
        client = R2Client()
        manifests: dict[str, dict] = {}
        key_info: dict[str, tuple[str, str]] = {}
        missing = []
        for drive_id, part in pending:
            key = shards.shard_key(args.dataset, part, drive_id)
            try:
                manifests[key] = client.get_json(shards.manifest_key(args.dataset, part, drive_id))
                key_info[key] = (drive_id, part)
            except ClientError as error:
                code = error.response.get("Error", {}).get("Code", "error")
                missing.append(f"{drive_id} {part} ({code})")
        if missing:
            print(
                f"error: no shard manifest on R2 for: {', '.join(missing)}",
                file=sys.stderr,
            )
            return 1

        work = Path(tempfile.mkdtemp(prefix=".pull-", dir=dest))
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    total_bytes = 0
    total_download_seconds = 0.0
    unpacked = 0
    started = time.perf_counter()
    try:
        download_seconds: dict[str, float] = {}
        for start in range(0, len(pending), args.workers):
            batch = pending[start : start + args.workers]
            keys = [shards.shard_key(args.dataset, part, drive_id) for drive_id, part in batch]
            total_download_seconds += _download_batch(
                client, keys, work, min(args.workers, len(keys)), key_info, download_seconds
            )
            for drive_id, part in batch:
                key = shards.shard_key(args.dataset, part, drive_id)
                tar = work / key
                expected = manifests[key]
                if tar.stat().st_size != expected["tar_size"]:
                    raise ValueError(
                        f"{key}: size {tar.stat().st_size} != manifest {expected['tar_size']}"
                    )
                digest = _sha256(tar)
                if digest != expected["tar_sha256"]:
                    raise ValueError(f"{key}: sha256 {digest} != manifest {expected['tar_sha256']}")
                unpack_started = time.perf_counter()
                embedded = shards.unpack_shard(tar, dest, verify=True)
                expected_manifest = {
                    name: value
                    for name, value in expected.items()
                    if name not in ("tar_size", "tar_sha256")
                }
                if embedded != expected_manifest:
                    raise ValueError(f"{key}: embedded manifest differs from R2 manifest")
                tar.unlink()
                total_bytes += expected["tar_size"]
                unpacked += 1
                size_mb = expected["tar_size"] / 1e6
                elapsed = time.perf_counter() - unpack_started
                print(
                    f"[unpack] {drive_id} {part}: {size_mb:.1f} MB in "
                    f"{elapsed:.1f}s ({size_mb / max(elapsed, 1e-9):.1f} MB/s)",
                    flush=True,
                )
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    finally:
        shutil.rmtree(work, ignore_errors=True)

    wall = time.perf_counter() - started
    overall_rate = total_bytes / 1e6 / max(total_download_seconds, 1e-9)
    print(
        f"overall: downloaded {unpacked} shards, {total_bytes / 1e6:.1f} MB in "
        f"{total_download_seconds:.1f}s download ({overall_rate:.1f} MB/s), "
        f"{skipped} skipped, {wall:.1f}s wall"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
