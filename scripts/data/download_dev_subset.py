"""Download the CADC / CADC-clear dev subset into the original archive layout.

Skips extracted drives and resumes partial downloads; partial raw pulls lidar and novatel only.
"""

from __future__ import annotations

import argparse
import io
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from collections import OrderedDict
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "data" / "cadc.yaml"
CAP_BYTES = 35 * 1024**3  # dev directory cap, including data already present
MIN_FREE_BYTES = 15 * 1024**3
PARTIAL_RAW_PREFIXES = ("raw/lidar_points_corrected/", "raw/novatel/")


def head_size(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=30) as response:
        return int(response.headers["Content-Length"])


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file backed by HTTP Range requests with block caching."""

    def __init__(self, url: str, block_size: int = 2 * 1024 * 1024, max_blocks: int = 32):
        self.url = url
        self.block_size = block_size
        self.max_blocks = max_blocks
        self.size = head_size(url)
        self.position = 0
        self.blocks: OrderedDict[int, bytes] = OrderedDict()
        self.fetched = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.position = offset
        elif whence == io.SEEK_CUR:
            self.position += offset
        elif whence == io.SEEK_END:
            self.position = self.size + offset
        else:
            raise ValueError("invalid whence")
        self.position = max(0, min(self.position, self.size))
        return self.position

    def _block(self, index: int) -> bytes:
        if index in self.blocks:
            self.blocks.move_to_end(index)
            return self.blocks[index]
        start = index * self.block_size
        end = min(start + self.block_size, self.size) - 1
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={start}-{end}"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        self.fetched += len(data)
        self.blocks[index] = data
        if len(self.blocks) > self.max_blocks:
            self.blocks.popitem(last=False)
        return data

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.size - self.position
        size = min(size, self.size - self.position)
        chunks = []
        remaining = size
        while remaining > 0:
            index = self.position // self.block_size
            offset = self.position % self.block_size
            block = self._block(index)
            take = min(remaining, len(block) - offset)
            chunks.append(block[offset : offset + take])
            self.position += take
            remaining -= take
        return b"".join(chunks)


def download_file(url: str, destination: Path, label: str) -> None:
    partial = destination.with_name(destination.name + ".part")
    partial.parent.mkdir(parents=True, exist_ok=True)
    before = partial.stat().st_size if partial.is_file() else 0
    command = ["curl", "-fL", "-sS", "--retry", "3", "--connect-timeout", "30"]
    if before > 0:
        command += ["-C", "-"]
    command += ["-o", str(partial), url]
    start = time.monotonic()
    subprocess.run(command, check=True)
    elapsed = max(time.monotonic() - start, 1e-6)
    total = partial.stat().st_size
    os.replace(partial, destination)
    mb = (total - before) / 1024**2
    print(
        f"  {label}: {total / 1024**2:.1f} MB total, {mb:.1f} MB new in "
        f"{elapsed:.1f} s ({mb / elapsed:.1f} MB/s)",
        flush=True,
    )


def stream_tar_zst(url: str, destination: Path, label: str, wildcards: list[str] | None = None) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    curl = ["curl", "-fL", "-sS", "--retry", "3", "--connect-timeout", "30", url]
    tar = ["tar", "-xf", "-", "-C", str(destination)]
    if wildcards:
        tar += ["--wildcards", *wildcards]
    command = (
        "set -o pipefail; "
        + " ".join(subprocess.list2cmdline([part]) for part in curl)
        + " | zstd -dc | "
        + " ".join(subprocess.list2cmdline([part]) for part in tar)
    )
    total = head_size(url)
    start = time.monotonic()
    subprocess.run(["bash", "-c", command], check=True)
    elapsed = max(time.monotonic() - start, 1e-6)
    mb = total / 1024**2
    print(f"  {label}: {mb:.1f} MB in {elapsed:.1f} s ({mb / elapsed:.1f} MB/s)", flush=True)


def extract_zip_members(url: str, drive_dir: Path, label: str) -> int:
    """Extract only the partial-raw members of a remote zip; returns compressed bytes read."""
    started = time.monotonic()
    extracted = 0
    with HttpRangeFile(url) as handle:
        with zipfile.ZipFile(handle) as archive:
            members = [
                info
                for info in archive.infolist()
                if info.filename.startswith(PARTIAL_RAW_PREFIXES) and not info.is_dir()
            ]
            for info in members:
                destination = drive_dir / info.filename
                if destination.is_file() and destination.stat().st_size == info.file_size:
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                temp = destination.with_name(destination.name + ".tmp")
                with archive.open(info) as source, open(temp, "wb") as target:
                    shutil.copyfileobj(source, target, 1024 * 1024)
                os.replace(temp, destination)
                extracted += 1
        bytes_read = handle.fetched
    elapsed = max(time.monotonic() - started, 1e-6)
    mb = bytes_read / 1024**2
    print(
        f"  {label}: {extracted} files extracted, ~{mb:.1f} MB fetched in "
        f"{elapsed:.1f} s ({mb / elapsed:.1f} MB/s)",
        flush=True,
    )
    return bytes_read


def partial_raw_size(url: str) -> int:
    with HttpRangeFile(url) as handle:
        with zipfile.ZipFile(handle) as archive:
            return sum(
                info.compress_size
                for info in archive.infolist()
                if info.filename.startswith(PARTIAL_RAW_PREFIXES) and not info.is_dir()
            )


def directory_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def free_bytes() -> int:
    return shutil.disk_usage("/home").free


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    parser.add_argument(
        "--only",
        default=None,
        help="restrict to one drive id such as 2018_03_06/0001",
    )
    args = parser.parse_args()

    config = yaml.safe_load(CONFIG.read_text())
    root = Path(os.environ.get(config.get("dataset_root_env", "SNOWBLIND_DATA_ROOT"), config["dataset_root"]))
    urls = config["urls"]

    # Deduplicate calibration downloads for pairs sharing a date.
    calib_jobs: dict[tuple[str, str], tuple[str, Path]] = {}
    drive_seqs: list[tuple[str, str, bool]] = []
    for entry in config["dev_subset"]:
        cadc_id = entry["drive_id"]
        include_raw = bool(entry.get("include_raw", False))
        drive_seqs.append(("cadc", cadc_id, include_raw))
        for paired in entry.get("paired_drive_ids", []):
            drive_seqs.append(("cadc_clear", paired, include_raw))
        calib_jobs[("cadc", cadc_id.split("/")[0])] = (
            f"{urls['cadc']}{cadc_id.split('/')[0]}/calib.zip",
            root / "cadc" / cadc_id.split("/")[0],
        )
        for paired in entry.get("paired_drive_ids", []):
            date = paired.split("/")[0]
            calib_jobs[("cadc_clear", date)] = (
                f"{urls['cadc_clear']}{date}/calib.tar.zst",
                root / "cadc_clear" / date,
            )

    planned_bytes = 0
    jobs: list[tuple[str, str, str, str, Path]] = []
    for (dataset, date), (url, destination) in sorted(calib_jobs.items()):
        if (destination / "calib" / "extrinsics.yaml").is_file():
            print(f"skip  calib   {dataset}/{date} (present)")
            continue
        size = head_size(url)
        planned_bytes += size
        print(f"fetch calib   {dataset}/{date}  {size / 1024**2:.2f} MB")
        jobs.append(("calib", dataset, f"{date}/-", url, destination))

    for dataset, drive_id, want_raw in drive_seqs:
        if args.only and drive_id != args.only:
            continue
        drive_dir = root / dataset / drive_id
        base_url = f"{urls[dataset]}{drive_id}/"
        if all(
            (drive_dir / name).is_file()
            for name in (
                "3d_ann.json",
                "labeled/lidar_points/timestamps.txt",
                "labeled/image_07/timestamps.txt",
            )
        ):
            print(f"skip  labeled {dataset}/{drive_id} (present)")
        else:
            archive_url = base_url + ("labeled.zip" if dataset == "cadc" else "labeled.tar.zst")
            size = head_size(archive_url)
            planned_bytes += size
            print(f"fetch labeled {dataset}/{drive_id}  {size / 1024**3:.2f} GB")
            jobs.append(("labeled", dataset, drive_id, archive_url, drive_dir))
        if want_raw:
            if (
                (drive_dir / "raw" / "lidar_points_corrected" / "timestamps.txt").is_file()
                and (drive_dir / "raw" / "novatel" / "timestamps.txt").is_file()
            ):
                print(f"skip  raw     {dataset}/{drive_id} (present)")
            else:
                # Extract only lidar_points_corrected and novatel, without raw images.
                archive_url = base_url + ("raw.zip" if dataset == "cadc" else "raw.tar.zst")
                if dataset == "cadc":
                    size = partial_raw_size(archive_url)
                    detail = f"{size / 1024**2:.0f} MB partial (lidar_points_corrected + novatel)"
                else:
                    size = 700 * 1024**2
                    detail = "~700 MB estimated partial (lidar_points_corrected + novatel)"
                planned_bytes += size
                print(f"fetch raw     {dataset}/{drive_id}  {detail}")
                jobs.append(("raw", dataset, drive_id, archive_url, drive_dir))

    existing = directory_bytes(root)
    projected = existing + planned_bytes
    print(
        f"\nplan: existing {existing / 1024**3:.2f} GiB + new ~{planned_bytes / 1024**3:.2f} GiB "
        f"= {projected / 1024**3:.2f} GiB (cap {CAP_BYTES / 1024**3:.0f} GiB)"
    )
    projected_free = free_bytes() - planned_bytes
    print(f"free after: {projected_free / 1024**3:.2f} GiB (need >= {MIN_FREE_BYTES / 1024**3:.0f} GiB)")
    if projected > CAP_BYTES:
        sys.exit("planned downloads exceed the dev directory cap")
    if projected_free < MIN_FREE_BYTES:
        sys.exit("planned downloads leave less than the required free space")
    if not args.yes:
        if input("Proceed with downloads? [y/N] ").strip().lower() not in ("y", "yes"):
            return

    for kind, dataset, drive_id, url, destination in jobs:
        started = time.monotonic()
        if kind == "calib":
            if dataset == "cadc":
                temp = destination.with_name("calib.zip")
                download_file(url, temp, f"calib {drive_id}")
                subprocess.run(
                    ["env", "UNZIP_DISABLE_ZIPBOMB_DETECTION=TRUE", "unzip", "-q", "-o", str(temp), "-d", str(destination)],
                    check=True,
                )
                temp.unlink()
            else:
                stream_tar_zst(url, destination, f"calib {drive_id}")
            print(f"done calib {dataset}/{drive_id} in {time.monotonic() - started:.1f} s", flush=True)
            continue

        destination.mkdir(parents=True, exist_ok=True)
        ann_path = destination / "3d_ann.json"
        if not ann_path.is_file():
            ann_url = f"{urls[dataset]}{drive_id}/3d_ann.json"
            download_file(ann_url, ann_path, f"3d_ann {dataset}/{drive_id}")

        if kind == "labeled":
            if dataset == "cadc":
                temp = destination / "labeled.zip"
                download_file(url, temp, f"labeled {dataset}/{drive_id}")
                subprocess.run(
                    ["env", "UNZIP_DISABLE_ZIPBOMB_DETECTION=TRUE", "unzip", "-q", "-o", str(temp), "-d", str(destination)],
                    check=True,
                )
                temp.unlink()
            else:
                stream_tar_zst(url, destination, f"labeled {dataset}/{drive_id}")
        elif dataset == "cadc":
            extract_zip_members(url, destination, f"raw {dataset}/{drive_id}")
        else:
            stream_tar_zst(
                url,
                destination,
                f"raw {dataset}/{drive_id}",
                wildcards=["raw/lidar_points_corrected/*", "raw/novatel/*"],
            )
        print(f"done {kind} {dataset}/{drive_id} in {time.monotonic() - started:.1f} s", flush=True)
        if directory_bytes(root) > CAP_BYTES or free_bytes() < MIN_FREE_BYTES:
            sys.exit("disk limits reached; stopping")


if __name__ == "__main__":
    main()
