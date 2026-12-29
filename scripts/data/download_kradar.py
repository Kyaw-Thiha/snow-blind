"""Download K-Radar's os2-64 lidar, labels and poses, one drive at a time.

Frames are converted to float32 (N, 4) x, y, z, intensity files as they stream in; no zip is kept.
Exit codes: 0 done, 75 Google's download limit is active (run again later), 1 error.
"""

from __future__ import annotations

import argparse
import http.client
import io
import json
import re
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from pathlib import Path

import numpy as np

REPO = "https://raw.githubusercontent.com/kaist-avelab/K-Radar/f90c28993d1757ce0236632b4d912c92a14976b2"
LABEL_ZIP = f"{REPO}/tools/revise_label/kradar_revised_label_v2_1.zip"
POSE_URL = f"{REPO}/resources/odometry/gt/gt_{{:02d}}.txt"
DRIVE_URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
# Google Drive ids of each drive's NN_lpc.zip in K-Radar's public folder.
LPC_IDS = {
    5: "1SjiRwos4kAz_0lz7QHl88GGRFgojecCN",
    9: "1Hzg1AfE8h6LHu_AXRDFA-QPVkM-VTw-D",
    12: "12O-48wSWataVMK_jLrRp-L380oXNuWIQ",
    13: "1YYDCgiyqooDEBZGd3GfLt-E2gF972lCX",
    15: "16gxYQNHQnQwAm93-fCYw0HKytjnWHCFa",
    18: "1DxEh6tyJKmQme3qJrhyGKcWYGEMpZPNW",
    20: "1mgQ6dxkR66vSWPsb1q98S0oL5EYuPdgu",
    27: "1HPOxs9LsgRTUjIf5qTyz5p9FyJB_dRF3",
    28: "1WYePfjteQ81pfeAsGknwlK4jSZIGfD7Z",
    29: "1VWUBzu3E8mlNr5ScE6DFy0rKkz7R38LC",
    30: "139TA0yPWOahVI4U8XT0pafKbaTcaId0X",
    31: "1MsGBi-WUhl_-D3efeLgjK2wjcE3Bg5Ob",
    35: "1lmiLPq_xXzITrrD-LXlgjvcnPe15nho8",
    36: "1CYySDxxK_qVaXrySITviX5mATcQQLpKW",
    37: "1jyTtsXPK4g2D5das3kHuotTjwZXBaHWk",
    46: "1lPdp3FbQ8ft7lrl5cHFkAtjGfEEPLPST",
    47: "1Mchb1Oz8Hc3XpZxsJfddqOPT8oPUcWlG",
    50: "1UI61uxpdqQGRHg5xY92kIfIeRVsGhCzy",
    51: "1pswyTJ1RPeZsnxE4y93NF0XgN4iuDKsa",
    52: "1zeF8oZHw7KHNbTX59iQVsFZ6CSpJ4k1p",
    53: "1l4c2efe_McirSnld__FVubV-lvgRNR-S",
    54: "1oA_yjkB6SD8KlVfy5f9Pq3px7p5vji1F",
    55: "1q3XD1bIYOqZR97jpMA0ZjoVyxKHaJo1S",
    56: "1pETRj5rWgfFXqJScrdfflKPM8hoCdvSF",
    57: "1NGa54DdlobdnF9HIIp6H6ipde9BpsYm4",
    58: "1eUN4qj1JAdMEfaGqVO-Wfyv3hl--mAPx",
}
KEEP_FREE_GIB = 8.0
EXIT_QUOTA = 75


class QuotaExceeded(RuntimeError):
    """Google answered with its 'Quota exceeded' page instead of the file."""


def open_range(file_id: str, start: int, end: int):
    """Open bytes start..end (inclusive) of a Drive file, or raise QuotaExceeded."""
    request = urllib.request.Request(
        DRIVE_URL.format(file_id), headers={"Range": f"bytes={start}-{end}"}
    )
    response = urllib.request.urlopen(request, timeout=60)
    # The limit page comes back as HTTP 200 with HTML, so the status alone is not enough.
    if response.status != 206:
        page = response.read(4000).decode("utf-8", "replace")
        if "Quota exceeded" in page:
            raise QuotaExceeded(file_id)
        raise RuntimeError(f"HTTP {response.status}, not a range reply: {page[:200]!r}")
    return response


class RemoteFile(io.RawIOBase):
    """Seekable view of a Drive file, used only to read the zip's file list."""

    def __init__(self, file_id: str):
        self.file_id, self.pos = file_id, 0
        with open_range(file_id, 0, 0) as response:
            self.size = int(response.headers["Content-Range"].rsplit("/", 1)[1])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buffer) -> int:
        count = min(len(buffer), self.size - self.pos)
        if count <= 0:
            return 0
        with open_range(self.file_id, self.pos, self.pos + count - 1) as response:
            data = response.read()
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, open(part, "wb") as out:
        shutil.copyfileobj(response, out)
    part.replace(path)


def get_labels_and_pose(base: Path, drive: int) -> list[int]:
    """Fetch labels and poses if missing; return the os2-64 frame number of each label."""
    label_dir = base / "labels" / str(drive)
    if not label_dir.is_dir():
        archive = base / "labels_v2_1.zip"
        if not archive.is_file():
            fetch(LABEL_ZIP, archive)
        with zipfile.ZipFile(archive) as bundle:
            for name in bundle.namelist():
                match = re.search(r"/(\d+)/(\d+_\d+\.txt)$", name)
                if match and int(match[1]) == drive:
                    label_dir.mkdir(parents=True, exist_ok=True)
                    (label_dir / match[2]).write_bytes(bundle.read(name))
    pose = base / "poses" / f"gt_{drive:02d}.txt"
    if not pose.is_file():
        fetch(POSE_URL.format(drive), pose)
    numbers = []
    for path in sorted(label_dir.glob("*.txt")):
        with open(path) as handle:
            numbers.append(int(handle.readline().split("=")[1].split("_")[1]))
    return numbers


def list_frames(cache: Path, drive: int) -> dict[int, list[int]]:
    """Map frame number to [offset, packed size, crc, method] inside the remote zip."""
    if not cache.is_file():
        remote = io.BufferedReader(RemoteFile(LPC_IDS[drive]), 1 << 20)
        with zipfile.ZipFile(remote) as bundle:
            frames = {
                int(re.search(r"_(\d+)\.pcd$", item.filename)[1]): [
                    item.header_offset, item.compress_size, item.CRC, item.compress_type
                ]
                for item in bundle.infolist()
                # Some zips have no top-level folder.
                if re.search(r"(^|/)os2-64/.*_\d+\.pcd$", item.filename)
            }
        if not frames:
            raise ValueError(f"drive {drive}: no os2-64 frames in the remote zip")
        cache.write_text(json.dumps(frames))
    return {int(key): value for key, value in json.loads(cache.read_text()).items()}


class RangeStream:
    """Sequential reader over a byte range of a Drive file, reconnecting on demand."""

    def __init__(self, file_id: str, end: int):
        self.file_id, self.end = file_id, end
        self.response = None
        self.pos = None

    def close(self) -> None:
        if self.response is not None:
            self.response.close()
        self.response, self.pos = None, None

    def seek(self, offset: int) -> None:
        if self.response is not None and self.pos is not None and self.pos <= offset:
            self.skip(offset - self.pos)
            return
        self.close()
        self.response = open_range(self.file_id, offset, self.end)
        self.pos = offset

    def read(self, count: int) -> bytes:
        chunks = []
        while count:
            chunk = self.response.read(min(count, 1 << 20))
            if not chunk:
                raise ConnectionError("range ended early")
            chunks.append(chunk)
            count -= len(chunk)
            self.pos += len(chunk)
        return b"".join(chunks)

    def skip(self, count: int) -> None:
        while count:
            chunk = self.response.read(min(count, 1 << 20))
            if not chunk:
                raise ConnectionError("range ended early")
            count -= len(chunk)
            self.pos += len(chunk)


def get_drive(base: Path, drive: int, limit: int | None) -> None:
    out_dir = base / str(drive) / "os2-64"
    manifest = base / str(drive) / "manifest.json"
    # A finished --limit trial does not count as a full drive.
    if manifest.is_file():
        if json.loads(manifest.read_text())["limit"] in (None, limit):
            print(f"drive {drive}: already done")
            return
        manifest.unlink()
    # Remove the partial zip left behind by the old resumable downloader.
    legacy_part = base / str(drive) / "os2-64.part"
    if legacy_part.exists():
        legacy_part.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)
    began = time.time()
    numbers = get_labels_and_pose(base, drive)[:limit]
    frames = list_frames(base / str(drive) / "zip_index.json", drive)
    wanted = [number for number in numbers if number in frames]
    start = min(frames[n][0] for n in wanted)
    # A local zip header is 30 bytes plus the name and extra field, well under 1 kB.
    zip_end = max(entry[0] + entry[1] for entry in frames.values()) + 100
    end = min(max(frames[n][0] + frames[n][1] for n in wanted) + 1000, zip_end)
    missing = [n for n in wanted if not (out_dir / f"{n:05d}.bin").is_file()]
    keep_bytes = KEEP_FREE_GIB * (1 << 30)
    # Converted frames come to about 0.55 of their packed size on the clear drives.
    need = 0.6 * sum(frames[n][1] for n in missing)
    free = shutil.disk_usage(base).free
    if free - need < keep_bytes:
        raise SystemExit(
            f"drive {drive}: needs {need / (1 << 30):.1f} GiB, "
            f"only {free / (1 << 30):.1f} GiB free; keep {KEEP_FREE_GIB:g} GiB"
        )
    print(
        f"drive {drive}: {len(wanted)} frames ({len(missing)} to convert), "
        f"{(end - start + 1) / 1e9:.2f} GB range",
        flush=True,
    )
    stream = RangeStream(LPC_IDS[drive], end)
    failures = 0
    try:
        for index, number in enumerate(missing, start=1):
            offset, packed, crc, method = frames[number]
            out = out_dir / f"{number:05d}.bin"
            while True:
                try:
                    stream.seek(offset)
                    header = stream.read(30)
                    if header[:4] != b"PK\x03\x04":
                        raise ValueError(f"no zip entry at {offset} for {out.name}")
                    name_size, extra_size = struct.unpack("<HH", header[26:30])
                    stream.skip(name_size + extra_size)
                    data = stream.read(packed)
                    break
                except QuotaExceeded:
                    raise
                except (OSError, urllib.error.URLError, http.client.HTTPException) as error:
                    stream.close()  # never retry on a dead socket
                    failures += 1
                    if failures > 5:
                        raise
                    print(
                        f"  connection lost ({error}); continuing in {10 * failures} s",
                        flush=True,
                    )
                    time.sleep(10 * failures)
            if method == 8:
                data = zlib.decompress(data, -15)
            if zlib.crc32(data) != crc:
                raise ValueError(f"checksum mismatch for {out.name}")
            head, body = data.split(b"DATA ascii", 1)
            fields = re.search(rb"FIELDS (.+)", head)[1].decode().split()
            table = np.array(body.split(), dtype=np.float32).reshape(-1, len(fields))
            points = table[:, [fields.index(name) for name in ("x", "y", "z", "intensity")]]
            # Beams with no return are stored as points at the origin.
            points = points[np.abs(points[:, :3]).sum(axis=1) > 0]
            if shutil.disk_usage(base).free - points.nbytes < keep_bytes:
                raise SystemExit(
                    f"drive {drive}: stopping at frame {number} before free space "
                    f"drops below {KEEP_FREE_GIB:g} GiB"
                )
            tmp = out.with_name(out.name + ".tmp")
            points.tofile(tmp)
            tmp.replace(out)
            failures = 0
            if index % 100 == 0:
                print(f"  drive {drive}: {index}/{len(missing)} frames", flush=True)
    finally:
        stream.close()
    files = [out_dir / f"{n:05d}.bin" for n in wanted]
    total = sum(path.stat().st_size for path in files)
    # Written last, so its presence means the drive is complete.
    manifest.write_text(json.dumps({
        "drive": drive, "frames": len(wanted), "missing": sorted(set(numbers) - set(wanted)),
        "limit": limit,
        # 16 bytes per x, y, z, intensity point.
        "points_per_frame": total / (16 * max(len(files), 1)),
        "size_gb": round(total / 1e9, 3),
    }))
    print(
        f"drive {drive}: done, {total / 1e9:.2f} GB kept, {time.time() - began:.0f} s",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="dataset root; writes <root>/kradar")
    parser.add_argument("--drives", type=int, nargs="+", required=True, choices=sorted(LPC_IDS))
    parser.add_argument("--labels-only", action="store_true",
                        help="labels and poses from GitHub, no lidar; works while Google blocks")
    parser.add_argument("--limit", type=int, help="only the first N labelled frames, for a trial")
    args = parser.parse_args()
    base = args.root / "kradar"
    base.mkdir(parents=True, exist_ok=True)
    for drive in args.drives:
        if args.labels_only:
            print(f"drive {drive}: {len(get_labels_and_pose(base, drive))} labelled frames")
            continue
        try:
            get_drive(base, drive, args.limit)
        except QuotaExceeded:
            print(f"drive {drive}: Google's download limit is active. Finished parts are kept; "
                  "run the same command again in 1 to 2 hours.", flush=True)
            return EXIT_QUOTA
    return 0


if __name__ == "__main__":
    sys.exit(main())
