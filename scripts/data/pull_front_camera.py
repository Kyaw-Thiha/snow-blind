"""Fetch raw 10 Hz front-camera frames for the viz clips into the film cache."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "data"))

import ingest
from snowblind.data.dataset import SnowblindDataset
from snowblind.data.shards import _timestamp_ns
from snowblind.viz.smooth_camera import SmoothCamera

CLIPS_PATH = REPO_ROOT / "configs" / "viz" / "clips.yaml"
DEST_ROOT = Path("/home/kevin/data/snowblind-film")
RECORDS_ROOT = Path("/home/kevin/data/snowblind") / "_records"
DATA_ROOT = Path(os.environ.get("SNOWBLIND_DATA_ROOT", "/home/kevin/data/snowblind"))
CADC_BASE = "https://wiselab.uwaterloo.ca/cadcd_data"
CLEAR_BASE = "https://wiselab.uwaterloo.ca/cadc-clear"
RIFE_BIN = DEST_ROOT / "_tools" / "rife-ncnn-vulkan"
RIFE_MODEL = DEST_ROOT / "_tools" / "rife-v4.6"
MARGIN_NS = 1_000_000_000
FRAME_STEP_NS = 100_000_000


def _parse_timestamps(text: str) -> np.ndarray:
    return np.asarray(
        [_timestamp_ns(line) for line in text.splitlines() if line.strip()],
        dtype=np.int64,
    )


def _selected_indices(stamps: np.ndarray, lo_ns: int, hi_ns: int) -> np.ndarray:
    return np.flatnonzero((stamps >= lo_ns) & (stamps <= hi_ns))


def _finished(image_dir: Path, lo_ns: int, hi_ns: int) -> bool:
    stamp_file = image_dir / "timestamps.txt"
    if not stamp_file.is_file():
        return False
    indices = _selected_indices(_parse_timestamps(stamp_file.read_text()), lo_ns, hi_ns)
    data_dir = image_dir / "data"
    return len(indices) > 0 and all(
        (data_dir / f"{int(index):010d}.png").is_file() for index in indices
    )


def _format_timestamp(t_ns: int) -> str:
    seconds, nanos = divmod(int(t_ns), 1_000_000_000)
    stamp = datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    return f"{stamp}.{nanos:09d}"


def _smooth_finished(smooth_dir: Path) -> bool:
    stamp_file = smooth_dir / "timestamps.txt"
    if not stamp_file.is_file():
        return False
    count = sum(1 for line in stamp_file.read_text().splitlines() if line.strip())
    return count > 0 and all(
        (smooth_dir / "data" / f"{index:010d}.jpg").is_file() for index in range(count)
    )


def _smooth_clip(clip: dict, calib) -> None:
    dataset_id = clip["dataset"]
    drive_id = clip["drive"]
    image_dir = DEST_ROOT / dataset_id / drive_id / "image_00"
    smooth_dir = image_dir.parent / "image_00_60hz"
    if _smooth_finished(smooth_dir):
        print(f"skip {clip['name']} {dataset_id}/{drive_id} (60 Hz complete)", flush=True)
        return
    if not RIFE_BIN.is_file() or not RIFE_MODEL.is_dir():
        raise FileNotFoundError(f"RIFE tools missing under {RIFE_BIN.parent}")
    shutil.rmtree(smooth_dir, ignore_errors=True)
    tmp_dir = image_dir.parent / "image_00_60hz.tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    in_dir = tmp_dir / "in"
    rife_dir = tmp_dir / "rife"
    data_dir = tmp_dir / "data"
    for folder in (in_dir, rife_dir, data_dir):
        folder.mkdir(parents=True)

    camera = SmoothCamera(dataset_id, drive_id, calib, source=DEST_ROOT)
    raw_stamps = _parse_timestamps((image_dir / "timestamps.txt").read_text())
    raw_paths = [
        path
        for path in sorted((image_dir / "data").glob("*.png"))
        if path.stem.isdigit() and int(path.stem) < len(raw_stamps)
    ]
    raw_times = np.asarray([int(raw_stamps[int(path.stem)]) for path in raw_paths], dtype=np.int64)
    order = np.argsort(raw_times)
    raw_times = raw_times[order]
    n = len(raw_times)
    if n < 2:
        raise ValueError(f"{dataset_id}/{drive_id}: need at least two raw frames for smoothing")
    for index, time_ns in enumerate(raw_times):
        cv2.imwrite(str(in_dir / f"{index:08d}.png"), camera.at(int(time_ns)))

    command = [
        str(RIFE_BIN), "-i", str(in_dir), "-o", str(rife_dir),
        "-n", str(6 * n), "-m", str(RIFE_MODEL), "-g", "0", "-j", "1:2:2",
        "-f", "%08d.png",
    ]
    subprocess.run(command, check=True)

    # Six slots per raw frame: the source then five RIFE intermediates.
    times = []
    for slot in range(6 * n - 5):
        index, step = divmod(slot, 6)
        if step == 0:
            source = in_dir / f"{index:08d}.png"
            stamp = int(raw_times[index])
        else:
            source = rife_dir / f"{slot + 1:08d}.png"
            delta = int(raw_times[index + 1] - raw_times[index])
            # Round the slot's timestamp to the nearest nanosecond.
            stamp = int(raw_times[index]) + (step * delta + 3) // 6
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"missing RIFE frame {source}")
        cv2.imwrite(
            str(data_dir / f"{slot:010d}.jpg"),
            image,
            [int(cv2.IMWRITE_JPEG_QUALITY), 95],
        )
        times.append(stamp)
    (tmp_dir / "timestamps.txt").write_text(
        "\n".join(_format_timestamp(stamp) for stamp in times) + "\n"
    )
    shutil.rmtree(in_dir, ignore_errors=True)
    shutil.rmtree(rife_dir, ignore_errors=True)
    tmp_dir.rename(smooth_dir)
    print(f"done  {clip['name']} {len(times)} frames at 60 Hz", flush=True)


def _pull_zip(url: str, image_dir: Path, lo_ns: int, hi_ns: int) -> int:
    data_dir = image_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    with ingest._HTTPRangeFile(url) as remote:
        with zipfile.ZipFile(remote) as archive:
            stamp_text = archive.read("raw/image_00/timestamps.txt").decode()
            stamps = _parse_timestamps(stamp_text)
            (image_dir / "timestamps.txt").write_text(stamp_text)
            indices = _selected_indices(stamps, lo_ns, hi_ns)
            for index in indices:
                target = data_dir / f"{int(index):010d}.png"
                if target.is_file():
                    continue
                member = f"raw/image_00/data/{int(index):010d}.png"
                with archive.open(member) as source, open(target, "wb") as handle:
                    shutil.copyfileobj(source, handle, 1 << 20)
    return len(indices)


def _pull_tar_zst(
    url: str, image_dir: Path, lo_ns: int, hi_ns: int, wide: set[int] | None
) -> int:
    # Stop the stream as soon as timestamps and all wanted frames are present.
    data_dir = image_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    wanted: set[int] | None = None
    written: set[int] = set()

    def consume(member, source) -> bool:
        nonlocal wanted, written
        name = member.name
        if name == "raw/image_00/timestamps.txt":
            stamp_text = source.read().decode()
            (image_dir / "timestamps.txt").write_text(stamp_text)
            stamps = _parse_timestamps(stamp_text)
            wanted = {int(index) for index in _selected_indices(stamps, lo_ns, hi_ns)}
            for existing in data_dir.glob("*.png"):
                if existing.stem.isdigit() and int(existing.stem) not in wanted:
                    existing.unlink()
            # Frames streamed before timestamps.txt may include out-of-window extras.
            written = {
                int(path.stem) for path in data_dir.glob("*.png") if path.stem.isdigit()
            }
            return not (wanted - written)
        if not name.startswith("raw/image_00/data/") or not name.endswith(".png"):
            return False
        stem = name.rsplit("/", 1)[-1].split(".")[0]
        if not stem.isdigit():
            return False
        index = int(stem)
        keep = index in wanted if wanted is not None else (wide is not None and index in wide)
        if not keep:
            return False
        target = data_dir / f"{index:010d}.png"
        if not target.is_file():
            with open(target, "wb") as handle:
                shutil.copyfileobj(source, handle, 1 << 20)
        written.add(index)
        return wanted is not None and not (wanted - written)

    ingest._stream_tar_zst(url, consume)
    return len(wanted or ())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smooth", action="store_true", help="also build the 60 Hz RIFE cache"
    )
    args = parser.parse_args()
    clips = yaml.safe_load(CLIPS_PATH.read_text())["clips"]
    for clip in clips:
        dataset = clip["dataset"]
        drive_id = clip["drive"]
        lo_ns = int(clip["first_ns"]) - MARGIN_NS
        hi_ns = int(clip["last_ns"]) + MARGIN_NS
        image_dir = DEST_ROOT / dataset / drive_id / "image_00"
        if _finished(image_dir, lo_ns, hi_ns):
            print(f"skip {clip['name']} {dataset}/{drive_id} (complete)", flush=True)
            continue
        print(f"fetch {clip['name']} {dataset}/{drive_id}", flush=True)
        if dataset == "cadc":
            count = _pull_zip(f"{CADC_BASE}/{drive_id}/raw.zip", image_dir, lo_ns, hi_ns)
        else:
            # Tar may list images before timestamps; pre-select around the lidar clock.
            path = RECORDS_ROOT / dataset / drive_id / "raw_lidar" / "frames.parquet"
            wide: set[int] | None = None
            if path.is_file():
                first_ns = int(
                    pq.read_table(path, columns=["timestamp_ns"]).column("timestamp_ns")[0].as_py()
                )
                start = max(0, (lo_ns - first_ns) // FRAME_STEP_NS - 20)
                stop = (hi_ns - first_ns) // FRAME_STEP_NS + 20
                wide = set(range(start, stop + 1))
            count = _pull_tar_zst(
                f"{CLEAR_BASE}/{drive_id}/raw.tar.zst", image_dir, lo_ns, hi_ns, wide
            )
        kept = sum(path.stat().st_size for path in (image_dir / "data").glob("*.png"))
        print(f"done  {clip['name']} {count} frames, {kept / 1e6:.1f} MB", flush=True)
    if args.smooth:
        datasets = {
            (clip["dataset"], clip["drive"]): SnowblindDataset(
                DATA_ROOT, clip["dataset"], None, part="labeled"
            )
            for clip in clips
        }
        for clip in clips:
            dataset = datasets[(clip["dataset"], clip["drive"])]
            calib = dataset.drive_info(clip["drive"]).calib.cameras[0]
            _smooth_clip(clip, calib)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
