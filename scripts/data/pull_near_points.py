"""Fetch labels and poses for train/val drives and count near-car zero-intensity points.

Lidar is range-read, counted in memory and never stored. Finished drives are skipped.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from snowblind.data import shards
from snowblind.data.r2 import R2Client
from snowblind.data.splits import load_split_entries
from snowblind.detect.bevfusion.view import near_snow_mask

RECORDS = Path.home() / "data" / "snowblind-records"
OUT = REPO / "runs" / "eval" / "frame_failures" / "near_points"
SAVED = REPO / "runs" / "detect" / "bevfusion_l"


def drives() -> list[tuple[str, str]]:
    """Train and val drives that have saved lidar-only detections."""
    return [
        (dataset, drive)
        for dataset in ("cadc", "cadc_clear")
        for drive, entry in sorted(load_split_entries(dataset).items())
        if entry["split"] in ("train", "val") and (SAVED / dataset / drive / "detections.parquet").is_file()
    ]


def fetch(client: R2Client, dataset: str, drive: str, part: str, wanted) -> dict[str, bytes]:
    """Read the wanted members of one tar with range requests, checking sha256."""
    manifest = client.get_json(shards.manifest_key(dataset, part, drive))
    manifest = manifest.get("manifest", manifest)
    spans, offset = [], 0
    for member in manifest["members"]:
        start = offset + 512
        offset = start + (member["size"] + 511) // 512 * 512
        if wanted(member["path"]):
            spans.append((member, start))
    blocks: list[list] = []
    for member, start in spans:
        end = start + member["size"]
        if blocks and start - blocks[-1][1] <= 4096 and end - blocks[-1][0] < 40_000_000:
            blocks[-1][1] = end
            blocks[-1][2].append((member, start))
        else:
            blocks.append([start, end, [(member, start)]])
    found = {}
    for first, last, members in blocks:
        body = client._s3().get_object(
            Bucket=client.bucket, Key=shards.shard_key(dataset, part, drive), Range=f"bytes={first}-{last - 1}"
        )["Body"].read()
        for member, start in members:
            data = body[start - first : start - first + member["size"]]
            if hashlib.sha256(data).hexdigest() != member["sha256"]:
                raise ValueError(f"checksum mismatch: {member['path']}")
            found[member["path"]] = data
    tables = {path: data for path, data in found.items() if path.endswith(".parquet")}
    if tables:
        target = RECORDS / shards.records_dir(dataset, drive, part)
        target.mkdir(parents=True, exist_ok=True)
        for path, data in tables.items():
            (target / Path(path).name).write_bytes(data)
        (target / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return found


def run(client: R2Client, dataset: str, drive: str) -> str:
    out = OUT / dataset / f"{drive.replace('/', '_')}.csv"
    if out.is_file():
        return f"skip {dataset} {drive}"
    fetch(client, dataset, drive, "raw_poses", lambda path: path.endswith(".parquet"))
    found = fetch(client, dataset, drive, "labeled", lambda path: path.endswith((".parquet", ".bin")))
    rows = []
    for path, data in sorted(found.items()):
        if path.endswith(".bin"):
            points = np.frombuffer(data, dtype=np.float32).reshape(-1, 4)
            rows.append((path, len(points), int(near_snow_mask(points).sum())))
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".tmp")
    with partial.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("lidar_path", "points", "near_zero"))
        writer.writerows(rows)
    partial.rename(out)
    return f"done {dataset} {drive}: {len(rows)} sweeps, median {np.median([row[2] for row in rows]):.0f} near-zero"


def main() -> int:
    client = R2Client()
    todo = drives()
    print(f"{len(todo)} train/val drives", flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for line in pool.map(lambda item: run(client, *item), todo):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
