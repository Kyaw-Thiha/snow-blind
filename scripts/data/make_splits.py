"""Generate the pair-based CADC / CADC-clear train/val/test split with snowfall metadata."""

from __future__ import annotations

import argparse
import csv
import io
import math
import random
import urllib.request
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import pyproj
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT_FILE = ROOT / "configs" / "data" / "splits" / "pairs_v1.yaml"

STATS_URL = (
    "https://raw.githubusercontent.com/mpitropov/cadc_devkit/master/"
    "cadc_dataset_route_stats.csv"
)
PAIRS_URL = "https://wiselab.uwaterloo.ca/cadc-clear/sequence_pairs.yaml"

SNOWFALL_SOURCE = (
    "Pitropov et al., Canadian Adverse Driving Conditions Dataset, arXiv:2001.10117, "
    "bins stated in the text describing Fig. 14 (number of drives per snowfall level)"
)
SNOWFALL_BINS = [
    (25, 249, 1, "Light"),
    (250, 499, 2, "Medium"),
    (500, 749, 3, "Heavy"),
    (750, 1500, 4, "Extreme"),
]
VALID_ROAD_COVER = {"None", "Partial", "Covered"}
BLOCK_MAX_GAP_M = 100.0
MAX_BLOCK_PAIRS = 8
UNPAIRED_DRIVE = "2019_02_27/0004"
SPLITS = ("train", "val", "test")
TARGETS = {"train": 45, "val": 10, "test": 20}
SEED = 2024
RESTARTS = 30
STEPS = 20000


def fetch_text(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as resp:
        return resp.read().decode("utf-8")


def _assign_blocks(
    blocks: list[list[str]], forced_block: int, level_by_drive: dict[str, int]
) -> list[int]:
    """Seeded whole-block assignment hitting the target totals and balancing strata."""
    levels = [1, 2, 3, 4]
    dates = sorted({drive_id.split("/")[0] for block in blocks for drive_id in block})
    n_blocks = len(blocks)
    n_entries = sum(len(block) for block in blocks)

    # Per-block contribution to each split x level and split x date cell.
    block_levels = []
    block_dates = []
    for block in blocks:
        level_counts = [0] * len(levels)
        date_counts = [0] * len(dates)
        for drive_id in block:
            level_counts[level_by_drive[drive_id] - 1] += 1
            date_counts[dates.index(drive_id.split("/")[0])] += 1
        block_levels.append(level_counts)
        block_dates.append(date_counts)
    level_totals = [sum(counts[i] for counts in block_levels) for i in range(len(levels))]
    date_totals = [sum(counts[i] for counts in block_dates) for i in range(len(dates))]

    def score(level_counts: list[list[int]], date_counts: list[list[int]]) -> float:
        total = 0.0
        for s, name in enumerate(SPLITS):
            fraction = TARGETS[name] / n_entries
            for counts, totals in ((level_counts, level_totals), (date_counts, date_totals)):
                for i, overall in enumerate(totals):
                    total += (counts[s][i] - overall * fraction) ** 2
        return total

    rng = random.Random(SEED)
    sizes = [len(block) for block in blocks]
    movable = [i for i in range(n_blocks) if i != forced_block]
    best_score = float("inf")
    best_assignment: list[int] | None = None

    # Shift the level/date cell counts of blocks a and b between splits; sign=-1 reverts a swap.
    def update_counts(
        level_counts: list[list[int]],
        date_counts: list[list[int]],
        a: int,
        b: int,
        sa: int,
        sb: int,
        sign: int,
    ) -> None:
        for counts, block_counts in ((level_counts, block_levels), (date_counts, block_dates)):
            for j in range(len(counts[0])):
                delta = sign * (block_counts[b][j] - block_counts[a][j])
                counts[sa][j] += delta
                counts[sb][j] -= delta

    for _ in range(RESTARTS):
        # Fill val then test from a shuffled block order; the rest (plus the forced block) is train.
        while True:
            rng.shuffle(movable)
            assignment = [0] * n_blocks
            remaining = {"val": TARGETS["val"], "test": TARGETS["test"]}
            for split_idx, name in ((1, "val"), (2, "test")):
                for i in movable:
                    if assignment[i] != 0 or sizes[i] > remaining[name]:
                        continue
                    assignment[i] = split_idx
                    remaining[name] -= sizes[i]
                    if remaining[name] == 0:
                        break
                if remaining[name] != 0:
                    break
            if remaining["val"] == 0 and remaining["test"] == 0:
                break

        level_counts = [[0] * len(levels) for _ in SPLITS]
        date_counts = [[0] * len(dates) for _ in SPLITS]
        for i, s in enumerate(assignment):
            for counts, block_counts in ((level_counts, block_levels), (date_counts, block_dates)):
                for j, value in enumerate(block_counts[i]):
                    counts[s][j] += value
        current = score(level_counts, date_counts)

        for step in range(STEPS):
            a, b = rng.sample(movable, 2)
            sa, sb = assignment[a], assignment[b]
            if sa == sb:
                continue
            # Swap two blocks in different splits; totals stay fixed.
            assignment[a], assignment[b] = sb, sa
            update_counts(level_counts, date_counts, a, b, sa, sb, 1)
            candidate = score(level_counts, date_counts)
            temperature = 0.5 * (1.0 - step / STEPS) + 0.001
            if candidate <= current or rng.random() < math.exp((current - candidate) / temperature):
                current = candidate
            else:
                assignment[a], assignment[b] = sa, sb
                update_counts(level_counts, date_counts, a, b, sa, sb, -1)
            if current < best_score:
                best_score = current
                best_assignment = list(assignment)
    assert best_assignment is not None
    return best_assignment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--poses-root",
        type=Path,
        required=True,
        help="dataset root holding _records/cadc/<drive>/raw_poses/poses.parquet",
    )
    args = parser.parse_args()

    # Route stats: snowfall_level from "Snow points removed", road cover copied as a string.
    cadc_stats: dict[str, dict] = {}
    for row in csv.DictReader(io.StringIO(fetch_text(STATS_URL))):
        drive_id = f"{row['Date']}/{int(row['Number']):04d}"
        cover = row["Road snow cover"]
        if cover not in VALID_ROAD_COVER:
            raise ValueError(f"{drive_id}: unexpected road snow cover {cover!r}")
        removed = int(row["Snow points removed"])
        match = next(
            ((level, name) for low, high, level, name in SNOWFALL_BINS if low <= removed <= high),
            None,
        )
        if match is None:
            raise ValueError(f"{drive_id}: snow points removed outside bins: {removed}")
        cadc_stats[drive_id] = {
            "snowfall_level": match[0],
            "snowfall": match[1],
            "road_snow_cover": cover,
        }
    pairs: dict[str, list[str]] = yaml.safe_load(fetch_text(PAIRS_URL)) or {}
    unexpected = set(cadc_stats) - set(pairs) - {UNPAIRED_DRIVE}
    missing = set(pairs) - set(cadc_stats)
    if unexpected or missing:
        raise ValueError(
            f"stats and sequence_pairs.yaml disagree: stats-only={sorted(unexpected)}, "
            f"pairs-only={sorted(missing)}"
        )
    if UNPAIRED_DRIVE in pairs:
        raise ValueError(f"{UNPAIRED_DRIVE}: expected no clear partner")

    # Blocks: merge into the previous released drive's block when the gap between its
    # last fix and this drive's first fix is <= 100 m on the same date.
    drive_ids = sorted(cadc_stats)
    geod = pyproj.Geod(ellps="WGS84")
    first_fix: dict[str, tuple[float, float]] = {}
    last_fix: dict[str, tuple[float, float]] = {}
    for drive_id in drive_ids:
        path = (
            args.poses_root
            / "_records"
            / "cadc"
            / drive_id
            / "raw_poses"
            / "poses.parquet"
        )
        if not path.is_file():
            raise FileNotFoundError(f"poses table not found: {path}")
        table = pq.read_table(path, columns=["timestamp_ns", "lat", "lon"]).sort_by(
            "timestamp_ns"
        )
        rows = table.to_pylist()
        first_fix[drive_id] = (rows[0]["lat"], rows[0]["lon"])
        last_fix[drive_id] = (rows[-1]["lat"], rows[-1]["lon"])

    blocks: list[list[str]] = []
    for drive_id in drive_ids:
        if blocks:
            previous = blocks[-1][-1]
            if previous.split("/")[0] == drive_id.split("/")[0]:
                gap = geod.inv(
                    last_fix[previous][1],
                    last_fix[previous][0],
                    first_fix[drive_id][1],
                    first_fix[drive_id][0],
                )[2]
                if gap <= BLOCK_MAX_GAP_M:
                    blocks[-1].append(drive_id)
                    continue
        blocks.append([drive_id])
    if max(len(block) for block in blocks) > MAX_BLOCK_PAIRS:
        raise ValueError(
            f"block has more than {MAX_BLOCK_PAIRS} pairs: "
            f"{max(blocks, key=len)}"
        )
    forced_block = next(i for i, block in enumerate(blocks) if UNPAIRED_DRIVE in block)
    assignment = _assign_blocks(
        blocks,
        forced_block,
        {drive_id: entry["snowfall_level"] for drive_id, entry in cadc_stats.items()},
    )

    block_of: dict[str, int] = {}
    for index, block in enumerate(blocks):
        for drive_id in block:
            block_of[drive_id] = index

    entries = []
    for drive_id in drive_ids:
        stats = cadc_stats[drive_id]
        entries.append(
            {
                "cadc_drive": drive_id,
                "clear_sequences": list(pairs.get(drive_id, [])),
                "block": block_of[drive_id],
                "date": drive_id.split("/")[0],
                "snowfall_level": stats["snowfall_level"],
                "snowfall": stats["snowfall"],
                "road_snow_cover": stats["road_snow_cover"],
                "split": SPLITS[assignment[block_of[drive_id]]],
            }
        )

    header = [
        "# CADC pair-based train/val/test split with snowfall metadata (drive_id = YYYY_MM_DD/NNNN).",
        "# Generated by scripts/data/make_splits.py; do not edit by hand.",
        f"#   stats: {STATS_URL} (\"Snow points removed\", \"Road snow cover\")",
        f"#   pairs: {PAIRS_URL}",
        "#   poses: raw_poses shard tables <poses-root>/_records/cadc/<drive>/raw_poses/poses.parquet",
        f"# Snowfall bins: {SNOWFALL_SOURCE}:",
        "#   Light 25-249 (1), Medium 250-499 (2), Heavy 500-749 (3), Extreme 750-1500 (4).",
        "# Rules: a drive joins the previous released drive's block when it is the next drive on the",
        "#   same date and their WGS84 geodesic gap (last fix to first fix) is <= 100 m; consecutive",
        "#   means consecutive in the released list (e.g. 0068 -> 0070). Whole blocks go to one",
        f"#   split, chosen by a seeded search (seed {SEED}) targeting 45 train / 10 val / 20 test",
        "#   entries, balanced per (split, snowfall level) and per (split, date).",
        f"# {UNPAIRED_DRIVE} has no CADC-clear partner: clear_sequences: [] and its block is forced to train.",
        "# Fields: cadc_drive, clear_sequences, block, date, snowfall_level (1-4), snowfall (name),",
        "#   road_snow_cover, split.",
    ]
    OUT_FILE.write_text(
        "\n".join(header)
        + "\n"
        + yaml.safe_dump({"pairs": entries}, sort_keys=False, width=100),
        encoding="utf-8",
    )

    levels = [name for _, _, _, name in SNOWFALL_BINS]
    dates = sorted({entry["date"] for entry in entries})
    print("Entries per split x snowfall level:")
    print(f"{'split':6s}" + "".join(f"{name:>9s}" for name in levels) + f"{'total':>7s}")
    for split in SPLITS:
        counts = Counter(
            entry["snowfall"] for entry in entries if entry["split"] == split
        )
        print(
            f"{split:6s}"
            + "".join(f"{counts[name]:>9d}" for name in levels)
            + f"{sum(counts.values()):>7d}"
        )
    print("Entries per split x date:")
    print(f"{'split':6s}" + "".join(f"{date:>12s}" for date in dates) + f"{'total':>7s}")
    for split in SPLITS:
        counts = Counter(entry["date"] for entry in entries if entry["split"] == split)
        print(
            f"{split:6s}"
            + "".join(f"{counts[date]:>12d}" for date in dates)
            + f"{sum(counts.values()):>7d}"
        )
    size_counts = Counter(len(block) for block in blocks)
    print(f"Blocks: {len(blocks)}, sizes: {dict(sorted(size_counts.items()))}")
    print("Largest blocks:")
    for block in sorted(blocks, key=lambda b: (-len(b), b)):
        if len(block) > 1:
            print(f"  {len(block)}: {', '.join(block)}")


if __name__ == "__main__":
    main()
