"""Generate CADC and CADC-clear drive split files with snowfall metadata.

Fetches source metadata and writes deterministic YAML under configs/data/splits/.
"""

from __future__ import annotations

import csv
import datetime
import io
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "configs" / "data" / "splits"

STATS_URL = (
    "https://raw.githubusercontent.com/mpitropov/cadc_devkit/master/"
    "cadc_dataset_route_stats.csv"
)
PAIRS_URL = "https://wiselab.uwaterloo.ca/cadc-clear/sequence_pairs.yaml"
CLEAR_URL = "https://wiselab.uwaterloo.ca/cadc-clear/"
CLEAR_SPLIT_URLS = {
    "train": "https://api.segments.ai/datasets/wiselab/public-cadc-clear-train/samples/",
    "val": "https://api.segments.ai/datasets/wiselab/public-cadc-clear-val/samples/",
}
CLEAR_SPLIT_PAGE = (
    "https://uwaterloo.ca/waterloo-intelligent-systems-engineering-lab/cadc-plus"
)

# Snow-points-removed ranges and labels follow the CADC paper bins in configs/data/cadc.yaml.
SNOWFALL_BINS = [(0, 24, 0), (25, 249, 1), (250, 499, 2), (500, 749, 3), (750, 1500, 4)]
VALID_ROAD_COVER = {"None", "Partial", "Covered"}


def fetch_text(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as resp:
        return resp.read().decode("utf-8")


def main() -> None:
    fetched = datetime.date.today().isoformat()

    # Route stats: snowfall_level from "Snow points removed", road cover copied as a string.
    cadc_stats: dict[str, dict] = {}
    for row in csv.DictReader(io.StringIO(fetch_text(STATS_URL))):
        drive_id = f"{row['Date']}/{int(row['Number']):04d}"
        cover = row["Road snow cover"]
        if cover not in VALID_ROAD_COVER:
            raise ValueError(f"{drive_id}: unexpected road snow cover {cover!r}")
        removed = int(row["Snow points removed"])
        level = next(
            (level for low, high, level in SNOWFALL_BINS if low <= removed <= high),
            None,
        )
        if level is None:
            raise ValueError(f"snow points removed outside bin range: {removed}")
        cadc_stats[drive_id] = {
            "snowfall_level": level,
            "road_snow_cover": cover,
        }

    pairs: dict[str, list[str]] = yaml.safe_load(fetch_text(PAIRS_URL)) or {}
    clear_to_cadc: dict[str, list[str]] = {}
    for cadc_id, clear_ids in pairs.items():
        for clear_id in clear_ids:
            clear_to_cadc.setdefault(clear_id, []).append(cadc_id)

    # CADC+ train/val split comes from the public Segments.ai datasets linked on the CADC+ page.
    clear_split: dict[str, str] = {}
    for split, url in CLEAR_SPLIT_URLS.items():
        for sample in json.loads(fetch_text(url)):
            name = sample["name"]
            if name in clear_split:
                raise ValueError(f"{name}: in both train and val split lists")
            clear_split[name] = split

    # Scrape the CADC-clear server listing (date directories, then sequence directories).
    date_dirs = sorted(set(re.findall(r'href="(\d{4}_\d{2}_\d{2})/"', fetch_text(CLEAR_URL))))
    server_clear: set[str] = set()
    for date in date_dirs:
        day_index = fetch_text(f"{CLEAR_URL}{date}/")
        for seq in re.findall(r'href="(\d{4})/"', day_index):
            server_clear.add(f"{date}/{seq}")

    if set(clear_split) != server_clear:
        raise SystemExit(
            "CADC+ split lists do not match the CADC-clear server listing: "
            f"not in split={sorted(server_clear - set(clear_split))}, "
            f"not on server={sorted(set(clear_split) - server_clear)}"
        )

    cadc_drives: dict[str, dict] = {}
    cadc_notes: list[str] = []
    for drive_id in sorted(cadc_stats):
        clear_ids = list(pairs.get(drive_id, []))
        if not clear_ids:
            cadc_notes.append(
                f"{drive_id}: no CADC-clear pair in sequence_pairs.yaml (paired_drive_ids: [])"
            )
        for clear_id in clear_ids:
            if clear_id not in server_clear:
                cadc_notes.append(
                    f"{drive_id}: paired CADC-clear sequence {clear_id} is missing on the server"
                )
        if len(clear_ids) > 1:
            cadc_notes.append(
                f"{drive_id}: paired with {len(clear_ids)} half-length CADC-clear "
                f"sequences: {', '.join(clear_ids)}"
            )
        cadc_drives[drive_id] = {
            "split": "test",
            "snowfall_level": cadc_stats[drive_id]["snowfall_level"],
            "road_snow_cover": cadc_stats[drive_id]["road_snow_cover"],
            "paired_drive_ids": clear_ids,
        }
    for drive_id in sorted(set(pairs) - set(cadc_stats)):
        cadc_notes.append(
            f"{drive_id}: listed in sequence_pairs.yaml but absent from route stats"
        )

    clear_drives: dict[str, dict] = {}
    clear_notes: list[str] = []
    for clear_id in sorted(server_clear):
        cadc_ids = list(clear_to_cadc.get(clear_id, []))
        if not cadc_ids:
            clear_notes.append(f"{clear_id}: no CADC match in sequence_pairs.yaml")
        if len(cadc_ids) > 1:
            clear_notes.append(
                f"{clear_id}: paired with multiple CADC drives: {', '.join(cadc_ids)}"
            )
        for cadc_id in cadc_ids:
            if cadc_id not in cadc_stats:
                clear_notes.append(
                    f"{clear_id}: paired CADC drive {cadc_id} is absent from route stats"
                )
            elif len(pairs.get(cadc_id, [])) > 1:
                clear_notes.append(
                    f"{clear_id}: one of the half-length sequences paired with {cadc_id}"
                )
        paired = cadc_stats.get(cadc_ids[0], {}) if cadc_ids else {}
        clear_drives[clear_id] = {
            "split": clear_split[clear_id],
            "snowfall_level": None,
            "road_snow_cover": None,
            "paired_drive_ids": cadc_ids,
            "paired_snowfall_level": paired.get("snowfall_level"),
            "paired_road_snow_cover": paired.get("road_snow_cover"),
        }

    cadc_header = [
        "# CADC drive splits and snowfall metadata (drive_id = YYYY_MM_DD/NNNN).",
        "# Generated by scripts/data/make_splits.py; do not edit by hand.",
        f"#   stats: {STATS_URL} (fetched {fetched})",
        f"#   pairs: {PAIRS_URL}",
        f"#   listing: {CLEAR_URL}",
        "# Fields:",
        '#   split: "test" for every CADC drive (project decision D6: CADC is test-only).',
        '#   snowfall_level: int 0-4 derived from "Snow points removed" (lidar points removed',
        "#     as snow): 0: 0-24, 1: 25-249, 2: 250-499, 3: 500-749, 4: 750-1500.",
        '#   road_snow_cover: string from "Road snow cover" ("None", "Partial" or "Covered").',
        "#   paired_drive_ids: list of paired CADC-clear drive ids, [] if none exists.",
        "# notes: exception strings (missing/multiple pairs, server mismatches).",
    ]
    clear_header = [
        "# CADC-clear drive splits and paired snowy-drive metadata (drive_id = YYYY_MM_DD/NNNN).",
        "# Generated by scripts/data/make_splits.py; do not edit by hand.",
        f"#   stats: {STATS_URL} (fetched {fetched})",
        f"#   pairs: {PAIRS_URL}",
        f"#   listing: {CLEAR_URL}",
        f"#   split: CADC+ release public Segments.ai datasets linked from {CLEAR_SPLIT_PAGE}",
        f"#     {CLEAR_SPLIT_URLS['train']}",
        f"#     {CLEAR_SPLIT_URLS['val']}",
        "# Fields:",
        '#   split: "train" or "val" from the CADC+ release.',
        "#   snowfall_level: null for every CADC-clear drive (clear weather; no route stats).",
        "#   road_snow_cover: null for every CADC-clear drive (same reason).",
        "#   paired_drive_ids: list of paired CADC drive ids from sequence_pairs.yaml.",
        "#   paired_snowfall_level, paired_road_snow_cover: stats of the paired CADC drive",
        "#     (same bins as configs/data/splits/cadc.yaml).",
        "# notes: exception strings (missing/multiple pairs, server mismatches).",
    ]
    cadc_text = "\n".join(cadc_header) + "\n" + yaml.safe_dump(
        {"drives": cadc_drives, "notes": cadc_notes}, sort_keys=False, width=100
    )
    (OUT_DIR / "cadc.yaml").write_text(cadc_text, encoding="utf-8")
    clear_text = "\n".join(clear_header) + "\n" + yaml.safe_dump(
        {"drives": clear_drives, "notes": clear_notes}, sort_keys=False, width=100
    )
    (OUT_DIR / "cadc_clear.yaml").write_text(clear_text, encoding="utf-8")

    print(f"CADC drives: {len(cadc_drives)}")
    print("  splits:", dict(sorted(Counter(d["split"] for d in cadc_drives.values()).items())))
    print(
        "  snowfall levels:",
        dict(sorted(Counter(d["snowfall_level"] for d in cadc_drives.values()).items())),
    )
    print("  exceptions:", cadc_notes or "none")

    print(f"CADC-clear drives: {len(clear_drives)}")
    print("  splits:", dict(sorted(Counter(d["split"] for d in clear_drives.values()).items())))
    print(
        "  paired snowfall levels:",
        dict(
            sorted(
                Counter(
                    d["paired_snowfall_level"] for d in clear_drives.values()
                ).items()
            )
        ),
    )
    print("  own snowfall levels:", dict(Counter(d["snowfall_level"] for d in clear_drives.values())))
    print("  exceptions:", clear_notes or "none")


if __name__ == "__main__":
    main()
