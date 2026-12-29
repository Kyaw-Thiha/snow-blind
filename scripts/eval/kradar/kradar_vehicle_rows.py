#!/usr/bin/env python3
"""Build per-vehicle lidar rows for labelled cars and trucks ahead within 50 m."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
for path in (REPO, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import kradar_detection as kd
import kradar_quick_miss as qm
from snowblind.eval import kradar

DEFAULT_ROOT = "/home/kevin/data/snowblind"
DEFAULT_STATE = REPO / "runs/kradar/start_tables/vehicle_states_per_frame.csv.gz"
DEFAULT_CONFIG = REPO / "configs/detector/kradar/bevfusion_l.yaml"
DEFAULT_RUNS = REPO / "runs"
BASE_COLUMNS = [
    "d", "k", "tid", "cl", "group", "r", "band", "x", "y", "st",
    "missed", "missed_one_to_one", "near_miss",
]
EXTRA_COLUMNS = [
    "n", "exp", "empty_share", "empty_front", "empty_share_allrows",
    "mean_intensity", "stray_share", "centroid_points", "centroid_dx",
    "centroid_dy", "centroid_offset", "box_empty_share", "box_beam_count",
    "box_front_range",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drives", type=int, nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--state-table", default=str(DEFAULT_STATE))
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS))
    parser.add_argument("--run", default="kradar_real")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--cutoff", type=float, default=None)
    args = parser.parse_args(argv)
    root = Path(args.root)
    cutoff = kd._resolve_cutoff(Path(args.config), args.cutoff)
    rows = []
    for drive in args.drives:
        files = sorted((root / "kradar/labels" / str(drive)).glob("*.txt"))
        # Order label files by their frame timestamp rather than by filename.
        stamps = []
        for path in files:
            seconds, fraction = path.read_text().splitlines()[0].split("timestamp=")[1].strip().split(".")
            stamps.append(int(seconds) * 1_000_000_000 + int(fraction.ljust(9, "0")[:9]))
        order = sorted(range(len(files)), key=stamps.__getitem__)
        # K-Radar labels run at 10 Hz; processed frames are every third label frame.
        for k in order[::3]:
            _, boxes = qm._read_frame_labels(root, drive, k)
            for box in boxes:
                group = kradar.vehicle_group(box["cls"])
                if group is None:
                    continue
                x, y = float(box["center"][0]), float(box["center"][1])
                r = float(np.hypot(x, y))
                if x <= 0.0 or r > kradar.RANGE_M:
                    continue
                rows.append({
                    "d": int(drive),
                    "k": int(k),
                    "tid": int(box["tid"]),
                    "cl": group,
                    "group": group,
                    "r": float(np.round(r, 3)),
                    "x": float(np.round(x, 3)),
                    "y": float(np.round(y, 3)),
                })
    table = pd.DataFrame(rows).drop_duplicates(["d", "k", "tid"], keep="first")
    table = table.sort_values(["d", "k", "tid"]).reset_index(drop=True)
    table["band"] = kradar.distance_band(table["r"].to_numpy())

    state = pd.read_csv(args.state_table)
    state["band"] = kradar.distance_band(state["r"].to_numpy())
    lookup = state.groupby(["cl", "band"])["exp"].first()
    table["exp"] = [
        float(lookup[(cl, int(band))])
        for cl, band in zip(table["cl"], table["band"])
    ]

    features = qm._lidar_feature_rows(root, table[["d", "k", "tid"]])
    table = table.merge(features, on=["d", "k", "tid"], how="left")
    if table["measured_n"].isna().any():
        raise ValueError("lidar features missing for some vehicle rows")
    table["n"] = table["measured_n"].astype(int)
    table["st"] = np.where(table["n"] >= 0.1 * table["exp"], "seen", "unseen")

    detections = kd._read_run_detections(Path(args.runs_dir), args.run, args.drives)
    scored = kd._score_flags(table, detections, cutoff)
    scored[BASE_COLUMNS + EXTRA_COLUMNS].to_csv(
        Path(args.out) / "vehicle_rows.csv.gz", index=False
    )
    print(
        f"wrote {len(scored)} rows for drives {args.drives} to "
        f"{Path(args.out) / 'vehicle_rows.csv.gz'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
