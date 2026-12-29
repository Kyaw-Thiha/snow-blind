"""Per-agent table for missed detections: one row per labelled non-ignore box, any range."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "eval" / "failures")]

from frame_failures import OUT, RANGE_M, RECORDS, matched, score_cutoffs

from snowblind.data.classes import IGNORE
from snowblind.data.dataset import SnowblindDataset, select_processed_frames
from snowblind.data.splits import load_split_entries
from snowblind.detect.base import read_detections
from snowblind.eval.tracking import moving_track_ids

MISSES = OUT / "misses"
LOW_M = 2.0


def passing_drives() -> list[tuple[str, str]]:
    quality = pd.read_csv(OUT / "label_quality.csv")
    return [(row.dataset, row.drive) for row in quality[quality.passes].itertuples()]


def build(run: Path, drives=None) -> pd.DataFrame:
    """Rows of every labelled non-ignore box and its detection outcomes for one detection run."""
    run = Path(run)
    cutoffs = score_cutoffs()
    if drives is None:
        selected = passing_drives()
    else:
        selected = [d if isinstance(d, tuple) else (None, d) for d in drives]
    rows = []
    for name in ("cadc", "cadc_clear"):
        wanted = {drive for dataset, drive in selected if dataset in (None, name)}
        if not wanted:
            continue
        dataset = SnowblindDataset(RECORDS, name, None)
        entries = load_split_entries(name)
        for drive in dataset.drives():
            if drive not in wanted:
                continue
            entry = entries[drive]
            if entry["split"] not in ("train", "val"):
                raise SystemExit(f"{name} {drive} is a {entry['split']} drive")
            all_frames = dataset.frames(drive)
            moving = moving_track_ids(all_frames, name)
            moving_travel = moving_track_ids(all_frames, "cadc_clear")
            detections: dict[int, list] = {}
            for det in read_detections(run / name / drive / "detections.parquet"):
                detections.setdefault(det.timestamp_ns, []).append(det)
            for frame in select_processed_frames(all_frames, name):
                if not frame.is_labeled:
                    continue
                boxes = [box for box in frame.boxes if box.cls != IGNORE]
                if not boxes:
                    continue
                saved = detections.get(frame.timestamp_ns, [])
                above = [det for det in saved if det.score >= cutoffs[det.cls.lower()]]
                below = [det for det in saved if det.score < cutoffs[det.cls.lower()]]
                gt_xy = np.array([box.center_lidar[:2] for box in boxes], dtype=float).reshape(-1, 2)
                det_xy = np.array([det.center_lidar[:2] for det in above], dtype=float).reshape(-1, 2)
                hit = matched(gt_xy, det_xy, np.ones((len(boxes), len(above)), dtype=bool))
                if len(det_xy):
                    gap = np.linalg.norm(gt_xy[:, None] - det_xy[None], axis=2)
                    near = gap.min(axis=1)
                    # Detection centres in each box's own yaw frame, with a 0.3 m footprint margin.
                    delta = det_xy[None] - gt_xy[:, None]
                    yaw = np.array([box.yaw_lidar for box in boxes], dtype=float)
                    local_x = delta[..., 0] * np.cos(yaw)[:, None] + delta[..., 1] * np.sin(yaw)[:, None]
                    local_y = -delta[..., 0] * np.sin(yaw)[:, None] + delta[..., 1] * np.cos(yaw)[:, None]
                    half = np.array([[box.size[0], box.size[1]] for box in boxes], dtype=float) / 2 + 0.3
                    inside = (np.abs(local_x) <= half[:, :1]) & (np.abs(local_y) <= half[:, 1:])
                    box_inside = inside.any(axis=1)
                else:
                    near = np.full(len(boxes), np.nan)
                    box_inside = np.zeros(len(boxes), dtype=bool)
                low = np.full(len(boxes), np.nan)
                if len(below):
                    low_xy = np.array([det.center_lidar[:2] for det in below], dtype=float).reshape(-1, 2)
                    low_scores = np.array([det.score for det in below], dtype=float)
                    gap = np.linalg.norm(gt_xy[:, None] - low_xy[None], axis=2)
                    within = gap <= LOW_M
                    low = np.where(within, low_scores[None], -np.inf).max(axis=1)
                    low = np.where(within.any(axis=1), low, np.nan)
                ego = frame.T_enu_lidar[:2, 3]
                for i, box in enumerate(boxes):
                    rows.append({
                        "dataset": name, "drive": drive, "split": entry["split"],
                        "level": entry["snowfall_level"] or 0,
                        "timestamp_ns": frame.timestamp_ns, "frame_idx": frame.frame_idx,
                        "track_id": box.track_id, "cls": box.cls, "points": int(box.points_count),
                        "range_m": float(np.hypot(*gt_xy[i])),
                        "x": float(box.center_enu[0]), "y": float(box.center_enu[1]),
                        "ego_x": float(ego[0]), "ego_y": float(ego[1]),
                        "moving": bool(box.track_id in moving),
                        "moving_travel": bool(box.track_id in moving_travel),
                        "detected": bool(hit[i]), "box_inside": bool(box_inside[i]),
                        "near_m": float(near[i]), "low_score": float(low[i]),
                    })
    columns = ["dataset", "drive", "split", "level", "timestamp_ns", "frame_idx", "track_id", "cls",
               "points", "range_m", "x", "y", "ego_x", "ego_y", "moving", "moving_travel",
               "detected", "box_inside", "near_m", "low_score"]
    return pd.DataFrame(rows, columns=columns)


def check_stack(table: pd.DataFrame, run_name: str) -> None:
    path = OUT / "stack" / f"{run_name}_frames.csv"
    if not path.is_file():
        return
    stack = pd.read_csv(path)
    agents = table[table.moving & (table.range_m <= RANGE_M)]
    counts = agents.groupby(["dataset", "drive", "timestamp_ns"]).agg(
        agents=("detected", "size"), missed=("detected", lambda s: int((~s).sum())))
    keyed = stack.set_index(["dataset", "drive", "timestamp_ns"])
    counts = counts.rename(columns={"agents": "agents_ours", "missed": "missed_ours"})
    joined = keyed[["agents", "missed"]].join(counts, how="left").fillna(0)
    for column in ("agents", "missed"):
        ours = joined[f"{column}_ours"].to_numpy()
        theirs = joined[column].to_numpy()
        if not np.array_equal(ours.astype(int), theirs.astype(int)):
            bad = joined[ours.astype(int) != theirs.astype(int)]
            raise AssertionError(f"{run_name}: {column} differs from {path.name} on {len(bad)} frames\n{bad.head()}")
    print(f"[check] {run_name}: agents and misses match {path.name} on {len(joined)} frames")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="folder with saved detections, e.g. runs/detect/filter_on")
    parser.add_argument("--out", default=None, help="output parquet; default runs/eval/frame_failures/misses/<run>.parquet")
    parser.add_argument("--drives", nargs="+", default=None, help="drive ids, optionally dataset/drive")
    args = parser.parse_args()
    run = Path(args.run)
    drives = None
    if args.drives:
        # Accept either plain drive ids or dataset/drive.
        drives = []
        for name in args.drives:
            dataset, _, drive = name.partition("/") if "/" in name else ("", "", name)
            drives.append((dataset, drive) if dataset in ("cadc", "cadc_clear") else (None, name))
    table = build(run, drives)
    out = Path(args.out) if args.out else MISSES / f"{run.name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    print(f"[out] {out} rows={len(table)}")
    if drives is None:
        check_stack(table, run.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
