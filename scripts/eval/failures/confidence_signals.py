"""AUROC of simple detector-confidence signals for failing frames, from saved outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "eval" / "failures")]

import frame_failures as ff
from snowblind.data.dataset import SnowblindDataset, select_processed_frames
from snowblind.data.classes import IGNORE
from snowblind.detect.base import read_detections

SIGNALS = ("mean_score", "near_count", "points_detected", "points_labeled")


def signals(frames: pd.DataFrame, run: Path) -> pd.DataFrame:
    """One row per frame. Every signal is expected to be low when the frame fails."""
    cutoffs = ff.score_cutoffs()
    rows = []
    for name, group in frames.groupby("dataset"):
        dataset = SnowblindDataset(ff.RECORDS, name, None)
        for drive in group.drive.unique():
            folder = run / name / drive
            points_file = folder / "box_points.parquet"
            points = {}
            if points_file.is_file():
                table = pq.read_table(points_file).to_pydict()
                points = dict(zip(table["det_id"], table["points"]))
            kept: dict[int, list] = {}
            for det in read_detections(folder / "detections.parquet"):
                if det.score >= cutoffs[det.cls.lower()] and np.hypot(*det.center_lidar[:2]) <= ff.RANGE_M:
                    kept.setdefault(det.timestamp_ns, []).append(det)
            for frame in select_processed_frames(dataset.frames(drive), name):
                dets = kept.get(frame.timestamp_ns, [])
                labeled = [box.points_count for box in frame.boxes
                           if box.cls != IGNORE and np.hypot(*box.center_lidar[:2]) <= ff.RANGE_M]
                rows.append({
                    "dataset": name, "drive": drive, "timestamp_ns": frame.timestamp_ns,
                    "mean_score": np.mean([det.score for det in dets]) if dets else 0.0,
                    "near_count": sum(np.hypot(*det.center_lidar[:2]) <= 20 for det in dets),
                    "points_detected": (np.mean([points[det.det_id] for det in dets]) if dets else 0.0) if points else np.nan,
                    "points_labeled": np.mean(labeled) if labeled else 0.0,
                })
    return frames.merge(pd.DataFrame(rows), on=["dataset", "drive", "timestamp_ns"], validate="one_to_one")


def table(frames: pd.DataFrame, columns, fail_name: str | None = None) -> pd.DataFrame:
    """Pooled and within-drive AUROC, where a low signal predicts failure."""
    rows = []
    for scope, part in (("snow", frames[frames.level > 0]), ("snow+clear", frames)):
        part = part[part.agents > 0].reset_index(drop=True)
        groups = [np.asarray(index) for index in part.groupby("drive").groups.values()]
        for threshold in ff.THRESHOLDS:
            fail = part[f"{fail_name}{threshold:.0%}"].to_numpy(bool) if fail_name else ff.failing(part, "all agents", threshold)
            for column in columns:
                if part[column].isna().any():
                    continue
                part["_score"] = -part[column] if column in SIGNALS else part[column]
                score = part._score.to_numpy()
                low, high = ff.drive_interval(groups, lambda i: ff.auroc(score[i], fail[i]))
                inside, used = ff.within_drive_auroc(part, "_score", fail)
                rows.append({"scope": scope, "over": f"{threshold:.0%}", "signal": column, "drives": len(groups),
                             "frames": len(part), "failing": int(fail.sum()), "across": ff.auroc(score, fail),
                             "low": low, "high": high, "within": inside, "within_drives": used})
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--name", required=True, help="frame_failures output with the labels for this run")
    args = parser.parse_args()
    out = ff.OUT / args.name
    frames = signals(pd.read_csv(out / "frames.csv"), Path(args.run))
    frames.to_csv(out / "signals.csv", index=False)
    result = table(frames, SIGNALS)
    result.to_csv(out / "signals_auroc.csv", index=False)
    print(result.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
