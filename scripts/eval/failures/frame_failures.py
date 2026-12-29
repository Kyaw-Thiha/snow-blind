"""Label frames as failing when too many moving agents are missed, on train and val drives only."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from snowblind.data.classes import IGNORE
from snowblind.data.dataset import SnowblindDataset, select_processed_frames
from snowblind.data.splits import load_split_entries
from snowblind.detect.base import read_detections
from snowblind.eval.tracking import moving_track_ids

RECORDS = Path.home() / "data" / "snowblind-records"
OUT = REPO / "runs" / "eval" / "frame_failures"
RANGE_M, MATCH_M = 50.0, 2.0
THRESHOLDS = (0.1, 0.2, 0.3)
SEGMENT_FRAMES = 10  # 3 s at the labeled rate
SEGMENT_MIN_AGENTS = 3.0  # mean moving agents per frame
# The published labels of this drive match neither its lidar detections nor any time shift or rotation of them.
BAD_LABELS = {"2019_02_27/0004"}
VARIANTS = {"all agents": ("agents", "missed"), "with lidar points": ("agents_lit", "missed_lit")}


def score_cutoffs() -> dict[str, float]:
    """The frozen per-class score cutoffs of the tracker."""
    config = yaml.safe_load((REPO / "configs/tracker/mctrack.yaml").read_text())
    online = config["THRESHOLD"]["INPUT_SCORE"]["ONLINE"] if "THRESHOLD" in config else config["INPUT_SCORE"]["ONLINE"]
    ids = config["CATEGORY_MAP_TO_NUMBER"]
    return {name.lower(): float(online[number]) for name, number in ids.items() if number in online}


def matched(gt_xy: np.ndarray, det_xy: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Which GT boxes get a detection of their own within MATCH_M."""
    hit = np.zeros(len(gt_xy), dtype=bool)
    if len(gt_xy) and len(det_xy):
        distance = np.linalg.norm(gt_xy[:, None] - det_xy[None], axis=2)
        allowed = allowed & (distance <= MATCH_M)
        rows, cols = linear_sum_assignment(np.where(allowed, distance, 1e6))
        hit[rows] = allowed[rows, cols]
    return hit


def drive_rows(dataset: SnowblindDataset, drive: str, run: Path, cutoffs: dict, travel_rule: bool) -> list[dict]:
    entry = load_split_entries(dataset.dataset)[drive]
    if entry["split"] not in ("train", "val"):
        raise SystemExit(f"{dataset.dataset} {drive} is a {entry['split']} drive")
    all_frames = dataset.frames(drive)
    moving = moving_track_ids(all_frames, "cadc_clear" if travel_rule else dataset.dataset)
    near_file = OUT / "near_points" / dataset.dataset / f"{drive.replace('/', '_')}.csv"
    near = {row["lidar_path"]: int(row["near_zero"]) for row in csv.DictReader(near_file.open())}
    detections: dict[int, list] = {}
    for det in read_detections(run / dataset.dataset / drive / "detections.parquet"):
        if det.score >= cutoffs[det.cls.lower()]:
            detections.setdefault(det.timestamp_ns, []).append(det)
    frames = select_processed_frames(all_frames, dataset.dataset)
    start = frames[0].timestamp_ns
    rows = []
    for frame in frames:
        if not frame.is_labeled:
            continue
        # Lidar-frame centres, so old saved ENU poses cannot affect the match.
        boxes = [box for box in frame.boxes if box.cls != IGNORE]
        dets = detections.get(frame.timestamp_ns, [])
        gt_xy = np.array([box.center_lidar[:2] for box in boxes], dtype=float).reshape(-1, 2)
        det_xy = np.array([det.center_lidar[:2] for det in dets], dtype=float).reshape(-1, 2)
        same = np.array([[box.cls == det.cls for det in dets] for box in boxes], dtype=bool).reshape(len(boxes), len(dets))
        agent = np.array([box.track_id in moving for box in boxes], dtype=bool) & (np.hypot(*gt_xy.T) <= RANGE_M)
        lit = np.array([box.points_count > 0 for box in boxes], dtype=bool)
        hit = matched(gt_xy, det_xy, np.ones_like(same))
        hit_class = matched(gt_xy, det_xy, same)
        rows.append({
            "dataset": dataset.dataset, "drive": drive, "split": entry["split"],
            "level": entry["snowfall_level"] or 0, "timestamp_ns": frame.timestamp_ns, "frame_idx": frame.frame_idx,
            "t": (frame.timestamp_ns - start) / 1e9, "near_zero": near[frame.lidar_path],
            "agents": int(agent.sum()), "missed": int((agent & ~hit).sum()),
            "agents_lit": int((agent & lit).sum()), "missed_lit": int((agent & lit & ~hit).sum()),
            "missed_class": int((agent & ~hit_class).sum()),
        })
    return rows


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    positives = int(label.sum())
    negatives = len(label) - positives
    if not positives or not negatives:
        return float("nan")
    return float((rankdata(score)[label].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def within_drive_auroc(frames: pd.DataFrame, column: str, fail: np.ndarray) -> tuple[float, int]:
    """AUROC over failing/passing pairs of the same drive, and the drives that have both."""
    wins = pairs = 0.0
    used = 0
    for _, index in frames.reset_index(drop=True).groupby("drive").groups.items():
        label = fail[index]
        count = label.sum() * (~label).sum()
        if count:
            wins += auroc(frames[column].to_numpy()[index], label) * count
            pairs += count
            used += 1
    return (wins / pairs if pairs else float("nan")), used


def drive_interval(groups: list[np.ndarray], statistic, draws: int = 1000) -> tuple[float, float]:
    """95% interval from resampling whole drives."""
    rng = np.random.default_rng(0)
    values = [statistic(np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]))
              for _ in range(draws)]
    return tuple(np.nanpercentile(values, [2.5, 97.5]))


def failing(frames: pd.DataFrame, variant: str, threshold: float) -> np.ndarray:
    agents, missed = VARIANTS[variant]
    # Integer form keeps "over 20%" exact, so 1 of 5 missed is not failing.
    return (frames[missed] * 10 > frames[agents] * round(threshold * 10)).to_numpy()


def shares(frames: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for key, group in frames.groupby(by):
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        row.update(drives=group.drive.nunique(), frames=len(group), no_agents=int((group.agents == 0).sum()),
                   agents=int(group.agents.sum()), missed=int(group.missed.sum()),
                   unlit=int((group.agents - group.agents_lit).sum()),
                   unlit_missed=int((group.missed - group.missed_lit).sum()), near=group.near_zero.median())
        for variant, (agents, _) in VARIANTS.items():
            scored = group[group[agents] > 0]
            for threshold in THRESHOLDS:
                name = f"{'all' if variant == 'all agents' else 'lit'}{threshold:.0%}"
                row[name] = 100 * failing(scored, variant, threshold).mean() if len(scored) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def predictors(frames: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scope, subset in (("snow", frames[frames.level > 0]), ("snow+clear", frames)):
        for variant, (agents, _) in VARIANTS.items():
            scored = subset[subset[agents] > 0].reset_index(drop=True)
            groups = [np.asarray(index) for index in scored.groupby("drive").groups.values()]
            for threshold in THRESHOLDS:
                fail = failing(scored, variant, threshold)
                for column in ("level", "near_zero"):
                    score = scored[column].to_numpy()
                    low, high = drive_interval(groups, lambda i: auroc(score[i], fail[i]))
                    inside, used = within_drive_auroc(scored, column, fail)
                    rows.append({"scope": scope, "agents": variant, "over": f"{threshold:.0%}", "predictor": column,
                                 "drives": len(groups), "frames": len(scored), "failing": int(fail.sum()),
                                 "auroc": auroc(score, fail), "low": low, "high": high,
                                 "within_drive": inside, "within_drives": used})
    return pd.DataFrame(rows)


def worst_segments(frames: pd.DataFrame, count: int = 10) -> pd.DataFrame:
    windows = []
    for (dataset, drive), group in frames.groupby(["dataset", "drive"]):
        group = group.sort_values("timestamp_ns").reset_index(drop=True)
        for first in range(len(group) - SEGMENT_FRAMES + 1):
            part = group.iloc[first : first + SEGMENT_FRAMES]
            agents = int(part.agents.sum())
            if agents < SEGMENT_MIN_AGENTS * SEGMENT_FRAMES or part.t.iloc[-1] - part.t.iloc[0] > 4.0:
                continue
            windows.append({
                "dataset": dataset, "drive": drive, "level": part.level.iloc[0],
                "start_s": part.t.iloc[0], "end_s": part.t.iloc[-1],
                "start_utc": datetime.fromtimestamp(part.timestamp_ns.iloc[0] / 1e9, timezone.utc).strftime("%H:%M:%S.%f")[:-3],
                "start_ns": part.timestamp_ns.iloc[0], "end_ns": part.timestamp_ns.iloc[-1],
                "missed": int(part.missed.sum()), "agents": agents, "missed_share": part.missed.sum() / agents,
                "unlit": int((part.agents - part.agents_lit).sum()), "near": part.near_zero.median(),
                "failing_frames": int(failing(part, "all agents", 0.2).sum()),
            })
    chosen: list[dict] = []
    for window in sorted(windows, key=lambda w: (-w["missed_share"], -w["missed"])):
        if all(w["drive"] != window["drive"] or window["start_ns"] > w["end_ns"] or window["end_ns"] < w["start_ns"]
               for w in chosen):
            chosen.append(window)
        if len(chosen) == count:
            break
    return pd.DataFrame(chosen)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="folder with saved detections, e.g. runs/detect/bevfusion_l")
    parser.add_argument("--name", required=True, help="output folder under runs/eval/frame_failures")
    parser.add_argument("--drives", nargs="+", default=None)
    parser.add_argument("--travel-rule", action="store_true", help="moving = over 2 m of travel, for snow too")
    parser.add_argument("--keep-bad-labels", action="store_true", help="include drives whose labels do not fit")
    args = parser.parse_args()
    cutoffs = score_cutoffs()
    print(f"[cutoffs] {json.dumps(cutoffs)}")
    rows = []
    for name in ("cadc", "cadc_clear"):
        dataset = SnowblindDataset(RECORDS, name, None)
        entries = load_split_entries(name)
        for drive in dataset.drives():
            if entries[drive]["split"] == "test" or (args.drives and drive not in args.drives):
                continue
            if drive in BAD_LABELS and not args.keep_bad_labels:
                continue
            if (Path(args.run) / name / drive / "detections.parquet").is_file():
                rows += drive_rows(dataset, drive, Path(args.run), cutoffs, args.travel_rule)
    frames = pd.DataFrame(rows)
    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    tables = {"frames": frames, "by_level": shares(frames, ["level"]), "by_drive": shares(frames, ["level", "dataset", "drive"]),
              "auroc": predictors(frames), "worst": worst_segments(frames)}
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
        if name != "frames":
            print(f"\n[{name}]\n{table.round(3).to_string(index=False)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
