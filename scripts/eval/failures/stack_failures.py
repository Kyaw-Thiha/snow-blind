"""Failing frames for the whole stack: missed agents, bad forecasts and both, filter off and on.

A detected moving agent has a bad forecast when its best-of-six ADE over 3 s is above the 90th
percentile of detected agents on clear drives with the filter off. The same limit is used for both
settings. Forecast tables use frames with 2 s of history and 3 s of future, and agents whose labels
last those 3 s, so every agent can be judged for both halves.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "eval" / "failures")]

import confidence_signals as cs
import frame_failures as ff
from snowblind.data.classes import IGNORE
from snowblind.data.dataset import SnowblindDataset, select_processed_frames
from snowblind.detect.base import read_detections
from snowblind.eval.metrics import forecast_error
from snowblind.eval.tracking import moving_track_ids

RUNS = REPO / "runs"
ARMS = ("filter_off", "filter_on")
STAGES = ("detect", "track", "predict")
HISTORY_S, HORIZON_S, PERCENTILE = 2.0, 3.0, 90
KINDS = {"missed": "missed agents", "bad": "bad forecasts", "either": "both combined"}


def complete_drives() -> list[tuple[str, str]]:
    quality = pd.read_csv(ff.OUT / "label_quality.csv")
    return [(row.dataset, row.drive) for row in quality[quality.passes].itertuples()
            if all((RUNS / stage / arm / row.dataset / row.drive / "meta.json").is_file() for stage in STAGES for arm in ARMS)]


def load_forecasts(arm: str, name: str, drive: str) -> dict[int, list]:
    """Per anchor: (track position, six paths, probabilities, time offsets)."""
    tracks = pq.read_table(RUNS / "track" / arm / name / drive / "tracks.parquet",
                           columns=["timestamp_ns", "track_id", "center_enu"]).to_pandas()
    where = {(row.timestamp_ns, row.track_id): np.asarray(row.center_enu[:2]) for row in tracks.itertuples()}
    paths = pq.read_table(RUNS / "predict" / arm / name / drive / "forecasts.parquet").to_pandas()
    found: dict[int, list] = {}
    for (anchor, track), group in paths.groupby(["anchor_ns", "track_id"]):
        group = group.sort_values("mode")
        modes = np.stack([np.stack(path) for path in group.xy_enu])
        found.setdefault(anchor, []).append(
            (where[(anchor, track)], modes, group.prob.to_numpy(), np.asarray(group.t_offset_s.iloc[0], dtype=float)))
    return found


def agent_rows(arm: str, dataset: SnowblindDataset, drive: str, cutoffs: dict) -> list[dict]:
    """One row per moving agent within 50 m that has labels for the next 3 s."""
    name = dataset.dataset
    all_frames = dataset.frames(drive)
    moving = moving_track_ids(all_frames, name)
    history: dict[str, list] = {}
    for frame in all_frames:
        for box in frame.boxes:
            history.setdefault(box.track_id, []).append((frame.timestamp_ns, *box.center_enu[:2]))
    truth = {track: np.array(rows) for track, rows in history.items()}
    detections: dict[int, list] = {}
    for det in read_detections(RUNS / "detect" / arm / name / drive / "detections.parquet"):
        if det.score >= cutoffs[det.cls.lower()]:
            detections.setdefault(det.timestamp_ns, []).append(det.center_lidar[:2])
    forecasts = load_forecasts(arm, name, drive)
    first, last = all_frames[0].timestamp_ns, all_frames[-1].timestamp_ns
    rows = []
    for frame in select_processed_frames(all_frames, name):
        now = frame.timestamp_ns
        if not frame.is_labeled or now - first < HISTORY_S * 1e9 or now + HORIZON_S * 1e9 > last:
            continue
        boxes = [box for box in frame.boxes if box.cls != IGNORE]
        if not boxes:
            continue
        near = np.array([box.center_lidar[:2] for box in boxes], dtype=float)
        dets = np.array(detections.get(now, []), dtype=float).reshape(-1, 2)
        hit = ff.matched(near, dets, np.ones((len(near), len(dets)), dtype=bool))
        options = forecasts.get(now, [])
        places = np.array([option[0] for option in options], dtype=float).reshape(-1, 2)
        world = np.array([box.center_enu[:2] for box in boxes], dtype=float)
        gap = np.linalg.norm(world[:, None] - places[None], axis=2)
        rows_i, cols = ff.linear_sum_assignment(np.where(gap <= ff.MATCH_M, gap, 1e6))
        chosen = {i: j for i, j in zip(rows_i, cols) if gap[i, j] <= ff.MATCH_M}
        for index, box in enumerate(boxes):
            path = truth[box.track_id]
            times = path[:, 0].astype(np.int64)
            if box.track_id not in moving or np.hypot(*near[index]) > ff.RANGE_M or times[-1] < now + HORIZON_S * 1e9 - 1e6:
                continue
            best = likely = np.nan
            if index in chosen:
                _, modes, probs, offsets = options[chosen[index]]
                error = forecast_error(modes, offsets, times, path[:, 1:], now, HORIZON_S)
                if error is not None:
                    best = error[0]
                    top = int(np.argmax(probs))
                    likely = forecast_error(modes[top : top + 1], offsets, times, path[:, 1:], now, HORIZON_S)[0]
            rows.append({"dataset": name, "drive": drive, "timestamp_ns": now, "track_id": box.track_id, "cls": box.cls,
                         "points": box.points_count, "detected": bool(hit[index]), "ade": best, "ade_likely": likely})
    return rows


def per_frame(agents: pd.DataFrame, frames: pd.DataFrame, limit: float, column: str = "ade") -> pd.DataFrame:
    agents = agents.assign(missed=~agents.detected, bad=agents.detected & (agents[column] > limit),
                           silent=agents.detected & agents[column].isna())
    agents["either"] = agents.missed | agents.bad
    counts = agents.groupby(["dataset", "drive", "timestamp_ns"]).agg(
        agents=("detected", "size"), missed=("missed", "sum"), bad=("bad", "sum"), either=("either", "sum"),
        silent=("silent", "sum")).reset_index()
    keep = ["dataset", "drive", "timestamp_ns", "level", "split", "near_zero", *cs.SIGNALS]
    result = counts.merge(frames[keep], on=["dataset", "drive", "timestamp_ns"], validate="one_to_one")
    for kind in KINDS:
        for threshold in ff.THRESHOLDS:
            result[f"{kind}{threshold:.0%}"] = result[kind] * 10 > result.agents * round(threshold * 10)
    return result


def level_table(frames: pd.DataFrame, kinds) -> pd.DataFrame:
    rows = []
    for level, group in [*frames.groupby("level"), ("snow", frames[frames.level > 0])]:
        group = group[group.agents > 0]
        for kind in kinds:
            rows.append({"level": level, "kind": KINDS[kind], "drives": group.drive.nunique(), "frames": len(group),
                         "agents": int(group.agents.sum()), "failed_agents": int(group[kind].sum()),
                         **{f"over{t:.0%}": 100 * (group[kind] * 10 > group.agents * round(t * 10)).mean() for t in ff.THRESHOLDS},
                         "mean_share": 100 * (group[kind] / group.agents).mean()})
    return pd.DataFrame(rows)


def show(title: str, table: pd.DataFrame, path: Path) -> None:
    table.to_csv(path, index=False)
    print(f"\n[{title}]\n{table.round(3).to_string(index=False)}", flush=True)


def main() -> int:
    drives = complete_drives()
    print(f"{len(drives)} drives finished for both settings")
    cutoffs = ff.score_cutoffs()
    sets = {name: SnowblindDataset(ff.RECORDS, name, None) for name in ("cadc", "cadc_clear")}
    out = ff.OUT / "stack"
    out.mkdir(parents=True, exist_ok=True)
    frames, agents = {}, {}
    for arm in ARMS:
        rows = [row for name, drive in drives for row in ff.drive_rows(sets[name], drive, RUNS / "detect" / arm, cutoffs, False)]
        frames[arm] = cs.signals(pd.DataFrame(rows), RUNS / "detect" / arm)
        agents[arm] = pd.DataFrame([row for name, drive in drives for row in agent_rows(arm, sets[name], drive, cutoffs)])
        frames[arm].to_csv(out / f"{arm}_frames.csv", index=False)
        agents[arm].to_csv(out / f"{arm}_agents.csv", index=False)
    reference = agents["filter_off"]
    clear = reference[(reference.dataset == "cadc_clear") & reference.detected]
    limits = {column: float(np.nanpercentile(clear[column], PERCENTILE)) for column in ("ade", "ade_likely")}
    print(f"ADE limits from {clear.drive.nunique()} clear drives, {clear.ade.notna().sum()} forecasts: "
          f"best of six {limits['ade']:.3f} m, most likely path {limits['ade_likely']:.3f} m")
    for arm in ARMS:
        show(f"{arm}: missed agents, all frames", level_table(frames[arm], ["missed"]), out / f"{arm}_missed_by_level.csv")
        by_drive = ff.shares(frames[arm], ["level", "dataset", "drive"])
        by_drive["mean_share"] = by_drive.drive.map(frames[arm][frames[arm].agents > 0].groupby("drive").apply(
            lambda g: 100 * (g.missed / g.agents).mean(), include_groups=False))
        by_drive.to_csv(out / f"{arm}_missed_by_drive.csv", index=False)
        stack = per_frame(agents[arm], frames[arm], limits["ade"])
        stack.to_csv(out / f"{arm}_stack_frames.csv", index=False)
        show(f"{arm}: stack, frames a forecast can be judged on", level_table(stack, KINDS), out / f"{arm}_stack_by_level.csv")
        likely = per_frame(agents[arm], frames[arm], limits["ade_likely"], "ade_likely")
        show(f"{arm}: stack, most likely path instead of best of six", level_table(likely, KINDS), out / f"{arm}_likely_by_level.csv")
        group = stack.groupby(["level", "dataset", "drive"])
        drive_table = group.size().rename("frames").to_frame()
        for kind in KINDS:
            drive_table[f"{kind}_over20%"] = 100 * group[f"{kind}20%"].mean()
            drive_table[f"{kind}_share"] = 100 * group.apply(lambda g, k=kind: (g[k] / g.agents).mean(), include_groups=False)
        drive_table.reset_index().to_csv(out / f"{arm}_stack_by_drive.csv", index=False)
        named = agents[arm].merge(frames[arm][["dataset", "drive", "timestamp_ns", "level"]], on=["dataset", "drive", "timestamp_ns"])
        found = named[named.detected]
        show(f"{arm}: detected agents", found.assign(bad=found.ade > limits["ade"], none=found.ade.isna()).groupby("level").agg(
            detected=("ade", "size"), no_forecast=("none", "sum"), bad=("bad", "sum"), mean_ade=("ade", "mean"),
            median_ade=("ade", "median")).reset_index(), out / f"{arm}_detected.csv")
        columns = ("level", "near_zero", *cs.SIGNALS)
        show(f"{arm}: AUROC, missed agents, all frames", cs.table(frames[arm], columns), out / f"{arm}_auroc_missed.csv")
        for kind in ("bad", "either"):
            show(f"{arm}: AUROC, {KINDS[kind]}", cs.table(stack, columns, kind), out / f"{arm}_auroc_{kind}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
