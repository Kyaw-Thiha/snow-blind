#!/usr/bin/env python3
"""Worst 3 s segments for missed moving agents and bad forecasts, snow and clear apart."""

from __future__ import annotations

import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "eval" / "failures"), str(REPO / "scripts" / "eval" / "forecast")]

import clip_forecast as cf
import frame_failures as ff
import stack_failures as sf
from snowblind.data.classes import IGNORE
from snowblind.data.dataset import SnowblindDataset
from snowblind.data.splits import load_split_entries
from snowblind.eval.metrics import forecast_error

ARM = "filter_on"
RUNS, OUT = REPO / "runs", REPO / "runs" / "eval" / "worst_segments"
WEATHER = {"cadc": "snow", "cadc_clear": "clear"}
WEATHER_DATASET = {"snow": "cadc", "clear": "cadc_clear"}
LIST_SIZE = 20
SHARED = [
    "segment_id", "rank", "weather", "dataset", "drive", "split", "level", "start_ns",
    "end_ns", "start_utc", "start_s", "end_s", "frames", "agents", "in_both", "overlaps",
]
MISS_EXTRA = [
    "missed", "missed_share", "unique_missed", "missed_range_min", "missed_range_median",
    "missed_range_max", "missed_points_min", "missed_points_median", "missed_points_max",
    "missed_zero_points", "missed_box_inside", "missed_tracked", "missed_tracked_share",
    "classes",
]
FORECAST_EXTRA = [
    "judged", "bad", "bad_share", "mean_ade", "median_ade", "worst_ade", "mean_ade_likely",
    "mean_cv_true", "mean_cv_track", "ade_over_cv_true", "cv_true_bad_share", "mean_speed_mps",
    "classes",
]
AGENT_COLUMNS = [
    "dataset", "drive", "split", "level", "timestamp_ns", "frame_idx", "t", "track_id", "cls",
    "range_m", "points", "detected", "box_inside", "tracked", "track_gap_m", "pred_track_id",
    "judged", "ade", "ade_likely", "cv_true", "cv_track", "speed_mps", "history_s",
]


def utc(ns: int) -> str:
    return datetime.fromtimestamp(ns / 1e9, timezone.utc).strftime("%H:%M:%S.%f")[:-3]


def limit_m() -> float:
    table = pd.read_csv(ff.OUT / "stack" / "filter_off_agents.csv")
    clear = table[(table.dataset == "cadc_clear") & table.detected]
    return float(np.nanpercentile(clear.ade, sf.PERCENTILE))


def build_agents(drives: list[tuple[str, str]], frames: pd.DataFrame,
                 misses: pd.DataFrame) -> pd.DataFrame:
    sets = {name: SnowblindDataset(ff.RECORDS, name, None) for name in WEATHER}
    entries = {name: load_split_entries(name) for name in WEATHER}
    for name, drive in drives:
        if entries[name][drive]["split"] not in ("train", "val"):
            raise SystemExit(f"{name} {drive} is a {entries[name][drive]['split']} drive")

    # Strict moving agents in every labelled processed frame, before history/future cuts.
    strict = misses[misses.moving & misses.moving_travel & (misses.range_m <= ff.RANGE_M)].copy()
    strict = strict.merge(frames[["dataset", "drive", "timestamp_ns", "t"]],
                          on=["dataset", "drive", "timestamp_ns"], how="left", validate="many_to_one")
    if strict.t.isna().any() or len(strict) != 60772:
        raise AssertionError(f"unexpected strict agent table: rows={len(strict)}, missing_t={int(strict.t.isna().sum())}")

    stack_rows = []
    cutoffs = ff.score_cutoffs()
    for name, drive in drives:
        for row in sf.agent_rows(ARM, sets[name], drive, cutoffs):
            stack_rows.append({
                "dataset": name, "drive": drive, "timestamp_ns": int(row["timestamp_ns"]),
                "track_id": row["track_id"], "ade": float(row["ade"]),
                "ade_likely": float(row["ade_likely"]), "detected_stack": bool(row["detected"]),
                "has_stack": True,
            })
    agents = strict.merge(pd.DataFrame(stack_rows),
                          on=["dataset", "drive", "timestamp_ns", "track_id"],
                          how="left", validate="one_to_one")
    has_stack = agents.has_stack.fillna(False).astype(bool)
    if not (agents.loc[has_stack, "detected"] == agents.loc[has_stack, "detected_stack"]).all():
        raise AssertionError("detected differs from sf.agent_rows")
    agents["judged"] = agents.detected & agents.ade.notna()

    index = agents.index
    extra = {
        "tracked": pd.Series(False, index=index),
        "track_gap_m": pd.Series(np.nan, index=index, dtype=float),
        "pred_track_id": pd.Series(pd.NA, index=index, dtype="Int64"),
        "history_s": pd.Series(np.nan, index=index, dtype=float),
        "cv_true": pd.Series(np.nan, index=index, dtype=float),
        "cv_track": pd.Series(np.nan, index=index, dtype=float),
        "speed_mps": pd.Series(np.nan, index=index, dtype=float),
    }
    misses_by_drive = {key: group for key, group in misses.groupby(["dataset", "drive"])}

    for (name, drive), sub in agents.groupby(["dataset", "drive"], sort=False):
        drive_misses = misses_by_drive[(name, drive)]
        observations: dict[str, list[tuple[int, float, float]]] = {}
        for frame in sets[name].frames(drive):
            for box in frame.boxes:
                if box.cls != IGNORE:
                    observations.setdefault(box.track_id, []).append(
                        (int(frame.timestamp_ns), float(box.center_enu[0]), float(box.center_enu[1])))
        label_path, speed_by_key = {}, {}
        for track_id, items in observations.items():
            items.sort(key=lambda item: item[0])
            times = np.asarray([item[0] for item in items], dtype=np.int64)
            xy = np.asarray([[item[1], item[2]] for item in items], dtype=float)
            label_path[track_id] = (times, xy)
            # Central differences for interior samples, one-sided at the ends.
            velocity = np.zeros_like(xy)
            if len(times) > 1:
                dt, step = np.diff(times) * 1e-9, np.diff(xy, axis=0)
                velocity[0] = step[0] / dt[0] if dt[0] > 0 else 0.0
                velocity[-1] = step[-1] / dt[-1] if dt[-1] > 0 else 0.0
                if len(times) > 2:
                    mid_dt = (times[2:] - times[:-2]) * 1e-9
                    velocity[1:-1] = np.where(mid_dt[:, None] > 0,
                                              (xy[2:] - xy[:-2]) / np.where(mid_dt > 0, mid_dt, 1.0)[:, None],
                                              0.0)
            for stamp, speed in zip(times, np.linalg.norm(velocity, axis=1)):
                speed_by_key[(track_id, int(stamp))] = float(speed)

        stamps = {int(ts) for ts in sub.timestamp_ns}
        boxes_by_ts: dict[int, list[tuple[str, float, float]]] = {}
        for row in drive_misses.itertuples(index=False):
            ts = int(row.timestamp_ns)
            if ts in stamps:
                boxes_by_ts.setdefault(ts, []).append((row.track_id, float(row.x), float(row.y)))

        tracks = pq.read_table(RUNS / "track" / ARM / name / drive / "tracks.parquet",
                               columns=["timestamp_ns", "track_id", "center_enu", "vel_enu"]).to_pandas()
        track_rows_by_ts, track_xv, first_ns = {}, {}, {}
        for row in tracks.itertuples():
            ts, tid = int(row.timestamp_ns), int(row.track_id)
            center, velocity = np.asarray(row.center_enu[:2], dtype=float), np.asarray(row.vel_enu[:2], dtype=float)
            track_rows_by_ts.setdefault(ts, []).append((tid, center))
            track_xv[(ts, tid)] = (center, velocity)
            first_ns[tid] = min(first_ns.get(tid, ts), ts)

        forecasts = pq.read_table(
            RUNS / "predict" / ARM / name / drive / "forecasts.parquet",
            columns=["anchor_ns", "track_id", "mode", "prob", "xy_enu", "t_offset_s"]).to_pandas()
        forecasts = forecasts[forecasts.anchor_ns.isin(stamps)]
        # Tuple per option: (track id, anchor xy, 6 modes, mode probs, horizon s).
        options_by_anchor: dict[int, list[tuple]] = {}
        for (anchor, tid), group in forecasts.groupby(["anchor_ns", "track_id"], sort=True):
            anchor, tid = int(anchor), int(tid)
            group = group.sort_values("mode")
            options_by_anchor.setdefault(anchor, []).append((
                tid, track_xv[(anchor, tid)][0],
                np.stack([np.stack(path) for path in group.xy_enu]), group.prob.to_numpy(),
                np.asarray(group.t_offset_s.iloc[0], dtype=float)))

        chosen, tracked_map, gap_map = {}, {}, {}
        for ts, boxes in boxes_by_ts.items():
            gt_xy = np.asarray([[item[1], item[2]] for item in boxes], dtype=float)
            options = options_by_anchor.get(ts, [])
            if options:
                places = np.asarray([option[1] for option in options], dtype=float)
                gap = np.linalg.norm(gt_xy[:, None, :] - places[None, :, :], axis=2)
                # One-to-one match within MATCH_M; 1e6 sentinel rejects far pairs.
                rows_i, cols = linear_sum_assignment(np.where(gap <= ff.MATCH_M, gap, 1e6))
                for i, j in zip(rows_i, cols):
                    if gap[i, j] <= ff.MATCH_M:
                        chosen[(ts, boxes[i][0])] = options[j]
            tracks_now = track_rows_by_ts.get(ts, [])
            if tracks_now:
                tr_xy = np.asarray([item[1] for item in tracks_now], dtype=float)
                gap = np.linalg.norm(gt_xy[:, None, :] - tr_xy[None, :, :], axis=2)
                # One-to-one match within MATCH_M; nearest gap is still recorded unmatched.
                nearest = gap.min(axis=1)
                rows_i, cols = linear_sum_assignment(np.where(gap <= ff.MATCH_M, gap, 1e6))
                matched = {int(i) for i, j in zip(rows_i, cols) if gap[i, j] <= ff.MATCH_M}
                for i, box in enumerate(boxes):
                    tracked_map[(ts, box[0])], gap_map[(ts, box[0])] = i in matched, float(nearest[i])
            else:
                for box in boxes:
                    tracked_map[(ts, box[0])], gap_map[(ts, box[0])] = False, math.nan

        for item in sub.itertuples():
            idx, ts, tid = item.Index, int(item.timestamp_ns), item.track_id
            extra["tracked"].loc[idx] = tracked_map[(ts, tid)]
            extra["track_gap_m"].loc[idx] = gap_map[(ts, tid)]
            extra["speed_mps"].loc[idx] = speed_by_key[(tid, ts)]
            option = chosen.get((ts, tid))
            if option is None and np.isfinite(item.ade):
                raise AssertionError(f"{name} {drive} {ts} {tid}: forecast match missing")
            if option is not None:
                pred_tid = int(option[0])
                extra["pred_track_id"].loc[idx] = pred_tid
                extra["history_s"].loc[idx] = max(0.0, (ts - first_ns[pred_tid]) * 1e-9)
            if bool(item.judged):
                if option is None:
                    raise AssertionError(f"{name} {drive} {ts} {tid}: judged without forecast")
                times_l, xy_l = label_path[tid]
                extra["cv_true"].loc[idx] = cf.constant_velocity_ade(ts, times_l, xy_l, option[4])
                center, velocity = track_xv[(ts, int(option[0]))]
                modes = (center[None, None, :]
                         + option[4][None, :, None] * velocity[None, None, :]).reshape(1, -1, 2)
                error = forecast_error(modes, option[4], times_l, xy_l, ts, cf.HORIZON_S)
                if error is not None:
                    extra["cv_track"].loc[idx] = float(error[0])

    for column, values in extra.items():
        agents[column] = values
    if agents.speed_mps.isna().any():
        raise AssertionError("label speed missing on some rows")
    return agents[AGENT_COLUMNS].sort_values(
        ["dataset", "drive", "timestamp_ns", "track_id"]).reset_index(drop=True)


def segment_windows(frames: pd.DataFrame, agents: pd.DataFrame, limit: float):
    counts = agents.groupby(["dataset", "drive", "timestamp_ns"]).agg(
        n_agents=("track_id", "size"), n_judged=("judged", "sum")).reset_index()
    frames = frames.merge(counts, on=["dataset", "drive", "timestamp_ns"], how="left")
    frames[["n_agents", "n_judged"]] = frames[["n_agents", "n_judged"]].fillna(0).astype(int)
    if frames.n_agents.sum() != len(agents):
        raise AssertionError("agent rows do not join to processed frames")
    frames = frames.sort_values(["dataset", "drive", "timestamp_ns"]).reset_index(drop=True)
    agent_groups = {key: group for key, group in agents.groupby(["dataset", "drive"])}
    miss_candidates, forecast_candidates = [], []

    for (name, drive), group in frames.groupby(["dataset", "drive"]):
        group = group.reset_index(drop=True)
        drive_agents = agent_groups.get((name, drive))
        if drive_agents is None or len(group) < ff.SEGMENT_FRAMES:
            continue
        for first in range(len(group) - ff.SEGMENT_FRAMES + 1):
            part_frames = group.iloc[first : first + ff.SEGMENT_FRAMES]
            if part_frames.t.iloc[-1] - part_frames.t.iloc[0] > 4.0:
                continue
            if (part_frames.n_agents < 3).any():
                continue
            start_ns, end_ns = int(part_frames.timestamp_ns.iloc[0]), int(part_frames.timestamp_ns.iloc[-1])
            part = drive_agents[(drive_agents.timestamp_ns >= start_ns) & (drive_agents.timestamp_ns <= end_ns)]
            shared = {
                "weather": WEATHER[name], "dataset": name, "drive": drive,
                "split": part_frames.split.iloc[0], "level": int(part_frames.level.iloc[0]),
                "start_ns": start_ns, "end_ns": end_ns, "start_utc": utc(start_ns),
                "start_s": float(part_frames.t.iloc[0]), "end_s": float(part_frames.t.iloc[-1]),
                "frames": int(len(part_frames)), "agents": int(len(part)),
            }
            missed_rows = part[~part.detected]
            missed, missed_tracked = int(len(missed_rows)), int(missed_rows.tracked.sum())
            classes = ", ".join(f"{cls} {int(count)}" for cls, count in sorted(
                missed_rows.cls.value_counts().items(), key=lambda item: (-item[1], item[0])))
            stats = (float(missed_rows.range_m.min()) if missed else math.nan,
                     float(missed_rows.range_m.median()) if missed else math.nan,
                     float(missed_rows.range_m.max()) if missed else math.nan)
            points = (float(missed_rows.points.min()) if missed else math.nan,
                      float(missed_rows.points.median()) if missed else math.nan,
                      float(missed_rows.points.max()) if missed else math.nan)
            miss_candidates.append({
                **shared, "missed": missed, "missed_share": missed / len(part),
                "unique_missed": int(missed_rows.track_id.nunique()),
                "missed_range_min": stats[0], "missed_range_median": stats[1], "missed_range_max": stats[2],
                "missed_points_min": points[0], "missed_points_median": points[1], "missed_points_max": points[2],
                "missed_zero_points": int((missed_rows.points == 0).sum()),
                "missed_box_inside": int(missed_rows.box_inside.sum()), "missed_tracked": missed_tracked,
                "missed_tracked_share": missed_tracked / missed if missed else math.nan, "classes": classes,
            })
            if (part_frames.n_judged < 3).any():
                continue
            judged_rows = part[part.judged]
            bad_rows = judged_rows[judged_rows.ade > limit]
            bad, judged = int(len(bad_rows)), int(len(judged_rows))
            mean_ade, mean_cv_true = float(judged_rows.ade.mean()), float(judged_rows.cv_true.mean())
            classes = ", ".join(f"{cls} {int(count)}" for cls, count in sorted(
                bad_rows.cls.value_counts().items(), key=lambda item: (-item[1], item[0])))
            forecast_candidates.append({
                **shared, "judged": judged, "bad": bad, "bad_share": bad / judged, "mean_ade": mean_ade,
                "median_ade": float(judged_rows.ade.median()), "worst_ade": float(judged_rows.ade.max()),
                "mean_ade_likely": float(judged_rows.ade_likely.mean()), "mean_cv_true": mean_cv_true,
                "mean_cv_track": float(judged_rows.cv_track.mean()),
                "ade_over_cv_true": mean_ade / mean_cv_true if math.isfinite(mean_cv_true) and mean_cv_true > 0 else math.nan,
                "cv_true_bad_share": float((judged_rows.cv_true > limit).sum() / judged),
                "mean_speed_mps": float(judged_rows.speed_mps.mean()), "classes": classes,
            })
    return miss_candidates, forecast_candidates


def select_windows(candidates: list[dict], score_columns: tuple[str, ...]) -> list[dict]:
    chosen: list[dict] = []
    per_drive: dict[tuple[str, str], list[dict]] = {}
    ordered = sorted(candidates, key=lambda row: tuple(-row[column] for column in score_columns)
                     + (row["dataset"], row["drive"], row["start_ns"]))
    for row in ordered:
        picked = per_drive.setdefault((row["dataset"], row["drive"]), [])
        if len(picked) >= 2:
            continue
        if any(not (row["end_ns"] < other["start_ns"] or row["start_ns"] > other["end_ns"]) for other in picked):
            continue
        chosen.append(row)
        picked.append(row)
        if len(chosen) == LIST_SIZE:
            break
    return chosen


def main() -> int:
    limit = limit_m()
    print(f"[limit] {limit:.6f} m", flush=True)
    quality = pd.read_csv(ff.OUT / "label_quality.csv")
    # Drives with passing label quality and filter_on outputs for every stack stage.
    drives = [(row.dataset, row.drive) for row in quality[quality.passes].itertuples()
              if all((RUNS / stage / ARM / row.dataset / row.drive).is_dir() for stage in sf.STAGES)]
    assert len(drives) == 66, f"expected 66 drives, got {len(drives)}"
    assert sum(name == "cadc" for name, _ in drives) == 54
    assert sum(name == "cadc_clear" for name, _ in drives) == 12
    frames = pd.read_csv(ff.OUT / "stack" / f"{ARM}_frames.csv",
                         usecols=["dataset", "drive", "split", "level", "timestamp_ns", "frame_idx", "t"])
    if set(zip(frames.dataset, frames.drive)) != set(drives):
        raise AssertionError("stack frames do not cover the expected drives")
    misses = pd.read_parquet(
        ff.OUT / "misses" / f"{ARM}.parquet",
        columns=["dataset", "drive", "split", "level", "timestamp_ns", "frame_idx", "track_id", "cls",
                 "points", "range_m", "x", "y", "moving", "moving_travel", "detected", "box_inside"])
    agents = build_agents(drives, frames, misses)
    print(f"[agents] {len(agents)} rows from {len(drives)} drives", flush=True)
    miss_candidates, forecast_candidates = segment_windows(frames, agents, limit)

    for kind, candidates in (("miss", miss_candidates), ("forecast", forecast_candidates)):
        for weather, name in WEATHER_DATASET.items():
            subset = [row for row in candidates if row["dataset"] == name]
            print(f"[eligible] {kind}/{weather}: {len(subset)} windows, "
                  f"{len({row['drive'] for row in subset})} drives", flush=True)

    miss_lists, forecast_lists = [], []
    for kind, candidates, target in (("miss", miss_candidates, miss_lists),
                                     ("forecast", forecast_candidates, forecast_lists)):
        for weather, name in WEATHER_DATASET.items():
            scores = ("missed_share", "missed") if kind == "miss" else ("bad_share", "mean_ade")
            chosen = select_windows([row for row in candidates if row["dataset"] == name], scores)
            for rank, row in enumerate(chosen, 1):
                row.update(segment_id=f"{kind}_{weather}_{rank:02d}", rank=rank)
            target.extend(chosen)
            print(f"[list] {kind}/{weather}: {len(chosen)} segments", flush=True)
            if len(chosen) < LIST_SIZE:
                print(f"[short] {kind}/{weather}: only {len(chosen)} of {LIST_SIZE} under the rules; not relaxed", flush=True)

    missed_segments, forecast_segments = pd.DataFrame(miss_lists), pd.DataFrame(forecast_lists)
    for left, right in ((missed_segments, forecast_segments), (forecast_segments, missed_segments)):
        in_both, overlaps = [], []
        for row in left.itertuples():
            hits = right[(right.dataset == row.dataset) & (right.drive == row.drive)
                         & (right.start_ns <= row.end_ns) & (right.end_ns >= row.start_ns)]
            ids = list(hits.segment_id)
            in_both.append(bool(ids))
            overlaps.append(";".join(ids))
        left["in_both"], left["overlaps"] = in_both, overlaps
    missed_segments, forecast_segments = (missed_segments[SHARED + MISS_EXTRA],
                                          forecast_segments[SHARED + FORECAST_EXTRA])

    missed_agent_rows = []
    for row in missed_segments.itertuples():
        part = agents[(agents.dataset == row.dataset) & (agents.drive == row.drive)
                      & (agents.timestamp_ns >= row.start_ns) & (agents.timestamp_ns <= row.end_ns)
                      & (~agents.detected)]
        for item in part.itertuples():
            missed_agent_rows.append({
                "segment_id": row.segment_id, "dataset": item.dataset, "drive": item.drive,
                "timestamp_ns": int(item.timestamp_ns), "timestamp_utc": utc(int(item.timestamp_ns)),
                "track_id": item.track_id, "cls": item.cls, "range_m": item.range_m, "points": item.points,
                "box_inside": bool(item.box_inside), "tracked": bool(item.tracked), "track_gap_m": item.track_gap_m,
            })
    missed_agents = pd.DataFrame(missed_agent_rows, columns=[
        "segment_id", "dataset", "drive", "timestamp_ns", "timestamp_utc", "track_id", "cls",
        "range_m", "points", "box_inside", "tracked", "track_gap_m"])
    if len(missed_agents) != int(missed_segments.missed.sum()):
        raise AssertionError("missed_agents row count differs from segment missed totals")

    forecast_agent_rows = []
    for row in forecast_segments.itertuples():
        part = agents[(agents.dataset == row.dataset) & (agents.drive == row.drive)
                      & (agents.timestamp_ns >= row.start_ns) & (agents.timestamp_ns <= row.end_ns)
                      & agents.judged]
        for item in part.itertuples():
            forecast_agent_rows.append({"segment_id": row.segment_id,
                                        **{column: getattr(item, column) for column in agents.columns}})
    forecast_agents = pd.DataFrame(forecast_agent_rows, columns=["segment_id", *agents.columns])
    forecast_agents.insert(6, "timestamp_utc", [utc(int(ts)) for ts in forecast_agents.timestamp_ns])
    if len(forecast_agents) != int(forecast_segments.judged.sum()):
        raise AssertionError("forecast_agents row count differs from segment judged totals")

    OUT.mkdir(parents=True, exist_ok=True)
    agents.to_parquet(OUT / "agents.parquet", index=False)
    for name, table in (("missed_segments.csv", missed_segments), ("forecast_segments.csv", forecast_segments),
                        ("missed_agents.csv", missed_agents), ("forecast_agents.csv", forecast_agents)):
        table.to_csv(OUT / name, index=False)
    for label, table in (("missed segments", missed_segments), ("forecast segments", forecast_segments)):
        for weather in ("snow", "clear"):
            part = table[table.weather == weather]
            print(f"\n[{label}: {weather}]\n{part.round(3).to_string(index=False)}", flush=True)
    all_judged = agents[agents.judged]
    for weather, name in (("snow", "cadc"), ("clear", "cadc_clear")):
        part = all_judged[all_judged.dataset == name]
        print(f"[all judged] {weather}: forecasts={len(part)}, mean_ade={part.ade.mean():.3f}, "
              f"mean_cv_true={part.cv_true.mean():.3f}, mean_cv_track={part.cv_track.mean():.3f}, "
              f"mean_speed_mps={part.speed_mps.mean():.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
