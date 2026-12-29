#!/usr/bin/env python3
"""K-Radar truth checks and stack failure scoring."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from snowblind.data.classes import IGNORE
from snowblind.data.dataset import SnowblindDataset
from snowblind.detect.base import DETECTIONS_FILE, read_detections
from snowblind.eval.kradar import (
    ALL_DRIVES,
    CLEAR_DRIVES,
    RANGE_M,
    build_moments,
    build_vehicle_frames,
    cell_gap,
    drive_bootstrap,
    drive_number,
    eligibility_counts,
    is_eligible_track,
    load_state_table,
    track_histories,
    vehicle_group,
    weather,
)
from snowblind.eval.metrics import forecast_error
from snowblind.eval.tracking import clear_mot, match_sequence
from snowblind.predict.base import FORECASTS_FILE, read_forecasts
from snowblind.track.base import TRACKS_FILE, read_tracks

DEFAULT_ROOT = "/home/kevin/data/snowblind"
DEFAULT_RUNS = str(REPO_ROOT / "runs")
HORIZON_S = 3.0
TOL_NS = 50_000_000
ERROR_M = 1.33
MATCH_M = 2.0
MIN_TRACK_S = 2.0
FORECAST_OFFSETS = np.arange(1, 61, dtype=np.float64) * 0.1
WARN_DRIVES = (30, 37, 46, 47, 51, 52, 53)
BREAK_ORDER = (
    "not counted",
    "survived",
    "lidar",
    "detector",
    "tracker",
    "track error",
    "DONUT",
)
SHARE_COLUMNS = {category: f"share_{category.replace(' ', '_')}" for category in BREAK_ORDER}
FAILURE_BREAKS = ("lidar", "detector", "tracker", "track error", "DONUT")
TRACKER_FAILURES = (
    "never tracked",
    "track dropped",
    "track in the wrong place",
    "track too short",
)
EMPTY_BEAMS_FILE = "empty_beams_per_frame.csv.gz"
LOST_DIAGNOSTIC_TRACKS = ((46, 0), (51, 100), (53, 0), (57, 0), (57, 1))


@dataclass
class MatchContext:
    """One tracker run's per-frame matches to GT boxes and live track tables."""

    processed_stamps: list[int]
    matches_by_ts: dict[int, dict[str, int]]
    live_by_ts: dict[int, list[Any]]
    first_ns: dict[int, int]


def _vehicle_boxes(frame: Any) -> list[Any]:
    boxes = []
    for box in frame.boxes:
        if box.cls == IGNORE or str(box.track_id).startswith("noid_"):
            continue
        if vehicle_group(box.cls) is None:
            continue
        boxes.append(box)
    return boxes


def _match_frame(boxes: list[Any], tracks: list[Any]) -> dict[str, int]:
    """One-to-one same-group matching of GT boxes to live tracks within 2 m."""
    matches: dict[str, int] = {}
    for group in ("car", "truck/bus"):
        gt = [box for box in boxes if vehicle_group(box.cls) == group]
        hyps = [track for track in tracks if vehicle_group(track.cls) == group]
        if not gt or not hyps:
            continue
        gt_xy = np.asarray([box.center_enu[:2] for box in gt], dtype=np.float64)
        hyp_xy = np.asarray([track.center_enu[:2] for track in hyps], dtype=np.float64)
        dist = np.linalg.norm(gt_xy[:, None, :] - hyp_xy[None, :, :], axis=2)
        allowed = dist <= MATCH_M
        if not allowed.any():
            continue
        solver = np.where(allowed, dist, 1e6)
        rows, cols = linear_sum_assignment(solver)
        for row, col in zip(rows, cols):
            if allowed[row, col]:
                matches[str(gt[row].track_id)] = int(hyps[col].track_id)
    return matches


def _build_matching(processed_frames: list[Any], tracks: list[Any]) -> MatchContext:
    by_ts: dict[int, list[Any]] = {}
    first_ns: dict[int, int] = {}
    for track in tracks:
        stamp = int(track.timestamp_ns)
        by_ts.setdefault(stamp, []).append(track)
        track_id = int(track.track_id)
        previous = first_ns.get(track_id)
        if previous is None or stamp < previous:
            first_ns[track_id] = stamp
    matches_by_ts: dict[int, dict[str, int]] = {}
    live_by_ts: dict[int, list[Any]] = {}
    processed_stamps = []
    for frame in processed_frames:
        stamp = int(frame.timestamp_ns)
        processed_stamps.append(stamp)
        live = by_ts.get(stamp, [])
        live_by_ts[stamp] = live
        matches_by_ts[stamp] = _match_frame(_vehicle_boxes(frame), live)
    return MatchContext(processed_stamps, matches_by_ts, live_by_ts, first_ns)


def _load_forecasts(path: Path) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
    if not path.is_file():
        return {}
    grouped: dict[tuple[int, int], list[Any]] = {}
    for forecast in read_forecasts(path):
        key = (int(forecast.anchor_ns), int(forecast.track_id))
        grouped.setdefault(key, []).append(forecast)
    result: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for key, items in grouped.items():
        items.sort(key=lambda item: int(item.mode))
        modes = np.stack([np.asarray(item.xy_enu, dtype=np.float64) for item in items])
        offsets = np.asarray(items[0].t_offset_s, dtype=np.float64)
        result[key] = (modes, offsets)
    return result


def _forecast_error(
    forecasts: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    anchor_ns: int,
    track_id: int | None,
    times: np.ndarray,
    xy: np.ndarray,
) -> float:
    if track_id is None:
        return math.inf
    entry = forecasts.get((int(anchor_ns), int(track_id)))
    if entry is None:
        return math.inf
    modes, offsets = entry
    error = forecast_error(modes, offsets, times, xy, int(anchor_ns), HORIZON_S, tol_ns=TOL_NS)
    if error is None:
        raise RuntimeError(
            f"forecast_error returned None with a live forecast at {anchor_ns} track {track_id}"
        )
    return float(error[0])


def _constant_speed_error(
    anchor_ns: int,
    proc_times: np.ndarray,
    proc_xy: np.ndarray,
    offsets: np.ndarray,
    gt_times: np.ndarray,
    gt_xy: np.ndarray,
) -> float:
    """clip_forecast.constant_velocity_ade extrapolation from processed-rate labels, scored on labels."""
    past = proc_times <= anchor_ns
    past_times = proc_times[past]
    past_xy = proc_xy[past]
    if len(past_times) >= 2 and past_times[-1] > past_times[-2]:
        velocity = (past_xy[-1] - past_xy[-2]) / ((past_times[-1] - past_times[-2]) * 1e-9)
    else:
        velocity = np.zeros(2, dtype=np.float64)
    start = np.array(
        [
            np.interp(anchor_ns, proc_times, proc_xy[:, 0]),
            np.interp(anchor_ns, proc_times, proc_xy[:, 1]),
        ],
        dtype=np.float64,
    )
    modes = (start[None, None, :] + offsets[None, :, None] * velocity).reshape(1, len(offsets), 2)
    error = forecast_error(modes, offsets, gt_times, gt_xy, anchor_ns, HORIZON_S, tol_ns=TOL_NS)
    if error is None:
        raise RuntimeError(f"constant speed forecast_error returned None at {anchor_ns}")
    return float(error[0])


def _processed_frames(dataset: Any, drive_id: str) -> tuple[list[Any], list[Any]]:
    frames = sorted(dataset.frames(str(drive_id)), key=lambda frame: frame.timestamp_ns)
    return frames, frames[::3]


def _run2_outcome(
    moment: pd.Series,
    context: MatchContext,
    forecasts: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    times: np.ndarray,
    xy: np.ndarray,
) -> tuple[str, float, int | None, Any]:
    label_id = str(moment["track_id"])
    anchor_ns, group = int(moment["anchor_ns"]), str(moment["group"])
    vehicle_xy = np.asarray([moment["x_enu"], moment["y_enu"]], dtype=np.float64)
    current = context.matches_by_ts.get(anchor_ns, {}).get(label_id)
    earlier = {
        int(match)
        for stamp in context.processed_stamps
        if stamp < anchor_ns
        for match in [context.matches_by_ts.get(stamp, {}).get(label_id)]
        if match is not None
    }
    if current is None and not earlier:
        return "never tracked", math.inf, None, None
    live = context.live_by_ts.get(anchor_ns, [])
    live_ids = {int(track.track_id) for track in live}
    near = []
    for track in live:
        if vehicle_group(track.cls) != group:
            continue
        distance = math.hypot(
            float(track.center_enu[0]) - vehicle_xy[0],
            float(track.center_enu[1]) - vehicle_xy[1],
        )
        if distance <= MATCH_M:
            near.append((distance, track))
    near.sort(key=lambda item: item[0])
    selected = int(current) if current is not None else None
    track_row = next(
        (track for track in live if selected is not None and int(track.track_id) == selected), None
    )
    if selected is None:
        alive_earlier = [track_id for track_id in earlier if track_id in live_ids]
        if near:
            track_row = near[0][1]
            selected = int(track_row.track_id)
        elif alive_earlier:
            return "track in the wrong place", math.inf, None, None
        else:
            return "track dropped", math.inf, None, None
    if track_row is None:
        return "track dropped", math.inf, selected, None
    first_ns = context.first_ns.get(selected)
    if first_ns is None or anchor_ns - first_ns < round(MIN_TRACK_S * 1e9):
        return "track too short", math.inf, selected, track_row
    error = _forecast_error(forecasts, anchor_ns, selected, times, xy)
    return ("usable" if error <= ERROR_M else "bad forecast"), error, selected, track_row


def _resolve_true_track_dir(
    runs_dir: Path, true_predict_run: str, drive_id: str, true_track_run: str | None
) -> Path:
    if true_track_run:
        return runs_dir / "track" / true_track_run / "kradar" / str(drive_id)
    meta_path = runs_dir / "predict" / true_predict_run / "kradar" / str(drive_id) / "meta.json"
    upstream = None
    if meta_path.is_file():
        try:
            upstream = (json.loads(meta_path.read_text()).get("upstream") or {}).get("track")
        except (OSError, ValueError):
            upstream = None
    if upstream:
        path = Path(upstream)
        if not path.is_absolute():
            path = next(
                (c for c in (REPO_ROOT / path, runs_dir.parent / path, runs_dir / path) if c.is_dir()),
                REPO_ROOT / path,
            )
        if path.is_dir():
            return path / "kradar" / str(drive_id)
    return runs_dir / "track" / "oracle_gt" / "kradar" / str(drive_id)


def _detector_missed(
    detections_by_ts: dict[int, list[Any]],
    anchor_ns: int,
    group: str,
    vehicle_xy: np.ndarray,
    cutoff: float,
) -> bool:
    for det in detections_by_ts.get(anchor_ns, ()):
        if float(det.score) < cutoff or vehicle_group(det.cls) != group:
            continue
        if (
            math.hypot(
                float(det.center_enu[0]) - vehicle_xy[0],
                float(det.center_enu[1]) - vehicle_xy[1],
            )
            <= MATCH_M
        ):
            return False
    return True


def _run3_error(track_row: Any, times: np.ndarray, xy: np.ndarray, anchor_ns: int) -> float:
    position = np.asarray(track_row.center_enu[:2], dtype=np.float64)
    velocity = np.asarray(track_row.vel_enu[:2], dtype=np.float64)
    modes = (position[None, None, :] + FORECAST_OFFSETS[None, :, None] * velocity[None, None, :])
    error = forecast_error(
        modes, FORECAST_OFFSETS, times, xy, anchor_ns, HORIZON_S, tol_ns=TOL_NS
    )
    if error is None:
        raise RuntimeError(f"run 3 forecast_error returned None at {anchor_ns}")
    return float(error[0])


def _read_optional(path: Path, reader: Any) -> list[Any]:
    return reader(path) if path.is_file() else []


def evaluate_moments(
    dataset: Any,
    state_table: pd.DataFrame,
    drives: list[str],
    runs_dir: Path,
    detect_run: str | None,
    track_run: str | None,
    predict_run: str | None,
    true_predict_run: str | None,
    true_track_run: str | None,
    cutoff: float,
    moments: pd.DataFrame | None = None,
    true_runs_dir: Path | None = None,
) -> pd.DataFrame:
    """Score all eligible moments with run 1, run 2, run 3 and detector status."""
    true_runs = true_runs_dir or runs_dir
    if moments is None:
        moments = build_moments(dataset, state_table, drives)
    if moments.empty:
        return moments.copy()
    rows_out: list[dict[str, Any]] = []
    for drive_id in sorted({str(value) for value in moments["d"].unique()}):
        drive_num = drive_number(drive_id)
        drive_moments = moments[moments["d"] == drive_num]
        frames_all, processed = _processed_frames(dataset, drive_id)
        histories = track_histories(frames_all)
        detections_by_ts: dict[int, list[Any]] = {}
        if detect_run:
            path = runs_dir / "detect" / detect_run / "kradar" / drive_id / DETECTIONS_FILE
            for det in _read_optional(path, read_detections):
                detections_by_ts.setdefault(int(det.timestamp_ns), []).append(det)
        track_path = runs_dir / "track" / track_run / "kradar" / drive_id / TRACKS_FILE if track_run else None
        track_rows = _read_optional(track_path, read_tracks) if track_path else []
        context = _build_matching(processed, track_rows)
        true_rows: list[Any] = []
        if true_predict_run:
            true_dir = _resolve_true_track_dir(true_runs, true_predict_run, drive_id, true_track_run)
            true_rows = _read_optional(true_dir / TRACKS_FILE, read_tracks)
        true_context = _build_matching(processed, true_rows)
        forecasts = (
            _load_forecasts(runs_dir / "predict" / predict_run / "kradar" / drive_id / FORECASTS_FILE)
            if predict_run
            else {}
        )
        true_forecasts = (
            _load_forecasts(true_runs / "predict" / true_predict_run / "kradar" / drive_id / FORECASTS_FILE)
            if true_predict_run
            else {}
        )
        for _, moment in drive_moments.iterrows():
            anchor_ns = int(moment["anchor_ns"])
            times, xy = histories[moment["track_id"]]
            outcome, run2_error, selected_track, track_row = _run2_outcome(
                moment, context, forecasts, times, xy
            )
            true_track_id = true_context.matches_by_ts.get(anchor_ns, {}).get(str(moment["track_id"]))
            run1_error = _forecast_error(true_forecasts, anchor_ns, true_track_id, times, xy)
            run3_error = _run3_error(track_row, times, xy, anchor_ns) if track_row is not None else math.inf
            vehicle_xy = np.asarray([moment["x_enu"], moment["y_enu"]], dtype=np.float64)
            missed = _detector_missed(detections_by_ts, anchor_ns, str(moment["group"]), vehicle_xy, cutoff)
            row = moment.to_dict()
            row.update(
                {
                    "run2_outcome": outcome,
                    "run2_error": run2_error,
                    "run2_usable": outcome == "usable",
                    "run2_track_id": selected_track,
                    "run1_error": run1_error,
                    "run1_usable": run1_error <= ERROR_M,
                    "run3_error": run3_error,
                    "run3_usable": run3_error <= ERROR_M,
                    "detector_missed": bool(missed),
                    "true_track_id": true_track_id,
                }
            )
            rows_out.append(row)
    return pd.DataFrame(rows_out)


def _nvehicles(table: pd.DataFrame) -> int:
    if table.empty:
        return 0
    return int(table.groupby(["d", "tid"]).ngroups)


def _mean(values: pd.Series) -> float:
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if len(finite) else float("nan")


def _median(values: pd.Series) -> float:
    finite = values[np.isfinite(values)]
    return float(finite.median()) if len(finite) else float("nan")


def _bootstrap_vehicle_diff(
    per_vehicle: pd.DataFrame,
    draws: int = 2000,
    seed: int = 0,
    groups: dict[int, int] | None = None,
) -> dict[str, float]:
    frame = per_vehicle.copy()
    if groups:
        frame["d"] = frame["d"].replace(dict(groups))
    by_drive = frame.groupby("d")["diff"].agg(["sum", "count"]).reset_index().sort_values("d")
    if by_drive.empty:
        return {"low": math.nan, "high": math.nan}
    drive_ids = by_drive["d"].to_numpy()
    sums = by_drive["sum"].to_numpy(dtype=np.float64)
    counts = by_drive["count"].to_numpy(dtype=np.float64)
    point = float((sums.sum() / counts.sum()) if counts.sum() else math.nan)
    rng = np.random.default_rng(seed)
    values = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        pick = rng.choice(len(drive_ids), len(drive_ids))
        mult = np.bincount(pick, minlength=len(drive_ids)).astype(np.float64)
        denominator = float(mult @ counts)
        values[draw] = float(mult @ sums) / denominator if denominator else math.nan
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return {"value": point, "low": float(low), "high": float(high)}


def _print_forecast_tables(evaluated: pd.DataFrame) -> None:
    rows = []
    for group in ("lost", "seen", "clear", "other"):
        part = evaluated[evaluated["moment_group"] == group]
        if part.empty:
            continue
        rows.append(
            {
                "group": group,
                "vehicles": _nvehicles(part),
                "moments": len(part),
                "run1_ok%": part["run1_usable"].mean() * 100,
                "run2_ok%": part["run2_usable"].mean() * 100,
                "run3_ok%": part["run3_usable"].mean() * 100,
                "run2_no_ok%": (~part["run2_usable"]).mean() * 100,
            }
        )
    print("\nForecast outcome by moment group")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    rows = []
    for drive in sorted(evaluated["d"].unique()):
        part = evaluated[evaluated["d"] == drive]
        rows.append(
            {
                "drive": int(drive),
                "weather": weather(drive),
                "warn": "yes" if drive in WARN_DRIVES else "",
                "vehicles": _nvehicles(part),
                "moments": len(part),
                "run1_ok%": part["run1_usable"].mean() * 100,
                "run2_ok%": part["run2_usable"].mean() * 100,
                "run3_ok%": part["run3_usable"].mean() * 100,
                "run1_med": _median(part["run1_error"]),
                "run2_med": _median(part["run2_error"]),
                "run3_med": _median(part["run3_error"]),
            }
        )
    print("\nForecast outcome by drive")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2f}"))


def _print_limits(evaluated: pd.DataFrame) -> dict[str, Any]:
    results: dict[str, Any] = {}
    lost = evaluated[evaluated["moment_group"] == "lost"].copy()
    lost["no2"] = ~lost["run2_usable"]
    lost["no1"] = ~lost["run1_usable"]
    n_lost_vehicles = _nvehicles(lost)
    if not lost.empty:
        per_vehicle = (
            lost.groupby(["d", "tid"])[["no2", "no1"]]
            .mean()
            .reset_index()
            .rename(columns={"no2": "run2", "no1": "run1"})
        )
        per_vehicle["diff"] = (per_vehicle["run2"] - per_vehicle["run1"]) * 100.0
        base = _bootstrap_vehicle_diff(per_vehicle)
        results["a"] = {
            "points": base["value"],
            "range": [base["low"], base["high"]],
            "vehicles": len(per_vehicle),
            "no57_58": _bootstrap_vehicle_diff(per_vehicle[~per_vehicle["d"].isin([57, 58])]),
            "merged": _bootstrap_vehicle_diff(per_vehicle, groups={57: 56, 58: 56, 29: 28}),
            "pass": bool(base["value"] >= 30.0 and base["low"] > 0.0),
        }
    compare = evaluated[evaluated["moment_group"].isin(["lost", "clear"])].copy()
    compare["bad"] = ~compare["run2_usable"]
    if not compare.empty and compare["moment_group"].nunique() == 2:
        gap = cell_gap(compare, "bad")
        boot = drive_bootstrap(compare, "bad")
        no57_table = compare[~compare["d"].isin([57, 58])]
        gap_no57 = cell_gap(no57_table, "bad")
        boot_no57 = drive_bootstrap(no57_table, "bad")
        merged = drive_bootstrap(compare, "bad", groups={57: 56, 58: 56, 29: 28})
        results["b"] = {
            "snow": gap["snow"],
            "clear": gap["clear"],
            "points": gap["gap"],
            "range": [boot["low"], boot["high"]],
            "no57_58": {
                "points": gap_no57["gap"],
                "range": [boot_no57["low"], boot_no57["high"]],
            },
            "merged": merged,
            "pass": bool(gap["gap"] >= 20.0 and boot["low"] > 0.0),
        }
    failing: set[tuple[int, int]] = set()
    for (drive, tid), part in lost.groupby(["d", "tid"]):
        ordered = part.sort_values("anchor_ns")
        stamps = ordered["anchor_ns"].to_numpy(dtype=np.int64)
        usable = ordered["run2_usable"].to_numpy()
        for index in range(len(usable) - 1):
            gap_ns = int(stamps[index + 1] - stamps[index])
            if gap_ns <= 1_600_000_000 and not usable[index] and not usable[index + 1]:
                failing.add((int(drive), int(tid)))
                break
    failing_drives = {drive for drive, _ in failing}
    results["c"] = {
        "vehicles": len(failing),
        "of_lost_vehicles": n_lost_vehicles,
        "drives": len(failing_drives),
        "drive_ids": sorted(failing_drives),
        "vehicle_ids": sorted(failing),
        "pass": bool(len(failing) >= 6 and len(failing_drives) >= 3),
    }
    print("\nForecast limits")
    if "a" in results:
        item = results["a"]
        print(
            f"(a) lost run2-run1 per vehicle: {item['points']:.1f} points "
            f"[{item['range'][0]:.1f}, {item['range'][1]:.1f}], "
            f"vehicles={item['vehicles']} pass={item['pass']} "
            f"no57/58={item['no57_58']['value']:.1f} "
            f"[{item['no57_58']['low']:.1f}, {item['no57_58']['high']:.1f}] "
            f"merged=[{item['merged']['low']:.1f}, {item['merged']['high']:.1f}]"
        )
    if "b" in results:
        item = results["b"]
        print(
            f"(b) run2 lost vs clear: lost={item['snow']:.1f}% clear={item['clear']:.1f}% "
            f"gap={item['points']:.1f} points "
            f"[{item['range'][0]:.1f}, {item['range'][1]:.1f}] pass={item['pass']} "
            f"no57/58={item['no57_58']['points']:.1f} "
            f"[{item['no57_58']['range'][0]:.1f}, {item['no57_58']['range'][1]:.1f}] "
            f"merged=[{item['merged']['low']:.1f}, {item['merged']['high']:.1f}]"
        )
    item = results["c"]
    print(
        f"(c) no usable at 2 lost moments in a row: {item['vehicles']} of "
        f"{item['of_lost_vehicles']} lost vehicles, drives={item['drives']} "
        f"{item['drive_ids']} pass={item['pass']}"
    )
    return results


def _break_class(row: pd.Series) -> str:
    state = row["state"]
    if state not in ("lost_none", "seen"):
        return "not counted"
    if row["run2_usable"]:
        return "survived"
    if row["detector_missed"]:
        return "lidar" if state == "lost_none" else "detector"
    if row["run2_outcome"] in TRACKER_FAILURES:
        return "tracker"
    if row["run1_usable"]:
        return "track error"
    return "DONUT"


def _empty_beams(root: str, runs_dir: Path) -> pd.DataFrame:
    candidates = [
        Path(root) / "kradar" / "tables" / EMPTY_BEAMS_FILE,
        runs_dir / "kradar" / "start_tables" / EMPTY_BEAMS_FILE,
        REPO_ROOT / "runs" / "kradar" / "start_tables" / EMPTY_BEAMS_FILE,
    ]
    for path in candidates:
        if path.is_file():
            table = pd.read_csv(path)
            table["drive"] = table["drive"].astype(int)
            table["label_index"] = table["label_index"].astype(int)
            return table
    return pd.DataFrame(columns=["drive", "label_index", "no_return_ahead"])


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (set, tuple)):
        return list(value)
    return str(value)


def _share(numerator: int, denominator: int) -> float:
    return 100.0 * numerator / denominator if denominator else math.nan


def _print_break_overview(table: pd.DataFrame) -> None:
    rows = [
        {
            "break": category,
            "vehicles": _nvehicles(table[table["first_break"] == category]),
            "moments": int((table["first_break"] == category).sum()),
            "share%": _share(int((table["first_break"] == category).sum()), len(table)),
        }
        for category in BREAK_ORDER
        if (table["first_break"] == category).any()
    ]
    print("\nFirst break overall")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    survived = table[table["first_break"] == "survived"]
    if not survived.empty:
        print(
            "survived with lidar lost: "
            f"{int((survived['state'] == 'lost_none').sum())}; "
            "survived with detector missed: "
            f"{int(survived['detector_missed'].sum())}"
        )
    donut = table[table["first_break"] == "DONUT"]
    if not donut.empty:
        print(
            "DONUT rows with constant speed also bad: "
            f"{int((~donut['run3_usable']).sum())}/{len(donut)}"
        )


def _case_rows(
    table: pd.DataFrame,
    column: str,
    split: str,
    order: list[Any] | None = None,
) -> list[dict[str, Any]]:
    values = sorted(table[column].unique(), key=lambda value: str(value))
    if order is not None:
        present = set(table[column])
        values = [value for value in order if value in present]
    rows = []
    for value in values:
        part = table[table[column] == value]
        vehicles = _nvehicles(part)
        row: dict[str, Any] = {
            "split": split,
            "value": str(value),
            "vehicles": vehicles,
            "moments": len(part),
            "too_few": vehicles < 5,
        }
        for category in BREAK_ORDER:
            count = int((part["first_break"] == category).sum())
            row[SHARE_COLUMNS[category]] = _share(count, len(part))
        rows.append(row)
    return rows


def _print_case_rows(rows: list[dict[str, Any]], title: str) -> None:
    display = []
    for row in rows:
        item = {key: value for key, value in row.items() if key != "split" and key != "too_few"}
        for category in BREAK_ORDER:
            key = SHARE_COLUMNS[category]
            value = row[key]
            if row["too_few"]:
                item[key] = "too few"
            elif value is None or not math.isfinite(value):
                item[key] = "-"
            else:
                item[key] = f"{value:.1f}"
        display.append(item)
    print(f"\nFirst break by {title}")
    print(pd.DataFrame(display).to_string(index=False))


def _second_table_records(
    vehicle_frames: pd.DataFrame,
    detections_by_drive: dict[int, dict[int, list[Any]]],
    cutoff: float,
) -> pd.DataFrame:
    excluded = vehicle_frames[~vehicle_frames["covered"] | ~vehicle_frames["moving"]].copy()
    categories = []
    reasons = []
    for _, row in excluded.iterrows():
        anchor_ns = int(row["anchor_ns"])
        detections = detections_by_drive.get(int(row["d"]), {}).get(anchor_ns, ())
        missed = _detector_missed(
            {anchor_ns: detections},
            anchor_ns,
            str(row["group"]),
            np.asarray([row["x_enu"], row["y_enu"]], dtype=np.float64),
            cutoff,
        )
        state = row["state"]
        if state not in ("lost_none", "seen"):
            categories.append("not counted")
        elif missed:
            categories.append("lidar" if state == "lost_none" else "detector")
        else:
            categories.append("found")
        if not bool(row["covered"]):
            reasons.append("cannot be scored")
        elif not bool(row["moving"]):
            reasons.append("parked")
        else:
            reasons.append("other")
    excluded["category"] = categories
    excluded["reason"] = reasons
    return excluded


def _print_second_table(excluded: pd.DataFrame) -> None:
    if excluded.empty:
        print("\nParked or unscorable vehicle-frames: none")
        return
    categories = ("not counted", "lidar", "detector", "found")
    rows = []
    for reason in ("parked", "cannot be scored", "other"):
        part = excluded[excluded["reason"] == reason]
        if part.empty:
            continue
        rows.append(
            {
                "reason": reason,
                "vehicles": _nvehicles(part),
                "frames": len(part),
                **{name: int((part["category"] == name).sum()) for name in categories},
            }
        )
    rows.append(
        {
            "reason": "TOTAL",
            "vehicles": _nvehicles(excluded),
            "frames": len(excluded),
            **{name: int((excluded["category"] == name).sum()) for name in categories},
        }
    )
    print("\nParked or unscorable vehicle-frames once per second")
    print(pd.DataFrame(rows).to_string(index=False))
    print(
        "shares: "
        + ", ".join(
            f"{name}={_share(int((excluded['category'] == name).sum()), len(excluded)):.1f}%"
            for name in categories
        )
    )


def _segment_buckets(row: pd.Series, segments_by_drive: dict[int, list[int]]) -> int:
    anchor_ns = int(row["anchor_ns"])
    starts = segments_by_drive.get(int(row["d"]), [anchor_ns])
    seg_start = max((start for start in starts if start <= anchor_ns), default=starts[0])
    return int(seg_start + ((anchor_ns - seg_start) // 3_000_000_000) * 3_000_000_000)


def _worst_segment_tables(
    breaks: pd.DataFrame,
    dataset: Any,
    empty_table: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    scored = breaks[breaks["first_break"] != "not counted"].copy()
    if scored.empty:
        return {"snow": pd.DataFrame(), "clear": pd.DataFrame()}
    segments_by_drive: dict[int, list[int]] = {}
    processed_by_drive: dict[int, list[Any]] = {}
    drive_start_ns: dict[int, int] = {}
    for drive in sorted(scored["d"].unique()):
        frames_all, processed = _processed_frames(dataset, str(int(drive)))
        processed_by_drive[int(drive)] = processed
        ordered = sorted(frames_all, key=lambda frame: frame.timestamp_ns)
        drive_start_ns[int(drive)] = int(ordered[0].timestamp_ns)
        starts = [int(ordered[0].timestamp_ns)]
        for previous, current in pairwise(ordered):
            if int(current.timestamp_ns) - int(previous.timestamp_ns) > 1_000_000_000:
                starts.append(int(current.timestamp_ns))
        segments_by_drive[int(drive)] = starts
    scored["bucket"] = scored.apply(lambda row: _segment_buckets(row, segments_by_drive), axis=1)
    empty_lookup = {
        (int(row.drive), int(row.label_index)): float(row.no_return_ahead)
        for row in empty_table.itertuples()
    }
    records = []
    for (drive, bucket), part in scored.groupby(["d", "bucket"]):
        drive = int(drive)
        bucket = int(bucket)
        failures = int(part["first_break"].isin(FAILURE_BREAKS).sum())
        frames = [
            frame
            for frame in processed_by_drive.get(drive, [])
            if bucket <= int(frame.timestamp_ns) < bucket + 3_000_000_000
        ]
        frame_indices = [int(frame.frame_idx) for frame in frames]
        empty_values = [
            empty_lookup[(drive, int(frame.frame_idx))]
            for frame in frames
            if (drive, int(frame.frame_idx)) in empty_lookup
        ]
        counts = Counter(part["first_break"])
        failure_counts = {name: counts.get(name, 0) for name in FAILURE_BREAKS}
        if any(failure_counts.values()):
            first_break = max(FAILURE_BREAKS, key=lambda name: failure_counts[name])
        elif counts.get("survived", 0):
            first_break = "survived"
        else:
            first_break = "not counted"
        records.append(
            {
                "d": drive,
                "weather": "snow" if drive not in CLEAR_DRIVES else "clear",
                "time_s": (bucket - drive_start_ns.get(drive, bucket)) / 1e9,
                "first_frame_idx": min(frame_indices)
                if frame_indices
                else int(part["frame_idx"].min()),
                "last_frame_idx": max(frame_indices)
                if frame_indices
                else int(part["frame_idx"].max()),
                "frames": len(frames),
                "vehicles": _nvehicles(part),
                "moments": len(part),
                "track_ids": ",".join(str(value) for value in sorted(part["tid"].unique())),
                "distance": float(part["distance"].median()),
                "points": float(part["points_n"].median())
                if part["points_n"].notna().any()
                else math.nan,
                "empty_share": float(np.mean(empty_values) * 100.0) if empty_values else math.nan,
                "broke_share": _share(failures, len(part)),
                "first_break": first_break,
            }
        )
    records_frame = pd.DataFrame(records)
    picked_tables = {}
    for label in ("snow", "clear"):
        pool = records_frame[records_frame["weather"] == label].sort_values(
            ["broke_share", "vehicles"], ascending=[False, False]
        )
        picked = []
        per_drive: Counter = Counter()
        for _, row in pool.iterrows():
            if per_drive[int(row["d"])] >= 2:
                continue
            picked.append(row)
            per_drive[int(row["d"])] += 1
            if len(picked) >= 20:
                break
        picked_tables[label] = (
            pd.DataFrame(picked).drop(columns=["weather"]) if picked else pd.DataFrame()
        )
        print(f"\nWorst 3 s segments in {label}")
        if picked_tables[label].empty:
            print("none")
        else:
            print(picked_tables[label].to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    return picked_tables


def _lost_stretches(rows_state: pd.DataFrame) -> list[tuple[int, int]]:
    """Lost stretches (first_k, last_k) joined across gaps of up to 0.3 s."""
    lost = sorted(int(k) for k, st in zip(rows_state["k"], rows_state["st"]) if st == "lost_none")
    stretches: list[tuple[int, int]] = []
    if not lost:
        return stretches
    start_k = previous = lost[0]
    for k in lost[1:]:
        # At 10 Hz, up to three non-lost frames is a gap of 0.3 s.
        if k - previous - 1 <= 3:
            previous = k
            continue
        stretches.append((start_k, previous))
        start_k = previous = k
    stretches.append((start_k, previous))
    return stretches


def _track_diagnostics(
    dataset: Any,
    state_table: pd.DataFrame,
    runs_dir: Path,
    track_run: str,
    empty_table: pd.DataFrame,
    drives: list[str] | None = None,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    allowed = {int(drive) for drive in drives} if drives else None
    empty_lookup = {
        (int(row.drive), int(row.label_index)): float(row.no_return_ahead)
        for row in empty_table.itertuples()
    }
    cache: dict[int, dict[str, Any]] = {}
    for drive_value, tid in LOST_DIAGNOSTIC_TRACKS:
        if allowed is not None and drive_value not in allowed:
            continue
        rows_state = state_table[(state_table["d"] == drive_value) & (state_table["tid"] == tid)].sort_values("k")
        if rows_state.empty:
            continue
        if drive_value not in cache:
            frames_all, processed = _processed_frames(dataset, str(drive_value))
            frame_by_idx = {int(frame.frame_idx): frame for frame in frames_all}
            frame_ts_by_k = {k: int(frame.timestamp_ns) for k, frame in frame_by_idx.items()}
            path = runs_dir / "track" / track_run / "kradar" / str(drive_value) / TRACKS_FILE
            tracks = read_tracks(path) if path.is_file() else []
            rows_by_track: dict[int, dict[int, Any]] = {}
            for row in tracks:
                rows_by_track.setdefault(int(row.track_id), {})[int(row.timestamp_ns)] = row
            cache[drive_value] = {
                "processed": processed,
                "frame_by_idx": frame_by_idx,
                "frame_ts_by_k": frame_ts_by_k,
                "context": _build_matching(processed, tracks),
                "rows_by_track": rows_by_track,
                "drive_start_ns": min(frame_ts_by_k.values()),
            }
        data = cache[drive_value]
        processed = data["processed"]
        frame_by_idx = data["frame_by_idx"]
        frame_ts_by_k = data["frame_ts_by_k"]
        context = data["context"]
        rows_by_track = data["rows_by_track"]
        drive_start_ns = data["drive_start_ns"]
        stretches = [
            (first, last)
            for first, last in _lost_stretches(rows_state)
            if last - first + 1 >= 10
            and bool(((rows_state["k"] < first) & (rows_state["st"] == "seen")).any())
        ]
        for stretch_idx, (start_k, end_k) in enumerate(stretches, 1):
            start_ts = frame_ts_by_k.get(start_k)
            end_ts = frame_ts_by_k.get(end_k)
            if start_ts is None or end_ts is None:
                continue
            stretch_end_ns = end_ts + 100_000_000
            length_s = (end_ts - start_ts) / 1e9 + 0.1
            empty_values = [
                empty_lookup.get((drive_value, k))
                for k in range(start_k, end_k + 1)
                if (drive_value, k) in empty_lookup
            ]
            empty_mean = float(np.mean(empty_values) * 100.0) if empty_values else math.nan
            label_id = None
            for k in range(start_k, end_k + 1):
                frame = frame_by_idx.get(k)
                if frame is None:
                    continue
                label_id = next(
                    (
                        str(box.track_id)
                        for box in _vehicle_boxes(frame)
                        if int(str(box.track_id).split("_")[0]) == tid
                    ),
                    None,
                )
                if label_id is not None:
                    break
            matched_ts = None
            followed: int | None = None
            if label_id is not None:
                for stamp in sorted(context.processed_stamps):
                    if stamp < start_ts - 1_000_000_000:
                        continue
                    if stamp >= start_ts:
                        break
                    matched = context.matches_by_ts.get(stamp, {}).get(label_id)
                    if matched is not None:
                        matched_ts = stamp
                        followed = int(matched)
            base = {
                "d": drive_value,
                "tid": tid,
                "stretch": stretch_idx,
                "start_frame_idx": start_k,
                "start_s": (start_ts - drive_start_ns) / 1e9,
                "length_s": length_s,
                "empty_ahead_mean_pct": empty_mean,
            }
            if followed is None or matched_ts is None:
                results.append(
                    {
                        **base,
                        "track_id": "no track before the gap",
                        "score_before": math.nan,
                        "lives_after_last_det_s": math.nan,
                        "drift_mps": math.nan,
                        "same_id_after": "n/a",
                        "distances_each_s": "",
                        "series": [],
                    }
                )
                continue
            rows = rows_by_track.get(followed, {})
            score_row = rows.get(matched_ts)
            score_before = float(score_row.score) if score_row is not None else math.nan
            last_track_ts = max(rows) if rows else matched_ts
            detection_stamps = [
                stamp for stamp, row in rows.items() if row.det_id is not None and stamp <= start_ts
            ]
            last_det_ts = max(detection_stamps) if detection_stamps else matched_ts
            lives_s = max(0.0, (last_track_ts - last_det_ts) / 1e9)
            processed_by_ts = {int(frame.timestamp_ns): frame for frame in processed}
            row_stamps = sorted(stamp for stamp in rows if last_det_ts <= stamp <= last_track_ts)
            drift_points = []
            for stamp in row_stamps:
                frame = processed_by_ts.get(stamp)
                if frame is None:
                    continue
                box = next(
                    (
                        box
                        for box in _vehicle_boxes(frame)
                        if int(str(box.track_id).split("_")[0]) == tid
                    ),
                    None,
                )
                if box is None:
                    continue
                track_row = rows[stamp]
                drift_points.append(
                    (
                        (stamp - last_det_ts) / 1e9,
                        float(
                            np.hypot(
                                track_row.center_enu[0] - box.center_enu[0],
                                track_row.center_enu[1] - box.center_enu[1],
                            )
                        ),
                    )
                )
            drift = (
                float(np.polyfit([point[0] for point in drift_points], [point[1] for point in drift_points], 1)[0])
                if len(drift_points) >= 2 and np.ptp([point[0] for point in drift_points]) > 0
                else math.nan
            )
            samples = []
            last_sample_ts = None
            for stamp in row_stamps:
                if stamp < start_ts:
                    continue
                if last_sample_ts is not None and stamp - last_sample_ts < 900_000_000:
                    continue
                frame = processed_by_ts.get(stamp)
                if frame is None:
                    continue
                box = next(
                    (
                        box
                        for box in _vehicle_boxes(frame)
                        if int(str(box.track_id).split("_")[0]) == tid
                    ),
                    None,
                )
                if box is None:
                    continue
                track_row = rows[stamp]
                empty = empty_lookup.get((drive_value, int(frame.frame_idx)), math.nan)
                samples.append(
                    {
                        "elapsed_s": round((stamp - start_ts) / 1e9, 2),
                        "distance_m": float(
                            np.hypot(
                                track_row.center_enu[0] - box.center_enu[0],
                                track_row.center_enu[1] - box.center_enu[1],
                            )
                        ),
                        "empty_ahead_pct": empty * 100.0 if math.isfinite(empty) else math.nan,
                        "score": float(track_row.score),
                        "since_det_s": (stamp - last_det_ts) / 1e9,
                    }
                )
                last_sample_ts = stamp
            after_id = None
            if label_id is not None:
                for stamp in sorted(context.processed_stamps):
                    if stamp < stretch_end_ns:
                        continue
                    matched = context.matches_by_ts.get(stamp, {}).get(label_id)
                    if matched is not None:
                        after_id = int(matched)
                        break
            same_id_after = bool(after_id == followed) if after_id is not None else False
            distance_text = " ".join(
                f"{sample['elapsed_s']:.1f}s:{sample['distance_m']:.2f}m"
                for sample in samples
            )
            results.append(
                {
                    **base,
                    "track_id": int(followed),
                    "score_before": score_before,
                    "lives_after_last_det_s": lives_s,
                    "drift_mps": drift,
                    "same_id_after": same_id_after,
                    "distances_each_s": distance_text,
                    "series": samples,
                }
            )
    return results


def _diagnostics_table(diagnostics: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for item in diagnostics:
        summary = {
            key: item.get(key)
            for key in (
                "d",
                "tid",
                "stretch",
                "start_frame_idx",
                "start_s",
                "length_s",
                "score_before",
                "track_id",
                "lives_after_last_det_s",
                "drift_mps",
                "same_id_after",
                "empty_ahead_mean_pct",
                "distances_each_s",
            )
        }
        if not item["series"]:
            rows.append(summary)
            continue
        for point in item["series"]:
            row = dict(summary)
            row.update(point)
            rows.append(row)
    return pd.DataFrame(rows)


def _print_diagnostics(diagnostics: list[dict[str, Any]]) -> None:
    print("\nLost-track gap diagnostics by stretch")
    if not diagnostics:
        print("none for selected drives")
        return
    summary = pd.DataFrame(
        [
            {
                key: item.get(key)
                for key in (
                    "d",
                    "tid",
                    "stretch",
                    "start_frame_idx",
                    "start_s",
                    "length_s",
                    "score_before",
                    "track_id",
                    "lives_after_last_det_s",
                    "drift_mps",
                    "same_id_after",
                    "empty_ahead_mean_pct",
                    "distances_each_s",
                )
            }
            for item in diagnostics
        ]
    )
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    series_rows = [
        {
            "d": item["d"],
            "tid": item["tid"],
            "stretch": item["stretch"],
            "start_frame_idx": item["start_frame_idx"],
            "start_s": item["start_s"],
            **point,
        }
        for item in diagnostics
        for point in item["series"]
    ]
    if series_rows:
        print("\nGap diagnostic series per ~1 s")
        print(pd.DataFrame(series_rows).to_string(index=False, float_format=lambda v: f"{v:.2f}"))


def _truth_d1(dataset: Any, runs_dir: Path, run_name: str) -> tuple[dict, dict]:
    all_matches = []
    per_drive = {}
    for drive_id in [str(value) for value in CLEAR_DRIVES]:
        _, processed = _processed_frames(dataset, drive_id)
        wrapped_frames = []
        for frame in processed:
            boxes = []
            for box in frame.boxes:
                group = vehicle_group(box.cls)
                cls = group if group is not None else IGNORE
                ahead = float(box.center_lidar[0]) > 0.0
                distance = float(np.hypot(box.center_lidar[0], box.center_lidar[1]))
                if str(box.track_id).startswith("noid_") or not ahead or distance > RANGE_M:
                    cls = IGNORE
                boxes.append(
                    SimpleNamespace(
                        track_id=str(box.track_id),
                        cls=cls,
                        center_enu=np.asarray(box.center_enu[:2], dtype=np.float64),
                        points_count=int(box.points_count),
                    )
                )
            wrapped_frames.append(
                SimpleNamespace(
                    is_labeled=True,
                    timestamp_ns=int(frame.timestamp_ns),
                    T_enu_lidar=np.asarray(frame.T_enu_lidar, dtype=np.float64),
                    boxes=boxes,
                )
            )
        hyps: dict[int, list[Any]] = {}
        path = runs_dir / "track" / run_name / "kradar" / drive_id / TRACKS_FILE
        if path.is_file():
            for track in read_tracks(path):
                group = vehicle_group(track.cls)
                if group is not None:
                    hyps.setdefault(int(track.timestamp_ns), []).append(
                        SimpleNamespace(
                            track_id=int(track.track_id),
                            cls=group,
                            center_enu=np.asarray(track.center_enu[:2], dtype=np.float64),
                        )
                    )
        matches = match_sequence(
            wrapped_frames,
            hyps,
            range_m=RANGE_M,
            min_points=-1,
            max_distance=MATCH_M,
            per_class=True,
        )
        all_matches.extend(matches)
        per_drive[drive_id] = clear_mot(matches)
    return clear_mot(all_matches), per_drive


def _truth_d2(
    dataset: Any, table: pd.DataFrame, runs_dir: Path, args: argparse.Namespace
) -> tuple[pd.DataFrame, dict[str, Any]]:
    moments = build_moments(dataset, table, [str(value) for value in CLEAR_DRIVES])
    rows = []
    for drive_id in [str(value) for value in CLEAR_DRIVES]:
        drive_moments = moments[moments["d"] == int(drive_id)]
        if drive_moments.empty:
            continue
        frames_all, processed = _processed_frames(dataset, drive_id)
        histories = track_histories(frames_all)
        collected: dict[str, list[list[Any]]] = {}
        for frame in processed:
            for box in _vehicle_boxes(frame):
                entry = collected.setdefault(str(box.track_id), [[], []])
                entry[0].append(int(frame.timestamp_ns))
                entry[1].append(np.asarray(box.center_enu[:2], dtype=np.float64))
        processed_histories = {
            key: (
                np.asarray(value[0], dtype=np.int64),
                np.asarray(value[1], dtype=np.float64).reshape(-1, 2),
            )
            for key, value in collected.items()
        }
        true_dir = _resolve_true_track_dir(
            runs_dir, args.true_predict, drive_id, args.true_track_run
        )
        true_path = true_dir / TRACKS_FILE
        context = _build_matching(processed, read_tracks(true_path) if true_path.is_file() else [])
        forecasts = _load_forecasts(
            runs_dir / "predict" / args.true_predict / "kradar" / drive_id / FORECASTS_FILE
        )
        offsets = next(iter(forecasts.values()), (None, FORECAST_OFFSETS))[1]
        for _, moment in drive_moments.iterrows():
            anchor_ns = int(moment["anchor_ns"])
            times, xy = histories[moment["track_id"]]
            true_track_id = context.matches_by_ts.get(anchor_ns, {}).get(str(moment["track_id"]))
            proc_times, proc_xy = processed_histories.get(
                str(moment["track_id"]),
                (np.zeros(0, dtype=np.int64), np.zeros((0, 2))),
            )
            rows.append(
                {
                    "d": int(drive_id),
                    "tid": int(moment["tid"]),
                    "anchor_ns": anchor_ns,
                    "donut_error": _forecast_error(forecasts, anchor_ns, true_track_id, times, xy),
                    "cv_error": _constant_speed_error(
                        anchor_ns, proc_times, proc_xy, offsets, times, xy
                    )
                    if len(proc_times)
                    else math.inf,
                }
            )
    frame = pd.DataFrame(rows)
    per_drive = {
        str(int(drive)): {
            "n_moments": len(part),
            "n_vehicles": _nvehicles(part),
            "donut_mean": _mean(part["donut_error"]),
            "donut_median": _median(part["donut_error"]),
            "cv_mean": _mean(part["cv_error"]),
            "cv_median": _median(part["cv_error"]),
            "donut_unscorable": int(np.isinf(part["donut_error"]).sum()),
        }
        for drive, part in frame.groupby("d")
    }
    finite = np.isfinite(frame["donut_error"]) & np.isfinite(frame["cv_error"])
    donut_mean = _mean(frame.loc[finite, "donut_error"])
    cv_mean = _mean(frame.loc[finite, "cv_error"])
    result = {
        "limit": "DONUT mean <= constant speed mean",
        "donut_mean": donut_mean,
        "donut_median": _median(frame.loc[finite, "donut_error"]),
        "cv_mean": cv_mean,
        "cv_median": _median(frame.loc[finite, "cv_error"]),
        "n_moments": len(frame),
        "n_vehicles": _nvehicles(frame) if len(frame) else 0,
        "n_scored": int(finite.sum()),
        "donut_unscorable": int(np.isinf(frame["donut_error"]).sum()),
        "per_drive": per_drive,
        "pass": bool(
            int(finite.sum()) > 0
            and math.isfinite(donut_mean)
            and math.isfinite(cv_mean)
            and donut_mean <= cv_mean
        ),
    }
    return frame, result


def run_truth(args: argparse.Namespace) -> int:
    dataset = SnowblindDataset(args.root, "kradar", None, part="labeled")
    table = load_state_table()
    runs_dir = Path(args.runs_dir)
    pooled_d1, per_drive_d1 = _truth_d1(dataset, runs_dir, args.track_run)
    d1 = {
        "limit": "pooled MOTA > 0.9",
        "pooled": pooled_d1,
        "per_drive": per_drive_d1,
        "pass": bool(pooled_d1["mota"] > 0.9),
    }
    print(f"D1 pooled MOTA={pooled_d1['mota']:.4f} pass={d1['pass']}")
    print(pd.DataFrame(per_drive_d1).T.to_string(float_format=lambda v: f"{v:.4f}"))
    _, d2 = _truth_d2(dataset, table, runs_dir, args)
    print(
        f"D2 DONUT mean={d2['donut_mean']:.3f} median={d2['donut_median']:.3f} "
        f"vs constant speed mean={d2['cv_mean']:.3f} median={d2['cv_median']:.3f} "
        f"n_moments={d2['n_moments']} n_scored={d2['n_scored']} "
        f"n_vehicles={d2['n_vehicles']} unscorable={d2['donut_unscorable']} pass={d2['pass']}"
    )
    print(pd.DataFrame(d2["per_drive"]).T.to_string(float_format=lambda v: f"{v:.3f}"))
    reference_path = Path(args.root) / "kradar" / "tables" / "forecast_eligibility.csv"
    if not reference_path.is_file():
        reference_path = REPO_ROOT / "runs/kradar/start_tables/forecast_eligibility.csv"
    reference = pd.read_csv(reference_path)
    ours = eligibility_counts(dataset, table)
    merged = reference.merge(ours, on=["d", "tid"], how="left", suffixes=("_ref", "_ours"))
    for column in ("ok_lost_ours", "ok_lost_moving_ours"):
        merged[column] = merged[column].fillna(0).astype(int)
    merged["diff_ok_lost"] = merged["ok_lost_ours"] - merged["ok_lost_ref"]
    merged["diff_ok_lost_moving"] = merged["ok_lost_moving_ours"] - merged["ok_lost_moving_ref"]
    differences = merged[
        ["d", "tid", "lost", "ok_lost_ref", "ok_lost_ours", "diff_ok_lost",
         "ok_lost_moving_ref", "ok_lost_moving_ours", "diff_ok_lost_moving"]
    ].to_dict(orient="records")
    moments_clear = build_moments(dataset, table, [str(v) for v in CLEAR_DRIVES])
    clear_10hz: set[tuple[int, int]] = set()
    for drive_id in [str(v) for v in CLEAR_DRIVES]:
        frames_all, _ = _processed_frames(dataset, drive_id)
        hist = track_histories(frames_all)
        for frame in frames_all:
            for box in _vehicle_boxes(frame):
                if float(box.center_lidar[0]) <= 0.0:
                    continue
                if float(np.hypot(box.center_lidar[0], box.center_lidar[1])) > RANGE_M:
                    continue
                times, xy = hist[str(box.track_id)]
                if is_eligible_track(times, xy, int(frame.timestamp_ns)) == (True, True):
                    clear_10hz.add((int(drive_id), int(str(box.track_id).split("_")[0])))
    moments_check = {
        "eligibility_differences": differences,
        "max_abs_diff_ok_lost": int(merged["diff_ok_lost"].abs().max()),
        "max_abs_diff_ok_lost_moving": int(merged["diff_ok_lost_moving"].abs().max()),
        "lost_vehicles_ok_lost_moving_gt0": int((merged["ok_lost_moving_ref"] > 0).sum()),
        "clear_vehicles_moments": _nvehicles(moments_clear),
        "clear_vehicles_10hz": len(clear_10hz),
    }
    checks = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "runs_dir": str(runs_dir),
        "D1": d1,
        "D2": d2,
        "moments_check": moments_check,
    }
    print(
        f"Moments check: max |diff ok_lost|={moments_check['max_abs_diff_ok_lost']} "
        f"max |diff ok_lost_moving|={moments_check['max_abs_diff_ok_lost_moving']} "
        f"lost with ok_lost_moving>0={moments_check['lost_vehicles_ok_lost_moving_gt0']} "
        f"clear vehicles={moments_check['clear_vehicles_moments']} "
        f"(10Hz={moments_check['clear_vehicles_10hz']})"
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(checks, indent=2) + "\n")
    print(f"wrote {out_path}")
    return 0


def run_forecast(args: argparse.Namespace) -> int:
    dataset = SnowblindDataset(args.root, "kradar", None, part="labeled")
    table = load_state_table()
    runs_dir = Path(args.runs_dir)
    drives = [str(drive_number(value)) for value in (args.drives or ALL_DRIVES)]
    moments = build_moments(dataset, table, drives)
    evaluated = evaluate_moments(
        dataset,
        table,
        drives,
        runs_dir,
        args.detect,
        args.track,
        args.predict,
        args.true_predict,
        args.true_track,
        args.cutoff,
        moments,
        Path(args.true_runs_dir) if args.true_runs_dir else runs_dir,
    )
    _print_forecast_tables(evaluated)
    limits = _print_limits(evaluated)
    empty_table = _empty_beams(args.root, runs_dir)
    diagnostics = _track_diagnostics(dataset, table, runs_dir, args.track, empty_table, drives)
    _print_diagnostics(diagnostics)
    out_dir = Path(args.out or REPO_ROOT / "runs" / "kradar" / "stack")
    out_dir.mkdir(parents=True, exist_ok=True)
    evaluated.to_csv(out_dir / "moments.csv", index=False)
    (out_dir / "limits.json").write_text(json.dumps(limits, indent=2, default=_json_default) + "\n")
    _diagnostics_table(diagnostics).to_csv(out_dir / "diagnostics.csv", index=False)
    print(f"wrote {out_dir}")
    return 0


def run_breaks(args: argparse.Namespace) -> int:
    dataset = SnowblindDataset(args.root, "kradar", None, part="labeled")
    table = load_state_table()
    runs_dir = Path(args.runs_dir)
    drives = [str(drive_number(value)) for value in (args.drives or ALL_DRIVES)]
    empty_table = _empty_beams(args.root, runs_dir)
    empty_lookup = {
        (int(row.drive), int(row.label_index)): float(row.no_return_ahead)
        for row in empty_table.itertuples()
    }
    moments = build_moments(dataset, table, drives)
    evaluated = evaluate_moments(
        dataset,
        table,
        drives,
        runs_dir,
        args.detect,
        args.track,
        args.predict,
        args.true_predict,
        args.true_track,
        args.cutoff,
        moments,
        Path(args.true_runs_dir) if args.true_runs_dir else runs_dir,
    )
    evaluated = evaluated[~((evaluated["d"] == 58) & (evaluated["tid"] == 2))].copy()
    evaluated["first_break"] = evaluated.apply(_break_class, axis=1)
    evaluated["empty_share"] = [
        empty_lookup.get((int(row["d"]), int(row["frame_idx"])), math.nan) * 100.0
        for _, row in evaluated.iterrows()
    ]
    evaluated["weather"] = [
        "clear" if int(drive) in CLEAR_DRIVES else "snow" for drive in evaluated["d"]
    ]
    evaluated["weather_tag"] = [weather(drive) for drive in evaluated["d"]]
    evaluated["motion"] = np.where(evaluated["parked"], "parked", "moving")
    empty_values = evaluated["empty_share"].to_numpy(dtype=np.float64)
    evaluated["empty_bucket"] = np.where(
        ~np.isfinite(empty_values),
        "unknown",
        np.where(
            empty_values < 40.0,
            "<40%",
            np.where(empty_values <= 80.0, "40-80%", ">80%"),
        ),
    )
    _print_break_overview(evaluated)
    dimensions = [
        ("weather_tag", "weather", ["clear", "sleet", "heavy_snow"]),
        ("group", "group", None),
        ("band", "distance_band", None),
        ("motion", "moving_or_parked", None),
        ("empty_bucket", "empty_beams_ahead", ["<40%", "40-80%", ">80%", "unknown"]),
        ("d", "drive", None),
    ]
    cases: list[dict[str, Any]] = []
    for column, title, order in dimensions:
        rows = _case_rows(evaluated, column, title, order)
        _print_case_rows(rows, title)
        cases.extend(rows)
    vehicle_frames = build_vehicle_frames(dataset, table, drives)
    vehicle_frames = vehicle_frames[
        ~((vehicle_frames["d"] == 58) & (vehicle_frames["tid"] == 2))
    ].copy()
    detections_by_drive: dict[int, dict[int, list[Any]]] = {}
    for drive_id in sorted(vehicle_frames["d"].unique()):
        path = runs_dir / "detect" / args.detect / "kradar" / str(int(drive_id)) / DETECTIONS_FILE
        by_ts: dict[int, list[Any]] = {}
        if path.is_file():
            for det in read_detections(path):
                by_ts.setdefault(int(det.timestamp_ns), []).append(det)
        detections_by_drive[int(drive_id)] = by_ts
    excluded = _second_table_records(vehicle_frames, detections_by_drive, args.cutoff)
    _print_second_table(excluded)
    worst = _worst_segment_tables(evaluated, dataset, empty_table)
    out_dir = Path(args.out or REPO_ROOT / "runs" / "kradar" / "stack")
    out_dir.mkdir(parents=True, exist_ok=True)
    evaluated.to_csv(out_dir / "moments.csv", index=False)
    evaluated.to_csv(out_dir / "first_breaks.csv", index=False)
    pd.DataFrame(cases).to_csv(out_dir / "cases.csv", index=False)
    excluded.to_csv(out_dir / "parked_and_unscored.csv", index=False)
    worst["snow"].to_csv(out_dir / "worst_segments_snow.csv", index=False)
    worst["clear"].to_csv(out_dir / "worst_segments_clear.csv", index=False)
    print(f"wrote {out_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(command: argparse.ArgumentParser) -> None:
        command.add_argument("--root", default=DEFAULT_ROOT)
        command.add_argument("--runs-dir", default=DEFAULT_RUNS)

    truth = sub.add_parser("truth", help="D1 and D2 truth checks")
    add_common(truth)
    truth.add_argument("--track-run", default="kradar_true_boxes")
    truth.add_argument("--true-predict", default="kradar_true_tracks")
    truth.add_argument("--true-track-run", default=None)
    truth.add_argument(
        "--out",
        default=str(REPO_ROOT / "runs" / "kradar" / "truth_checks.json"),
    )
    truth.set_defaults(func=run_truth)

    for name, func in (("forecast", run_forecast), ("breaks", run_breaks)):
        command = sub.add_parser(name)
        add_common(command)
        command.add_argument("--detect", required=True)
        command.add_argument("--track", required=True)
        command.add_argument("--predict", required=True)
        command.add_argument("--true-predict", required=True)
        command.add_argument("--true-track", default=None)
        command.add_argument("--cutoff", type=float, required=True)
        command.add_argument("--drives", nargs="+", default=None)
        command.add_argument("--true-runs-dir", default=None)
        command.add_argument("--out", default=None)
        command.set_defaults(func=func)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
