"""Shared K-Radar scoring definitions: drives, groups, cells and moments."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CLEAR_DRIVES = (5, 9, 18)
SLEET_DRIVES = (27, 28, 29, 30, 31, 35, 36, 37, 50, 51, 52, 53)
HEAVY_SNOW_DRIVES = (46, 47, 54, 55, 56, 57, 58)
SNOW_DRIVES = tuple(sorted(SLEET_DRIVES + HEAVY_SNOW_DRIVES))
ALL_DRIVES = tuple(sorted(CLEAR_DRIVES + SNOW_DRIVES))

_FEB_STORM = frozenset((27, 28, 29, 30, 31, 35, 36, 37))
_MAR_STORM = frozenset((46, 47, 50, 51, 52, 53, 54, 55, 56, 57, 58))

VEHICLE_GROUPS = ("car", "truck/bus")
RANGE_M = 50.0
BAND_M = 10.0
BAND_COUNT = 5

STATE_TABLE = (
    Path(__file__).resolve().parents[2]
    / "runs"
    / "kradar"
    / "start_tables"
    / "vehicle_states_per_frame.csv.gz"
)


def drive_number(drive: Any) -> int:
    """Normalise a drive id such as '5', 5 or '05' to its integer number."""
    return int(str(drive).strip())


def weather(drive: Any) -> str:
    """K-Radar weather tag of one drive: clear, sleet or heavy_snow."""
    number = drive_number(drive)
    if number in CLEAR_DRIVES:
        return "clear"
    if number in SLEET_DRIVES:
        return "sleet"
    if number in HEAVY_SNOW_DRIVES:
        return "heavy_snow"
    raise KeyError(f"unknown K-Radar drive {drive!r}")


def is_snow(drive: Any) -> bool:
    return drive_number(drive) in SNOW_DRIVES


def storm(drive: Any) -> str | None:
    """Storm date of one drive, or None for a clear drive."""
    number = drive_number(drive)
    if number in _FEB_STORM:
        return "2022-02-14"
    if number in _MAR_STORM:
        return "2022-03-18"
    return None


def vehicle_group(name: Any) -> str | None:
    """Map an internal, nuScenes or table class name to car or truck/bus."""
    if name is None:
        return None
    value = str(name).strip().lower()
    if value in ("car", "sedan", "vehicle.car", "automobile"):
        return "car"
    if value in (
        "truck",
        "bus",
        "truck/bus",
        "trailer",
        "construction_vehicle",
        "bus or truck",
    ):
        return "truck/bus"
    return None


def distance_band(distance: Any) -> Any:
    """10 m range band: 0 for [0, 10), 1 for [10, 20), ... up to 4 within 50 m."""
    bands = np.floor(np.asarray(distance, dtype=np.float64) / BAND_M).astype(int)
    return int(bands) if np.ndim(distance) == 0 else bands


def load_state_table(path: str | Path | None = None) -> pd.DataFrame:
    """Load the per-frame vehicle state table (one row per ahead vehicle at 10 Hz)."""
    table = pd.read_csv(path or STATE_TABLE)
    for column in ("d", "k", "tid"):
        if column in table:
            table[column] = table[column].astype(int)
    return table


def frame_states(table: pd.DataFrame, drive: Any, frame_idx: int) -> dict[str, dict[str, Any]]:
    """State rows for one label frame, keyed by track id string."""
    number = drive_number(drive)
    rows = table[(table["d"] == number) & (table["k"] == int(frame_idx))]
    return {str(int(tid)): row for tid, row in zip(rows["tid"], rows.to_dict("records"))}


def join_states(
    table: pd.DataFrame, drive: Any, frame_idx: int, boxes: Iterable[Any]
) -> list[dict[str, Any] | None]:
    """State row per box, matched by the track id before '_'; None for noid_ or missing."""
    states = frame_states(table, drive, frame_idx)
    joined: list[dict[str, Any] | None] = []
    for box in boxes:
        track_id = str(box.track_id)
        if track_id.startswith("noid_"):
            joined.append(None)
            continue
        joined.append(states.get(track_id.split("_")[0]))
    return joined


def _table_cells(table: pd.DataFrame, bad_column: str) -> pd.DataFrame:
    """Per-vehicle bad rate in each (snow, group, band, drive) cell."""
    if "group" in table:
        group = table["group"].map(vehicle_group)
    elif "cl" in table:
        group = table["cl"].map(vehicle_group)
    elif "cls" in table:
        group = table["cls"].map(vehicle_group)
    else:
        raise KeyError("table needs a group, cl or cls column")
    if "band" in table:
        band = table["band"].astype(int)
    elif "r" in table:
        band = distance_band(table["r"].to_numpy())
    else:
        raise KeyError("table needs a band or r column")
    snow = np.asarray([is_snow(d) for d in table["d"]], dtype=bool)
    bad = np.asarray(table[bad_column], dtype=np.float64)
    cells = pd.DataFrame(
        {
            "snow": snow,
            "group": np.asarray(group),
            "band": np.asarray(band, dtype=int),
            "drive": [drive_number(d) for d in table["d"]],
            "tid": np.asarray(table["tid"]),
            "bad": bad,
        }
    )
    # Non-vehicle classes do not belong to a scored group.
    cells = cells[cells["group"].notna()]
    return (
        cells.groupby(["snow", "group", "band", "drive", "tid"], sort=False)["bad"]
        .mean()
        .reset_index()
    )


def _cell_means(vehicles: pd.DataFrame) -> dict[str, float]:
    """Snow/clear cell means (vehicle-averaged) and their weighted gap in percent."""
    table = vehicles.groupby(["snow", "group", "band"])["bad"].agg(["mean", "size"])
    table = table.unstack("snow").dropna()
    if table.empty or ("size", True) not in table.columns:
        return {"snow": float("nan"), "clear": float("nan"), "gap": float("nan")}
    weight = table[("size", True)]
    snow = table[("mean", True)]
    clear = table[("mean", False)]
    total = float(weight.sum())
    snow_mean = float((snow * weight).sum() / total)
    clear_mean = float((clear * weight).sum() / total)
    gap = float(((snow - clear) * weight).sum() / total)
    return {
        "snow": snow_mean * 100.0,
        "clear": clear_mean * 100.0,
        "gap": gap * 100.0,
    }


def cell_gap(table: pd.DataFrame, bad_column: str) -> dict[str, float]:
    """Vehicle-averaged bad rate in each shared group x 10 m cell, snow vs clear.

    Returns percent rates for snow and clear and their snow-vehicle-weighted gap.
    """
    return _cell_means(_table_cells(table, bad_column))


def _drive_matrices(vehicles: pd.DataFrame, groups: Mapping[int, int] | None) -> dict[str, Any]:
    """Per-drive sum of vehicle rates and vehicle counts for every shared cell."""
    frame = vehicles.copy()
    if groups:
        frame["drive"] = frame["drive"].replace(dict(groups))
    frame["cell"] = list(zip(frame["group"].astype(str), frame["band"].astype(int)))
    cell_index = sorted(frame["cell"].unique())
    cell_pos = {cell: index for index, cell in enumerate(cell_index)}
    sides: dict[str, dict[str, Any]] = {}
    for side, mask in (("snow", frame["snow"]), ("clear", ~frame["snow"])):
        part = frame[mask]
        drive_ids = sorted(part["drive"].unique())
        drive_pos = {drive: index for index, drive in enumerate(drive_ids)}
        rates = np.zeros((len(drive_ids), len(cell_index)), dtype=np.float64)
        counts = np.zeros_like(rates)
        for row in part.itertuples(index=False):
            di = drive_pos[row.drive]
            ci = cell_pos[row.cell]
            rates[di, ci] += float(row.bad)
            counts[di, ci] += 1.0
        sides[side] = {"drives": np.asarray(drive_ids), "rates": rates, "counts": counts}
    return {"cells": cell_index, "sides": sides}


def _gap_from_matrices(
    matrices: Mapping[str, Any], snow_mult: np.ndarray, clear_mult: np.ndarray
) -> float:
    """Cell-gap percent for one bootstrap weight vector over drives."""
    snow = matrices["sides"]["snow"]
    clear = matrices["sides"]["clear"]
    snow_count = snow_mult @ snow["counts"]
    clear_count = clear_mult @ clear["counts"]
    keep = (snow_count > 0) & (clear_count > 0)
    if not keep.any():
        return float("nan")
    snow_mean = (snow_mult @ snow["rates"])[keep] / snow_count[keep]
    clear_mean = (clear_mult @ clear["rates"])[keep] / clear_count[keep]
    weight = snow_count[keep]
    return float(((snow_mean - clear_mean) * weight).sum() / weight.sum() * 100.0)


def drive_bootstrap(
    table: pd.DataFrame,
    bad_column: str,
    draws: int = 2000,
    seed: int = 0,
    groups: Mapping[int, int] | None = None,
) -> dict[str, float]:
    """Whole-drive bootstrap 95% range of the cell gap (snow and clear drives resampled)."""
    vehicles = _table_cells(table, bad_column)
    matrices = _drive_matrices(vehicles, groups)
    snow_n = len(matrices["sides"]["snow"]["drives"])
    clear_n = len(matrices["sides"]["clear"]["drives"])
    rng = np.random.default_rng(seed)
    gaps = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        snow_pick = rng.choice(snow_n, snow_n)
        clear_pick = rng.choice(clear_n, clear_n)
        snow_mult = np.bincount(snow_pick, minlength=snow_n).astype(np.float64)
        clear_mult = np.bincount(clear_pick, minlength=clear_n).astype(np.float64)
        gaps[draw] = _gap_from_matrices(matrices, snow_mult, clear_mult)
    if not np.isfinite(gaps).any():
        return {"low": float("nan"), "high": float("nan")}
    low, high = np.nanpercentile(gaps, [2.5, 97.5])
    return {"low": float(low), "high": float(high)}


def track_histories(frames: Sequence[Any]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Label times (ns) and ENU centres of every track in a drive's labelled frames."""
    times: dict[str, list[int]] = {}
    centres: dict[str, list[np.ndarray]] = {}
    for frame in sorted(frames, key=lambda item: item.timestamp_ns):
        for box in frame.boxes:
            times.setdefault(box.track_id, []).append(int(frame.timestamp_ns))
            centres.setdefault(box.track_id, []).append(
                np.asarray(box.center_enu[:2], dtype=np.float64)
            )
    return {
        track_id: (
            np.asarray(stamps, dtype=np.int64),
            np.asarray(centres[track_id], dtype=np.float64),
        )
        for track_id, stamps in times.items()
    }


def _segments(labelled: Sequence[Any], max_gap_ns: int) -> list[tuple[int, int]]:
    """Time ranges split wherever consecutive labelled frames are over max_gap_ns apart."""
    ordered = sorted(labelled, key=lambda frame: frame.timestamp_ns)
    if not ordered:
        return []
    segments = []
    start = int(ordered[0].timestamp_ns)
    previous = start
    for frame in ordered[1:]:
        stamp = int(frame.timestamp_ns)
        if stamp - previous > max_gap_ns:
            segments.append((start, previous))
            start = stamp
        previous = stamp
    segments.append((start, previous))
    return segments


def moment_anchors(frames: Sequence[Any]) -> list[Any]:
    """Processed frames nearest each whole second from each segment's start."""
    ordered = sorted(frames, key=lambda frame: frame.timestamp_ns)
    # Stack rate is every third 10 Hz labelled frame.
    processed = ordered[::3]
    anchors = []
    for start_ns, end_ns in _segments(ordered, 1_000_000_000):
        segment_processed = [
            frame for frame in processed if start_ns <= frame.timestamp_ns <= end_ns
        ]
        if not segment_processed:
            continue
        seen: set[int] = set()
        grid_ns = start_ns
        while grid_ns <= end_ns:
            frame = min(
                segment_processed,
                key=lambda item: abs(item.timestamp_ns - grid_ns),
            )
            if frame.timestamp_ns not in seen:
                seen.add(frame.timestamp_ns)
                anchors.append(frame)
            grid_ns += 1_000_000_000
    return anchors


ELIGIBLE_HISTORY_S = 2.0
ELIGIBLE_FUTURE_S = 3.0
ELIGIBLE_TOL_S = 0.05
ELIGIBLE_GAP_S = 0.35
MOVING_M = 4.5


def is_eligible_track(
    times: np.ndarray,
    xy: np.ndarray,
    anchor_ns: int,
) -> tuple[bool, bool]:
    """(labels cover -2..+3 s without a gap over 0.35 s, moved over 4.5 m in 3 s)."""
    start_ns = anchor_ns - round(ELIGIBLE_HISTORY_S * 1e9)
    end_ns = anchor_ns + round(ELIGIBLE_FUTURE_S * 1e9)
    tol_ns = round(ELIGIBLE_TOL_S * 1e9)
    gap_ns = round(ELIGIBLE_GAP_S * 1e9)
    window = (times >= start_ns - tol_ns) & (times <= end_ns + tol_ns)
    stamps = times[window]
    if len(stamps) < 2:
        return False, False
    if stamps[0] > start_ns + tol_ns or stamps[-1] < end_ns - tol_ns:
        return False, False
    if len(stamps) > 1 and int(np.diff(stamps).max()) > gap_ns:
        return False, False
    x0 = np.interp(anchor_ns, times, xy[:, 0])
    y0 = np.interp(anchor_ns, times, xy[:, 1])
    x1 = np.interp(end_ns, times, xy[:, 0])
    y1 = np.interp(end_ns, times, xy[:, 1])
    moved = float(np.hypot(x1 - x0, y1 - y0))
    return True, moved > MOVING_M


def _anchor_speed(times: np.ndarray, xy: np.ndarray, anchor_ns: int) -> float:
    """Instantaneous speed (m/s) from label positions 0.5 s before and after the anchor."""
    half_ns = 500_000_000
    if len(times) < 2 or times[0] > anchor_ns - half_ns or times[-1] < anchor_ns + half_ns:
        return float("nan")
    x0 = np.interp(anchor_ns - half_ns, times, xy[:, 0])
    y0 = np.interp(anchor_ns - half_ns, times, xy[:, 1])
    x1 = np.interp(anchor_ns + half_ns, times, xy[:, 0])
    y1 = np.interp(anchor_ns + half_ns, times, xy[:, 1])
    return float(np.hypot(x1 - x0, y1 - y0) / 1.0)


def build_vehicle_frames(
    dataset: Any,
    state_table: pd.DataFrame | None = None,
    drives: Sequence[Any] | None = None,
) -> pd.DataFrame:
    """Every ahead vehicle at once-per-second anchors, with coverage and motion flags."""
    table = state_table if state_table is not None else load_state_table()
    selected = [str(drive_number(drive)) for drive in (drives or ALL_DRIVES)]
    rows: list[dict[str, Any]] = []
    for drive_id in selected:
        drive = drive_number(drive_id)
        frames = dataset.frames(drive_id)
        histories = track_histories(frames)
        anchors = moment_anchors(frames)
        snow = is_snow(drive)
        for anchor in anchors:
            states = frame_states(table, drive, anchor.frame_idx)
            anchor_ns = int(anchor.timestamp_ns)
            for box in anchor.boxes:
                if box.cls == "ignore" or str(box.track_id).startswith("noid_"):
                    continue
                group = vehicle_group(box.cls)
                if group is None:
                    continue
                # Ahead and within range in the lidar frame.
                if float(box.center_lidar[0]) <= 0.0:
                    continue
                distance = float(np.hypot(box.center_lidar[0], box.center_lidar[1]))
                if distance > RANGE_M:
                    continue
                times, xy = histories[box.track_id]
                covered, moving = is_eligible_track(times, xy, anchor_ns)
                speed = _anchor_speed(times, xy, anchor_ns)
                tid = int(str(box.track_id).split("_")[0])
                state = states.get(str(tid))
                state_name = str(state["st"]) if state is not None else None
                if snow:
                    if state_name == "lost_none":
                        moment_group = "lost"
                    elif state_name == "seen":
                        moment_group = "seen"
                    else:
                        moment_group = "other"
                else:
                    moment_group = "clear"
                rows.append(
                    {
                        "d": drive,
                        "anchor_ns": anchor_ns,
                        "frame_idx": int(anchor.frame_idx),
                        "tid": tid,
                        "track_id": str(box.track_id),
                        "group": group,
                        "cls": box.cls,
                        "state": state_name,
                        "moment_group": moment_group,
                        "distance": distance,
                        "band": distance_band(distance),
                        "x_enu": float(box.center_enu[0]),
                        "y_enu": float(box.center_enu[1]),
                        "x_lidar": float(box.center_lidar[0]),
                        "y_lidar": float(box.center_lidar[1]),
                        "covered": bool(covered),
                        "moving": bool(moving),
                        "speed": speed,
                        "parked": bool(np.isfinite(speed) and speed < 0.5),
                        "points_n": float(state["n"]) if state is not None else float("nan"),
                        "empty_at_vehicle": float(state["none"])
                        if state is not None
                        else float("nan"),
                    }
                )
    return pd.DataFrame(rows)


def build_moments(
    dataset: Any,
    state_table: pd.DataFrame | None = None,
    drives: Sequence[Any] | None = None,
) -> pd.DataFrame:
    """Eligible forecast moments: anchor frame x ahead moving vehicle with labels around it."""
    frames = build_vehicle_frames(dataset, state_table, drives)
    if frames.empty:
        return frames
    return frames[frames["covered"] & frames["moving"]].reset_index(drop=True)


def eligibility_counts(
    dataset: Any,
    state_table: pd.DataFrame | None = None,
    drives: Sequence[Any] | None = None,
) -> pd.DataFrame:
    """Per-vehicle ok_lost and ok_lost_moving counts at the 10 Hz label rate."""
    table = state_table if state_table is not None else load_state_table()
    selected = [str(drive_number(drive)) for drive in (drives or ALL_DRIVES)]
    counts: dict[tuple[int, int], dict[str, int]] = {}
    for drive_id in selected:
        drive = drive_number(drive_id)
        if not is_snow(drive):
            continue
        frames = dataset.frames(drive_id)
        histories = track_histories(frames)
        box_tracks: dict[int, dict[int, str]] = {}
        for frame in frames:
            per_frame: dict[int, str] = {}
            for box in frame.boxes:
                if str(box.track_id).startswith("noid_"):
                    continue
                tid = int(str(box.track_id).split("_")[0])
                per_frame.setdefault(tid, str(box.track_id))
            box_tracks[int(frame.frame_idx)] = per_frame
        lost_rows = table[
            (table["d"] == drive) & (table["st"] == "lost_none") & (table["tid"] >= 0)
        ]
        for row in lost_rows.itertuples(index=False):
            k = int(row.k)
            tid = int(row.tid)
            track_id = box_tracks.get(k, {}).get(tid)
            if track_id is None:
                continue
            times, xy = histories[track_id]
            # The state table only holds ahead boxes within 50 m, what we score.
            covered, moving = is_eligible_track(times, xy, int(frames[k].timestamp_ns))
            entry = counts.setdefault(
                (drive, tid), {"ok_lost": 0, "ok_lost_moving": 0, "lost_frames_ahead": 0}
            )
            entry["lost_frames_ahead"] += 1
            if covered:
                entry["ok_lost"] += 1
                if moving:
                    entry["ok_lost_moving"] += 1
    rows = [{"d": drive, "tid": tid, **values} for (drive, tid), values in sorted(counts.items())]
    return pd.DataFrame(rows)
