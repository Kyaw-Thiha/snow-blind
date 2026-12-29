"""Assign one cause to every missed moving agent, and optionally check misses against raw scans."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "eval" / "failures"), str(REPO / "scripts" / "eval" / "misses")]

from frame_failures import RECORDS, score_cutoffs
from miss_table import LOW_M

from snowblind.data.dataset import SnowblindDataset
from snowblind.detect.base import read_detections
from snowblind.detect.bevfusion.view import near_snow_mask

OUT = REPO / "runs" / "eval" / "miss_causes"
WORST = REPO / "runs" / "eval" / "worst_segments"
RUN = REPO / "runs" / "detect" / "filter_on"
HIDDEN_LIMITS = (0.3, 0.5, 0.7)
CAUSE_ORDER = ("blocked", "too few points", "box centre off",
               "wrong class or low score", "points but no box")
# (column, detector-first rule order, hidden limit, point threshold column)
CAUSE_SETTINGS = (
    ("cause", False, 0.5, "min_points"),
    ("cause_detector_first", True, 0.5, "min_points"),
    ("cause_p10", False, 0.5, "p10_points"),
    ("cause_hidden30", False, 0.3, "min_points"),
    ("cause_hidden70", False, 0.7, "min_points"),
)
POOLED = {
    "Car": "vehicle", "Truck": "vehicle", "Bus": "vehicle",
    "Pedestrian": "vulnerable", "Bicycle": "vulnerable",
}
GRID_LONG, GRID_SHORT = 8, 5


def _to_box_frame(points: np.ndarray, center: np.ndarray, yaw: float) -> np.ndarray:
    """World/lidar points (N, 3) in a box's yaw frame around its centre."""
    dx = points[:, 0] - center[0]
    dy = points[:, 1] - center[1]
    c, s = np.cos(yaw), np.sin(yaw)
    return np.column_stack([dx * c + dy * s, -dx * s + dy * c, points[:, 2] - center[2]])


def _inside(points: np.ndarray, center: np.ndarray, size: np.ndarray, yaw: float,
            margin: float = 0.0) -> np.ndarray:
    local = _to_box_frame(points, center, yaw)
    half = np.asarray(size, dtype=float) / 2 + margin
    return np.all(np.abs(local) <= half, axis=1)


def _corners(center: np.ndarray, size: np.ndarray, yaw: float) -> np.ndarray:
    l, w, h = np.asarray(size, dtype=float)
    sx = np.array([-0.5, 0.5]) * l
    sy = np.array([-0.5, 0.5]) * w
    sz = np.array([-0.5, 0.5]) * h
    x, y, z = np.meshgrid(sx, sy, sz, indexing="ij")
    local = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    c, s = np.cos(yaw), np.sin(yaw)
    world = np.empty_like(local)
    world[:, 0] = center[0] + local[:, 0] * c - local[:, 1] * s
    world[:, 1] = center[1] + local[:, 0] * s + local[:, 1] * c
    world[:, 2] = center[2] + local[:, 2]
    return world


def _visible_samples(center: np.ndarray, size: np.ndarray, yaw: float):
    """Grid points and view weights on every box face visible from the lidar origin."""
    l, w, h = np.asarray(size, dtype=float)
    c, s = np.cos(yaw), np.sin(yaw)
    ox = -center[0] * c - center[1] * s
    oy = center[0] * s - center[1] * c
    oz = -center[2]
    u, v = np.meshgrid(np.linspace(-0.5, 0.5, GRID_LONG),
                       np.linspace(-0.5, 0.5, GRID_SHORT), indexing="ij")
    u, v = u.ravel(), v.ravel()
    faces = []
    if ox > l / 2:
        faces.append((np.column_stack([np.full_like(u, l / 2), u * w, v * h]), w * h, c, s, 0.0))
    if ox < -l / 2:
        faces.append((np.column_stack([np.full_like(u, -l / 2), u * w, v * h]), w * h, -c, -s, 0.0))
    if oy > w / 2:
        faces.append((np.column_stack([u * l, np.full_like(u, w / 2), v * h]), l * h, -s, c, 0.0))
    if oy < -w / 2:
        faces.append((np.column_stack([u * l, np.full_like(u, -w / 2), v * h]), l * h, s, -c, 0.0))
    if oz > h / 2:
        faces.append((np.column_stack([u * l, v * w, np.full_like(u, h / 2)]), l * w, 0.0, 0.0, 1.0))
    if oz < -h / 2:
        faces.append((np.column_stack([u * l, v * w, np.full_like(u, -h / 2)]), l * w, 0.0, 0.0, -1.0))
    if not faces:
        return np.empty((0, 3)), np.empty((0,))
    points, weights = [], []
    for local, area, nx, ny, nz in faces:
        world = np.empty_like(local)
        world[:, 0] = center[0] + local[:, 0] * c - local[:, 1] * s
        world[:, 1] = center[1] + local[:, 0] * s + local[:, 1] * c
        world[:, 2] = center[2] + local[:, 2]
        distance = np.linalg.norm(world, axis=1)
        # Face area per sample times cosine incidence over squared range.
        cosine = np.abs(world @ np.array([nx, ny, nz])) / distance
        points.append(world)
        weights.append((area / len(local)) * cosine / (distance ** 2))
    return np.vstack(points), np.concatenate(weights)


def _segment_hits_box(samples: np.ndarray, center: np.ndarray, size: np.ndarray,
                      yaw: float) -> np.ndarray:
    """Whether the segment from the lidar origin to each sample enters the box."""
    origin = _to_box_frame(np.zeros((1, 3)), center, yaw)
    points = _to_box_frame(samples, center, yaw)
    half = np.asarray(size, dtype=float) / 2
    direction = points - origin
    # Slab intersection of each origin-to-sample segment with the box.
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-half - origin) / direction
        t2 = (half - origin) / direction
        lo = np.minimum(t1, t2)
        hi = np.maximum(t1, t2)
    zero = np.abs(direction) < 1e-12
    within = (np.abs(origin) <= half) & np.ones_like(direction, dtype=bool)
    lo = np.where(zero, np.where(within, -np.inf, np.inf), lo)
    hi = np.where(zero, np.where(within, np.inf, -np.inf), hi)
    enter = lo.max(axis=1)
    leave = hi.min(axis=1)
    return (leave > 1e-6) & (enter <= leave) & (enter < 1.0 - 1e-6)


def _frame_geometry(boxes, row_indices: list[int], track_ids: list[str]):
    """Compute hidden, blocker, in_view and sample counts for selected boxes in one frame."""
    centers = np.asarray([box.center_lidar for box in boxes], dtype=float)
    sizes = np.asarray([box.size for box in boxes], dtype=float)
    yaws = np.asarray([box.yaw_lidar for box in boxes], dtype=float)
    ranges = np.hypot(centers[:, 0], centers[:, 1])
    radii = 0.5 * np.linalg.norm(sizes, axis=1)
    by_track = {}
    for pos, box in enumerate(boxes):
        if box.track_id in by_track:
            raise AssertionError(f"duplicate track_id {box.track_id} in frame")
        by_track[box.track_id] = pos
    output = []
    for row_pos, track_id in zip(row_indices, track_ids):
        ai = by_track[track_id]
        samples, weights = _visible_samples(centers[ai], sizes[ai], yaws[ai])
        # Box is in view when its corners span the lidar's -25..15 degree vertical FOV.
        corners = _corners(centers[ai], sizes[ai], yaws[ai])
        elev = np.degrees(np.arctan2(corners[:, 2], np.hypot(corners[:, 0], corners[:, 1])))
        view = bool(elev.min() <= 15.0 and elev.max() >= -25.0)
        skipped = 0
        if len(samples):
            max_sample = float(np.linalg.norm(samples, axis=1).max())
            # Only boxes whose nearest point could lie before the farthest sample can occlude.
            candidates = np.flatnonzero(
                (np.arange(len(boxes)) != ai)
                & (ranges - radii < max_sample + 1e-6)
            )
            hidden_mask = np.zeros(len(samples), dtype=bool)
            best = (0.0, None, None, None)
            for bj in candidates:
                if (_inside(centers[ai:ai + 1], centers[bj], sizes[bj], yaws[bj])[0]
                        or _inside(centers[bj:bj + 1], centers[ai], sizes[ai], yaws[ai])[0]):
                    skipped += 1
                    continue
                hit = _segment_hits_box(samples, centers[bj], sizes[bj], yaws[bj])
                if not hit.any():
                    continue
                hidden_mask |= hit
                count = float(weights[hit].sum())
                if count > best[0]:
                    best = (count, boxes[bj].track_id, boxes[bj].cls, float(ranges[bj]))
            total_weight = float(weights.sum())
            hidden = float(weights[hidden_mask].sum() / total_weight) if total_weight > 0 else 0.0
            blocker_track, blocker_cls, blocker_range = best[1], best[2], best[3]
        else:
            hidden = 0.0
            blocker_track = blocker_cls = blocker_range = None
        output.append((row_pos, hidden, blocker_track, blocker_cls, blocker_range, view, skipped))
    return output


def _low_same_class(boxes, rows, detections: dict[int, list], cutoffs: dict) -> dict[int, bool]:
    """For agents with a below-cutoff box within 2 m, whether that best box has their class."""
    result = {}
    for row_pos, track_id, stamp, low_score in rows:
        if not np.isfinite(low_score):
            continue
        box = next(box for box in boxes if box.track_id == track_id)
        below = [det for det in detections.get(stamp, [])
                 if det.score < cutoffs[det.cls.lower()]]
        if not below:
            result[row_pos] = False
            continue
        gt = np.asarray(box.center_lidar[:2], dtype=float)
        xy = np.asarray([det.center_lidar[:2] for det in below], dtype=float)
        gap = np.linalg.norm(xy - gt, axis=1)
        near = np.flatnonzero(gap <= LOW_M)
        if len(near) == 0:
            result[row_pos] = False
            continue
        scores = np.asarray([below[i].score for i in near], dtype=float)
        best = below[int(near[int(np.argmax(scores))])]
        result[row_pos] = bool(best.cls == box.cls)
    return result


def _assign_min_points(table: pd.DataFrame) -> pd.DataFrame:
    """Per class x 10 m cell point threshold from visible detected clear then snow agents."""
    bins = np.floor(table.range_m.to_numpy() / 10.0).astype(int)
    table = table.assign(_bin=bins)
    clear = table[(table.dataset == "cadc_clear") & table.detected & (table.hidden < 0.1)]
    snow = table[(table.dataset == "cadc") & table.detected & (table.hidden < 0.1)]
    combined = pd.concat([clear, snow])
    clear_groups = {key: group.points.to_numpy() for key, group in clear.groupby(["cls", "_bin"])}
    all_groups = {key: group.points.to_numpy() for key, group in combined.groupby(["cls", "_bin"])}
    pooled_all = combined[["points", "_bin"]].assign(
        _pool=combined.cls.map(POOLED).fillna(combined.cls).to_numpy())
    pooled_groups = {key: group.points.to_numpy()
                     for key, group in pooled_all.groupby(["_pool", "_bin"])}
    thresholds: dict[tuple[str, int], tuple[float, float, str]] = {}
    # Fall back from clear cell to clear+snow cell, nearest bin, then pooled class.
    for cls, b in sorted(set(zip(table.cls, table._bin))):
        pts = clear_groups.get((cls, b))
        source = "clear"
        ref_bin = b
        if pts is None or len(pts) < 30:
            pts = all_groups.get((cls, b))
            source = "clear+snow"
            ref_bin = b
        if pts is None or len(pts) < 30:
            possible = [(abs(ob - b), ob) for (oc, ob), values in all_groups.items()
                        if oc == cls and len(values) >= 30]
            if possible:
                ref_bin = min(possible)[1]
                pts = all_groups[(cls, ref_bin)]
                source = "nearest_bin"
        if pts is None or len(pts) < 30:
            pool = POOLED.get(cls, cls)
            pts = pooled_groups.get((pool, b))
            ref_bin = b
            if pts is None or len(pts) < 30:
                possible = [(abs(ob - b), ob) for (op, ob), values in pooled_groups.items()
                            if op == pool and len(values) >= 30]
                if possible:
                    ref_bin = min(possible)[1]
                    pts = pooled_groups[(pool, ref_bin)]
                elif pts is None or len(pts) < 30:
                    pooled_rows = pooled_all[pooled_all._pool == pool]
                    pts = pooled_rows.points.to_numpy()
                    ref_bin = None
            source = "pooled"
        raw = float(np.percentile(pts, 10)) if len(pts) else 0.0
        if ref_bin is not None and ref_bin != b:
            # Point counts roughly fall with squared range, so rescale a borrowed bin.
            raw *= ((10 * ref_bin + 5) / (10 * b + 5)) ** 2
        p10 = max(5.0, raw)
        thresholds[(cls, b)] = (max(5.0, 0.5 * raw), p10, source)
    table["min_points"] = [thresholds[(c, b)][0] for c, b in zip(table.cls, table._bin)]
    table["p10_points"] = [thresholds[(c, b)][1] for c, b in zip(table.cls, table._bin)]
    table["min_points_from"] = [thresholds[(c, b)][2] for c, b in zip(table.cls, table._bin)]
    return table.drop(columns="_bin")


def _cause(hidden, points, min_points, box_inside, near_m, low_score,
           detector_first: bool, hidden_limit: float) -> np.ndarray:
    blocked = hidden >= hidden_limit
    few = points < min_points
    centre = box_inside & (near_m > LOW_M)
    low = np.asarray(pd.notna(low_score), dtype=bool)
    if detector_first:
        conditions = [centre, low, blocked, few]
        choices = list(CAUSE_ORDER[2:4]) + list(CAUSE_ORDER[0:2])
    else:
        conditions = [blocked, few, centre, low]
        choices = list(CAUSE_ORDER[0:4])
    return np.select(conditions, choices, default=CAUSE_ORDER[4])


def build_table() -> pd.DataFrame:
    agents = pd.read_parquet(WORST / "agents.parquet")
    misses = pd.read_parquet(REPO / "runs" / "eval" / "frame_failures" / "misses" / "filter_on.parquet")
    keys = ["dataset", "drive", "timestamp_ns", "track_id"]
    base = agents[["dataset", "drive", "timestamp_ns", "track_id", "split", "cls", "range_m",
                   "points", "detected"]].copy()
    frame_cols = misses[keys + ["box_inside", "near_m", "low_score"]]
    joined = base.merge(frame_cols, on=keys, how="left", validate="one_to_one", indicator=True)
    if (joined._merge != "both").any() or joined.near_m.isna().all():
        raise AssertionError("miss table join incomplete")
    joined = joined.drop(columns="_merge")
    if len(joined) != len(base):
        raise AssertionError(f"join changed row count {len(joined)} != {len(base)}")
    table = joined.reset_index(drop=True)

    hidden = np.full(len(table), np.nan)
    blocker_track = np.full(len(table), None, dtype=object)
    blocker_cls = np.full(len(table), None, dtype=object)
    blocker_range = np.full(len(table), np.nan)
    in_view = np.zeros(len(table), dtype=bool)
    low_same = np.full(len(table), None, dtype=object)
    skipped_total = 0
    skipped_agents = 0
    cutoffs = score_cutoffs()

    for (name, drive), group in table.groupby(["dataset", "drive"], sort=False):
        dataset = SnowblindDataset(RECORDS, name, None)
        all_frames = {frame.timestamp_ns: frame for frame in dataset.frames(drive)}
        dets = {}
        for det in read_detections(RUN / name / drive / "detections.parquet"):
            dets.setdefault(det.timestamp_ns, []).append(det)
        for stamp, frame_group in group.groupby("timestamp_ns", sort=False):
            frame = all_frames.get(int(stamp))
            if frame is None:
                raise AssertionError(f"frame missing for {name} {drive} {stamp}")
            boxes = frame.boxes
            row_indices = list(frame_group.index)
            track_ids = list(frame_group.track_id)
            for row_pos, hid, b_track, b_cls, b_range, view, skipped in _frame_geometry(
                    boxes, row_indices, track_ids):
                hidden[row_pos] = hid
                blocker_track[row_pos] = b_track
                blocker_cls[row_pos] = b_cls
                blocker_range[row_pos] = b_range
                in_view[row_pos] = view
                skipped_total += skipped
                skipped_agents += int(skipped > 0)
            for row_pos, flag in _low_same_class(
                    boxes, [(int(row), str(tid), int(stamp), float(low))
                            for row, tid, low in zip(frame_group.index, frame_group.track_id,
                                                     frame_group.low_score)],
                    dets, cutoffs).items():
                low_same[row_pos] = flag

    table["hidden"] = hidden
    table["blocker_track_id"] = blocker_track
    table["blocker_cls"] = blocker_cls
    table["blocker_range_m"] = blocker_range
    table["in_view"] = in_view
    table["low_same_class"] = low_same
    table = _assign_min_points(table)

    table["box_shared"] = (table.near_m <= LOW_M).fillna(False).astype(bool)
    miss_mask = ~table.detected.to_numpy()
    miss = {name: table[name].to_numpy()[miss_mask] for name in
            ("hidden", "points", "min_points", "p10_points", "box_inside", "near_m", "low_score")}
    for column_name, detector_first, hidden_limit, threshold in CAUSE_SETTINGS:
        values = _cause(miss["hidden"], miss["points"], miss[threshold],
                        miss["box_inside"], miss["near_m"], miss["low_score"],
                        detector_first, hidden_limit)
        column = np.full(len(table), None, dtype=object)
        column[miss_mask] = values
        table[column_name] = column
    zero = np.array([None] * len(table), dtype=object)
    z_mask = miss_mask & (table.points.to_numpy() == 0)
    z_hidden = table.hidden.to_numpy()[z_mask]
    z_in_view = table.in_view.to_numpy()[z_mask]
    # Zero-point misses: note whether occlusion, view or nothing explains the miss.
    z_values = np.array(["nothing in the way"] * len(z_hidden), dtype=object)
    z_values[(z_hidden >= 0.1) & (z_hidden < 0.5)] = "partly blocked"
    z_values[z_hidden >= 0.5] = "blocked"
    z_values[~z_in_view] = "outside lidar view"
    zero[z_mask] = z_values
    table["zero_check"] = zero

    segments = pd.read_csv(WORST / "missed_segments.csv")
    snow_segments = segments[segments.segment_id.str.startswith("miss_snow_")]
    table["in_worst_snow"] = False
    table["segment_id"] = None
    for seg in snow_segments.itertuples():
        mask = ((table.dataset == seg.dataset) & (table.drive == seg.drive)
                & (table.timestamp_ns >= seg.start_ns) & (table.timestamp_ns <= seg.end_ns))
        if table.loc[mask, "segment_id"].notna().any():
            raise AssertionError(f"overlapping snow segment {seg.segment_id}")
        table.loc[mask, "in_worst_snow"] = True
        table.loc[mask, "segment_id"] = seg.segment_id

    columns = ["dataset", "drive", "timestamp_ns", "track_id", "split", "cls", "range_m",
               "points", "detected", "hidden", "blocker_track_id", "blocker_cls",
               "blocker_range_m", "min_points", "min_points_from", "p10_points", "in_view",
               "near_m", "box_inside", "low_score", "low_same_class", "box_shared", "zero_check",
               "cause", "cause_detector_first", "cause_p10", "cause_hidden30", "cause_hidden70",
               "in_worst_snow", "segment_id"]
    table = table[columns]
    print(f"[hidden] skipped double-label blockers: {skipped_total} pairs, "
          f"{skipped_agents} agent rows")
    print(f"[min_points] sources: {table.min_points_from.value_counts().to_dict()}")
    return table


def describe_sets(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    listed = pd.read_csv(WORST / "missed_agents.csv")
    listed = listed[listed.segment_id.str.startswith("miss_snow_")]
    keys = ["dataset", "drive", "timestamp_ns", "track_id"]
    joined = listed[keys].merge(table, on=keys, how="left", validate="one_to_one", indicator=True)
    if (joined._merge != "both").any() or len(joined) != 474:
        raise AssertionError(f"snow list misses did not join: rows={len(joined)}")
    snow_list = joined.drop(columns="_merge")
    clear = table[(table.dataset == "cadc_clear") & (~table.detected)]
    all_snow = table[(table.dataset == "cadc") & (~table.detected)]
    if len(snow_list) != 474 or len(clear) != 390 or len(all_snow) != 3693:
        raise AssertionError(f"unexpected row counts {len(snow_list)}/{len(clear)}/{len(all_snow)}")
    return {"snow_list": snow_list, "clear": clear, "all_snow": all_snow}


def print_counts(sets: dict[str, pd.DataFrame], table: pd.DataFrame) -> None:
    for order, detector_first in (("cause", False), ("cause_detector_first", True)):
        for limit in HIDDEN_LIMITS:
            print(f"[causes] order={order} hidden_limit={limit}")
            for name, sub in sets.items():
                values = _cause(sub.hidden.to_numpy(), sub.points.to_numpy(),
                                sub.min_points.to_numpy(), sub.box_inside.to_numpy(),
                                sub.near_m.to_numpy(), sub.low_score.to_numpy(),
                                detector_first, limit)
                counts = pd.Series(values).value_counts().to_dict()
                row = ", ".join(f"{label}={counts.get(label, 0)}" for label in CAUSE_ORDER)
                print(f"  {name} ({len(sub)}): {row}")
    for name, sub in sets.items():
        zero = sub[sub.zero_check.notna()].zero_check.value_counts().to_dict()
        print(f"[zero_check] {name}: {zero}")
    for dataset_name, label in (("cadc", "snow"), ("cadc_clear", "clear")):
        # Detection rate by points/min_points band for agents not hidden by the blocked rule.
        free = table[(table.dataset == dataset_name) & (table.hidden < 0.5)]
        ratio = free.points.to_numpy() / free.min_points.to_numpy()
        bands = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, np.inf)]
        parts = []
        for low, high in bands:
            mask = (ratio >= low) & (ratio < high)
            rate = float(free.detected.to_numpy()[mask].mean()) if mask.any() else np.nan
            parts.append(f"[{low:g},{high:g}): n={int(mask.sum())} rate={rate:.3f}")
        print(f"[detection_bands] {label} unblocked: " + "; ".join(parts))


def scan_mode(scan_root: Path, drives: list[str]) -> None:
    agents_path = OUT / "agents.parquet"
    if not agents_path.is_file():
        raise SystemExit("run the main mode first: agents.parquet is missing")
    table = pd.read_parquet(agents_path)
    scan_out = OUT / "scan_check"
    scan_out.mkdir(parents=True, exist_ok=True)
    output_columns = ["dataset", "drive", "timestamp_ns", "track_id", "cls", "range_m", "points",
                      "hidden", "cause", "zero_check", "scan_points", "scan_points_filtered",
                      "cone_front", "cone_front_zero", "cone_behind", "front_range_median",
                      "front_labelled", "ego_near"]
    total_eq = total_rows = 0
    for entry in drives:
        if "/" not in entry:
            raise SystemExit(f"drive must be dataset/drive, got {entry!r}")
        name, drive = entry.split("/", 1)
        misses = table[(table.dataset == name) & (table.drive == drive) & (~table.detected)].copy()
        labels = SnowblindDataset(RECORDS, name, None)
        frames = {frame.timestamp_ns: frame for frame in labels.frames(drive)}
        scans = SnowblindDataset(scan_root, name, None)
        scan_frames = {frame.timestamp_ns: frame for frame in scans.frames(drive)}
        rows = []
        for row in misses.itertuples():
            stamp = int(row.timestamp_ns)
            frame = frames[stamp]
            box = next((b for b in frame.boxes if b.track_id == row.track_id), None)
            if box is None:
                raise AssertionError(f"box missing for {entry} {stamp} {row.track_id}")
            if stamp not in scan_frames:
                raise AssertionError(f"scan frame missing for {entry} {stamp}")
            raw_pts = scans.load_lidar(scan_frames[stamp])
            pts = raw_pts.astype(np.float64)
            inside = _inside(pts, box.center_lidar, box.size, box.yaw_lidar, margin=0.1)
            scan_points = int(inside.sum())
            kept = ~near_snow_mask(raw_pts)
            scan_points_filtered = int((inside & kept).sum())
            corners = _corners(box.center_lidar, box.size, box.yaw_lidar)
            az_center = np.arctan2(box.center_lidar[1], box.center_lidar[0])
            corner_az = np.arctan2(corners[:, 1], corners[:, 0])
            corner_delta = (corner_az - az_center + np.pi) % (2 * np.pi) - np.pi
            corner_elev = np.arctan2(corners[:, 2], np.hypot(corners[:, 0], corners[:, 1]))
            az = np.arctan2(pts[:, 1], pts[:, 0])
            delta = (az - az_center + np.pi) % (2 * np.pi) - np.pi
            elev = np.arctan2(pts[:, 2], np.hypot(pts[:, 0], pts[:, 1]))
            window = ((delta >= corner_delta.min()) & (delta <= corner_delta.max())
                      & (elev >= corner_elev.min()) & (elev <= corner_elev.max()))
            ranges = np.linalg.norm(pts[:, :3], axis=1)
            corner_ranges = np.linalg.norm(corners[:, :3], axis=1)
            front_mask = window & (ranges < corner_ranges.min() - 0.5)
            behind_mask = window & (ranges > corner_ranges.max() + 0.5)
            front_ranges = ranges[front_mask]
            cone_front = int(front_mask.sum())
            cone_front_zero = int((front_mask & (pts[:, 3] == 0)).sum())
            cone_behind = int(behind_mask.sum())
            front_range_median = float(np.median(front_ranges)) if cone_front else np.nan
            if cone_front:
                front_pts = pts[front_mask, :3]
                labelled = np.zeros(cone_front, dtype=bool)
                for other in frame.boxes:
                    labelled |= _inside(front_pts, other.center_lidar, other.size,
                                        other.yaw_lidar)
                front_labelled = float(labelled.mean())
                ego_near = float((front_ranges <= 3.0).mean())
            else:
                front_labelled = np.nan
                ego_near = np.nan
            rows.append({
                "dataset": name, "drive": drive, "timestamp_ns": stamp,
                "track_id": row.track_id, "cls": row.cls, "range_m": row.range_m,
                "points": row.points, "hidden": row.hidden, "cause": row.cause,
                "zero_check": row.zero_check, "scan_points": scan_points,
                "scan_points_filtered": scan_points_filtered, "cone_front": cone_front,
                "cone_front_zero": cone_front_zero, "cone_behind": cone_behind,
                "front_range_median": front_range_median, "front_labelled": front_labelled,
                "ego_near": ego_near,
            })
        out = pd.DataFrame(rows, columns=output_columns)
        path = scan_out / f"{name}_{drive.replace('/', '_')}.csv"
        out.to_csv(path, index=False)
        equal = int((out.scan_points == out.points).sum()) if len(out) else 0
        total_eq += equal
        total_rows += len(out)
        print(f"[scan] {entry}: misses={len(out)} scan_points==points {equal}/{len(out)} "
              f"-> {path.name}")
    print(f"[scan] total scan_points==points: {total_eq}/{total_rows}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan-root", type=Path, default=None)
    parser.add_argument("--drives", nargs="+", default=None)
    args = parser.parse_args()
    if args.scan_root is not None:
        if not args.drives:
            raise SystemExit("--scan-root requires --drives")
        scan_mode(args.scan_root, args.drives)
        return 0
    table = build_table()
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUT / "agents.parquet", index=False)
    sets = describe_sets(table)
    sets["snow_list"].to_csv(OUT / "snow_list_misses.csv", index=False)
    sets["clear"].to_csv(OUT / "clear_misses.csv", index=False)
    sets["all_snow"].to_csv(OUT / "all_snow_misses.csv", index=False)
    print(f"[out] {OUT / 'agents.parquet'} rows={len(table)}")
    print_counts(sets, table)
    print(f"[out] snow_list={len(sets['snow_list'])} clear={len(sets['clear'])} "
          f"all_snow={len(sets['all_snow'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
