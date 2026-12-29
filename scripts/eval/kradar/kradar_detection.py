#!/usr/bin/env python3
"""Fit BEVFusion inputs to K-Radar and score BEVFusion detections on K-Radar."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from snowblind.data.dataset import SnowblindDataset
from snowblind.detect.base import DETECTIONS_FILE, read_detections
from snowblind.detect.bevfusion.view import (
    OS2_ROW_CENTRES_DEG,
    OS2_ROWS,
    os2_row_from_elevation,
)
from snowblind.eval import kradar
from snowblind.eval.metrics import class_ap, greedy_match

DEFAULT_ROOT = "/home/kevin/data/snowblind"
CLEAR_DRIVES = (5, 9, 18)
DEFAULT_CONFIG = REPO / "configs/detector/kradar/bevfusion_l.yaml"
DEFAULT_OUT = REPO / "runs/kradar/detection"
NUSCENES_DIR = REPO / "third_party" / "mmdetection3d" / "demo" / "data" / "nuscenes"
MATCH_M = 2.0
NEAR_MISS_M = 4.0
CUTOFF_GRID = tuple(round(0.05 * step, 2) for step in range(1, 13))
QUANTILES = (0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100)


def _check_clear(drives: list[int]) -> None:
    extra = sorted(set(drives) - set(CLEAR_DRIVES))
    if extra:
        raise SystemExit(
            f"only clear drives {list(CLEAR_DRIVES)} are allowed here, got {extra}"
        )


def _processed_table(
    dataset: SnowblindDataset, table: pd.DataFrame, drives: list[int]
) -> pd.DataFrame:
    pieces = []
    for drive in drives:
        indices = [
            int(item.frame.frame_idx) for item in dataset.processed_frames(str(drive))
        ]
        part = table[(table["d"] == int(drive)) & table["k"].isin(indices)]
        pieces.append(part)
    rows = pd.concat(pieces, ignore_index=True)
    # Only ahead vehicles within 50 m are scored.
    rows = rows[(rows["x"] > 0.0) & (rows["r"] <= 50.0)].copy()
    rows["group"] = rows["cl"].map(kradar.vehicle_group)
    rows["band"] = kradar.distance_band(rows["r"].to_numpy())
    return rows


def _read_run_detections(
    runs_dir: Path, run_name: str, drives: list[int]
) -> dict[int, dict[int, dict[str, tuple[np.ndarray, np.ndarray]]]]:
    root = runs_dir / "detect" / run_name / "kradar"
    detections: dict[int, dict[int, dict[str, tuple[np.ndarray, np.ndarray]]]] = {}
    for drive in drives:
        path = root / str(drive) / DETECTIONS_FILE
        if not path.is_file():
            raise FileNotFoundError(f"detections not found: {path}")
        frames: dict[int, dict[str, tuple[list[float], list[np.ndarray]]]] = {}
        for det in read_detections(path):
            group = kradar.vehicle_group(det.cls)
            if group is None:
                continue
            scores, xy = frames.setdefault(int(det.frame_idx), {}).setdefault(group, ([], []))
            scores.append(float(det.score))
            xy.append(np.asarray(det.center_lidar[:2], dtype=np.float64))
        detections[int(drive)] = {
            frame_idx: {
                group: (
                    np.asarray(scores, dtype=np.float64),
                    np.asarray(xy, dtype=np.float64).reshape(-1, 2),
                )
                for group, (scores, xy) in groups.items()
            }
            for frame_idx, groups in frames.items()
        }
    return detections


def _frame_ground_z(points: np.ndarray) -> float | None:
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    road = (x >= 5.0) & (x <= 20.0) & (np.abs(y) <= 5.0)
    if not road.any():
        return None
    # Lowest point in each 2-degree azimuth slab rejects walls and vehicles above the road.
    azimuth = np.degrees(np.arctan2(y[road], x[road]))
    bins = np.floor(azimuth / 2.0).astype(int)
    _, inverse = np.unique(bins, return_inverse=True)
    lowest = np.full(int(inverse.max()) + 1, np.inf)
    np.minimum.at(lowest, inverse, z[road])
    if len(lowest) < 3:
        return None
    return float(np.median(lowest))


def _quantiles(values: np.ndarray) -> list[float]:
    return [float(value) for value in np.percentile(values, QUANTILES)]


def _print_quantiles(name: str, values: np.ndarray) -> None:
    parts = " ".join(
        f"p{q}={value:.3f}" for q, value in zip(QUANTILES, _quantiles(values))
    )
    print(f"{name}: {parts}")


def cmd_fit(args: argparse.Namespace) -> int:
    drives = [int(value) for value in args.drives]
    _check_clear(drives)
    root = Path(args.root)
    dataset = SnowblindDataset(root, "kradar", None)
    available = {int(drive) for drive in dataset.drives()}
    missing = [drive for drive in drives if drive not in available]
    if missing:
        raise SystemExit(f"drives not available: {missing}")

    frame_grounds: list[float] = []
    ground_by_drive: dict[int, float] = {}
    intensity_chunks: list[np.ndarray] = []
    row_counts = np.zeros(OS2_ROWS, dtype=np.int64)
    row_within = 0
    row_total = 0
    elevation_min = np.inf
    elevation_max = -np.inf
    car_bottoms: list[float] = []
    row_centers = np.asarray(OS2_ROW_CENTRES_DEG, dtype=np.float64)

    for drive in drives:
        drive_grounds: list[float] = []
        for item in dataset.processed_frames(str(drive)):
            frame = item.frame
            for box in frame.boxes:
                if (
                    kradar.vehicle_group(box.cls) == "car"
                    and box.center_lidar[0] > 0.0
                    and float(np.hypot(box.center_lidar[0], box.center_lidar[1])) <= 50.0
                ):
                    car_bottoms.append(
                        float(box.center_lidar[2] - float(box.size[2]) / 2.0)
                    )
            path = root / frame.lidar_path
            if not path.is_file():
                raise FileNotFoundError(f"lidar file not found: {path}")
            points = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
            ground = _frame_ground_z(points)
            if ground is not None:
                drive_grounds.append(ground)
                frame_grounds.append(ground)
            range_mask = np.hypot(points[:, 0], points[:, 1]) <= 50.0
            intensity_chunks.append(points[range_mask, 3].astype(np.float32))
            elevation = np.degrees(
                np.arctan2(points[:, 2], np.hypot(points[:, 0], points[:, 1]))
            )
            row = os2_row_from_elevation(elevation)
            row_counts += np.bincount(row, minlength=OS2_ROWS)
            row_within += int((np.abs(elevation - row_centers[row]) <= 0.15).sum())
            row_total += len(elevation)
            elevation_min = min(elevation_min, float(elevation.min()))
            elevation_max = max(elevation_max, float(elevation.max()))
        if not drive_grounds:
            raise SystemExit(f"no road points found on drive {drive}")
        ground_by_drive[drive] = float(np.median(drive_grounds))

    ground_median = float(np.median(frame_grounds))
    z_shift = -1.84 - ground_median
    kradar_intensity = np.concatenate(intensity_chunks)
    sample_path = min(NUSCENES_DIR.glob("*LIDAR_TOP*.pcd.bin"))
    sample = np.fromfile(sample_path, dtype=np.float32).reshape(-1, 5)
    sample = sample[np.hypot(sample[:, 0], sample[:, 1]) <= 50.0]
    nuscenes_intensity = sample[:, 3]
    kradar_median = float(np.median(kradar_intensity))
    nuscenes_median = float(np.median(nuscenes_intensity))
    if kradar_median <= 0:
        raise SystemExit("K-Radar median intensity is not positive")
    intensity_scale = nuscenes_median / kradar_median
    scaled_intensity = np.minimum(kradar_intensity * intensity_scale, 255.0)

    bottoms = np.asarray(car_bottoms, dtype=np.float64)
    in_range = float(
        ((bottoms >= -1.65) & (bottoms <= -1.30)).mean() * 100.0
    ) if len(bottoms) else float("nan")

    print(f"fit clear drives: {drives}")
    print(f"ground z per frame: median {ground_median:.3f} m over {len(frame_grounds)} frames")
    print(
        "ground z per drive: "
        + ", ".join(f"{d}={value:.3f}" for d, value in ground_by_drive.items())
    )
    print(f"z_shift = -1.84 - {ground_median:.3f} = {z_shift:.3f}")
    print(
        f"car bottoms ahead within 50 m (n={len(bottoms)}): median {np.median(bottoms):.3f} m "
        f"({-np.median(bottoms):.3f} m below lidar), "
        f"5-95% {np.percentile(bottoms, 5):.3f} to {np.percentile(bottoms, 95):.3f}, "
        f"within -1.65..-1.30 m: {in_range:.1f}%"
    )
    _print_quantiles("nuscenes intensity", nuscenes_intensity)
    _print_quantiles("kradar intensity", kradar_intensity)
    print(
        f"intensity medians: kradar {kradar_median:.4f}, nuscenes {nuscenes_median:.4f}, "
        f"intensity_scale {intensity_scale:.6f} (clip 255)"
    )
    _print_quantiles("kradar intensity scaled+clipped", scaled_intensity)
    occupied = int((row_counts > 0).sum())
    print(
        f"height angle rows: {occupied}/{OS2_ROWS} occupied, range "
        f"{elevation_min:.3f} to {elevation_max:.3f} deg, "
        f"{row_within / max(row_total, 1) * 100.0:.1f}% within 0.15 deg of row centres"
    )
    for start in range(0, OS2_ROWS, 8):
        values = " ".join(
            f"{index}:{int(row_counts[index])}"
            for index in range(start, min(start + 8, OS2_ROWS))
        )
        print(f"row counts {start:02d}-{min(start + 7, OS2_ROWS - 1):02d}: {values}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "drives": drives,
        "frames_ground": len(frame_grounds),
        "ground_z_median": ground_median,
        "ground_by_drive": {str(k): v for k, v in ground_by_drive.items()},
        "z_shift": z_shift,
        "car_bottoms": {
            "n": len(bottoms),
            "median": float(np.median(bottoms)) if len(bottoms) else None,
            "in_range_pct": in_range,
        },
        "intensity": {
            "sample": str(sample_path),
            "kradar_median": kradar_median,
            "nuscenes_median": nuscenes_median,
            "intensity_scale": intensity_scale,
            "quantiles": list(QUANTILES),
            "kradar": _quantiles(kradar_intensity),
            "kradar_scaled_clipped": _quantiles(scaled_intensity),
            "nuscenes": _quantiles(nuscenes_intensity),
        },
        "rows": {
            "occupied": occupied,
            "counts": [int(value) for value in row_counts],
            "centres_deg": [float(value) for value in row_centers],
            "within_centre_pct": row_within / max(row_total, 1) * 100.0,
        },
    }
    (out_dir / "fit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {out_dir / 'fit.json'}")
    return 0


def _car_ap(
    detections: dict[int, dict[int, dict[str, tuple[np.ndarray, np.ndarray]]]],
    table: pd.DataFrame,
) -> float:
    gt_frames: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    for row in table[table["group"] == "car"].itertuples(index=False):
        key = (int(row.d), int(row.k))
        gt_frames.setdefault(key, {}).setdefault("Car", []).append([row.x, row.y])
    det_frames: dict[tuple[int, int], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for drive, frames in detections.items():
        for frame_idx, groups in frames.items():
            det = groups.get("car")
            if det is None:
                continue
            scores, xy = det
            keep = (xy[:, 0] > 0.0) & (np.hypot(xy[:, 0], xy[:, 1]) <= 50.0)
            if keep.any():
                det_frames[(int(drive), int(frame_idx))] = {
                    "Car": (scores[keep], xy[keep])
                }
    gt = {
        key: {name: np.asarray(xy, dtype=np.float64) for name, xy in value.items()}
        for key, value in gt_frames.items()
    }
    return class_ap(
        det_frames, gt, thresholds=(MATCH_M,), classes=("Car",)
    )["Car"][MATCH_M]


def _f1_at(
    detections: dict[int, dict[int, dict[str, tuple[np.ndarray, np.ndarray]]]],
    table: pd.DataFrame,
    cutoff: float,
) -> tuple[int, int, int, float]:
    gt_frames: dict[tuple[int, int], dict[str, list[list[float]]]] = {}
    for row in table.itertuples(index=False):
        gt_frames.setdefault((int(row.d), int(row.k)), {}).setdefault(
            row.group, []
        ).append([row.x, row.y])
    keys = set(gt_frames)
    for drive, frames in detections.items():
        for frame_idx in frames:
            keys.add((int(drive), int(frame_idx)))
    tp = fp = fn = 0
    for drive, frame_idx in keys:
        gt_groups = gt_frames.get((drive, frame_idx), {})
        det_groups = detections.get(drive, {}).get(frame_idx, {})
        for group in kradar.VEHICLE_GROUPS:
            gt_xy = np.asarray(gt_groups.get(group, []), dtype=np.float64).reshape(-1, 2)
            det = det_groups.get(group)
            det_xy = np.zeros((0, 2), dtype=np.float64)
            if det is not None:
                scores, xy = det
                keep = (
                    (scores >= cutoff)
                    & (xy[:, 0] > 0.0)
                    & (np.hypot(xy[:, 0], xy[:, 1]) <= 50.0)
                )
                det_xy = xy[keep]
            matched = len(greedy_match(gt_xy, det_xy, MATCH_M))
            tp += matched
            fp += len(det_xy) - matched
            fn += len(gt_xy) - matched
    denom = 2 * tp + fp + fn
    f1 = 2 * tp / denom if denom else 0.0
    return tp, fp, fn, float(f1)


def _write_fitted_config(
    path: Path, values: dict[str, float | int], today: str, drives: list[int]
) -> None:
    replacements = {
        "z_shift": str(float(values["z_shift"])),
        "intensity_scale": str(float(values["intensity_scale"])),
        "row_step": str(int(values["row_step"])),
        "score_cutoff": str(float(values["score_cutoff"])),
        "fitted_on": f'"{today}"',
    }
    seen = set()
    lines = []
    for line in path.read_text().splitlines():
        key = line.split(":", 1)[0].strip()
        if ":" in line and key in replacements:
            lines.append(f"{key}: {replacements[key]}")
            seen.add(key)
        elif line.startswith("# Fitted on clear drives"):
            drive_list = ", ".join(str(drive) for drive in drives)
            lines.append(
                f"# Fitted on clear drives {drive_list} by scripts/eval/kradar/kradar_detection.py "
                f"on {today}."
            )
        else:
            lines.append(line)
    missing = sorted(set(replacements) - seen)
    if missing:
        raise ValueError(f"{path} has no config keys {missing}")
    path.write_text("\n".join(lines) + "\n")


def cmd_choose(args: argparse.Namespace) -> int:
    root = Path(args.root)
    runs_dir = Path(args.runs_dir)
    fit_path = Path(args.fit_json)
    if not fit_path.is_file():
        raise SystemExit(f"fit output not found: {fit_path} (run fit first)")
    fit = json.loads(fit_path.read_text())
    drives = [int(drive) for drive in fit["drives"]]
    _check_clear(drives)
    dataset = SnowblindDataset(root, "kradar", None)
    table = _processed_table(
        dataset, kradar.load_state_table(), drives
    )
    det1 = _read_run_detections(runs_dir, args.run_step1, drives)
    det2 = _read_run_detections(runs_dir, args.run_step2, drives)
    ap1 = _car_ap(det1, table)
    ap2 = _car_ap(det2, table)
    row_step = 2 if ap2 > ap1 + 0.01 else 1
    chosen = det2 if row_step == 2 else det1
    print(f"car AP at 2 m (clear drives {drives}): row_step 1 {ap1:.4f}, row_step 2 {ap2:.4f}")
    print(f"chosen row_step: {row_step}")
    rows = []
    for cutoff in CUTOFF_GRID:
        tp, fp, fn, f1 = _f1_at(chosen, table, cutoff)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        rows.append(
            {
                "cutoff": cutoff,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    grid = pd.DataFrame(rows)
    print(grid.round(4).to_string(index=False))
    best = grid.loc[grid["f1"].idxmax()]
    score_cutoff = float(best["cutoff"])
    print(f"chosen score_cutoff: {score_cutoff:.2f} (F1 {best['f1']:.4f})")

    config_path = Path(args.config)
    today = date.today().isoformat()
    values = {
        "z_shift": fit["z_shift"],
        "intensity_scale": fit["intensity"]["intensity_scale"],
        "row_step": row_step,
        "score_cutoff": score_cutoff,
    }
    paths = [config_path]
    filter_off = config_path.parent / "filter_off" / config_path.name
    if filter_off.is_file():
        paths.append(filter_off)
    for path in paths:
        _write_fitted_config(path, values, today, drives)
        print(f"wrote fitted config: {path}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid.to_csv(out_dir / "choose_cutoff_grid.csv", index=False)
    (out_dir / "choose.json").write_text(
        json.dumps(
            {
                "drives": drives,
                "car_ap_row_step1": ap1,
                "car_ap_row_step2": ap2,
                "row_step": row_step,
                "score_cutoff": score_cutoff,
                "fitted_on": today,
                **values,
            },
            indent=2,
        )
        + "\n"
    )
    return 0


def _resolve_cutoff(config_path: Path, override: float | None) -> float:
    if override is not None:
        return float(override)
    config = yaml.safe_load(Path(config_path).read_text()) or {}
    value = config.get("score_cutoff")
    if value is None:
        raise SystemExit(
            f"{config_path} has no score_cutoff; run choose or pass --cutoff"
        )
    return float(value)


def cmd_usable(args: argparse.Namespace) -> int:
    drives = [int(value) for value in args.drives]
    _check_clear(drives)
    cutoff = _resolve_cutoff(Path(args.config), args.cutoff)
    root = Path(args.root)
    dataset = SnowblindDataset(root, "kradar", None)
    table = _processed_table(
        dataset, kradar.load_state_table(), drives
    )
    vehicles = table[
        (table["group"] == "car") & (table["st"] == "seen") & (table["r"] < 30.0)
    ].reset_index(drop=True)
    detections = _read_run_detections(Path(args.runs_dir), args.run, drives)
    matched = np.zeros(len(vehicles), dtype=bool)
    for (drive, frame_idx), group in vehicles.groupby(["d", "k"]):
        index = group.index
        det = detections.get(int(drive), {}).get(int(frame_idx), {}).get("car")
        if det is None:
            continue
        scores, xy = det
        xy = xy[scores >= cutoff]
        if not len(xy):
            continue
        gt_xy = group[["x", "y"]].to_numpy(dtype=np.float64)
        distances = np.linalg.norm(gt_xy[:, None, :] - xy[None, :, :], axis=2)
        matched[index] = distances.min(axis=1) <= MATCH_M
    vehicles["matched"] = matched
    share = float(matched.mean() * 100.0) if len(matched) else float("nan")
    print(
        f"usable: {share:.1f}% of {len(vehicles)} seen car vehicle-frames "
        f"(r < 30 m, clear drives {drives}) have a car box >= {cutoff:.2f} within 2 m"
    )
    print(f"limit 60%: {'PASS' if share >= 60.0 else 'FAIL'}")
    by_drive = (
        vehicles.groupby("d")
        .agg(vehicle_frames=("matched", "size"), vehicles=("tid", "nunique"),
             matched=("matched", "sum"))
        .reset_index()
    )
    by_drive["share_pct"] = by_drive["matched"] / by_drive["vehicle_frames"] * 100.0
    print("per drive:")
    print(by_drive.round(1).to_string(index=False))
    by_vehicle = (
        vehicles.groupby(["d", "tid"])
        .agg(vehicle_frames=("matched", "size"), matched=("matched", "sum"))
        .reset_index()
    )
    by_vehicle["share_pct"] = (
        by_vehicle["matched"] / by_vehicle["vehicle_frames"] * 100.0
    )
    print("per vehicle:")
    print(by_vehicle.round(1).to_string(index=False))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_drive.to_csv(out_dir / "usable_by_drive.csv", index=False)
    by_vehicle.to_csv(out_dir / "usable_by_vehicle.csv", index=False)
    (out_dir / "usable.json").write_text(
        json.dumps(
            {
                "drives": drives,
                "cutoff": cutoff,
                "vehicle_frames": len(vehicles),
                "matched": int(matched.sum()),
                "share_pct": share,
                "limit_pct": 60.0,
                "pass": bool(share >= 60.0),
            },
            indent=2,
        )
        + "\n"
    )
    return 0


def _score_flags(
    table: pd.DataFrame,
    detections: dict[int, dict[int, dict[str, tuple[np.ndarray, np.ndarray]]]],
    cutoff: float,
) -> pd.DataFrame:
    out = table.reset_index(drop=True).copy()
    out["missed"] = True
    out["missed_one_to_one"] = True
    out["near_miss"] = False
    for (drive, frame_idx), group in out.groupby(["d", "k"], sort=False):
        frame_dets = detections.get(int(drive), {}).get(int(frame_idx), {})
        for name, rows in group.groupby("group", sort=False):
            det = frame_dets.get(name)
            if det is None:
                continue
            scores, xy = det
            xy = xy[scores >= cutoff]
            if not len(xy):
                continue
            gt_xy = rows[["x", "y"]].to_numpy(dtype=np.float64)
            distances = np.linalg.norm(gt_xy[:, None, :] - xy[None, :, :], axis=2)
            nearest = distances.min(axis=1)
            hit = nearest <= MATCH_M
            out.loc[rows.index[hit], "missed"] = False
            out.loc[rows.index[(~hit) & (nearest <= NEAR_MISS_M)], "near_miss"] = True
            matched_indices = [gt_index for gt_index, _ in greedy_match(gt_xy, xy, MATCH_M)]
            out.loc[rows.index[matched_indices], "missed_one_to_one"] = False
    return out


def _long_missed_vehicles(
    table: pd.DataFrame,
    positions: dict[tuple[int, int], int],
    min_run: int = 4,
) -> dict:
    snow = table[table["d"].map(kradar.is_snow)].copy()
    snow["pos"] = [
        positions[(int(drive), int(frame_idx))]
        for drive, frame_idx in zip(snow["d"], snow["k"])
    ]
    rows = []
    for (drive, tid), group in snow.groupby(["d", "tid"], sort=True):
        ordered = group.sort_values("pos")
        positions_run = ordered["pos"].to_numpy()
        missed = ordered["missed"].to_numpy(dtype=bool)
        best = 0
        best_start = None
        current = 0
        current_start = None
        previous = None
        for position, is_missed in zip(positions_run, missed):
            if is_missed and (current == 0 or position == previous + 1):
                if current == 0:
                    current_start = int(position)
                current += 1
            elif is_missed:
                current = 1
                current_start = int(position)
            else:
                current = 0
            if current > best:
                best = current
                best_start = current_start
            previous = position
        if best >= min_run:
            rows.append(
                {
                    "d": int(drive),
                    "tid": int(tid),
                    "cl": str(ordered["cl"].iloc[0]),
                    "storm": kradar.storm(int(drive)),
                    "start_pos": best_start,
                    "length": best,
                }
            )
    frame = pd.DataFrame(rows, columns=["d", "tid", "cl", "storm", "start_pos", "length"])
    drives = sorted(int(drive) for drive in frame["d"].unique())
    storms = sorted({kradar.storm(drive) for drive in drives} - {None})
    return {
        "vehicles": len(frame),
        "drives": drives,
        "n_drives": len(drives),
        "storms": storms,
        "rows": frame,
    }


def _limit2_pass(result: dict) -> bool:
    return (
        result["vehicles"] >= 8
        and result["n_drives"] >= 4
        and {"2022-02-14", "2022-03-18"}.issubset(set(result["storms"]))
    )


def _rate_table(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for key, group in table.groupby(columns, sort=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = {name: value for name, value in zip(columns, key)}
        row["vehicle_frames"] = len(group)
        row["vehicles"] = int(group.groupby(["d", "tid"]).ngroups)
        row["missed_pct"] = float(group["missed"].mean() * 100.0)
        row["one_to_one_pct"] = float(group["missed_one_to_one"].mean() * 100.0)
        row["near_miss_pct"] = float(group["near_miss"].mean() * 100.0)
        rows.append(row)
    return pd.DataFrame(rows)


def cmd_score(args: argparse.Namespace) -> int:
    cutoff = _resolve_cutoff(Path(args.config), args.cutoff)
    root = Path(args.root)
    runs_dir = Path(args.runs_dir)
    dataset = SnowblindDataset(root, "kradar", None)
    drives = sorted(int(drive) for drive in kradar.ALL_DRIVES)
    available = {int(drive) for drive in dataset.drives()}
    missing = [drive for drive in drives if drive not in available]
    if missing:
        raise SystemExit(f"drives not available: {missing}")
    table = _processed_table(dataset, kradar.load_state_table(), drives)
    detections = _read_run_detections(runs_dir, args.run, drives)
    positions = {
        (int(drive), int(item.frame.frame_idx)): position
        for drive in drives
        for position, item in enumerate(dataset.processed_frames(str(drive)))
    }

    scored = _score_flags(table, detections, cutoff)
    overall_missed = float(scored["missed"].mean() * 100.0)
    overall_one = float(scored["missed_one_to_one"].mean() * 100.0)
    near_pct = float(scored["near_miss"].mean() * 100.0)
    print(f"score run {args.run}: {len(scored)} vehicle-frames, cutoff {cutoff:.2f}")
    print(
        f"overall missed: {overall_missed:.2f}% (one-to-one {overall_one:.2f}%), "
        f"missed with a box 2-4 m off: {near_pct:.2f}% of vehicle-frames "
        f"({float(scored['near_miss'].sum())})"
    )

    cells = kradar.cell_gap(scored, "missed")
    boot = kradar.drive_bootstrap(scored, "missed")
    cells_one = kradar.cell_gap(scored, "missed_one_to_one")
    no5758 = scored[~scored["d"].isin([57, 58])]
    cells_no = kradar.cell_gap(no5758, "missed")
    boot_no = kradar.drive_bootstrap(no5758, "missed")
    merged_boot = kradar.drive_bootstrap(
        scored, "missed", groups={57: 56, 58: 56, 29: 28}
    )
    limit1 = bool(cells["gap"] >= 20.0 and boot["low"] > 0.0)
    print(
        f"limit 1 cell gap: snow {cells['snow']:.1f}%, clear {cells['clear']:.1f}%, "
        f"gap {cells['gap']:.1f} pts, 95% range {boot['low']:.1f} to {boot['high']:.1f} "
        f"-> {'PASS' if limit1 else 'FAIL'}"
    )
    print(
        f"one-to-one cell gap: snow {cells_one['snow']:.1f}%, clear {cells_one['clear']:.1f}%, "
        f"gap {cells_one['gap']:.1f} pts"
    )
    print(
        f"without 57 and 58: gap {cells_no['gap']:.1f} pts, 95% range "
        f"{boot_no['low']:.1f} to {boot_no['high']:.1f}"
    )
    print(
        f"merged drives (56+57+58, 28+29): 95% range "
        f"{merged_boot['low']:.1f} to {merged_boot['high']:.1f}"
    )

    limit2 = _long_missed_vehicles(scored, positions)
    limit2_no = _long_missed_vehicles(no5758, positions)
    print(
        f"limit 2: {limit2['vehicles']} snow vehicles missed for 4 processed frames in a row "
        f"in {limit2['n_drives']} drives {limit2['drives']}, storms {limit2['storms']} "
        f"-> {'PASS' if _limit2_pass(limit2) else 'FAIL'}"
    )
    print(
        f"without 57 and 58: {limit2_no['vehicles']} vehicles in {limit2_no['n_drives']} drives "
        f"{limit2_no['drives']}, storms {limit2_no['storms']} "
        f"-> {'PASS' if _limit2_pass(limit2_no) else 'FAIL'}"
    )
    if len(limit2["rows"]):
        print("limit 2 vehicles:")
        print(limit2["rows"].to_string(index=False))

    reports = {
        "state": _rate_table(scored, ["st"]),
        "class": _rate_table(scored, ["cl"]),
        "band": _rate_table(scored, ["band"]),
        "drive": _rate_table(scored, ["d", "wx"]),
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, frame in reports.items():
        print(f"miss rates by {key}:")
        print(frame.round(1).to_string(index=False))
        frame.to_csv(out_dir / f"score_by_{key}.csv", index=False)

    cutoff_rows = []
    cutoffs = sorted({cutoff, 0.05, 0.1, 0.2, 0.3})
    for value in cutoffs:
        try_cut = scored if value == cutoff else _score_flags(table, detections, value)
        cells_try = kradar.cell_gap(try_cut, "missed")
        boot_try = kradar.drive_bootstrap(try_cut, "missed")
        cells_try_no = kradar.cell_gap(
            try_cut[~try_cut["d"].isin([57, 58])], "missed"
        )
        l2 = _long_missed_vehicles(try_cut, positions)
        cutoff_rows.append(
            {
                "cutoff": value,
                "missed_pct": float(try_cut["missed"].mean() * 100.0),
                "one_to_one_pct": float(try_cut["missed_one_to_one"].mean() * 100.0),
                "snow_pct": cells_try["snow"],
                "clear_pct": cells_try["clear"],
                "gap": cells_try["gap"],
                "low": boot_try["low"],
                "high": boot_try["high"],
                "gap_no5758": cells_try_no["gap"],
                "limit1_pass": bool(cells_try["gap"] >= 20.0 and boot_try["low"] > 0.0),
                "limit2_vehicles": l2["vehicles"],
                "limit2_drives": l2["n_drives"],
                "limit2_pass": _limit2_pass(l2),
            }
        )
    cutoff_table = pd.DataFrame(cutoff_rows)
    print("cutoff sensitivity:")
    display = cutoff_table.copy()
    for column in display.columns:
        if column != "cutoff" and display[column].dtype != bool:
            display[column] = display[column].round(1)
    display["cutoff"] = display["cutoff"].map(lambda value: f"{value:.2f}")
    print(display.to_string(index=False))
    cutoff_table.to_csv(out_dir / "score_cutoffs.csv", index=False)

    columns = [
        "d", "k", "tid", "cl", "group", "r", "band", "x", "y", "st",
        "missed", "missed_one_to_one", "near_miss",
    ]
    scored[columns].to_csv(out_dir / "score_misses.csv.gz", index=False)
    summary = {
        "run": args.run,
        "cutoff": cutoff,
        "vehicle_frames": len(scored),
        "overall_missed_pct": overall_missed,
        "overall_one_to_one_pct": overall_one,
        "near_miss_pct": near_pct,
        "cell_gap": cells,
        "bootstrap": boot,
        "cell_gap_one_to_one": cells_one,
        "no_57_58": {"cell_gap": cells_no, "bootstrap": boot_no, "limit2": {k: v for k, v in limit2_no.items() if k != "rows"}},
        "merged_bootstrap": merged_boot,
        "limit1_pass": limit1,
        "limit2": {k: v for k, v in limit2.items() if k != "rows"},
        "limit2_pass": _limit2_pass(limit2),
    }
    (out_dir / "score.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote tables to {out_dir}")
    return 0


def _add_common(parser: argparse.ArgumentParser, drives: bool = False) -> None:
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    if drives:
        parser.add_argument("--drives", nargs="+", default=[str(d) for d in CLEAR_DRIVES])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    fit = subparsers.add_parser("fit", help="fit z shift, intensity scale and row angle check")
    _add_common(fit, drives=True)
    fit.set_defaults(func=cmd_fit)

    choose = subparsers.add_parser("choose", help="choose row_step and score cutoff")
    _add_common(choose)
    choose.add_argument("--runs-dir", default=str(REPO / "runs"))
    choose.add_argument("--run-step1", required=True)
    choose.add_argument("--run-step2", required=True)
    choose.add_argument("--fit-json", default=str(DEFAULT_OUT / "fit.json"))
    choose.add_argument("--config", default=str(DEFAULT_CONFIG))
    choose.set_defaults(func=cmd_choose)

    usable = subparsers.add_parser("usable", help="check clear-drive car usability")
    _add_common(usable, drives=True)
    usable.add_argument("--runs-dir", default=str(REPO / "runs"))
    usable.add_argument("--run", required=True)
    usable.add_argument("--config", default=str(DEFAULT_CONFIG))
    usable.add_argument("--cutoff", type=float, default=None)
    usable.set_defaults(func=cmd_usable)

    score = subparsers.add_parser("score", help="score detection misses and limits")
    _add_common(score)
    score.add_argument("--runs-dir", default=str(REPO / "runs"))
    score.add_argument("--run", required=True)
    score.add_argument("--config", default=str(DEFAULT_CONFIG))
    score.add_argument("--cutoff", type=float, default=None)
    score.set_defaults(func=cmd_score)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
