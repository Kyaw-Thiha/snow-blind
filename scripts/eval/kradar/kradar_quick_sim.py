#!/usr/bin/env python3
"""Test 3: replay real beam loss onto clear frames and compare detector failure models."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

# The laptop is shared; keep BLAS thread pools small unless the caller set them.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "2")

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from snowblind.data import kradar_beams as beams
from snowblind.data.dataset import SnowblindDataset
from snowblind.detect.base import DETECTIONS_FILE, read_detections
from snowblind.eval import kradar

ROOT = Path("/home/kevin/data/snowblind")
OUT = REPO / "runs/kradar/quick/test3"
CONFIG_PATH = REPO / "configs/detector/kradar/bevfusion_l.yaml"
SCORE_MISSES = REPO / "runs/kradar/detection/score_misses.csv.gz"
REAL_DETECTIONS = REPO / "runs/detect/kradar_real"

CLEAR_DRIVES = (5, 9, 18)
COVERED_DRIVES = (51, 52, 53, 57, 58)
COPIES = ("replayed", "random", "sector", "patches")
SEED = 20261228
MATCH_M = 2.0
CUTOFF = 0.15
NUM_SWEEPS = 4
EMPTY_AHEAD_MIN = 0.40
SPAN = beams.N_ROWS * beams.N_COLS


def _load_points(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.float32).reshape(-1, 4)


def _processed_views(dataset: SnowblindDataset, drive: int):
    """Processed frames and the views the detector builds for them."""
    from snowblind.detect.bevfusion.mmdet3d_dataset import raw_frames_from_context
    from snowblind.detect.bevfusion.view import build_views

    processed = dataset.processed_frames(str(drive))
    raw = raw_frames_from_context(SimpleNamespace(frames=processed))
    views = build_views(
        dataset.drive_info(str(drive)),
        raw,
        [item.frame for item in processed],
        num_sweeps=NUM_SWEEPS,
    )
    return processed, views


def _eligible_sources(dataset: SnowblindDataset, plan_dir: Path, force: bool) -> pd.DataFrame:
    path = plan_dir / "eligible_sources.parquet"
    if path.is_file() and not force:
        return pd.read_parquet(path)
    records = []
    for drive in COVERED_DRIVES:
        processed = dataset.processed_frames(str(drive))
        for pos, item in enumerate(processed):
            if len(item.sweeps) < NUM_SWEEPS:
                continue
            points = _load_points(ROOT / item.frame.lidar_path)
            value = beams.empty_share(beams.beam_grid(points), 0.0, 45.0)
            if value <= EMPTY_AHEAD_MIN:
                continue
            # Age 0 is the keyframe, age j is the j-th preceding frame.
            paths = [item.frame.lidar_path] + [
                sweep.frame.lidar_path for sweep in reversed(item.sweeps)
            ]
            records.append(
                {
                    "d": drive,
                    "frame_idx": int(item.frame.frame_idx),
                    "pos": pos,
                    "empty45": value,
                    **{f"path{age}": value for age, value in enumerate(paths)},
                }
            )
    table = pd.DataFrame(records)
    plan_dir.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    return table


def _random_mask(
    rows: np.ndarray, cols: np.ndarray, n_points: int, share: float, seed: int
) -> np.ndarray:
    """Scattered returned cells removing about `share` of the points, as a flat bool mask."""
    flat = np.zeros(SPAN, dtype=bool)
    if share <= 0.0 or n_points == 0:
        return flat
    if share >= 1.0:
        flat[:] = True
        return flat
    index = rows * beams.N_COLS + cols
    counts = np.bincount(index, minlength=SPAN)
    occupied = np.flatnonzero(counts)
    order = np.random.default_rng(seed).permutation(len(occupied))
    cumulative = np.cumsum(counts[occupied[order]])
    target = share * n_points
    after = int(np.searchsorted(cumulative, target))
    before = max(after - 1, 0)
    chosen = after if abs(cumulative[min(after, len(cumulative) - 1)] - target) < abs(
        cumulative[before] - target
    ) else before
    flat[occupied[order[: chosen + 1]]] = True
    return flat


def _sector_mask(column_counts: np.ndarray, share: float, rng: np.random.Generator) -> np.ndarray:
    """Solid azimuth blocks on all beam rows, tuned to remove `share` of keyframe points."""
    mask = np.zeros(beams.N_COLS, dtype=bool)
    total = float(column_counts.sum())
    if share <= 0.0 or total <= 0.0:
        return mask
    if share >= 1.0:
        mask[:] = True
        return mask
    target = share * total
    width = round(share * beams.N_COLS)
    block_count = int(rng.integers(1, 5))
    block_count = max(1, min(block_count, width)) if width else 1
    widths = rng.multinomial(max(width - block_count, 0), [1.0 / block_count] * block_count) + 1
    gaps = rng.multinomial(beams.N_COLS - width, [1.0 / (block_count + 1)] * (block_count + 1))
    cursor = int(gaps[0])
    for block_width, gap in zip(widths, gaps[1:]):
        end = cursor + int(block_width)
        mask[np.arange(cursor, min(end, beams.N_COLS)) % beams.N_COLS] = True
        cursor = end + int(gap)
    # Shift block edges one column at a time towards the exact weighted share.
    for _ in range(500):
        removed = float(column_counts[mask].sum())
        if abs(removed - target) <= 0.5 * max(float(column_counts[column_counts > 0].min()), 1.0):
            break
        edges = np.flatnonzero(mask[1:] != mask[:-1]) + 1
        if len(edges) == 0:
            break
        if removed < target:
            # Grow a block at its boundary.
            candidates = []
            for edge in edges:
                for col in (edge - 1, edge):
                    col %= beams.N_COLS
                    if not mask[col] and column_counts[col] > 0:
                        candidates.append(col)
            if not candidates:
                break
            best = max(candidates, key=lambda col: column_counts[col])
            mask[best] = True
        else:
            boundary = []
            for edge in edges:
                for col in (edge - 1, edge):
                    col %= beams.N_COLS
                    if mask[col]:
                        boundary.append(col)
            if not boundary:
                break
            best = min(set(boundary), key=lambda col: column_counts[col])
            mask[best] = False
    return np.tile(mask, (beams.N_ROWS, 1))


def _patch_mask(cell_counts: np.ndarray, share: float, rng: np.random.Generator) -> np.ndarray:
    """Irregular row x azimuth blobs, chosen by thresholding a smooth random field."""
    flat_counts = cell_counts.ravel()
    target = share * float(flat_counts.sum())
    if share <= 0.0 or target <= 0.0:
        return np.zeros((beams.N_ROWS, beams.N_COLS), dtype=bool)
    if share >= 1.0:
        return np.ones((beams.N_ROWS, beams.N_COLS), dtype=bool)
    coarse_rows, coarse_cols = 10, 96
    coarse = rng.standard_normal((coarse_rows, coarse_cols))
    row_pos = np.linspace(0, coarse_rows - 1, beams.N_ROWS)
    col_pos = np.linspace(0, coarse_cols, beams.N_COLS, endpoint=False)
    r0 = np.floor(row_pos).astype(int)
    r1 = np.minimum(r0 + 1, coarse_rows - 1)
    fr = (row_pos - r0)[:, None]
    c0 = np.floor(col_pos).astype(int)
    c1 = (c0 + 1) % coarse_cols
    fc = (col_pos - c0)[None, :]
    field = (
        coarse[r0[:, None], c0[None, :]] * (1 - fr) * (1 - fc)
        + coarse[r0[:, None], c1[None, :]] * (1 - fr) * fc
        + coarse[r1[:, None], c0[None, :]] * fr * (1 - fc)
        + coarse[r1[:, None], c1[None, :]] * fr * fc
    )
    occupied = np.flatnonzero(flat_counts)
    order = occupied[np.argsort(-field.ravel()[occupied])]
    cumulative = np.cumsum(flat_counts[order])
    after = int(np.searchsorted(cumulative, target))
    before = max(after - 1, 0)
    if after >= len(order):
        chosen = order
    else:
        count = after + 1 if abs(cumulative[after] - target) < abs(
            cumulative[before] - target
        ) else before + 1
        chosen = order[:count]
    mask = np.zeros(SPAN, dtype=bool)
    mask[chosen] = True
    return mask.reshape(beams.N_ROWS, beams.N_COLS)


def cmd_plan(args: argparse.Namespace) -> int:
    plan_dir = OUT / "plan"
    plan_dir.mkdir(parents=True, exist_ok=True)
    dataset = SnowblindDataset(ROOT, "kradar", None)
    eligible = _eligible_sources(dataset, plan_dir, args.force)
    by_drive = {
        drive: eligible[eligible["d"] == drive].reset_index(drop=True)
        for drive in COVERED_DRIVES
    }
    for drive in COVERED_DRIVES:
        if by_drive[drive].empty:
            raise SystemExit(f"no eligible covered frames in drive {drive}")
    rng = np.random.default_rng(SEED)
    counter = 0
    for drive in CLEAR_DRIVES:
        _, views = _processed_views(dataset, drive)
        n_views = len(views)
        frame_idx = np.zeros(n_views, dtype=np.int64)
        source_drive = np.zeros(n_views, dtype=np.int64)
        source_frame_idx = np.zeros(n_views, dtype=np.int64)
        clear_paths = [[""] * (NUM_SWEEPS + 1) for _ in range(n_views)]
        source_paths = [[""] * (NUM_SWEEPS + 1) for _ in range(n_views)]
        shares = np.full((n_views, NUM_SWEEPS + 1), np.nan)
        seeds = np.zeros((n_views, NUM_SWEEPS + 1), dtype=np.uint64)
        sector_bits = np.zeros((n_views, SPAN // 8), dtype=np.uint8)
        patch_bits = np.zeros((n_views, SPAN // 8), dtype=np.uint8)

        for vi, view in enumerate(views):
            frame_idx[vi] = int(view.frame_idx)
            clear_paths[vi][0] = view.lidar_path
            for age, sweep in enumerate(reversed(view.sweeps), start=1):
                clear_paths[vi][age] = sweep.lidar_path
            sd = COVERED_DRIVES[counter % len(COVERED_DRIVES)]
            counter += 1
            candidates = by_drive[sd]
            pick = candidates.iloc[int(rng.integers(len(candidates)))]
            source_drive[vi] = sd
            source_frame_idx[vi] = int(pick["frame_idx"])
            for age in range(NUM_SWEEPS + 1):
                source_paths[vi][age] = str(pick[f"path{age}"])

            key_points = _load_points(ROOT / clear_paths[vi][0])
            key_rows, key_cols = beams.cell_index(key_points)
            counts = np.bincount(
                key_rows * beams.N_COLS + key_cols, minlength=SPAN
            ).reshape(beams.N_ROWS, beams.N_COLS)
            for age in range(NUM_SWEEPS + 1):
                if not clear_paths[vi][age]:
                    continue
                points = _load_points(ROOT / clear_paths[vi][age])
                source = _load_points(ROOT / source_paths[vi][age])
                source_grid = beams.beam_grid(source)
                r_idx, c_idx = beams.cell_index(points)
                shares[vi, age] = float((~source_grid[r_idx, c_idx]).mean())
            view_rng = np.random.default_rng((SEED, drive, int(view.frame_idx), 7))
            seeds[vi] = view_rng.integers(0, 2**63 - 1, size=NUM_SWEEPS + 1, dtype=np.uint64)
            sector = _sector_mask(counts.sum(axis=0), shares[vi, 0], view_rng)
            patches = _patch_mask(counts, shares[vi, 0], view_rng)
            sector_bits[vi] = np.packbits(sector.ravel())
            patch_bits[vi] = np.packbits(patches.ravel())

        clear_width = max(len(p) for row in clear_paths for p in row)
        source_width = max(len(p) for row in source_paths for p in row)
        out = plan_dir / f"plan_{drive}.npz"
        np.savez_compressed(
            out,
            frame_idx=frame_idx,
            source_drive=source_drive,
            source_frame_idx=source_frame_idx,
            clear_paths=np.asarray(clear_paths, dtype=f"<U{clear_width}"),
            source_paths=np.asarray(source_paths, dtype=f"<U{source_width}"),
            shares=shares,
            seeds=seeds,
            sector_bits=sector_bits,
            patch_bits=patch_bits,
        )
        print(
            f"plan drive {drive}: {n_views} views, keyframe removal share "
            f"median {np.nanmedian(shares[:, 0]):.3f} "
            f"range {np.nanmin(shares[:, 0]):.3f}-{np.nanmax(shares[:, 0]):.3f}",
            flush=True,
        )
    return 0


class _Modifier:
    """Build modified raw scans in memory from a drive plan."""

    def __init__(self, plan: dict, copy: str):
        self.plan = plan
        self.copy = copy
        self._unpacked: dict[int, np.ndarray] = {}

    def _mask(self, view_index: int) -> np.ndarray:
        mask = self._unpacked.get(view_index)
        if mask is None:
            key = "sector_bits" if self.copy == "sector" else "patch_bits"
            mask = np.unpackbits(self.plan[key][view_index]).astype(bool)
            self._unpacked[view_index] = mask
        return mask

    def raw(self, view_index: int, age: int, original: np.ndarray) -> np.ndarray:
        if self.copy == "replayed":
            source_rel = str(self.plan["source_paths"][view_index, age])
            source_grid = beams.beam_grid(_load_points(ROOT / source_rel))
            rows, cols = beams.cell_index(original)
            return original[source_grid[rows, cols]]
        rows, cols = beams.cell_index(original)
        if self.copy == "random":
            mask = _random_mask(
                rows,
                cols,
                len(original),
                float(self.plan["shares"][view_index, age]),
                int(self.plan["seeds"][view_index, age]),
            )
            return original[~mask[rows * beams.N_COLS + cols]]
        mask = self._mask(view_index)
        return original[~mask[rows * beams.N_COLS + cols]]


_ORIGINAL_LOAD_FRAME_POINTS = None


def _install_loader(modifier: _Modifier | None) -> None:
    """Point the unchanged detector loader at in-memory modified raw scans."""
    global _ORIGINAL_LOAD_FRAME_POINTS
    import snowblind.detect.bevfusion.mmdet3d_dataset as dsmod
    from snowblind.detect.bevfusion.view import (
        lidar_point_features,
        near_snow_mask,
        row_mask,
    )

    if modifier is None:
        return
    _ORIGINAL_LOAD_FRAME_POINTS = dsmod.load_frame_points

    def patched(
        data_info,
        y_forward=False,
        drop_near_snow=False,
        z_shift=0.3794456386566163,
        intensity_scale=255.0,
        intensity_max=None,
        row_step=1,
    ):
        view_index = int(data_info["sample_idx"])
        timestamp = float(data_info["timestamp"])
        current_path = data_info["lidar_points"]["lidar_path"]
        current = modifier.raw(
            view_index, 0, _load_points(Path(current_path))
        )
        current = current[row_mask(current, row_step)]
        if drop_near_snow:
            current = current[~near_snow_mask(current)]
        points = [
            lidar_point_features(
                current,
                z_shift=z_shift,
                intensity_scale=intensity_scale,
                intensity_max=intensity_max,
                y_forward=y_forward,
            )
        ]
        sweeps = data_info.get("lidar_sweeps", [])
        for pos, sweep in enumerate(sweeps):
            age = len(sweeps) - pos
            raw = modifier.raw(
                view_index,
                age,
                _load_points(Path(sweep["lidar_points"]["lidar_path"])),
            )
            raw = raw[row_mask(raw, row_step)]
            raw = raw[~((np.abs(raw[:, 0]) < 1.0) & (np.abs(raw[:, 1]) < 1.0))]
            lidar2sensor = np.asarray(
                sweep["lidar_points"]["lidar2sensor"], dtype=np.float32
            )
            xyz = raw[:, :3] @ lidar2sensor[:3, :3] - lidar2sensor[:3, 3]
            aligned = np.column_stack([xyz, raw[:, 3]]).astype(np.float32)
            if drop_near_snow:
                aligned = aligned[~near_snow_mask(aligned)]
            points.append(
                lidar_point_features(
                    aligned,
                    z_shift=z_shift,
                    intensity_scale=intensity_scale,
                    intensity_max=intensity_max,
                    time_offset_s=timestamp - float(sweep["timestamp"]),
                    y_forward=y_forward,
                )
            )
        return np.ascontiguousarray(np.concatenate(points, axis=0), dtype=np.float32)

    dsmod.load_frame_points = patched


def _run_detector(
    dataset: SnowblindDataset,
    drive: int,
    processed,
    out_dir: Path,
    copy: str,
    plan: dict | None,
) -> float:
    from snowblind.detect.base import RunContext
    from snowblind.detect.bevfusion import adapter

    config = yaml.safe_load(CONFIG_PATH.read_text())
    try:
        import torch

        torch.set_num_threads(2)
    except ImportError:
        pass
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = RunContext(
        dataset=dataset,
        drive=dataset.drive_info(str(drive)),
        frames=processed,
        upstream=None,
        out_dir=out_dir,
        config=config,
        config_path=str(CONFIG_PATH),
        run_name=f"sim_{copy}",
    )
    modifier = None if copy == "sanity" else _Modifier(plan, copy)
    _install_loader(modifier)
    started = time.perf_counter()
    try:
        adapter.run(ctx)
    finally:
        import snowblind.detect.bevfusion.mmdet3d_dataset as dsmod

        if _ORIGINAL_LOAD_FRAME_POINTS is not None:
            dsmod.load_frame_points = _ORIGINAL_LOAD_FRAME_POINTS
    return time.perf_counter() - started


def _vehicle_detection_map(detections) -> dict[int, dict[str, tuple[np.ndarray, np.ndarray]]]:
    frames: dict[int, dict[str, list]] = {}
    for det in detections:
        group = kradar.vehicle_group(det.cls)
        if group is None:
            continue
        entry = frames.setdefault(int(det.frame_idx), {}).setdefault(group, ([], []))
        entry[0].append(float(det.score))
        entry[1].append(np.asarray(det.center_lidar[:2], dtype=np.float64))
    return {
        frame_idx: {
            group: (np.asarray(scores), np.asarray(xy).reshape(-1, 2))
            for group, (scores, xy) in groups.items()
        }
        for frame_idx, groups in frames.items()
    }


def _detected(frame_dets, frame_idx: int, group: str, x: float, y: float) -> bool:
    det = frame_dets.get(int(frame_idx), {}).get(group)
    if det is None:
        return False
    scores, xy = det
    xy = xy[scores >= CUTOFF]
    if not len(xy):
        return False
    nearest = np.linalg.norm(xy - np.array([x, y]), axis=1).min()
    return bool(nearest <= MATCH_M)


def _make_rows(
    drive: int,
    processed,
    plan: dict,
    copy: str,
    det_path: Path,
    out_path: Path | None,
) -> pd.DataFrame:
    detections = read_detections(det_path)
    frame_dets = _vehicle_detection_map(detections)
    modifier = _Modifier(plan, copy)
    records = []
    noid_dropped = 0
    for view_index, item in enumerate(processed):
        frame = item.frame
        original_key = None
        if copy == "sanity":
            key_points = _load_points(ROOT / frame.lidar_path)
            grid = beams.beam_grid(key_points)
            removed_share = 0.0
        else:
            clear_rel = str(plan["clear_paths"][view_index, 0])
            original_key = _load_points(ROOT / clear_rel)
            modified_key = modifier.raw(view_index, 0, original_key)
            grid = beams.beam_grid(modified_key)
            removed_share = float(1.0 - len(modified_key) / max(len(original_key), 1))
        for box in frame.boxes:
            group = kradar.vehicle_group(box.cls)
            if group is None:
                continue
            x, y = float(box.center_lidar[0]), float(box.center_lidar[1])
            r = float(np.hypot(x, y))
            if not (x > 0.0 and r <= 50.0):
                continue
            if str(box.track_id).startswith("noid_"):
                noid_dropped += 1
                continue
            tid = int(str(box.track_id).split("_")[0])
            bearing = float(np.degrees(np.arctan2(y, x)))
            records.append(
                {
                    "d": drive,
                    "k": int(frame.frame_idx),
                    "tid": tid,
                    "cl": box.cls,
                    "group": group,
                    "r": r,
                    "x": x,
                    "y": y,
                    "detected": _detected(frame_dets, frame.frame_idx, group, x, y),
                    "empty_share": beams.empty_share(grid, bearing, 10.0),
                    "source_drive": int(plan["source_drive"][view_index])
                    if copy != "sanity"
                    else -1,
                    "keyframe_removed_share": removed_share,
                }
            )
    table = pd.DataFrame(records)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(out_path, index=False)
    table.attrs["noid_dropped"] = noid_dropped
    return table


def _sanity_compare(drives, processed_by_drive, out_dir: Path) -> int:
    frames_rows = []
    disagreements = 0
    noid_total = 0
    for drive in drives:
        processed = processed_by_drive[drive]
        selected_frames = {int(item.frame.frame_idx): item.frame for item in processed}
        out_det = read_detections(out_dir / str(drive) / DETECTIONS_FILE)
        saved_det = read_detections(REAL_DETECTIONS / "kradar" / str(drive) / DETECTIONS_FILE)
        ours = _vehicle_detection_map(out_det)
        saved = _vehicle_detection_map(saved_det)
        drive_rows = 0
        drive_agree = 0
        for frame_idx, frame in sorted(selected_frames.items()):
            for box in frame.boxes:
                group = kradar.vehicle_group(box.cls)
                if group is None:
                    continue
                x, y = float(box.center_lidar[0]), float(box.center_lidar[1])
                r = float(np.hypot(x, y))
                if not (x > 0.0 and r <= 50.0):
                    continue
                if str(box.track_id).startswith("noid_"):
                    noid_total += 1
                    continue
                ours_flag = _detected(ours, frame_idx, group, x, y)
                saved_flag = _detected(saved, frame_idx, group, x, y)
                agree = ours_flag == saved_flag
                drive_rows += 1
                drive_agree += int(agree)
                disagreements += int(not agree)
                frames_rows.append(
                    {
                        "d": drive,
                        "k": int(frame_idx),
                        "tid": int(str(box.track_id).split("_")[0]),
                        "group": group,
                        "ours": ours_flag,
                        "saved": saved_flag,
                        "agree": agree,
                    }
                )
        print(
            f"sanity drive {drive}: {drive_rows} vehicle rows, agreement "
            f"{drive_agree}/{drive_rows} = {100.0 * drive_agree / max(drive_rows, 1):.1f}%",
            flush=True,
        )
    table = pd.DataFrame(frames_rows)
    table.to_csv(out_dir / "compare.csv", index=False)
    total = len(table)
    print(
        f"sanity total: {total} vehicle rows, agreement {1 - disagreements / max(total, 1):.4f}, "
        f"disagreements {disagreements}, noid rows dropped {noid_total}"
    )
    return 0 if (total and disagreements / total < 0.02) else 1


def cmd_sanity(args: argparse.Namespace) -> int:
    out_dir = OUT / "sanity"
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = SnowblindDataset(ROOT, "kradar", None)
    processed_by_drive = {}
    for drive in CLEAR_DRIVES:
        processed = dataset.processed_frames(str(drive))
        if args.frames_per_drive:
            indices = np.linspace(0, len(processed) - 1, args.frames_per_drive).astype(int)
            processed = [processed[int(i)] for i in sorted(set(indices))]
        processed_by_drive[drive] = processed
        elapsed = _run_detector(
            dataset, drive, processed, out_dir / str(drive), "sanity", None
        )
        print(
            f"sanity run drive {drive}: {len(processed)} frames in {elapsed:.1f}s",
            flush=True,
        )
    return _sanity_compare(CLEAR_DRIVES, processed_by_drive, out_dir)


def cmd_sim(args: argparse.Namespace) -> int:
    drive = int(args.drive)
    copies = list(args.copies)
    dataset = SnowblindDataset(ROOT, "kradar", None)
    processed = dataset.processed_frames(str(drive))
    if args.max_frames:
        processed = processed[: args.max_frames]
    base = OUT / ("sample" if args.sample else "")
    for copy in copies:
        if copy == "sanity":
            raise SystemExit("use --mode sanity")
        # Load this drive's removal plan.
        plan_path = OUT / "plan" / f"plan_{drive}.npz"
        if not plan_path.is_file():
            raise FileNotFoundError(f"missing plan {plan_path}; run `plan` first")
        data = np.load(plan_path, allow_pickle=False)
        plan = {key: data[key] for key in data.files}
        if args.max_frames and len(plan["frame_idx"]) != len(processed):
            # Sample uses the prefix of the same views.
            plan = {key: value[: len(processed)] for key, value in plan.items()}
        det_dir = base / "detect" / copy / "kradar" / str(drive)
        rows_dir = base / "rows" / copy / "kradar" / str(drive)
        det_path = det_dir / DETECTIONS_FILE
        rows_path = rows_dir / "rows.parquet"
        meta_path = det_dir / "meta.json"
        if det_path.is_file() and rows_path.is_file() and meta_path.is_file() and not args.force:
            print(f"skip {copy} drive {drive}: cached", flush=True)
            continue
        det_dir.mkdir(parents=True, exist_ok=True)
        rows_dir.mkdir(parents=True, exist_ok=True)
        elapsed = _run_detector(dataset, drive, processed, det_dir, copy, plan)
        rows = _make_rows(drive, processed, plan, copy, det_path, rows_path)
        meta = {
            "drive": drive,
            "copy": copy,
            "n_frames": len(processed),
            "adapter_seconds": elapsed,
            "rows": len(rows),
            "noid_dropped": int(rows.attrs.get("noid_dropped", 0)),
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        print(
            f"sim {copy} drive {drive}: {len(processed)} frames in {elapsed:.1f}s "
            f"({elapsed / max(len(processed), 1):.2f}s/frame), {len(rows)} rows, "
            f"noid dropped {meta['noid_dropped']}",
            flush=True,
        )
    return 0


def _real_rows(dataset: SnowblindDataset, force: bool = False) -> pd.DataFrame:
    cache_dir = OUT / "rows" / "real" / "kradar"
    pieces = []
    table = pd.read_csv(SCORE_MISSES)
    table = table[table["d"].isin(COVERED_DRIVES)].copy()
    for drive in COVERED_DRIVES:
        path = cache_dir / str(drive) / "rows.parquet"
        if path.is_file() and not force:
            pieces.append(pd.read_parquet(path))
            continue
        sub = table[table["d"] == drive].reset_index(drop=True).copy()
        by_frame = {int(frame.frame_idx): frame for frame in dataset.frames(str(drive))}
        empty = np.full(len(sub), np.nan)
        for frame_idx, group in sub.groupby("k", sort=False):
            frame = by_frame.get(int(frame_idx))
            if frame is None:
                continue
            grid = beams.beam_grid(_load_points(ROOT / frame.lidar_path))
            bearings = np.degrees(np.arctan2(group["y"].to_numpy(), group["x"].to_numpy()))
            empty[group.index.to_numpy()] = [
                beams.empty_share(grid, float(bearing), 10.0) for bearing in bearings
            ]
        sub["detected"] = ~sub["missed"].astype(bool)
        sub["empty_share"] = empty
        keep = ["d", "k", "tid", "cl", "group", "r", "band", "x", "y", "detected", "empty_share"]
        sub = sub[keep].reset_index(drop=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        sub.to_parquet(path, index=False)
        pieces.append(sub)
    return pd.concat(pieces, ignore_index=True)


def _vehicle_weights(table: pd.DataFrame) -> np.ndarray:
    counts = table.groupby(["d", "tid"])["detected"].transform("size").to_numpy(float)
    return 1.0 / counts


class _ConstantModel:
    """Predict the same detection probability for every row."""

    def __init__(self, value: float):
        self.value = value

    def predict_proba(self, X):
        p = np.full(len(X), self.value)
        return np.column_stack([1 - p, p])


def _fit_logistic(train: pd.DataFrame, include_empty: bool = True):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    features = _features(train, include_empty)
    target = train["detected"].astype(int).to_numpy()
    weights = _vehicle_weights(train)
    model = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, random_state=0)
    )
    if len(np.unique(target)) < 2:
        return _ConstantModel(float(target.mean()))
    model.fit(features, target, logisticregression__sample_weight=weights)
    return model


def _fit_boosted(train: pd.DataFrame):
    from sklearn.ensemble import HistGradientBoostingClassifier

    features = _features(train)
    target = train["detected"].astype(int).to_numpy()
    weights = _vehicle_weights(train)
    if len(np.unique(target)) < 2:
        return _ConstantModel(float(target.mean()))
    model = HistGradientBoostingClassifier(random_state=0, max_iter=150)
    model.fit(features, target, sample_weight=weights)
    return model


def _features(table: pd.DataFrame, include_empty: bool = True) -> np.ndarray:
    columns = [
        table["r"].to_numpy(float),
        (table["group"] == "truck/bus").to_numpy(float),
    ]
    if include_empty:
        columns.insert(0, table["empty_share"].to_numpy(float))
    return np.column_stack(columns)


def _auroc(target: np.ndarray, score: np.ndarray, weight: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if len(np.unique(target)) < 2:
        return float("nan")
    return float(roc_auc_score(target, score, sample_weight=weight))


def _mean_weights(value: np.ndarray, weight: np.ndarray) -> float:
    return float(np.sum(value * weight) / np.sum(weight))


def _bootstrap_range(
    per_drive: pd.Series, rng: np.random.Generator, reps: int = 4000
) -> tuple[float, float]:
    values = per_drive.to_numpy(float)
    valid = values[~np.isnan(values)]
    if len(valid) == 0:
        return float("nan"), float("nan")
    draws = rng.integers(0, len(values), size=(reps, len(values)))
    samples = values[draws]
    means = np.nanmean(samples, axis=1)
    return float(np.nanpercentile(means, 2.5)), float(np.nanpercentile(means, 97.5))


def cmd_score(args: argparse.Namespace) -> int:
    dataset = SnowblindDataset(ROOT, "kradar", None)
    real = _real_rows(dataset, force=args.force_features)
    for drive in COVERED_DRIVES:
        sub = real[real["d"] == drive]
        print(
            f"real drive {drive}: rows {len(sub)}, detected {int(sub['detected'].sum())}, "
            f"missed {int((~sub['detected'].astype(bool)).sum())}",
            flush=True,
        )
    sim = {}
    counts = []
    for copy in COPIES:
        pieces = []
        for drive in CLEAR_DRIVES:
            path = OUT / "rows" / copy / "kradar" / str(drive) / "rows.parquet"
            if not path.is_file():
                raise FileNotFoundError(f"missing simulated rows {path}")
            part = pd.read_parquet(path)
            pieces.append(part)
            counts.append(
                {
                    "set": copy,
                    "drive": drive,
                    "rows": len(part),
                    "positives": int(part["detected"].sum()),
                    "negatives": int((~part["detected"].astype(bool)).sum()),
                }
            )
        sim[copy] = pd.concat(pieces, ignore_index=True)
    for drive in COVERED_DRIVES:
        sub = real[real["d"] == drive]
        counts.append(
            {
                "set": "real",
                "drive": drive,
                "rows": len(sub),
                "positives": int(sub["detected"].sum()),
                "negatives": int((~sub["detected"].astype(bool)).sum()),
            }
        )
    counts = pd.DataFrame(counts)
    counts.to_csv(OUT / "counts.csv", index=False)

    rows_out = []
    for test_drive in COVERED_DRIVES:
        test = real[real["d"] == test_drive].reset_index(drop=True)
        weights = _vehicle_weights(test)
        target = test["detected"].astype(int).to_numpy()
        observed = _mean_weights(target.astype(float), weights)
        qualifies = bool(target.sum() >= 5 and (1 - target).sum() >= 5)
        real_train = real[real["d"] != test_drive]
        real_model = _fit_logistic(real_train)
        real_boost = _fit_boosted(real_train)
        real_base = _fit_logistic(real_train, include_empty=False)
        predictions = {"real": real_model.predict_proba(_features(test))[:, 1]}
        boosted_predictions = {"real": real_boost.predict_proba(_features(test))[:, 1]}
        base_predictions = {"real": real_base.predict_proba(_features(test, False))[:, 1]}
        for copy in COPIES:
            train = sim[copy][sim[copy]["source_drive"] != test_drive]
            model = _fit_logistic(train)
            boost = _fit_boosted(train)
            base = _fit_logistic(train, include_empty=False)
            predictions[copy] = model.predict_proba(_features(test))[:, 1]
            boosted_predictions[copy] = boost.predict_proba(_features(test))[:, 1]
            base_predictions[copy] = base.predict_proba(_features(test, False))[:, 1]
        pred_share = {}
        base_pred_share = {}
        for name, pred in predictions.items():
            auroc_w = _auroc(target, pred, weights)
            auroc_u = _auroc(target, pred, np.ones_like(weights))
            pred_w = _mean_weights(pred, weights)
            pred_u = float(pred.mean())
            base_pred = base_predictions[name]
            base_pred_w = _mean_weights(base_pred, weights)
            row = {
                "model": name,
                "test_drive": test_drive,
                "rows": len(test),
                "detected": int(target.sum()),
                "missed": int(len(test) - target.sum()),
                "qualifies": qualifies,
                "auroc_weighted": auroc_w,
                "auroc_unweighted": auroc_u,
                "boosted_auroc_weighted": _auroc(
                    target, boosted_predictions[name], weights
                ),
                "auroc_weighted_no_empty": _auroc(target, base_pred, weights),
                "auroc_unweighted_no_empty": _auroc(
                    target, base_pred, np.ones_like(weights)
                ),
                "pred_share_weighted": pred_w,
                "pred_share_unweighted": pred_u,
                "pred_share_weighted_no_empty": base_pred_w,
                "observed_share_weighted": observed,
                "observed_share_unweighted": float(target.mean()),
            }
            rows_out.append(row)
            pred_share[name] = pred_w
            base_pred_share[name] = base_pred_w
        for row in rows_out[-len(predictions):]:
            name = row["model"]
            row["rate_diff_vs_real"] = abs(pred_share[name] - pred_share["real"])
            row["pred_vs_observed"] = abs(pred_share[name] - observed)
            row["rate_diff_vs_real_no_empty"] = abs(
                base_pred_share[name] - base_pred_share["real"]
            )
            row["pred_vs_observed_no_empty"] = abs(base_pred_share[name] - observed)
    per_drive = pd.DataFrame(rows_out)
    per_drive.to_csv(OUT / "per_drive_metrics.csv", index=False)

    rng = np.random.default_rng(SEED)
    summary_rows = []
    for name in ("real",) + COPIES:
        sub = per_drive[(per_drive["model"] == name) & per_drive["qualifies"]]
        all_sub = per_drive[per_drive["model"] == name]
        auroc_mean = float(sub["auroc_weighted"].mean())
        auroc_low, auroc_high = _bootstrap_range(
            sub.set_index("test_drive")["auroc_weighted"], rng
        )
        boosted_mean = float(sub["boosted_auroc_weighted"].mean())
        base_auroc_mean = float(sub["auroc_weighted_no_empty"].mean())
        base_auroc_low, base_auroc_high = _bootstrap_range(
            sub.set_index("test_drive")["auroc_weighted_no_empty"], rng
        )
        rate_series = all_sub.set_index("test_drive")["rate_diff_vs_real"]
        rate_low, rate_high = _bootstrap_range(rate_series, rng)
        base_rate_series = all_sub.set_index("test_drive")["rate_diff_vs_real_no_empty"]
        base_rate_low, base_rate_high = _bootstrap_range(base_rate_series, rng)
        obs_series = all_sub.set_index("test_drive")["pred_vs_observed"]
        obs_low, obs_high = _bootstrap_range(obs_series, rng)
        base_obs_series = all_sub.set_index("test_drive")["pred_vs_observed_no_empty"]
        base_obs_low, base_obs_high = _bootstrap_range(base_obs_series, rng)
        # Pooled AUROC uses each test drive's out-of-drive predictions concatenated.
        pooled_target = []
        pooled_score = []
        pooled_base_score = []
        pooled_weight = []
        for test_drive in COVERED_DRIVES:
            test = real[real["d"] == test_drive].reset_index(drop=True)
            target = test["detected"].astype(int).to_numpy()
            weights = _vehicle_weights(test)
            if name == "real":
                train = real[real["d"] != test_drive]
            else:
                train = sim[name][sim[name]["source_drive"] != test_drive]
            model = _fit_logistic(train)
            base = _fit_logistic(train, include_empty=False)
            pooled_target.append(target)
            pooled_score.append(model.predict_proba(_features(test))[:, 1])
            pooled_base_score.append(base.predict_proba(_features(test, False))[:, 1])
            pooled_weight.append(weights)
        pooled_auroc = _auroc(
            np.concatenate(pooled_target),
            np.concatenate(pooled_score),
            np.concatenate(pooled_weight),
        )
        base_pooled_auroc = _auroc(
            np.concatenate(pooled_target),
            np.concatenate(pooled_base_score),
            np.concatenate(pooled_weight),
        )
        summary_rows.append(
            {
                "model": name,
                "auroc_mean_weighted": auroc_mean,
                "auroc_ci_low": auroc_low,
                "auroc_ci_high": auroc_high,
                "auroc_mean_unweighted": float(sub["auroc_unweighted"].mean()),
                "boosted_auroc_mean_weighted": boosted_mean,
                "auroc_pooled_weighted": pooled_auroc,
                "auroc_mean_weighted_no_empty": base_auroc_mean,
                "auroc_ci_low_no_empty": base_auroc_low,
                "auroc_ci_high_no_empty": base_auroc_high,
                "auroc_pooled_weighted_no_empty": base_pooled_auroc,
                "rate_diff_mean": float(rate_series.mean()),
                "rate_diff_ci_low": rate_low,
                "rate_diff_ci_high": rate_high,
                "rate_diff_mean_no_empty": float(base_rate_series.mean()),
                "rate_diff_ci_low_no_empty": base_rate_low,
                "rate_diff_ci_high_no_empty": base_rate_high,
                "pred_vs_observed_mean": float(obs_series.mean()),
                "pred_vs_observed_ci_low": obs_low,
                "pred_vs_observed_ci_high": obs_high,
                "pred_vs_observed_mean_no_empty": float(base_obs_series.mean()),
                "pred_vs_observed_ci_low_no_empty": base_obs_low,
                "pred_vs_observed_ci_high_no_empty": base_obs_high,
                "pred_share_mean_weighted": float(all_sub["pred_share_weighted"].mean()),
                "observed_share_mean_weighted": float(
                    all_sub["observed_share_weighted"].mean()
                ),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "summary.csv", index=False)

    # Observed detection share by distance band and empty-beam share.
    band_rows = []
    empty_edges = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0001])
    empty_labels = ["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]
    for name, frame in [("real", real)] + [(copy, sim[copy]) for copy in COPIES]:
        frame = frame.copy()
        frame["band"] = kradar.distance_band(frame["r"].to_numpy())
        frame["empty_bin"] = pd.cut(
            frame["empty_share"], bins=empty_edges, labels=empty_labels, right=False
        )
        for band, group in frame.groupby("band"):
            band_rows.append(
                {
                    "set": name,
                    "band": int(band),
                    "rows": len(group),
                    "detected": int(group["detected"].sum()),
                    "share": float(group["detected"].mean()),
                }
            )
        for bin_label, group in frame.groupby("empty_bin", observed=False):
            band_rows.append(
                {
                    "set": name,
                    "empty_bin": str(bin_label),
                    "rows": len(group),
                    "detected": int(group["detected"].sum()),
                    "share": float(group["detected"].mean()) if len(group) else float("nan"),
                }
            )
    band_table = pd.DataFrame([r for r in band_rows if "band" in r])
    empty_table = pd.DataFrame([r for r in band_rows if "empty_bin" in r])
    band_table["band"] = band_table["band"].astype(str)
    band_table.to_csv(OUT / "detected_by_band.csv", index=False)
    empty_table.to_csv(OUT / "detected_by_empty.csv", index=False)

    _plot_comparison(
        band_table, "band", [str(i) for i in range(5)], "Distance band (m)", OUT / "detected_by_band.png"
    )
    _plot_comparison(
        empty_table, "empty_bin", empty_labels, "Empty-beam share within +-10 deg", OUT / "detected_by_empty.png"
    )

    verdict = _verdict(summary, per_drive)
    (OUT / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
    print(summary.round(4).to_string(index=False))
    print("verdict:")
    print(json.dumps(verdict, indent=2))
    return 0


def _plot_comparison(table: pd.DataFrame, xcol: str, order: list[str], xlabel: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "real": "#222222",
        "replayed": "#d62728",
        "random": "#1f77b4",
        "sector": "#2ca02c",
        "patches": "#ff7f0e",
    }
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, group in table.groupby("set", sort=False):
        group = group.set_index(xcol).reindex(order)
        x = np.arange(len(order))
        y = group["share"].to_numpy(float)
        ax.plot(
            x,
            y,
            marker="o",
            linewidth=2.2 if name == "real" else 1.4,
            color=colors[name],
            label=name,
        )
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(order)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("detected share")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _verdict(summary: pd.DataFrame, per_drive: pd.DataFrame) -> dict:
    values = summary.set_index("model")
    real_auroc = float(values.loc["real", "auroc_mean_weighted"])
    replayed_auroc = float(values.loc["replayed", "auroc_mean_weighted"])
    replayed_rate = float(values.loc["replayed", "rate_diff_mean"])
    qualifying = int(
        per_drive[(per_drive["model"] == "real") & per_drive["qualifies"]].shape[0]
    )
    inconclusive = bool(qualifying < 3 or real_auroc < 0.60)
    auroc_ok = bool(replayed_auroc >= real_auroc - 0.05)
    rate_ok = bool(replayed_rate <= 0.10)
    if inconclusive:
        status = "inconclusive"
    else:
        status = "pass" if (auroc_ok and rate_ok) else "fail"
    patterns = {}
    for name in ("random", "sector"):
        auroc = float(values.loc[name, "auroc_mean_weighted"])
        rate = float(values.loc[name, "rate_diff_mean"])
        patterns[name] = bool(
            auroc >= replayed_auroc - 0.02 and rate <= replayed_rate + 0.02
        )
    return {
        "status": status,
        "qualifying_test_drives": qualifying,
        "real_auroc": real_auroc,
        "replayed_auroc": replayed_auroc,
        "auroc_condition": auroc_ok,
        "replayed_rate_diff": replayed_rate,
        "rate_condition": rate_ok,
        "auroc_inconclusive": inconclusive,
        "pattern_holds": bool(patterns["random"] or patterns["sector"]),
        "pattern_by_copy": patterns,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="choose covered source frames and build removal plans")
    plan.add_argument("--force", action="store_true")
    plan.set_defaults(func=cmd_plan)

    sanity = sub.add_parser("sanity", help="run unmodified clear frames and compare saved detections")
    sanity.add_argument("--frames-per-drive", type=int, default=12)
    sanity.set_defaults(func=cmd_sanity)

    sim = sub.add_parser("sim", help="run simulated removal copies through the detector")
    sim.add_argument("--drive", type=int, required=True, choices=CLEAR_DRIVES)
    sim.add_argument("--copies", nargs="+", default=list(COPIES), choices=COPIES)
    sim.add_argument("--max-frames", type=int, default=None)
    sim.add_argument("--sample", action="store_true")
    sim.add_argument("--force", action="store_true")
    sim.set_defaults(func=cmd_sim)

    score = sub.add_parser("score", help="fit models and write tables and plots (no GPU)")
    score.add_argument("--force-features", action="store_true")
    score.set_defaults(func=cmd_score)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
