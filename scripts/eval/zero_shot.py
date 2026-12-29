#!/usr/bin/env python3
"""Zero-shot evaluation of detection, tracking and forecasting runs against CADC GT.

Pretrained-only: no thresholds or parameters are tuned on the evaluation data.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from snowblind.data import splits
from snowblind.data.classes import IGNORE
from snowblind.data.dataset import DATASETS, SnowblindDataset, select_processed_frames
from snowblind.eval.metrics import (
    AP_THRESHOLDS,
    TARGET_CLASSES,
    class_ap,
    forecast_error,
    greedy_match,
    moving_recall,
)
from snowblind.eval.tracking import clear_mot, match_sequence, moving_track_ids

STAGE_FILE = {
    "detect": "detections.parquet",
    "track": "tracks.parquet",
    "predict": "forecasts.parquet",
}
DEFAULT_DRIVES = ("cadc:all", "cadc:test", "cadc_clear:all", "cadc_clear:test")
DEFAULT_DETECT = ("bevfusion_lc", "bevfusion_l", "oracle_gt")
DEFAULT_TRACK = ("mctrack_lc", "mctrack_l", "mctrack_oracle", "oracle_gt")
DEFAULT_PREDICT = (
    "donut_osm",
    "donut_nomap",
    "donut_osm_l",
    "donut_nomap_l",
    "donut_osm_oracledet",
    "donut_nomap_oracledet",
    "donut_osm_gt",
    "donut_nomap_gt",
    "simpl_osm",
    "simpl_nomap",
    "simpl_osm_l",
    "simpl_nomap_l",
    "simpl_osm_oracledet",
    "simpl_nomap_oracledet",
    "simpl_osm_gt",
    "simpl_nomap_gt",
)
GROUP_ORDER = ("clear", "L1", "L2", "L3", "L4")
HORIZONS = (3.0, 6.0)
RANGE_M = 50.0
TRACK_DISTANCE_M = 2.0
FORECAST_MATCH_M = 2.0
SUMMARY_FIELDS = (
    "stage",
    "run",
    "dataset",
    "split",
    "group",
    "n_drives",
    "n_frames",
    "ap_Car",
    "ap_Pedestrian",
    "ap_Truck",
    "ap_Bus",
    "ap_Bicycle",
    "map",
    "map_min1pt",
    "map_ignore_not_fp",
    "map_min1pt_ignore_not_fp",
    "moving_recall",
    "n_moving",
    "mota",
    "mota_Car",
    "mota_Pedestrian",
    "mota_Truck",
    "mota_Bus",
    "mota_Bicycle",
    "mota_unfiltered",
    "idf1",
    "motp",
    "id_switches",
    "fp",
    "fn",
    "n_objects",
    "minade3",
    "minfde3",
    "n_anchors_i10",
    "n_forecast_anchors",
    "n_anchors_3s",
    "n_agents_3s",
    "minade6",
    "minfde6",
    "n_anchors_6s",
    "n_agents_6s",
)


@dataclass
class DriveGT:
    info: object
    processed: list
    boxes_by_ts: dict[int, list]
    ignored_by_ts: dict[int, list]
    ego_xy: dict[int, np.ndarray]
    tracks: dict[str, tuple[np.ndarray, np.ndarray]]
    moving_tracks: set[str]
    sparse: bool


class GroundTruth:
    """Lazy per-drive CADC ground truth shared across stages."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self._datasets: dict[tuple[str, str], SnowblindDataset] = {}
        self._drives: dict[tuple[str, str], DriveGT] = {}

    def dataset(self, dataset: str, split: str) -> SnowblindDataset:
        key = (dataset, split)
        if key not in self._datasets:
            self._datasets[key] = SnowblindDataset(
                self.root, dataset, None if split == "all" else split, part="labeled"
            )
        return self._datasets[key]

    def drive(self, dataset: str, split: str, drive_id: str) -> DriveGT:
        key = (dataset, drive_id)
        if key in self._drives:
            return self._drives[key]
        reader = self.dataset(dataset, split)
        info = reader.drive_info(drive_id)
        frames = sorted(reader.frames(drive_id), key=lambda frame: frame.timestamp_ns)
        processed = select_processed_frames(frames, dataset)
        # Sparse CADC-clear drives annotate fewer than half of their labeled-part frames.
        sparse = dataset == "cadc_clear" and sum(
            1 for frame in frames if frame.is_labeled
        ) < len(frames) / 2
        boxes_by_ts: dict[int, list] = {}
        ignored_by_ts: dict[int, list] = {}
        observations: dict[str, list[tuple[int, float, float, bool]]] = {}
        for frame in frames:
            boxes = [box for box in frame.boxes if box.cls != IGNORE]
            boxes_by_ts[frame.timestamp_ns] = boxes
            ignored_by_ts[frame.timestamp_ns] = [
                box for box in frame.boxes if box.cls == IGNORE
            ]
            for box in boxes:
                observations.setdefault(box.track_id, []).append(
                    (
                        frame.timestamp_ns,
                        float(box.center_enu[0]),
                        float(box.center_enu[1]),
                        bool(box.stationary),
                    )
                )
        tracks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for track_id, items in observations.items():
            items.sort(key=lambda item: item[0])
            times = np.asarray([item[0] for item in items], dtype=np.int64)
            xy = np.asarray([(item[1], item[2]) for item in items], dtype=np.float64)
            tracks[track_id] = (times, xy)
        moving_tracks = moving_track_ids(frames, dataset)
        ego_xy = {
            frame.timestamp_ns: frame.T_enu_lidar[:2, 3].astype(np.float64)
            for frame in processed
        }
        drive = DriveGT(
            info=info,
            processed=processed,
            boxes_by_ts=boxes_by_ts,
            ignored_by_ts=ignored_by_ts,
            ego_xy=ego_xy,
            tracks=tracks,
            moving_tracks=moving_tracks,
            sparse=sparse,
        )
        self._drives[key] = drive
        return drive


def parse_segments(values: list[str]) -> list[tuple[str, str]]:
    segments = []
    for value in values:
        dataset, sep, split = value.partition(":")
        if not sep or dataset not in DATASETS:
            raise ValueError(f"segment must be DATASET:SPLIT, got {value!r}")
        segments.append((dataset, split))
    return segments


def run_drives(
    runs_dir: Path,
    stage: str,
    run_name: str,
    dataset: str,
    split: str,
    split_entries: dict[tuple[str, str], dict],
) -> list[tuple[str, Path]]:
    """Drives of one run folder whose split metadata matches dataset/split."""
    base = runs_dir / stage / run_name / dataset
    if not base.is_dir():
        return []
    drives = []
    for date_dir in sorted(base.iterdir()):
        if not date_dir.is_dir():
            continue
        for drive_dir in sorted(date_dir.iterdir()):
            if not (drive_dir / STAGE_FILE[stage]).is_file():
                continue
            drive_id = f"{date_dir.name}/{drive_dir.name}"
            entry = split_entries.get((dataset, drive_id))
            if split != "all" and (entry is None or entry.get("split") != split):
                continue
            drives.append((drive_id, drive_dir))
    return drives


def group_label(dataset: str, split: str, info) -> str:
    if dataset == "cadc":
        level = getattr(info, "snowfall_level", None)
        return f"L{level}" if level is not None else "unknown"
    return "clear"


def display_group(dataset: str, split: str, group: str) -> str:
    if split == "all":
        return f"all-drives:{group}"
    if split == "test":
        return f"test-only:{group}"
    if (dataset, split) == ("cadc_clear", "val"):
        return group
    return f"{dataset}/{split}:{group}"


def _in_range(xy: np.ndarray, ego_xy: np.ndarray, limit: float = RANGE_M) -> float:
    return float(np.linalg.norm(xy[:2] - ego_xy))


def _detections_by_frame(
    path: Path, ego_xy: dict[int, np.ndarray]
) -> dict[int, list[tuple[str, float, np.ndarray]]]:
    table = pq.read_table(
        path, columns=["timestamp_ns", "cls", "score", "center_enu"]
    ).to_pydict()
    frames: dict[int, list[tuple[str, float, np.ndarray]]] = {}
    for stamp, cls, score, center in zip(
        table["timestamp_ns"], table["cls"], table["score"], table["center_enu"]
    ):
        stamp = int(stamp)
        ego = ego_xy.get(stamp)
        if ego is None:
            continue
        xy = np.asarray(center[:2], dtype=np.float64)
        if _in_range(xy, ego) <= RANGE_M:
            frames.setdefault(stamp, []).append((cls, float(score), xy))
    return frames


def evaluate_detection(
    runs_dir: Path,
    run_name: str,
    segments: list[tuple[str, str]],
    split_entries: dict[tuple[str, str], dict],
    gt: GroundTruth,
) -> list[dict]:
    rows = []
    for dataset, split in segments:
        drives = run_drives(runs_dir, "detect", run_name, dataset, split, split_entries)
        groups: dict[str, dict] = {}
        for drive_id, drive_dir in drives:
            drive = gt.drive(dataset, split, drive_id)
            label = group_label(dataset, split, drive.info)
            bucket = groups.setdefault(
                label,
                {
                    "n_drives": 0,
                    "n_frames": 0,
                    "det_frames": {},
                    "gt_frames": {},
                    "gt_frames_min1": {},
                    "ignored_cls": {},
                    "ignored_points": {},
                    "det_all": {},
                    "moving_gt": {},
                },
            )
            bucket["n_drives"] += 1
            by_stamp = _detections_by_frame(
                drive_dir / STAGE_FILE["detect"], drive.ego_xy
            )
            for frame in drive.processed:
                stamp = frame.timestamp_ns
                gt_boxes = drive.boxes_by_ts.get(stamp, [])
                # Sparse CADC-clear drives annotate every 10th frame; empty means unannotated.
                if drive.sparse and not gt_boxes:
                    continue
                ego = drive.ego_xy[stamp]
                key = (drive_id, stamp)
                bucket["n_frames"] += 1
                gt_by_class: dict[str, np.ndarray] = {}
                moving_xy = []
                for box in gt_boxes:
                    xy = np.asarray(box.center_enu[:2], dtype=np.float64)
                    if _in_range(xy, ego) > RANGE_M:
                        continue
                    if box.cls in TARGET_CLASSES:
                        gt_by_class.setdefault(box.cls, []).append(xy)
                    if box.track_id in drive.moving_tracks:
                        moving_xy.append(xy)
                bucket["gt_frames"][key] = {
                    cls: np.asarray(points, dtype=np.float64).reshape(-1, 2)
                    for cls, points in gt_by_class.items()
                }
                gt_min1: dict[str, list[np.ndarray]] = {}
                ignored_points: list[np.ndarray] = []
                for box in gt_boxes:
                    xy = np.asarray(box.center_enu[:2], dtype=np.float64)
                    if _in_range(xy, ego) > RANGE_M:
                        continue
                    if box.cls in TARGET_CLASSES and box.points_count >= 1:
                        gt_min1.setdefault(box.cls, []).append(xy)
                    if box.points_count < 1:
                        ignored_points.append(xy)
                bucket["gt_frames_min1"][key] = {
                    cls: np.asarray(points, dtype=np.float64).reshape(-1, 2)
                    for cls, points in gt_min1.items()
                }
                ignored_cls_xy = [
                    np.asarray(box.center_enu[:2], dtype=np.float64)
                    for box in drive.ignored_by_ts.get(stamp, [])
                ]
                bucket["ignored_cls"][key] = (
                    np.asarray(ignored_cls_xy, dtype=np.float64).reshape(-1, 2)
                    if ignored_cls_xy
                    else np.zeros((0, 2), dtype=np.float64)
                )
                bucket["ignored_points"][key] = (
                    np.asarray(ignored_points, dtype=np.float64).reshape(-1, 2)
                    if ignored_points
                    else np.zeros((0, 2), dtype=np.float64)
                )
                bucket["moving_gt"][key] = np.asarray(
                    moving_xy, dtype=np.float64
                ).reshape(-1, 2)
                dets = by_stamp.get(stamp, [])
                det_by_class: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                for cls in TARGET_CLASSES:
                    items = [(score, xy) for det_cls, score, xy in dets if det_cls == cls]
                    if items:
                        det_by_class[cls] = (
                            np.asarray([item[0] for item in items], dtype=np.float64),
                            np.stack([item[1] for item in items]),
                        )
                bucket["det_frames"][key] = det_by_class
                bucket["det_all"][key] = (
                    np.stack([xy for _, _, xy in dets])
                    if dets
                    else np.zeros((0, 2), dtype=np.float64)
                )
        for label, bucket in groups.items():
            aps = class_ap(bucket["det_frames"], bucket["gt_frames"])
            class_means = {}
            for cls in TARGET_CLASSES:
                values = [aps[cls][threshold] for threshold in AP_THRESHOLDS]
                class_means[cls] = float(np.nanmean(values)) if not all(
                    math.isnan(value) for value in values
                ) else float("nan")
            valid = [value for value in class_means.values() if not math.isnan(value)]
            mean_ap = float(np.mean(valid)) if valid else float("nan")

            def mean_ap_variant(gt_frames, ignored_by_frame):
                aps = class_ap(
                    bucket["det_frames"],
                    gt_frames,
                    ignored_frames=ignored_by_frame,
                )
                values = []
                for cls in TARGET_CLASSES:
                    cls_values = [aps[cls][threshold] for threshold in AP_THRESHOLDS]
                    if not all(math.isnan(value) for value in cls_values):
                        values.append(float(np.nanmean(cls_values)))
                return float(np.mean(values)) if values else float("nan")

            def combined_ignored(*sources):
                frames = set().union(*(source.keys() for source in sources))
                out = {}
                for frame in frames:
                    parts = [source.get(frame, np.zeros((0, 2))) for source in sources]
                    out[frame] = (
                        np.concatenate(parts, axis=0)
                        if any(len(part) for part in parts)
                        else np.zeros((0, 2))
                    )
                return out

            ignored_with_points = combined_ignored(
                bucket["ignored_cls"], bucket["ignored_points"]
            )
            map_min1pt = mean_ap_variant(bucket["gt_frames_min1"], None)
            map_ignore_not_fp = mean_ap_variant(bucket["gt_frames"], bucket["ignored_cls"])
            map_min1pt_ignore = mean_ap_variant(
                bucket["gt_frames_min1"], ignored_with_points
            )
            recall, n_moving = moving_recall(
                bucket["det_all"], bucket["moving_gt"], TRACK_DISTANCE_M
            )
            rows.append(
                {
                    "stage": "detect",
                    "run": run_name,
                    "dataset": dataset,
                    "split": split,
                    "group": label,
                    "n_drives": bucket["n_drives"],
                    "n_frames": bucket["n_frames"],
                    "ap_Car": class_means["Car"],
                    "ap_Pedestrian": class_means["Pedestrian"],
                    "ap_Truck": class_means["Truck"],
                    "ap_Bus": class_means["Bus"],
                    "ap_Bicycle": class_means["Bicycle"],
                    "map": mean_ap,
                    "map_min1pt": map_min1pt,
                    "map_ignore_not_fp": map_ignore_not_fp,
                    "map_min1pt_ignore_not_fp": map_min1pt_ignore,
                    "moving_recall": recall,
                    "n_moving": n_moving,
                }
            )
    return rows


def evaluate_tracking(
    runs_dir: Path,
    run_name: str,
    segments: list[tuple[str, str]],
    split_entries: dict[tuple[str, str], dict],
    gt: GroundTruth,
) -> list[dict]:
    # motmetrics still uses deprecated numpy aliases removed in numpy 1.24.
    np.bool = bool
    np.float = float
    import motmetrics as mm

    names = [
        "num_frames",
        "num_objects",
        "mota",
        "motp",
        "idf1",
        "num_switches",
        "num_false_positives",
        "num_misses",
    ]
    metrics = mm.metrics.create()
    rows = []
    for dataset, split in segments:
        drives = run_drives(runs_dir, "track", run_name, dataset, split, split_entries)
        groups: dict[str, dict] = {}
        for drive_id, drive_dir in drives:
            drive = gt.drive(dataset, split, drive_id)
            label = group_label(dataset, split, drive.info)
            bucket = groups.setdefault(
                label,
                {
                    "old_acc": mm.MOTAccumulator(auto_id=True),
                    "id_acc": mm.MOTAccumulator(auto_id=True),
                    "matches": [],
                    "n_drives": 0,
                    "offset": 0,
                },
            )
            bucket["n_drives"] += 1
            table = pq.read_table(
                drive_dir / STAGE_FILE["track"],
                columns=["timestamp_ns", "track_id", "cls", "center_enu"],
            ).to_pydict()
            by_stamp: dict[int, list[tuple[int, np.ndarray]]] = {}
            hyps: dict[int, list[object]] = {}
            for stamp, track_id, cls, center in zip(
                table["timestamp_ns"],
                table["track_id"],
                table["cls"],
                table["center_enu"],
            ):
                stamp = int(stamp)
                track_id = int(track_id)
                center_arr = np.asarray(center, dtype=np.float64)
                by_stamp.setdefault(stamp, []).append((track_id, center_arr[:2]))
                hyps.setdefault(stamp, []).append(
                    SimpleNamespace(
                        track_id=track_id, cls=cls, center_enu=center_arr
                    )
                )
            offset = bucket["offset"]
            # The old unfiltered motmetrics score, kept as mota_unfiltered.
            gt_ids: dict[str, int] = {}
            for frame in drive.processed:
                stamp = frame.timestamp_ns
                gt_boxes = drive.boxes_by_ts.get(stamp, [])
                if not gt_boxes:
                    continue
                hyp = by_stamp.get(stamp, [])
                gt_frame_ids = [
                    offset + gt_ids.setdefault(box.track_id, len(gt_ids))
                    for box in gt_boxes
                ]
                hyp_ids = [offset + track_id for track_id, _ in hyp]
                gt_xy = np.asarray(
                    [box.center_enu[:2] for box in gt_boxes], dtype=np.float64
                ).reshape(-1, 2)
                hyp_xy = (
                    np.stack([xy for _, xy in hyp])
                    if hyp
                    else np.zeros((0, 2), dtype=np.float64)
                )
                if len(gt_xy) and len(hyp_xy):
                    distances = np.linalg.norm(
                        gt_xy[:, None, :] - hyp_xy[None, :, :], axis=2
                    )
                    distances = np.where(
                        distances <= TRACK_DISTANCE_M, distances, np.nan
                    )
                else:
                    distances = np.full((len(gt_xy), len(hyp_xy)), np.nan)
                bucket["old_acc"].update(gt_frame_ids, hyp_ids, distances)

            # Filtered CLEAR-MOT score from the shared matcher.
            matches = match_sequence(drive.processed, hyps)
            bucket["matches"].extend(matches)
            id_gt_ids: dict[str, int] = {}
            for match in matches:
                gt_boxes = [box for box, _, _ in match.pairs] + list(match.misses)
                hyp_objs = [hyp for _, hyp, _ in match.pairs] + list(
                    match.false_positives
                )
                if not gt_boxes and not hyp_objs:
                    continue
                gt_frame_ids = [
                    offset + id_gt_ids.setdefault(box.track_id, len(id_gt_ids))
                    for box in gt_boxes
                ]
                hyp_ids = [offset + int(hyp.track_id) for hyp in hyp_objs]
                distances = np.full((len(gt_boxes), len(hyp_objs)), np.nan)
                gt_index = {id(box): k for k, box in enumerate(gt_boxes)}
                hyp_index = {id(hyp): k for k, hyp in enumerate(hyp_objs)}
                for box, hyp, dist in match.pairs:
                    distances[gt_index[id(box)], hyp_index[id(hyp)]] = dist
                bucket["id_acc"].update(gt_frame_ids, hyp_ids, distances)
            # Advance the id space so drives do not share motmetrics ids.
            bucket["offset"] = offset + 1_000_000_000
        for label, bucket in groups.items():
            old_summary = metrics.compute(bucket["old_acc"], metrics=["mota"]).iloc[0]
            stats = clear_mot(bucket["matches"])
            class_mota = {
                cls: clear_mot(bucket["matches"], cls)["mota"]
                for cls in TARGET_CLASSES
            }
            id_summary = metrics.compute(
                bucket["id_acc"], metrics=["idf1", "motp"]
            ).iloc[0]
            row = {
                "stage": "track",
                "run": run_name,
                "dataset": dataset,
                "split": split,
                "group": label,
                "n_drives": bucket["n_drives"],
                "mota": float(stats["mota"]),
                "mota_Car": class_mota["Car"],
                "mota_Pedestrian": class_mota["Pedestrian"],
                "mota_Truck": class_mota["Truck"],
                "mota_Bus": class_mota["Bus"],
                "mota_Bicycle": class_mota["Bicycle"],
                "mota_unfiltered": float(old_summary["mota"]),
                "idf1": float(id_summary["idf1"]),
                "motp": float(id_summary["motp"]),
                "id_switches": int(stats["idsw"]),
                "fp": int(stats["fp"]),
                "fn": int(stats["fn"]),
                "n_objects": int(stats["objects"]),
            }
            rows.append(row)
    return rows


def evaluate_forecast(
    runs_dir: Path,
    run_name: str,
    segments: list[tuple[str, str]],
    split_entries: dict[tuple[str, str], dict],
    gt: GroundTruth,
) -> list[dict]:
    rows = []
    for dataset, split in segments:
        drives = run_drives(runs_dir, "predict", run_name, dataset, split, split_entries)
        groups: dict[str, dict] = {}
        for drive_id, drive_dir in drives:
            drive = gt.drive(dataset, split, drive_id)
            label = group_label(dataset, split, drive.info)
            meta = json.loads((drive_dir / "meta.json").read_text())
            upstream_rel = (meta.get("upstream") or {}).get("track")
            if not upstream_rel:
                raise ValueError(f"{drive_dir}/meta.json has no upstream track")
            upstream = Path(upstream_rel)
            track_path = (
                upstream if upstream.is_absolute() else REPO_ROOT / upstream
            ) / dataset / drive_id / STAGE_FILE["track"]
            if not track_path.is_file():
                raise FileNotFoundError(f"missing upstream tracks: {track_path}")
            bucket = groups.setdefault(
                label,
                {
                    "n_drives": 0,
                    "n_frames": 0,
                    "n_anchors_i10": 0,
                    "n_forecast_anchors": 0,
                    "anchors": {horizon: set() for horizon in HORIZONS},
                    "sum_ade": {horizon: 0.0 for horizon in HORIZONS},
                    "sum_fde": {horizon: 0.0 for horizon in HORIZONS},
                    "count": {horizon: 0 for horizon in HORIZONS},
                },
            )
            bucket["n_drives"] += 1
            processed = [
                frame for frame in drive.processed
                if not drive.sparse or frame.is_labeled
            ]
            bucket["n_frames"] += len(processed)
            table = pq.read_table(
                drive_dir / STAGE_FILE["predict"],
                columns=["anchor_ns", "track_id", "mode", "xy_enu", "t_offset_s"],
            ).to_pydict()
            grouped: dict[tuple[int, int], list[tuple[int, np.ndarray, np.ndarray]]] = {}
            for anchor, track_id, mode, xy, offsets in zip(
                table["anchor_ns"],
                table["track_id"],
                table["mode"],
                table["xy_enu"],
                table["t_offset_s"],
            ):
                grouped.setdefault((int(anchor), int(track_id)), []).append(
                    (
                        int(mode),
                        np.asarray(xy, dtype=np.float64),
                        np.asarray(offsets, dtype=np.float64),
                    )
                )
            forecasts: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
            by_anchor: dict[int, list[int]] = {}
            for (anchor, track_id), items in grouped.items():
                items.sort(key=lambda item: item[0])
                offsets = items[0][2]
                modes = np.stack([item[1] for item in items])
                forecasts[(anchor, track_id)] = (modes, offsets)
                by_anchor.setdefault(anchor, []).append(track_id)
            labeled_stamps = {frame.timestamp_ns for frame in processed}
            anchors = sorted(
                anchor for anchor in by_anchor
                if not drive.sparse or anchor in labeled_stamps
            )
            bucket["n_forecast_anchors"] += len(anchors)
            start_ns = min(frame.timestamp_ns for frame in processed)
            bucket["n_anchors_i10"] += sum(
                1
                for frame in processed
                if frame.timestamp_ns - start_ns >= 2_000_000_000
                and drive.boxes_by_ts.get(frame.timestamp_ns)
            )
            track_table = pq.read_table(
                track_path, columns=["timestamp_ns", "track_id", "center_enu"]
            ).to_pydict()
            anchor_set = set(anchors)
            positions: dict[tuple[int, int], np.ndarray] = {}
            for stamp, track_id, center in zip(
                track_table["timestamp_ns"],
                track_table["track_id"],
                track_table["center_enu"],
            ):
                stamp = int(stamp)
                if stamp in anchor_set:
                    positions[(stamp, int(track_id))] = np.asarray(
                        center[:2], dtype=np.float64
                    )
            for anchor_ns in anchors:
                moving_boxes = [
                    box
                    for box in drive.boxes_by_ts.get(anchor_ns, [])
                    if box.track_id in drive.moving_tracks
                ]
                if not moving_boxes:
                    continue
                pred_ids = [
                    track_id
                    for track_id in by_anchor[anchor_ns]
                    if (anchor_ns, track_id) in positions
                ]
                if not pred_ids:
                    continue
                gt_xy = np.asarray(
                    [box.center_enu[:2] for box in moving_boxes], dtype=np.float64
                )
                pred_xy = np.stack(
                    [positions[(anchor_ns, track_id)] for track_id in pred_ids]
                )
                for gt_index, pred_index in greedy_match(
                    gt_xy, pred_xy, FORECAST_MATCH_M
                ):
                    gt_track_id = moving_boxes[gt_index].track_id
                    pred_track_id = pred_ids[pred_index]
                    modes, offsets = forecasts[(anchor_ns, pred_track_id)]
                    gt_times, gt_track_xy = drive.tracks[gt_track_id]
                    for horizon in HORIZONS:
                        error = forecast_error(
                            modes,
                            offsets,
                            gt_times,
                            gt_track_xy,
                            anchor_ns,
                            horizon,
                        )
                        if error is None:
                            continue
                        ade, fde = error
                        bucket["sum_ade"][horizon] += ade
                        bucket["sum_fde"][horizon] += fde
                        bucket["count"][horizon] += 1
                        bucket["anchors"][horizon].add((drive_id, anchor_ns))
        for label, bucket in groups.items():
            row = {
                "stage": "predict",
                "run": run_name,
                "dataset": dataset,
                "split": split,
                "group": label,
                "n_drives": bucket["n_drives"],
                "n_frames": bucket["n_frames"],
                "n_anchors_i10": bucket["n_anchors_i10"],
                "n_forecast_anchors": bucket["n_forecast_anchors"],
            }
            for horizon in HORIZONS:
                tag = f"{int(horizon)}s"
                count = bucket["count"][horizon]
                row[f"minade{int(horizon)}"] = (
                    bucket["sum_ade"][horizon] / count if count else float("nan")
                )
                row[f"minfde{int(horizon)}"] = (
                    bucket["sum_fde"][horizon] / count if count else float("nan")
                )
                row[f"n_anchors_{tag}"] = len(bucket["anchors"][horizon])
                row[f"n_agents_{tag}"] = count
            rows.append(row)
    return rows


def _format_float(value: object, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{float(value):.{digits}f}"


def _format_percent(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{100.0 * float(value):.1f}%"


def render_markdown(rows: list[dict]) -> str:
    lines = [
        "# Zero-shot evaluation",
        "",
        "Pretrained-only, no thresholds tuned on the evaluation data. Levels are CADC",
        "snowfall level (L1-L4); clear is CADC-clear. Rows are labelled all-drives",
        "(every drive with a run) or test-only (pairs_v1 test split).",
        "",
    ]
    detect_rows = [row for row in rows if row["stage"] == "detect"]
    if detect_rows:
        lines += [
            "## Detection",
            "",
            "| Run | Group | Drives | Frames | Car | Pedestrian | Truck | Bus | Bicycle | mAP | mAP min1pt | mAP ign-not-FP | mAP both | Moving recall | Moving GT |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in detect_rows:
            lines.append(
                "| {run} | {group} | {n_drives} | {n_frames} | {Car} | {Ped} | {Truck} | {Bus} | {Bicycle} | {map} | {map_min1} | {map_ign} | {map_both} | {recall} | {n_moving} |".format(
                    run=row["run"],
                    group=display_group(
                        row["dataset"], row["split"], row["group"]
                    ),
                    n_drives=row["n_drives"],
                    n_frames=row["n_frames"],
                    Car=_format_float(row["ap_Car"]),
                    Ped=_format_float(row["ap_Pedestrian"]),
                    Truck=_format_float(row["ap_Truck"]),
                    Bus=_format_float(row["ap_Bus"]),
                    Bicycle=_format_float(row["ap_Bicycle"]),
                    map=_format_float(row["map"]),
                    map_min1=_format_float(row.get("map_min1pt")),
                    map_ign=_format_float(row.get("map_ignore_not_fp")),
                    map_both=_format_float(row.get("map_min1pt_ignore_not_fp")),
                    recall=_format_float(row["moving_recall"]),
                    n_moving=row["n_moving"],
                )
            )
        lines.append("")
    track_rows = [row for row in rows if row["stage"] == "track"]
    if track_rows:
        lines += [
            "## Tracking",
            "",
            "| Run | Group | Drives | Objects | MOTA | MOTA Car | MOTA Pedestrian | MOTA Truck | MOTA Bus | MOTA Bicycle | MOTA unfiltered | IDF1 | MOTP | IDSW | FP | FN |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in track_rows:
            lines.append(
                "| {run} | {group} | {n_drives} | {n_objects} | {mota} | {mota_Car} | {mota_Ped} | {mota_Truck} | {mota_Bus} | {mota_Bicycle} | {mota_unfiltered} | {idf1} | {motp} | {idsw} | {fp} | {fn} |".format(
                    run=row["run"],
                    group=display_group(
                        row["dataset"], row["split"], row["group"]
                    ),
                    n_drives=row["n_drives"],
                    n_objects=row["n_objects"],
                    mota=_format_percent(row["mota"]),
                    mota_Car=_format_percent(row.get("mota_Car")),
                    mota_Ped=_format_percent(row.get("mota_Pedestrian")),
                    mota_Truck=_format_percent(row.get("mota_Truck")),
                    mota_Bus=_format_percent(row.get("mota_Bus")),
                    mota_Bicycle=_format_percent(row.get("mota_Bicycle")),
                    mota_unfiltered=_format_percent(row.get("mota_unfiltered")),
                    idf1=_format_percent(row["idf1"]),
                    motp=_format_float(row["motp"]),
                    idsw=row["id_switches"],
                    fp=row["fp"],
                    fn=row["fn"],
                )
            )
        lines.append("")
    forecast_rows = [row for row in rows if row["stage"] == "predict"]
    if forecast_rows:
        lines += [
            "## Forecasting",
            "",
            "| Run | Group | Drives | I10 anchors | Forecast anchors | minADE6 3s | minFDE6 3s | Anchors 3s | Agents 3s | minADE6 6s | minFDE6 6s | Anchors 6s | Agents 6s |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in forecast_rows:
            lines.append(
                "| {run} | {group} | {n_drives} | {i10} | {fanchors} | {ade3} | {fde3} | {anchors3} | {agents3} | {ade6} | {fde6} | {anchors6} | {agents6} |".format(
                    run=row["run"],
                    group=display_group(
                        row["dataset"], row["split"], row["group"]
                    ),
                    n_drives=row["n_drives"],
                    i10=row["n_anchors_i10"],
                    fanchors=row["n_forecast_anchors"],
                    ade3=_format_float(row["minade3"]),
                    fde3=_format_float(row["minfde3"]),
                    anchors3=row["n_anchors_3s"],
                    agents3=row["n_agents_3s"],
                    ade6=_format_float(row["minade6"]),
                    fde6=_format_float(row["minfde6"]),
                    anchors6=row["n_anchors_6s"],
                    agents6=row["n_agents_6s"],
                )
            )
        lines.append("")
    return "\n".join(lines)


def write_summary(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = {}
            for field in SUMMARY_FIELDS:
                value = row.get(field, "")
                if isinstance(value, float):
                    out[field] = "" if math.isnan(value) else f"{value:.6f}"
                else:
                    out[field] = value
            writer.writerow(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", default=os.environ.get("SNOWBLIND_DATA_ROOT", "/home/kevin/data/snowblind")
    )
    parser.add_argument(
        "--runs-dir",
        default=os.environ.get("SNOWBLIND_RUNS_DIR", str(REPO_ROOT / "runs")),
    )
    parser.add_argument("--out-dir", default=None)
    parser.add_argument(
        "--segments",
        nargs="+",
        default=list(DEFAULT_DRIVES),
        help="DATASET:SPLIT pairs to evaluate, or DATASET:all for every drive with a run",
    )
    parser.add_argument("--detect", nargs="+", default=list(DEFAULT_DETECT))
    parser.add_argument("--track", nargs="+", default=list(DEFAULT_TRACK))
    parser.add_argument("--predict", nargs="+", default=list(DEFAULT_PREDICT))
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-run-name", default=None)
    args = parser.parse_args(argv)

    segments = parse_segments(args.segments)
    split_entries = {
        (dataset, drive_id): entry
        for dataset in DATASETS
        for drive_id, entry in splits.load_split_entries(dataset).items()
    }
    gt = GroundTruth(args.root)
    runs_dir = Path(args.runs_dir)
    rows: list[dict] = []
    for run_name in args.detect:
        rows += evaluate_detection(
            runs_dir, run_name, segments, split_entries, gt
        )
    for run_name in args.track:
        rows += evaluate_tracking(runs_dir, run_name, segments, split_entries, gt)
    for run_name in args.predict:
        rows += evaluate_forecast(
            runs_dir, run_name, segments, split_entries, gt
        )
    out_dir = Path(args.out_dir) if args.out_dir else runs_dir / "eval" / "zero_shot"
    write_summary(out_dir / "summary.csv", rows)
    markdown = render_markdown(rows)
    (out_dir / "report.md").write_text(markdown)
    print(markdown)
    if args.wandb_project:
        import wandb
        from dotenv import load_dotenv

        load_dotenv(REPO_ROOT / ".env")
        run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            entity="kthiha-personal",
            config={
                "segments": [f"{dataset}:{split}" for dataset, split in segments],
                "runs": {
                    "detect": args.detect,
                    "track": args.track,
                    "predict": args.predict,
                },
            },
        )
        table = [
            [
                None if isinstance(row.get(field), float) and math.isnan(row[field])
                else row.get(field)
                for field in SUMMARY_FIELDS
            ]
            for row in rows
        ]
        headline = {}
        headline_fields = (
            "map", "moving_recall", "mota", "idf1",
            "minade3", "minfde3", "minade6", "minfde6",
        )
        for row in rows:
            for field in headline_fields:
                value = row.get(field)
                is_number = isinstance(value, (int, float, np.integer, np.floating))
                if is_number and not math.isnan(value):
                    key = (
                        f"{row['stage']}/{row['run']}/{row['dataset']}:"
                        f"{row['split']}/{row['group']}/{field}"
                    )
                    headline[key] = float(value)
        run.log({"summary": wandb.Table(columns=list(SUMMARY_FIELDS), data=table)})
        run.log(headline)
        print(f"wandb run: {run.url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
