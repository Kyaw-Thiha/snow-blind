"""CLEAR-MOT matching and metrics shared by evaluation and reporting."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from snowblind.data.classes import IGNORE

MOVING_DISPLACEMENT_M = 2.0


@dataclass
class FrameMatch:
    """One scored frame: matched pairs plus false, missed and ignored boxes."""

    timestamp_ns: int
    pairs: list[tuple[Any, Any, float]]
    false_positives: list[Any]
    misses: list[Any]
    ignored_boxes: list[Any]
    ignored_hyps: list[Any]
    switches: list[tuple[str, Any, Any]]


def moving_track_ids(frames: Sequence[Any], dataset: str) -> set[str]:
    """Track ids that move: any non-stationary CADC box, else >2 m net travel."""
    if dataset == "cadc":
        return {
            box.track_id
            for frame in frames
            for box in frame.boxes
            if box.cls != IGNORE and not box.stationary
        }
    centres: dict[str, list[np.ndarray]] = {}
    for frame in frames:
        for box in frame.boxes:
            if box.cls != IGNORE:
                centres.setdefault(box.track_id, []).append(
                    np.asarray(box.center_enu[:2], dtype=np.float64)
                )
    moving: set[str] = set()
    for track_id, points in centres.items():
        xy = np.asarray(points, dtype=np.float64)
        if len(xy) < 2:
            continue
        step = xy[:, None, :] - xy[None, :, :]
        if float(np.sqrt((step * step).sum(axis=2)).max()) > MOVING_DISPLACEMENT_M:
            moving.add(track_id)
    return moving


def match_sequence(
    frames: Sequence[Any],
    hyps: dict[int, list[Any]],
    *,
    range_m: float = 50.0,
    min_points: int = 1,
    max_distance: float = 2.0,
    per_class: bool = True,
) -> list[FrameMatch]:
    """Match scored GT boxes to hypotheses frame by frame, CLEAR-MOT style."""
    matches: list[FrameMatch] = []
    last_match: dict[str, Any] = {}
    # On drives with sparse boxes, skip labeled frames that have no GT boxes.
    labeled = [frame for frame in frames if frame.is_labeled]
    with_boxes = sum(1 for frame in labeled if frame.boxes)
    sparse = bool(labeled) and with_boxes < len(labeled) / 2
    for frame in [frame for frame in labeled if not sparse or frame.boxes]:
        timestamp = int(frame.timestamp_ns)
        ego = np.asarray(frame.T_enu_lidar[:2, 3], dtype=np.float64)
        scored: list[Any] = []
        ignored: list[Any] = []
        for box in frame.boxes:
            centre = np.asarray(box.center_enu[:2], dtype=np.float64)
            within = float(np.linalg.norm(centre - ego)) <= range_m
            if box.cls == IGNORE or box.points_count < min_points or not within:
                ignored.append(box)
            else:
                scored.append(box)

        candidates: list[Any] = []
        ignored_hyps: list[Any] = []
        for index, hyp in enumerate(hyps.get(timestamp, ())):
            centre = np.asarray(hyp.center_enu[:2], dtype=np.float64)
            if float(np.linalg.norm(centre - ego)) <= range_m:
                hyp_id = getattr(hyp, "track_id", None)
                if hyp_id is None:
                    hyp_id = getattr(hyp, "det_id", None)
                if hyp_id is None:
                    hyp_id = index
                candidates.append((hyp_id, hyp))
            else:
                ignored_hyps.append(hyp)

        gt_xy = np.asarray(
            [box.center_enu[:2] for box in scored], dtype=np.float64
        ).reshape(-1, 2)
        hyp_xy = np.asarray(
            [hyp.center_enu[:2] for _, hyp in candidates], dtype=np.float64
        ).reshape(-1, 2)
        dist = np.linalg.norm(gt_xy[:, None, :] - hyp_xy[None, :, :], axis=2)

        pairs: list[tuple[Any, Any, float]] = []
        gt_used = np.zeros(len(scored), dtype=bool)
        hyp_used = np.zeros(len(candidates), dtype=bool)

        # Carry forward last frame's correspondence when it is still in range.
        ids = [hyp_id for hyp_id, _ in candidates]
        for gi, box in enumerate(scored):
            previous = last_match.get(box.track_id)
            if previous is None:
                continue
            for hj, hyp_id in enumerate(ids):
                if hyp_used[hj] or hyp_id != previous:
                    continue
                hyp = candidates[hj][1]
                if per_class and hyp.cls != box.cls:
                    break
                if dist[gi, hj] <= max_distance:
                    pairs.append((box, hyp, float(dist[gi, hj])))
                    gt_used[gi] = True
                    hyp_used[hj] = True
                break

        free_gt = np.flatnonzero(~gt_used)
        free_hyp = np.flatnonzero(~hyp_used)
        matched_now: list[tuple[int, int]] = []
        if len(free_gt) and len(free_hyp):
            cost = dist[np.ix_(free_gt, free_hyp)]
            allowed = cost <= max_distance
            if per_class:
                gt_cls = np.asarray([scored[gi].cls for gi in free_gt])
                hyp_cls = np.asarray([candidates[hj][1].cls for hj in free_hyp])
                allowed &= gt_cls[:, None] == hyp_cls[None, :]
            # Forbidden pairs get a cost above any allowed distance.
            solver = np.where(allowed, cost, 1e6)
            rows, cols = linear_sum_assignment(solver)
            for row, col in zip(rows, cols):
                if allowed[row, col]:
                    matched_now.append((int(free_gt[row]), int(free_hyp[col])))

        switches: list[tuple[str, Any, Any]] = []
        for gi, hj in matched_now:
            box = scored[gi]
            hyp = candidates[hj][1]
            hyp_id = ids[hj]
            pairs.append((box, hyp, float(dist[gi, hj])))
            gt_used[gi] = True
            hyp_used[hj] = True
            previous = last_match.get(box.track_id)
            if previous is not None and previous != hyp_id:
                switches.append((box.track_id, previous, hyp_id))
            last_match[box.track_id] = hyp_id

        false_positives: list[Any] = []
        ignored_xy = np.asarray(
            [box.center_enu[:2] for box in ignored], dtype=np.float64
        ).reshape(-1, 2)
        for hj, (_, hyp) in enumerate(candidates):
            if hyp_used[hj]:
                continue
            # A hyp near an ignored GT box is ignored rather than counted as FP.
            if len(ignored_xy):
                centre = np.asarray(hyp.center_enu[:2], dtype=np.float64)
                if float(
                    np.linalg.norm(ignored_xy - centre, axis=1).min()
                ) <= max_distance:
                    ignored_hyps.append(hyp)
                    continue
            false_positives.append(hyp)

        misses = [box for gi, box in enumerate(scored) if not gt_used[gi]]
        matches.append(
            FrameMatch(
                timestamp_ns=timestamp,
                pairs=pairs,
                false_positives=false_positives,
                misses=misses,
                ignored_boxes=ignored,
                ignored_hyps=ignored_hyps,
                switches=switches,
            )
        )
    return matches


def clear_mot(matches: Sequence[FrameMatch], cls: str | None = None) -> dict[str, float]:
    """CLEAR-MOT counts and rates for all classes or one class."""
    objects = tp = fp = fn = idsw = 0
    for match in matches:
        for box, _, _ in match.pairs:
            if cls is None or box.cls == cls:
                objects += 1
                tp += 1
        for box in match.misses:
            if cls is None or box.cls == cls:
                objects += 1
                fn += 1
        for hyp in match.false_positives:
            if cls is None or hyp.cls == cls:
                fp += 1
        if match.switches:
            gt_cls = {box.track_id: box.cls for box, _, _ in match.pairs}
            for gt_id, _, _ in match.switches:
                if cls is None or gt_cls.get(gt_id) == cls:
                    idsw += 1
    if objects:
        mota = 1.0 - (fn + fp + idsw) / objects
        recall = tp / objects
    else:
        mota = float("nan")
        recall = float("nan")
    precision = tp / (tp + fp) if tp + fp else float("nan")
    return {
        "objects": objects,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "idsw": idsw,
        "mota": mota,
        "precision": precision,
        "recall": recall,
    }
