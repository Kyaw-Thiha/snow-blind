"""Numpy-only metrics for zero-shot evaluation (detection, recall, forecasting)."""

from __future__ import annotations

import numpy as np

TARGET_CLASSES = ("Car", "Pedestrian", "Truck", "Bus", "Bicycle")
AP_THRESHOLDS = (0.5, 1.0, 2.0, 4.0)
RECALL_GRID = np.linspace(0.0, 1.0, 101)


def greedy_match(
    gt_xy: np.ndarray, hyp_xy: np.ndarray, max_distance: float
) -> list[tuple[int, int]]:
    """One-to-one nearest pairs within max_distance, greedily by ascending distance."""
    gt_xy = np.asarray(gt_xy, dtype=np.float64).reshape(-1, 2)
    hyp_xy = np.asarray(hyp_xy, dtype=np.float64).reshape(-1, 2)
    if not len(gt_xy) or not len(hyp_xy):
        return []
    dist = np.linalg.norm(gt_xy[:, None, :] - hyp_xy[None, :, :], axis=2)
    gi, hi = np.nonzero(dist <= max_distance)
    order = np.argsort(dist[gi, hi], kind="stable")
    gt_used: set[int] = set()
    hyp_used: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for index in order:
        i, j = int(gi[index]), int(hi[index])
        if i in gt_used or j in hyp_used:
            continue
        gt_used.add(i)
        hyp_used.add(j)
        pairs.append((i, j))
    return pairs


def _average_precision(tp: np.ndarray, fp: np.ndarray, n_gt: int) -> float:
    """101-point interpolated AP, nuScenes style."""
    if n_gt == 0:
        return float("nan")
    if not len(tp):
        return 0.0
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recall = cum_tp / n_gt
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1.0)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    index = np.searchsorted(recall, RECALL_GRID, side="left")
    valid = index < len(recall)
    values = np.zeros(len(RECALL_GRID), dtype=np.float64)
    values[valid] = precision[index[valid]]
    return float(values.mean())


def class_ap(
    det_frames: dict[object, dict[str, tuple[np.ndarray, np.ndarray]]],
    gt_frames: dict[object, dict[str, np.ndarray]],
    thresholds: tuple[float, ...] = AP_THRESHOLDS,
    classes: tuple[str, ...] = TARGET_CLASSES,
    ignored_frames: dict[object, np.ndarray] | None = None,
    ignore_distance: float = 2.0,
) -> dict[str, dict[float, float]]:
    """Per-class BEV centre-distance AP; det values are (scores, xy), gt values xy.

    ignored_frames optionally maps frame -> xy of ignored GT boxes; a would-be false
    positive within ignore_distance of one is not counted as a false positive.
    """
    result: dict[str, dict[float, float]] = {}
    frames = set(gt_frames) | set(det_frames)
    for cls in classes:
        n_gt = sum(len(gt_frames.get(frame, {}).get(cls, ())) for frame in gt_frames)
        per_threshold: dict[float, float] = {}
        for threshold in thresholds:
            scores: list[float] = []
            tps: list[float] = []
            fps: list[float] = []
            for frame in frames:
                gt_xy = np.asarray(
                    gt_frames.get(frame, {}).get(cls, ()), dtype=np.float64
                ).reshape(-1, 2)
                det = det_frames.get(frame, {}).get(cls)
                if det is None or not len(det[0]):
                    continue
                det_scores, det_xy = det
                ignored_xy = (
                    np.asarray(ignored_frames.get(frame, ()), dtype=np.float64).reshape(-1, 2)
                    if ignored_frames is not None
                    else np.zeros((0, 2), dtype=np.float64)
                )
                order = np.argsort(-det_scores, kind="stable")
                matched = np.zeros(len(gt_xy), dtype=bool)
                if len(gt_xy):
                    dist = np.linalg.norm(
                        det_xy[order][:, None, :] - gt_xy[None, :, :], axis=2
                    )
                for row, det_index in enumerate(order):
                    tp = False
                    if len(gt_xy):
                        row_dist = dist[row].copy()
                        row_dist[matched] = np.inf
                        nearest = int(np.argmin(row_dist))
                        if row_dist[nearest] <= threshold:
                            matched[nearest] = True
                            tp = True
                    if (
                        not tp
                        and len(ignored_xy)
                        and float(
                            np.linalg.norm(ignored_xy - det_xy[det_index], axis=1).min()
                        )
                        <= ignore_distance
                    ):
                        continue
                    scores.append(float(det_scores[det_index]))
                    tps.append(1.0 if tp else 0.0)
                    fps.append(0.0 if tp else 1.0)
            if n_gt == 0:
                per_threshold[threshold] = float("nan")
                continue
            order = np.argsort(-np.asarray(scores), kind="stable")
            tp_array = np.asarray(tps)[order] if scores else np.zeros(0)
            fp_array = np.asarray(fps)[order] if scores else np.zeros(0)
            per_threshold[threshold] = _average_precision(tp_array, fp_array, n_gt)
        result[cls] = per_threshold
    return result


def moving_recall(
    det_frames: dict[object, np.ndarray],
    moving_frames: dict[object, np.ndarray],
    distance_m: float = 2.0,
) -> tuple[float, int]:
    """Class-agnostic fraction of moving GT boxes with an unmatched detection within distance_m."""
    n_gt = 0
    matched = 0
    for frame, gt_xy in moving_frames.items():
        gt_xy = np.asarray(gt_xy, dtype=np.float64).reshape(-1, 2)
        n_gt += len(gt_xy)
        if not len(gt_xy):
            continue
        hyp_xy = det_frames.get(frame)
        if hyp_xy is None:
            continue
        matched += len(greedy_match(gt_xy, hyp_xy, distance_m))
    recall = float(matched) / n_gt if n_gt else float("nan")
    return recall, n_gt


def forecast_error(
    modes_xy: np.ndarray,
    offsets_s: np.ndarray,
    gt_times_ns: np.ndarray,
    gt_xy: np.ndarray,
    anchor_ns: int,
    horizon_s: float,
    tol_ns: int = 1_000_000,
) -> tuple[float, float] | None:
    """minADE / minFDE over K modes up to horizon_s against interpolated GT; None if GT future is missing."""
    offsets = np.asarray(offsets_s, dtype=np.float64)
    keep = offsets <= horizon_s + 1e-6
    if not keep.any() or offsets[keep][-1] < horizon_s - 1e-6:
        return None
    end_ns = anchor_ns + round(horizon_s * 1e9)
    if (
        len(gt_times_ns) < 2
        or gt_times_ns[0] > anchor_ns + tol_ns
        or gt_times_ns[-1] < end_ns - tol_ns
    ):
        return None
    query = anchor_ns + offsets[keep] * 1e9
    gt = np.stack(
        [np.interp(query, gt_times_ns, gt_xy[:, axis]) for axis in range(2)], axis=1
    )
    errors = np.linalg.norm(
        np.asarray(modes_xy, dtype=np.float64)[:, keep, :] - gt[None, :, :], axis=2
    )
    return float(errors.mean(axis=1).min()), float(errors[:, -1].min())
