#!/usr/bin/env python3
"""Who caused each bad forecast: DONUT rerun on true tracks for every judged row of the worst segments."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "eval" / "failures"), str(REPO / "scripts" / "eval" / "forecast")]

import frame_failures as ff
import stack_failures as sf
from worst_segments import limit_m

from snowblind.data.classes import IGNORE
from snowblind.data.dataset import SnowblindDataset
from snowblind.eval.metrics import forecast_error

RUNS = REPO / "runs"
OUT = RUNS / "eval" / "worst_segments"
TRUTH = OUT / "truth_runs"
MATCH_M = 0.05  # true track must sit within 5 cm of the label at the anchor
SHORT_HISTORY_S = 2.0


def load_drive(dataset_name: str, drive: str, rows: pd.DataFrame):
    """Label paths and anchors, fresh true tracks and their forecasts for one drive."""
    dataset = SnowblindDataset(ff.RECORDS, dataset_name, None)
    frames = dataset.frames(drive)
    label_path: dict[str, list[tuple[int, float, float]]] = {}
    labels_at: dict[int, dict[str, np.ndarray]] = {}
    for frame in frames:
        stamp = int(frame.timestamp_ns)
        for box in frame.boxes:
            label_path.setdefault(box.track_id, []).append(
                (stamp, float(box.center_enu[0]), float(box.center_enu[1])))
            if box.cls != IGNORE:
                labels_at.setdefault(stamp, {})[box.track_id] = np.asarray(
                    box.center_enu[:2], dtype=float)
    paths = {}
    first_ns = {}
    for track_id, entries in label_path.items():
        array = np.asarray(entries, dtype=float)
        order = np.argsort(array[:, 0], kind="stable")
        paths[track_id] = (array[order, 0].astype(np.int64), array[order, 1:3])
        first_ns[track_id] = int(array[:, 0].min())

    tracks = pd.read_parquet(
        TRUTH / "track" / "oracle_gt" / dataset_name / drive / "tracks.parquet",
        columns=["timestamp_ns", "track_id", "center_enu"])
    true_tracks_at: dict[int, list[tuple[int, np.ndarray]]] = {}
    for row in tracks.itertuples():
        true_tracks_at.setdefault(int(row.timestamp_ns), []).append(
            (int(row.track_id), np.asarray(row.center_enu[:2], dtype=float)))

    forecasts = pd.read_parquet(
        TRUTH / "predict" / "donut_true_tracks" / dataset_name / drive / "forecasts.parquet",
        columns=["anchor_ns", "track_id", "mode", "prob", "xy_enu", "t_offset_s"])
    true_forecasts = {}
    for (anchor, track_id), group in forecasts.groupby(["anchor_ns", "track_id"], sort=True):
        group = group.sort_values("mode")
        true_forecasts[(int(anchor), int(track_id))] = (
            np.stack([np.stack(path) for path in group.xy_enu]),
            group.prob.to_numpy(),
            np.asarray(group.t_offset_s.iloc[0], dtype=float),
        )

    # One-to-one label-to-true-track match at each anchor in the segments.
    anchors = sorted({int(stamp) for stamp in rows.timestamp_ns})
    matched_track: dict[tuple[int, str], int] = {}
    for stamp in anchors:
        boxes = labels_at.get(stamp, {})
        candidates = true_tracks_at.get(stamp, [])
        if not boxes or not candidates:
            continue
        ids = list(boxes)
        box_xy = np.stack([boxes[track_id] for track_id in ids])
        true_xy = np.stack([centre for _, centre in candidates])
        gap = np.linalg.norm(box_xy[:, None, :] - true_xy[None], axis=2)
        rows_i, cols = linear_sum_assignment(np.where(gap <= MATCH_M, gap, 1e6))
        for i, j in zip(rows_i, cols):
            if gap[i, j] <= MATCH_M:
                matched_track[(stamp, ids[i])] = candidates[j][0]
    return paths, first_ns, matched_track, true_forecasts


def main() -> int:
    limit = limit_m()
    print(f"[limit] {limit:.6f} m", flush=True)
    forecast_agents = pd.read_csv(OUT / "forecast_agents.csv")
    forecast_segments = pd.read_csv(OUT / "forecast_segments.csv")

    result_rows: list[dict] = []
    unmatched: list[dict] = []
    for (dataset_name, drive), rows in forecast_agents.groupby(["dataset", "drive"], sort=False):
        paths, first_ns, matched_track, true_forecasts = load_drive(dataset_name, drive, rows)
        for row in rows.itertuples():
            stamp = int(row.timestamp_ns)
            track_id = str(row.track_id)
            true_track = matched_track.get((stamp, track_id))
            reason = None
            if true_track is None:
                reason = "no true track within 0.05 m of label at anchor"
            else:
                option = true_forecasts.get((stamp, true_track))
                if option is None:
                    reason = "no DONUT forecast for true track at anchor"
            ade_true = likely_true = math.nan
            if reason is None:
                times, xy = paths[track_id]
                modes, probs, offsets = option
                error = forecast_error(modes, offsets, times, xy, stamp, sf.HORIZON_S)
                if error is None:
                    reason = "label path lacks 3 s future"
                else:
                    ade_true = float(error[0])
                    top = int(np.argmax(probs))
                    likely_true = float(forecast_error(
                        modes[top : top + 1], offsets, times, xy, stamp, sf.HORIZON_S)[0])
            bad_before = bool(row.ade > limit)
            bad_after = bool(ade_true > limit) if math.isfinite(ade_true) else None
            if reason is not None:
                cause = reason
            elif not bad_before:
                cause = ""
            else:
                cause = "detection/tracking" if ade_true <= limit else "DONUT"
            result_rows.append({
                "segment_id": row.segment_id, "dataset": dataset_name, "drive": drive,
                "timestamp_ns": stamp, "track_id": row.track_id, "cls": row.cls,
                "ade_before": float(row.ade), "ade_true_tracks": ade_true,
                "likely_true_tracks": likely_true, "cv_true": float(row.cv_true),
                "true_history_s": max(0.0, (stamp - first_ns[track_id]) * 1e-9),
                "bad_before": bad_before, "bad_after": bad_after, "cause": cause,
            })
            if reason is not None:
                unmatched.append(result_rows[-1])

    cause_agents = pd.DataFrame(result_rows, columns=[
        "segment_id", "dataset", "drive", "timestamp_ns", "track_id", "cls", "ade_before",
        "ade_true_tracks", "likely_true_tracks", "cv_true", "true_history_s", "bad_before",
        "bad_after", "cause"])

    segment_rows = []
    for segment in forecast_segments.itertuples():
        group = cause_agents[cause_agents.segment_id == segment.segment_id]
        judged = len(group)
        bad_before = int(group.bad_before.sum())
        still_bad = int((group.bad_before & (group.ade_true_tracks > limit)).sum())
        newly_bad = int((~group.bad_before & (group.ade_true_tracks > limit)).sum())
        fixed = int((group.bad_before & (group.ade_true_tracks <= limit)).sum())
        fixed_share = fixed / bad_before if bad_before else math.nan
        if bad_before == 0:
            verdict = "none"
        elif fixed_share >= 2 / 3:
            verdict = "detection/tracking"
        elif fixed_share <= 1 / 3:
            verdict = "DONUT"
        else:
            verdict = "mixed"
        stayed_short = int((
            group.bad_before & (group.ade_true_tracks > limit) & (group.true_history_s < SHORT_HISTORY_S)
        ).sum())
        if judged != int(segment.judged) or bad_before != int(segment.bad):
            raise AssertionError(
                f"{segment.segment_id}: judged {judged} vs {segment.judged}, "
                f"bad_before {bad_before} vs {segment.bad}")
        segment_rows.append({
            "segment_id": segment.segment_id, "judged": judged, "bad_before": bad_before,
            "bad_after_same": still_bad, "newly_bad": newly_bad, "fixed": fixed,
            "fixed_share": fixed_share, "mean_ade_before": float(group.ade_before.mean()),
            "mean_ade_after": float(group.ade_true_tracks.mean()),
            "mean_cv_true": float(group.cv_true.mean()), "verdict": verdict,
            "stayed_short_history": stayed_short,
        })
    cause_segments = pd.DataFrame(segment_rows, columns=[
        "segment_id", "judged", "bad_before", "bad_after_same", "newly_bad", "fixed",
        "fixed_share", "mean_ade_before", "mean_ade_after", "mean_cv_true", "verdict",
        "stayed_short_history"])

    cause_agents.to_csv(OUT / "cause_agents.csv", index=False)
    cause_segments.to_csv(OUT / "cause_segments.csv", index=False)

    print(f"\n[unmatched rows] {len(unmatched)}")
    for row in unmatched:
        print(f"{row['segment_id']} {row['dataset']} {row['drive']} {row['timestamp_ns']} "
              f"{row['track_id']}: {row['cause']}", flush=True)

    print(f"\n[cause per segment]\n{cause_segments.round(3).to_string(index=False)}", flush=True)

    totals = []
    for label, prefix in (("snow", "forecast_snow_"), ("clear", "forecast_clear_"), ("all", "forecast_")):
        part = cause_segments[cause_segments.segment_id.str.startswith(prefix)]
        bad = int(part.bad_before.sum())
        fixed = int(part.fixed.sum())
        share = fixed / bad if bad else math.nan
        verdict = ("none" if bad == 0 else "detection/tracking" if share >= 2 / 3
                   else "DONUT" if share <= 1 / 3 else "mixed")
        totals.append({
            "weather": label, "segments": len(part), "judged": int(part.judged.sum()),
            "bad_before": bad, "bad_after_same": int(part.bad_after_same.sum()),
            "newly_bad": int(part.newly_bad.sum()), "fixed": fixed, "fixed_share": share,
            "mean_ade_before": float(part.mean_ade_before.mean()),
            "mean_ade_after": float(part.mean_ade_after.mean()),
            "mean_cv_true": float(part.mean_cv_true.mean()), "verdict": verdict,
            "stayed_short_history": int(part.stayed_short_history.sum()),
        })
    print(f"\n[weather totals]\n{pd.DataFrame(totals).round(3).to_string(index=False)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
