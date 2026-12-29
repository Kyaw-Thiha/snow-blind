#!/usr/bin/env python3
"""Per-clip forecast evaluation against CADC true tracks (minADE/minFDE, ML and CV baselines)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from snowblind.data.classes import IGNORE
from snowblind.data.dataset import SnowblindDataset, select_processed_frames
from snowblind.eval.metrics import forecast_error, greedy_match
from snowblind.eval.tracking import moving_track_ids

RANGE_M = 50.0
MIN_POINTS = 1
MATCH_M = 2.0
HORIZON_S = 3.0
MIN_HISTORY_S = 2.0
MIN_FUTURE_S = 3.0
TOL_NS = 1_000_000
CLASS_ORDER = ("Car", "Pedestrian", "Truck", "Bus", "Bicycle")
CSV_FIELDS = (
    "run",
    "history",
    "scope",
    "class",
    "n_agents",
    "n_covered",
    "coverage",
    "minADE3",
    "minFDE3",
    "ML_ADE3",
    "CV_ADE3",
    "n_anchors",
)


@dataclass
class Clip:
    name: str
    dataset: str
    drive: str
    first_frame: int
    last_frame: int
    first_ns: int
    last_ns: int


@dataclass
class DriveData:
    clip: Clip
    processed: list
    boxes_by_ts: dict[int, list]
    tracks: dict[str, tuple[np.ndarray, np.ndarray]]
    moving_ids: set[str]
    start_ns: int
    end_ns: int


@dataclass
class AgentRecord:
    key: tuple[str, int, str]
    scope: str
    group: str
    cls: str
    anchor_ns: int
    covered: bool
    history_s: float = math.nan
    minade3: float = math.nan
    minfde3: float = math.nan
    mlade3: float = math.nan
    cvade3: float = math.nan


def load_clips(path: Path) -> list[Clip]:
    data = yaml.safe_load(path.read_text())
    fields = Clip.__dataclass_fields__
    return [Clip(**{key: entry[key] for key in fields}) for entry in data["clips"]]


def load_drive_data(clip: Clip, root: str | Path) -> DriveData:
    dataset = SnowblindDataset(root, clip.dataset, None, part="labeled")
    frames = sorted(dataset.frames(clip.drive), key=lambda frame: frame.timestamp_ns)
    processed = select_processed_frames(frames, clip.dataset)
    boxes_by_ts: dict[int, list] = {}
    observations: dict[str, list[tuple[int, float, float]]] = {}
    for frame in frames:
        boxes = [box for box in frame.boxes if box.cls != IGNORE]
        boxes_by_ts[frame.timestamp_ns] = boxes
        for box in boxes:
            observations.setdefault(box.track_id, []).append(
                (
                    int(frame.timestamp_ns),
                    float(box.center_enu[0]),
                    float(box.center_enu[1]),
                )
            )
    tracks = {}
    for track_id, items in observations.items():
        items.sort(key=lambda item: item[0])
        tracks[track_id] = (
            np.asarray([item[0] for item in items], dtype=np.int64),
            np.asarray([(item[1], item[2]) for item in items], dtype=np.float64),
        )
    return DriveData(
        clip=clip,
        processed=processed,
        boxes_by_ts=boxes_by_ts,
        tracks=tracks,
        moving_ids=moving_track_ids(frames, clip.dataset),
        start_ns=int(frames[0].timestamp_ns),
        end_ns=int(frames[-1].timestamp_ns),
    )


def clip_anchors(drive: DriveData) -> list:
    """Processed frames inside the clip with enough drive before and after."""
    clip = drive.clip
    anchors = []
    for frame in drive.processed:
        if not clip.first_frame <= frame.frame_idx <= clip.last_frame:
            continue
        if not clip.first_ns <= frame.timestamp_ns <= clip.last_ns:
            continue
        if frame.timestamp_ns - drive.start_ns < round(MIN_HISTORY_S * 1e9):
            continue
        if frame.timestamp_ns + round(MIN_FUTURE_S * 1e9) > drive.end_ns:
            continue
        anchors.append(frame)
    return anchors


def load_forecasts(
    path: Path, anchors: set[int]
) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    table = pq.read_table(
        path, columns=["anchor_ns", "track_id", "mode", "prob", "xy_enu", "t_offset_s"]
    ).to_pydict()
    grouped: dict[tuple[int, int], list[tuple[int, float, np.ndarray, np.ndarray]]] = {}
    for anchor, track_id, mode, prob, xy, offsets in zip(
        table["anchor_ns"],
        table["track_id"],
        table["mode"],
        table["prob"],
        table["xy_enu"],
        table["t_offset_s"],
    ):
        anchor = int(anchor)
        if anchor not in anchors:
            continue
        grouped.setdefault((anchor, int(track_id)), []).append(
            (
                int(mode),
                float(prob),
                np.asarray(xy, dtype=np.float64),
                np.asarray(offsets, dtype=np.float64),
            )
        )
    result = {}
    for key, items in grouped.items():
        items.sort(key=lambda item: item[0])
        modes = np.stack([item[2] for item in items])
        probs = np.asarray([item[1] for item in items], dtype=np.float64)
        offsets = items[0][3]
        result[key] = (modes, offsets, probs)
    return result


def load_track_positions(
    path: Path, anchors: set[int]
) -> tuple[dict[int, dict[int, np.ndarray]], dict[tuple[int, int], float]]:
    table = pq.read_table(
        path, columns=["timestamp_ns", "track_id", "center_enu"]
    ).to_pydict()
    positions: dict[int, dict[int, np.ndarray]] = {}
    stamps_by_track: dict[int, list[int]] = {}
    for stamp, track_id, center in zip(
        table["timestamp_ns"], table["track_id"], table["center_enu"]
    ):
        stamp = int(stamp)
        track_id = int(track_id)
        stamps_by_track.setdefault(track_id, []).append(stamp)
        if stamp in anchors:
            positions.setdefault(stamp, {})[track_id] = np.asarray(
                center[:2], dtype=np.float64
            )
    history: dict[tuple[int, int], float] = {}
    for track_id, stamps in stamps_by_track.items():
        stamps.sort()
        for stamp in stamps:
            if stamp in anchors:
                # Input history spans at most the 5 s DONUT window.
                history[(stamp, track_id)] = min(
                    max(0.0, (stamp - stamps[0]) * 1e-9), 5.0
                )
    return positions, history


def constant_velocity_ade(
    anchor_ns: int,
    times: np.ndarray,
    xy: np.ndarray,
    offsets: np.ndarray,
) -> float:
    """ADE of a constant-velocity extrapolation from the last true step."""
    past = times <= anchor_ns
    past_times = times[past]
    past_xy = xy[past]
    if len(past_times) >= 2 and past_times[-1] > past_times[-2]:
        velocity = (past_xy[-1] - past_xy[-2]) / (
            (past_times[-1] - past_times[-2]) * 1e-9
        )
    else:
        velocity = np.zeros(2, dtype=np.float64)
    start = np.array(
        [
            np.interp(anchor_ns, times, xy[:, 0]),
            np.interp(anchor_ns, times, xy[:, 1]),
        ],
        dtype=np.float64,
    )
    modes = (start[None, None, :] + offsets[None, :, None] * velocity).reshape(
        1, len(offsets), 2
    )
    error = forecast_error(modes, offsets, times, xy, anchor_ns, HORIZON_S)
    return float(error[0]) if error is not None else math.nan


def evaluate_clip(
    run_name: str,
    clips: list[Clip],
    drive_cache: dict[tuple[str, str], DriveData],
    root: str | Path,
    runs_dir: Path,
) -> list[AgentRecord]:
    records: list[AgentRecord] = []
    for clip in clips:
        drive_key = (clip.dataset, clip.drive)
        if drive_key not in drive_cache:
            drive_cache[drive_key] = load_drive_data(clip, root)
        drive = drive_cache[drive_key]
        anchors = clip_anchors(drive)
        anchor_ns_set = {frame.timestamp_ns for frame in anchors}
        run_dir = runs_dir / "predict" / run_name / clip.dataset / clip.drive
        meta_path = run_dir / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"missing predict run metadata: {meta_path}")
        meta = json.loads(meta_path.read_text())
        upstream_rel = (meta.get("upstream") or {}).get("track")
        if not upstream_rel:
            raise ValueError(f"{meta_path} has no upstream track")
        upstream = Path(upstream_rel)
        if not upstream.is_absolute():
            upstream = REPO_ROOT / upstream
        track_path = upstream / clip.dataset / clip.drive / "tracks.parquet"
        if not track_path.is_file():
            raise FileNotFoundError(f"missing upstream tracks: {track_path}")
        forecasts = load_forecasts(run_dir / "forecasts.parquet", anchor_ns_set)
        positions, track_history = load_track_positions(track_path, anchor_ns_set)
        group = "clear" if clip.dataset == "cadc_clear" else "snow"
        for anchor in anchors:
            anchor_ns = int(anchor.timestamp_ns)
            ego = np.asarray(anchor.T_enu_lidar[:2, 3], dtype=np.float64)
            agents = []
            for box in drive.boxes_by_ts.get(anchor_ns, ()):
                if box.track_id not in drive.moving_ids:
                    continue
                if box.points_count < MIN_POINTS:
                    continue
                if float(np.linalg.norm(box.center_enu[:2] - ego)) > RANGE_M:
                    continue
                times, xy = drive.tracks[box.track_id]
                # GT track must span anchor to the horizon (1 ms tolerance).
                end_ns = anchor_ns + round(HORIZON_S * 1e9)
                if (
                    len(times) < 2
                    or times[0] > anchor_ns + TOL_NS
                    or times[-1] < end_ns - TOL_NS
                ):
                    continue
                agents.append(box)
            if not agents:
                continue
            anchor_forecasts = {
                track_id: value
                for (stamp, track_id), value in forecasts.items()
                if stamp == anchor_ns
            }
            anchor_positions = positions.get(anchor_ns, {})
            pred_ids = [
                track_id
                for track_id in anchor_forecasts
                if track_id in anchor_positions
            ]
            gt_xy = np.asarray(
                [box.center_enu[:2] for box in agents], dtype=np.float64
            )
            pred_xy = (
                np.asarray(
                    [anchor_positions[track_id] for track_id in pred_ids],
                    dtype=np.float64,
                )
                if pred_ids
                else np.zeros((0, 2), dtype=np.float64)
            )
            matched = {
                gt_index: pred_ids[pred_index]
                for gt_index, pred_index in greedy_match(
                    gt_xy, pred_xy, MATCH_M
                )
            }
            for gt_index, box in enumerate(agents):
                key = (clip.name, anchor_ns, box.track_id)
                times, xy = drive.tracks[box.track_id]
                true_history_s = min(max(0.0, (anchor_ns - int(times[0])) * 1e-9), 5.0)
                pred_id = matched.get(gt_index)
                history_s = (
                    track_history.get((anchor_ns, pred_id), true_history_s)
                    if pred_id is not None
                    else true_history_s
                )
                record = AgentRecord(
                    key=key,
                    scope=clip.name,
                    group=group,
                    cls=box.cls,
                    anchor_ns=anchor_ns,
                    covered=False,
                    history_s=history_s,
                )
                if pred_id is not None:
                    modes, offsets, probs = anchor_forecasts[pred_id]
                    error = forecast_error(
                        modes, offsets, times, xy, anchor_ns, HORIZON_S
                    )
                    if error is not None:
                        best = int(np.argmax(probs))
                        ml_error = forecast_error(
                            modes[best : best + 1],
                            offsets,
                            times,
                            xy,
                            anchor_ns,
                            HORIZON_S,
                        )
                        if ml_error is not None:
                            record.covered = True
                            record.minade3 = float(error[0])
                            record.minfde3 = float(error[1])
                            record.mlade3 = float(ml_error[0])
                            record.cvade3 = constant_velocity_ade(
                                anchor_ns, times, xy, offsets
                            )
                records.append(record)
    return records


def _mean(values: list[float]) -> float:
    values = [value for value in values if math.isfinite(value)]
    return float(np.mean(values)) if values else math.nan


def summarize(records: list[AgentRecord], run_name: str, clips: list[Clip]) -> list[dict]:
    classes = [cls for cls in CLASS_ORDER if any(r.cls == cls for r in records)]
    for cls in sorted({r.cls for r in records} - set(CLASS_ORDER)):
        classes.append(cls)
    categories = [("class", cls) for cls in ("ALL", *classes)]
    clip_names = {clip.name for clip in clips}
    scopes = [clip.name for clip in clips] + ["snow", "clear"]
    rows = []
    for scope in scopes:
        in_scope = [
            record
            for record in records
            if (record.scope == scope if scope in clip_names else record.group == scope)
        ]
        for kind, value in categories:
            selected = (
                in_scope
                if kind == "class" and value == "ALL"
                else [record for record in in_scope if record.cls == value]
            )
            for history_label, bucket in (
                ("all", selected),
                ("<1s", [r for r in selected if r.history_s < 1.0]),
                (">=1s", [r for r in selected if r.history_s >= 1.0]),
            ):
                covered = [record for record in bucket if record.covered]
                rows.append(
                    {
                        "run": run_name,
                        "history": history_label,
                        "scope": scope,
                        "class": value,
                        "n_agents": len(bucket),
                        "n_covered": len(covered),
                        "coverage": len(covered) / len(bucket) if bucket else math.nan,
                        "minADE3": _mean([r.minade3 for r in covered]),
                        "minFDE3": _mean([r.minfde3 for r in covered]),
                        "ML_ADE3": _mean([r.mlade3 for r in covered]),
                        "CV_ADE3": _mean([r.cvade3 for r in covered]),
                        "n_anchors": len({r.anchor_ns for r in bucket}),
                    }
                )
    return rows


def pair_common_rows(
    records_a: list[AgentRecord],
    records_b: list[AgentRecord],
    run_a: str,
    run_b: str,
) -> list[dict]:
    common_a = {record.key: record for record in records_a if record.covered}
    common_b = {record.key: record for record in records_b if record.covered}
    keys = [key for key in common_a if key in common_b]
    rows = []
    scopes = ["all", "snow", "clear"]
    classes = ["ALL"] + sorted(
        {common_a[key].cls for key in keys},
        key=lambda cls: (
            CLASS_ORDER.index(cls) if cls in CLASS_ORDER else len(CLASS_ORDER),
            cls,
        ),
    )
    for scope in scopes:
        for cls in classes:
            selected = [
                key
                for key in keys
                if (scope == "all" or common_a[key].group == scope)
                and (cls == "ALL" or common_a[key].cls == cls)
            ]
            row = {
                "pair": f"{run_a} vs {run_b}",
                "scope": scope,
                "class": cls,
                "n_common": len(selected),
            }
            for label, records in ((run_a, common_a), (run_b, common_b)):
                covered = [records[key] for key in selected]
                row[f"{label}_minADE3"] = _mean([r.minade3 for r in covered])
                row[f"{label}_minFDE3"] = _mean([r.minfde3 for r in covered])
                row[f"{label}_ML_ADE3"] = _mean([r.mlade3 for r in covered])
                row[f"{label}_CV_ADE3"] = _mean([r.cvade3 for r in covered])
            rows.append(row)
    return rows


def _format(value: object, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "-"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{float(value):.{digits}f}"


def print_table(rows: list[dict], title: str) -> None:
    print(f"\n{title}")
    header = (
        f"{'run':<12} {'history':<6} {'scope':<8} {'class':<10} {'n':>5} {'cov':>5} "
        f"{'cover':>6} {'minADE':>7} {'minFDE':>7} {'ML_ADE':>7} {'CV_ADE':>7}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['run']:<12} {row['history']:<6} {row['scope']:<8} {row['class']:<10} "
            f"{row['n_agents']:>5d} {row['n_covered']:>5d} "
            f"{_format(row['coverage']):>6} {_format(row['minADE3']):>7} "
            f"{_format(row['minFDE3']):>7} {_format(row['ML_ADE3']):>7} "
            f"{_format(row['CV_ADE3']):>7}"
        )


def print_pair_table(rows: list[dict], runs: tuple[str, str]) -> None:
    run_a, run_b = runs
    print(f"\nCommon covered agents: {run_a} vs {run_b}")
    header = (
        f"{'scope':<6} {'class':<10} {'n':>5} "
        f"{run_a + ' ADE':>12} {'FDE':>7} {'ML':>7} {'CV':>7} "
        f"{run_b + ' ADE':>12} {'FDE':>7} {'ML':>7} {'CV':>7}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['scope']:<6} {row['class']:<10} {row['n_common']:>5d} "
            f"{_format(row[f'{run_a}_minADE3']):>12} "
            f"{_format(row[f'{run_a}_minFDE3']):>7} "
            f"{_format(row[f'{run_a}_ML_ADE3']):>7} "
            f"{_format(row[f'{run_a}_CV_ADE3']):>7} "
            f"{_format(row[f'{run_b}_minADE3']):>12} "
            f"{_format(row[f'{run_b}_minFDE3']):>7} "
            f"{_format(row[f'{run_b}_ML_ADE3']):>7} "
            f"{_format(row[f'{run_b}_CV_ADE3']):>7}"
        )


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = {}
            for field in fields:
                value = row.get(field, "")
                if isinstance(value, float):
                    out[field] = "" if not math.isfinite(value) else f"{value:.6f}"
                else:
                    out[field] = value
            writer.writerow(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs="+", required=True)
    parser.add_argument(
        "--clips", default=str(REPO_ROOT / "configs" / "viz" / "clips.yaml")
    )
    parser.add_argument(
        "--root", default=os.environ.get("SNOWBLIND_DATA_ROOT", "/home/kevin/data/snowblind")
    )
    parser.add_argument(
        "--runs-dir", default=os.environ.get("SNOWBLIND_RUNS_DIR", str(REPO_ROOT / "runs"))
    )
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)

    clips = load_clips(Path(args.clips))
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir) if args.out_dir else runs_dir / "eval" / "clip_forecast"
    drive_cache: dict[tuple[str, str], DriveData] = {}
    all_records: dict[str, list[AgentRecord]] = {}
    for run_name in args.run:
        records = evaluate_clip(run_name, clips, drive_cache, args.root, runs_dir)
        all_records[run_name] = records
        rows = summarize(records, run_name, clips)
        write_csv(out_dir / f"{run_name}.csv", rows, CSV_FIELDS)
        print_table(rows, f"Forecast clip evaluation: {run_name}")
    if len(args.run) == 2:
        run_a, run_b = args.run
        pairs = pair_common_rows(
            all_records[run_a], all_records[run_b], run_a, run_b
        )
        pair_fields = (
            "pair",
            "scope",
            "class",
            "n_common",
            *[f"{run}_minADE3" for run in (run_a, run_b)],
            *[f"{run}_minFDE3" for run in (run_a, run_b)],
            *[f"{run}_ML_ADE3" for run in (run_a, run_b)],
            *[f"{run}_CV_ADE3" for run in (run_a, run_b)],
        )
        write_csv(out_dir / f"{run_a}__vs__{run_b}.csv", pairs, pair_fields)
        print_pair_table(pairs, (run_a, run_b))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
