#!/usr/bin/env python3
"""Score a track run on the clip windows in configs/viz/clips.yaml."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from snowblind.data.classes import IGNORE
from snowblind.data.dataset import SnowblindDataset, select_processed_frames
from snowblind.data.geometry import wrap_yaw
from snowblind.eval.tracking import clear_mot, match_sequence, moving_track_ids
from snowblind.track.base import TRACKS_FILE, read_tracks

CLASSES = ("Car", "Truck", "Bus", "Pedestrian", "Bicycle")
FIELDS = (
    "clip",
    "group",
    "cls",
    "objects",
    "mota",
    "miss_rate",
    "fp_rate",
    "switch_rate",
    "precision",
    "recall",
    "n_moving",
    "hdg_med_deg",
    "hdg_90",
    "hdg_180",
    "vel_err_med",
    "speed_ratio_med",
)
GROUPS = {"cadc": "snow", "cadc_clear": "clear"}


def _clip_frames(dataset: SnowblindDataset, clip: dict) -> list:
    processed = select_processed_frames(
        dataset.frames(clip["drive"]), dataset.dataset
    )
    first_ns, last_ns = clip.get("first_ns"), clip.get("last_ns")
    if first_ns is not None and last_ns is not None:
        return [f for f in processed if first_ns <= f.timestamp_ns <= last_ns]
    return [
        f
        for f in processed
        if clip["first_frame"] <= f.frame_idx <= clip["last_frame"]
    ]


def _true_velocities(dataset: SnowblindDataset, drive_id: str) -> tuple[dict, set[str]]:
    """ENU velocities from neighbouring labeled boxes and moving track ids."""
    observations: dict[str, list[tuple[int, np.ndarray]]] = {}
    all_frames = dataset.frames(drive_id)
    for frame in all_frames:
        for box in frame.boxes:
            if box.cls != IGNORE:
                observations.setdefault(box.track_id, []).append(
                    (int(frame.timestamp_ns), np.asarray(box.center_enu[:2], dtype=np.float64))
                )
    velocities: dict[tuple[str, int], np.ndarray] = {}
    for track_id, obs in observations.items():
        obs.sort(key=lambda item: item[0])
        for index, (stamp, xy) in enumerate(obs):
            prev = obs[index - 1] if index > 0 else None
            nxt = obs[index + 1] if index + 1 < len(obs) else None
            if prev is not None and nxt is not None:
                vel = (nxt[1] - prev[1]) / ((nxt[0] - prev[0]) * 1e-9)
            elif nxt is not None:
                vel = (nxt[1] - xy) / ((nxt[0] - stamp) * 1e-9)
            elif prev is not None:
                vel = (xy - prev[1]) / ((stamp - prev[0]) * 1e-9)
            else:
                vel = np.zeros(2, dtype=np.float64)
            velocities[(track_id, stamp)] = vel
    return velocities, moving_track_ids(all_frames, dataset.dataset)


def _moving_samples(
    matches: list, velocities: dict, moving: set[str]
) -> list[dict[str, float]]:
    samples = []
    for match in matches:
        for box, hyp, _ in match.pairs:
            if box.track_id not in moving:
                continue
            true_vel = velocities.get((box.track_id, int(match.timestamp_ns)))
            if true_vel is None:
                continue
            track_vel = np.asarray(hyp.vel_enu, dtype=np.float64).reshape(2)
            true_speed = float(np.linalg.norm(true_vel))
            samples.append(
                {
                    "cls": box.cls,
                    "heading": abs(math.degrees(wrap_yaw(float(hyp.yaw_enu) - float(box.yaw_enu)))),
                    "vel_err": float(np.linalg.norm(track_vel - true_vel)),
                    "ratio": float(np.linalg.norm(track_vel)) / true_speed
                    if true_speed > 1e-6
                    else float("nan"),
                }
            )
    return samples


def _rows(
    name: str,
    group: str,
    matches: list,
    classes: tuple[str, ...],
    samples: list[dict[str, float]],
) -> list[dict]:
    rows = []
    for cls in ("all", *classes):
        stats = clear_mot(matches, None if cls == "all" else cls)
        objects = stats["objects"]
        cls_samples = [s for s in samples if cls == "all" or s["cls"] == cls]
        heading = np.asarray([s["heading"] for s in cls_samples], dtype=np.float64)
        ratio = [s["ratio"] for s in cls_samples if not math.isnan(s["ratio"])]
        row = {
            "clip": name,
            "group": group,
            "cls": cls,
            "objects": objects,
            "mota": stats["mota"],
            "miss_rate": stats["fn"] / objects if objects else float("nan"),
            "fp_rate": stats["fp"] / objects if objects else float("nan"),
            "switch_rate": stats["idsw"] / objects if objects else float("nan"),
            "precision": stats["precision"],
            "recall": stats["recall"],
            "n_moving": len(cls_samples),
            "hdg_med_deg": float(np.median(heading)) if len(heading) else float("nan"),
            "hdg_90": float(np.mean((heading >= 45.0) & (heading <= 135.0)))
            if len(heading)
            else float("nan"),
            "hdg_180": float(np.mean(heading > 135.0)) if len(heading) else float("nan"),
            "vel_err_med": float(np.median([s["vel_err"] for s in cls_samples]))
            if cls_samples
            else float("nan"),
            "speed_ratio_med": float(np.median(ratio)) if ratio else float("nan"),
        }
        rows.append(row)
    return rows


def _format(value: float) -> str:
    if math.isnan(value):
        return "nan"
    return f"{value:.3f}"


def _print_rows(title: str, rows: list[dict]) -> None:
    print(f"\n{title}")
    header = " ".join(
        [
            f"{'class':<12}", f"{'objects':>9}", f"{'mota':>8}", f"{'miss':>8}",
            f"{'fp':>8}", f"{'sw':>8}", f"{'prec':>8}", f"{'rec':>8}",
            f"{'hdg':>7}", f"{'h90':>7}", f"{'h180':>7}", f"{'verr':>7}", f"{'vrat':>7}",
        ]
    )
    print(header)
    for row in rows:
        print(
            " ".join(
                [
                    f"{row['cls']:<12}", f"{row['objects']:>9}", f"{_format(row['mota']):>8}",
                    f"{_format(row['miss_rate']):>8}", f"{_format(row['fp_rate']):>8}",
                    f"{_format(row['switch_rate']):>8}", f"{_format(row['precision']):>8}",
                    f"{_format(row['recall']):>8}", f"{_format(row['hdg_med_deg']):>7}",
                    f"{_format(row['hdg_90']):>7}", f"{_format(row['hdg_180']):>7}",
                    f"{_format(row['vel_err_med']):>7}", f"{_format(row['speed_ratio_med']):>7}",
                ]
            )
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="/home/kevin/data/snowblind")
    parser.add_argument(
        "--runs-dir",
        default=os.environ.get("SNOWBLIND_RUNS_DIR", str(REPO_ROOT / "runs")),
    )
    parser.add_argument("--clips", default=str(REPO_ROOT / "configs" / "viz" / "clips.yaml"))
    parser.add_argument("--run", required=True, help="track run name under runs/track")
    parser.add_argument("--range", type=float, default=50.0)
    parser.add_argument("--min-points", type=int, default=1)
    parser.add_argument("--max-distance", type=float, default=2.0)
    parser.add_argument(
        "--per-class",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--out", default=None, help="CSV path")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.clips).read_text()) or {}
    clips = config.get("clips", [])
    if not clips:
        parser.error(f"no clips in {args.clips}")

    datasets: dict[str, SnowblindDataset] = {}
    drive_data: dict[tuple[str, str], tuple[dict, set[str]]] = {}
    frames_by_clip: dict[str, list] = {}
    matches_by_clip: list[tuple[dict, list]] = []
    for clip in clips:
        dataset_name = clip["dataset"]
        if dataset_name not in datasets:
            datasets[dataset_name] = SnowblindDataset(
                args.root, dataset_name, None, part="labeled"
            )
        dataset = datasets[dataset_name]
        drive_key = (dataset_name, clip["drive"])
        if drive_key not in drive_data:
            drive_data[drive_key] = _true_velocities(dataset, clip["drive"])
        frames = _clip_frames(dataset, clip)
        tracks = read_tracks(
            Path(args.runs_dir)
            / "track"
            / args.run
            / dataset_name
            / clip["drive"]
            / TRACKS_FILE
        )
        hyps: dict[int, list] = {}
        for track in tracks:
            hyps.setdefault(int(track.timestamp_ns), []).append(track)
        matches = match_sequence(
            frames,
            hyps,
            range_m=args.range,
            min_points=args.min_points,
            max_distance=args.max_distance,
            per_class=args.per_class,
        )
        frames_by_clip[clip["name"]] = frames
        matches_by_clip.append((clip, matches))

    rows: list[dict] = []
    by_group: dict[str, list] = {"snow": [], "clear": []}
    samples_by_group: dict[str, list] = {"snow": [], "clear": []}
    for clip, matches in matches_by_clip:
        group = GROUPS[clip["dataset"]]
        by_group[group].extend(matches)
        velocities, moving = drive_data[(clip["dataset"], clip["drive"])]
        samples = _moving_samples(matches, velocities, moving)
        samples_by_group[group].extend(samples)
        clip_rows = _rows(clip["name"], group, matches, CLASSES, samples)
        rows.extend(clip_rows)
        _print_rows(
            f"{clip['name']} ({group}, {clip['dataset']} {clip['drive']}, "
            f"{len(frames_by_clip[clip['name']])} frames)",
            clip_rows,
        )

    for group in ("snow", "clear"):
        if not by_group[group]:
            continue
        total_rows = _rows(
            f"{group}_total", group, by_group[group], CLASSES, samples_by_group[group]
        )
        rows.extend(total_rows)
        _print_rows(f"{group}_total", total_rows)

    out = Path(args.out) if args.out else (
        Path(args.runs_dir) / "eval" / "clip_report" / f"{args.run}.csv"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        f"{value:.6f}"
                        if isinstance(value, float) and not math.isnan(value)
                        else value
                    )
                    for key, value in row.items()
                }
            )
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
