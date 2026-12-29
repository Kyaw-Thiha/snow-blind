#!/usr/bin/env python3
"""Render top false-positive crops and per-clip contact sheets for the shared clips."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from snowblind.data.dataset import SnowblindDataset, select_processed_frames
from snowblind.data.geometry import compose, invert, transform_points
from snowblind.detect.base import Detection, read_detections
from snowblind.eval.tracking import match_sequence
from snowblind.viz.camera import CameraBox, FrontCamera, project_box
from snowblind.viz.topdown import TopDownPanel, TopDownView

TOP_N = 20
CHAIN_STATIONARY_M = 2.0
CHAIN_MOVING_M = 4.0
MOVING_SPEED_MPS = 0.5
NEARBY_GT_M = 35.0
TOPDOWN_M = 10.0
CARD_W, CARD_H = 1200, 620
CAM_W, CAM_H = 760, 540
TOPDOWN_PX = 400
SHEET_COLS, SHEET_ROWS = 4, 5
SHEET_CARD_W, SHEET_CARD_H = 600, 310
SHEET_HEADER = 48

INDEX_FIELDS = (
    "rank",
    "file",
    "clip",
    "class",
    "score",
    "range_m",
    "points_in_box",
    "frames",
    "camera",
    "frame_idx",
    "timestamp_ns",
    "x_enu",
    "y_enu",
    "chain_length",
    "verdict",
    "verdict_detail",
)


@dataclass
class Chain:
    detections: list[tuple[Detection, int, object]]

    def best(self):
        return max(self.detections, key=lambda item: item[0].score)


def _speed(det: Detection) -> float:
    return float(np.linalg.norm(np.asarray(det.vel_enu, dtype=np.float64)))


def _box_inside_lidar(points: np.ndarray, det: Detection) -> int:
    center = np.asarray(det.center_lidar, dtype=np.float64)
    length, width, height = (float(v) for v in det.size_lwh)
    d = points - center
    c, s = math.cos(det.yaw_lidar), math.sin(det.yaw_lidar)
    along = d[:, 0] * c + d[:, 1] * s
    across = -d[:, 0] * s + d[:, 1] * c
    inside = (
        (np.abs(along) <= length / 2.0)
        & (np.abs(across) <= width / 2.0)
        & (np.abs(d[:, 2]) <= height / 2.0)
    )
    return int(inside.sum())


def _chain_false_positives(matches, frames_by_ts: dict[int, object]) -> list[Chain]:
    completed: list[Chain] = []
    active: list[Chain] = []
    for match in matches:
        frame = frames_by_ts[int(match.timestamp_ns)]
        fps = list(match.false_positives)
        assigned_chain: dict[int, int] = {}
        used_fp: set[int] = set()
        candidates = []
        for ci, chain in enumerate(active):
            prev_det = chain.detections[-1][0]
            moving = _speed(prev_det) > MOVING_SPEED_MPS
            prev_xy = np.asarray(prev_det.center_enu[:2], dtype=np.float64)
            for fi, det in enumerate(fps):
                if det.cls != prev_det.cls:
                    continue
                limit = CHAIN_MOVING_M if moving or _speed(det) > MOVING_SPEED_MPS else CHAIN_STATIONARY_M
                dist = float(np.linalg.norm(np.asarray(det.center_enu[:2]) - prev_xy))
                if dist <= limit:
                    candidates.append((dist, ci, fi))
        for _, ci, fi in sorted(candidates):
            if ci in assigned_chain or fi in used_fp:
                continue
            assigned_chain[ci] = fi
            used_fp.add(fi)
        next_active: list[Chain] = []
        for ci, chain in enumerate(active):
            if ci in assigned_chain:
                fi = assigned_chain[ci]
                chain.detections.append((fps[fi], int(frame.frame_idx), frame))
                next_active.append(chain)
            else:
                completed.append(chain)
        for fi, det in enumerate(fps):
            if fi in used_fp:
                continue
            next_active.append(Chain([(det, int(frame.frame_idx), frame)]))
        active = next_active
    completed.extend(active)
    return completed


def _visible_camera(
    dataset: SnowblindDataset, drive, frame, det: Detection
) -> int | None:
    best = None
    best_score = 0.0
    for cam_index, camera in enumerate(drive.calib.cameras):
        if not (dataset.root / frame.camera_paths[cam_index]).is_file():
            continue
        T_cam_enu = compose(camera.T_cam_lidar, invert(frame.T_enu_lidar))
        depth, uv = project_box(
            T_cam_enu, camera.camera_matrix, det.center_enu, det.size_lwh, det.yaw_enu
        )
        valid = depth > 0.2
        if int(valid.sum()) < 2:
            continue
        width, height = camera.image_width, camera.image_height
        points = uv[valid]
        points = points[np.isfinite(points).all(axis=1)]
        if len(points) == 0:
            continue
        x0 = max(0.0, float(points[:, 0].min()))
        x1 = min(float(width), float(points[:, 0].max()))
        y0 = max(0.0, float(points[:, 1].min()))
        y1 = min(float(height), float(points[:, 1].max()))
        area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        inside = (
            (points[:, 0] >= 0) & (points[:, 0] < width)
            & (points[:, 1] >= 0) & (points[:, 1] < height)
        )
        n_inside = int(inside.sum())
        if n_inside == 0:
            continue
        score = area * (0.5 + n_inside / 8.0)
        if score > best_score:
            best_score = score
            best = cam_index
    return best


def _camera_crop(
    dataset: SnowblindDataset,
    drive,
    frame,
    det: Detection,
    cam_index: int,
) -> tuple[np.ndarray, float]:
    camera = drive.calib.cameras[cam_index]
    image_rgb = dataset.load_image(frame, cam_index)
    image_bgr = np.ascontiguousarray(image_rgb[:, :, ::-1])
    fc = FrontCamera(camera, frame, image_bgr)
    # Grey true boxes nearby provide context for whether the false positive sits on an object.
    fp_xy = np.asarray(det.center_enu[:2], dtype=np.float64)
    for box in frame.boxes:
        if float(np.linalg.norm(np.asarray(box.center_enu[:2]) - fp_xy)) > NEARBY_GT_M:
            continue
        fc.draw(
            CameraBox(
                center_enu=box.center_enu,
                size=box.size,
                yaw_enu=box.yaw_enu,
                colour=(165, 165, 165),
                thickness=1,
                priority=0,
            )
        )
    fc.draw(
        CameraBox(
            center_enu=det.center_enu,
            size=det.size_lwh,
            yaw_enu=det.yaw_enu,
            colour=(255, 0, 255),
            label=f"FP {det.cls} {det.score:.2f}",
            thickness=3,
            priority=10,
        )
    )
    fc.finish()
    depth, uv = project_box(
        fc.T_cam_enu, fc.K, det.center_enu, det.size_lwh, det.yaw_enu
    )
    valid = depth > 0.2
    points = uv[valid][np.isfinite(uv[valid]).all(axis=1)]
    if len(points):
        x0, y0 = points.min(axis=0)
        x1, y1 = points.max(axis=0)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        bw, bh = max(24.0, x1 - x0), max(24.0, y1 - y0)
    else:
        cx, cy, bw, bh = fc.width / 2.0, fc.height / 2.0, 100.0, 100.0
    aspect = CAM_W / CAM_H
    crop_w = max(bw * 2.4 + 160.0, 420.0)
    crop_h = max(bh * 2.4 + 140.0, crop_w / aspect)
    crop_w = max(crop_w, crop_h * aspect)
    if crop_w > fc.width:
        crop_w = float(fc.width)
        crop_h = crop_w / aspect
    if crop_h > fc.height:
        crop_h = float(fc.height)
        crop_w = crop_h * aspect
    x0 = int(round(np.clip(cx - crop_w / 2.0, 0, max(0.0, fc.width - crop_w))))
    y0 = int(round(np.clip(cy - crop_h / 2.0, 0, max(0.0, fc.height - crop_h))))
    x1 = min(fc.width, x0 + int(round(crop_w)))
    y1 = min(fc.height, y0 + int(round(crop_h)))
    crop = fc.image[y0:y1, x0:x1]
    crop = cv2.resize(crop, (CAM_W, CAM_H), interpolation=cv2.INTER_AREA)
    return crop, float(np.linalg.norm(fp_xy - np.asarray(frame.T_enu_lidar[:2, 3])))


def _topdown_view(
    dataset: SnowblindDataset,
    frame,
    det: Detection,
    lidar_points: np.ndarray,
) -> np.ndarray:
    center_xy = (float(det.center_enu[0]), float(det.center_enu[1]))
    view = TopDownView(
        TOPDOWN_PX,
        TOPDOWN_PX,
        center_xy,
        yaw=0.0,
        pixels_per_metre=TOPDOWN_PX / TOPDOWN_M,
    )
    panel = TopDownPanel(view)
    enu = transform_points(frame.T_enu_lidar, lidar_points)
    panel.draw_points(enu[:, :2], enu[:, 2], z_range=(-1.5, 4.0))
    fp_xy = np.asarray(det.center_enu[:2], dtype=np.float64)
    for box in frame.boxes:
        if float(np.linalg.norm(np.asarray(box.center_enu[:2]) - fp_xy)) > TOPDOWN_M * 0.75:
            continue
        panel.draw_box(
            box.center_enu,
            box.size,
            box.yaw_enu,
            colour=(160, 160, 160),
            thickness=1,
        )
    panel.draw_box(
        det.center_enu,
        det.size_lwh,
        det.yaw_enu,
        colour=(255, 0, 255),
        thickness=2,
        label=f"FP {det.cls}",
        label_colour=(255, 0, 255),
    )
    return panel.image


def _card(
    clip: dict,
    rank: int,
    chain: Chain,
    camera_crop: np.ndarray,
    topdown: np.ndarray,
    range_m: float,
    points_in_box: int,
    cam_index: int,
) -> np.ndarray:
    det, frame_idx, frame = chain.best()
    canvas = np.full((CARD_H, CARD_W, 3), 18, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (CARD_W - 1, 66), (28, 28, 28), -1)
    caption = (
        f"#{rank:02d} {clip['name']} frame {frame_idx} | class {det.cls} | score {det.score:.3f} | "
        f"range {range_m:.1f} m | points in box {points_in_box} | frames {len(chain.detections)} | cam {cam_index}"
    )
    cv2.putText(
        canvas, caption, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (240, 240, 240), 1, cv2.LINE_AA
    )
    cv2.putText(
        canvas,
        f"timestamp_ns {int(det.timestamp_ns)}   center_enu ({det.center_enu[0]:.1f}, {det.center_enu[1]:.1f})   "
        f"max known GT nearby {NEARBY_GT_M:g} m (grey)",
        (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (185, 185, 185), 1, cv2.LINE_AA,
    )
    canvas[76:76 + CAM_H, 8:8 + CAM_W] = camera_crop
    canvas[86:86 + TOPDOWN_PX, 786:786 + TOPDOWN_PX] = topdown
    cv2.putText(
        canvas, "top-down lidar 10 x 10 m", (786, 506),
        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (205, 205, 205), 1, cv2.LINE_AA,
    )
    cv2.rectangle(canvas, (8, 76), (8 + CAM_W - 1, 76 + CAM_H - 1), (80, 80, 80), 1)
    cv2.rectangle(canvas, (786, 86), (786 + TOPDOWN_PX - 1, 86 + TOPDOWN_PX - 1), (80, 80, 80), 1)
    return canvas


def _sheet(cards: list[np.ndarray], clip_name: str, path: Path) -> None:
    width = SHEET_COLS * SHEET_CARD_W
    height = SHEET_HEADER + SHEET_ROWS * SHEET_CARD_H
    sheet = np.full((height, width, 3), 12, dtype=np.uint8)
    cv2.putText(
        sheet,
        f"{clip_name}: top {len(cards)} false positives (rank, class, score, range, points, frames)",
        (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (240, 240, 240), 1, cv2.LINE_AA,
    )
    for index, card in enumerate(cards):
        row, col = divmod(index, SHEET_COLS)
        small = cv2.resize(card, (SHEET_CARD_W, SHEET_CARD_H), interpolation=cv2.INTER_AREA)
        y = SHEET_HEADER + row * SHEET_CARD_H
        x = col * SHEET_CARD_W
        sheet[y : y + SHEET_CARD_H, x : x + SHEET_CARD_W] = small
    cv2.imwrite(str(path), sheet)


def _load_clip(clip: dict, root: Path):
    dataset = SnowblindDataset(root, clip["dataset"], None, part="labeled")
    drive = dataset.drive_info(clip["drive"])
    all_frames = dataset.frames(clip["drive"])
    processed = select_processed_frames(all_frames, clip["dataset"])
    frames = [
        frame
        for frame in processed
        if clip["first_frame"] <= frame.frame_idx <= clip["last_frame"]
        and clip["first_ns"] <= frame.timestamp_ns <= clip["last_ns"]
    ]
    return dataset, drive, frames


def _existing_verdicts(path: Path) -> dict[tuple[str, str], tuple[str, str]]:
    if not path.is_file():
        return {}
    with open(path, newline="") as handle:
        return {
            (row["rank"], row["file"]): (row.get("verdict", ""), row.get("verdict_detail", ""))
            for row in csv.DictReader(handle)
        }


def process_clip(
    clip: dict,
    root: Path,
    runs_dir: Path,
    detect_run: str,
    out_root: Path,
    force: bool,
) -> None:
    name = clip["name"]
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "index.csv"
    if not force and (out / "sheet.png").is_file() and index_path.is_file():
        print(f"{name}: skip (finished; --force to redo)")
        return
    dataset, drive, frames = _load_clip(clip, root)
    detections = read_detections(
        runs_dir / "detect" / detect_run / clip["dataset"] / clip["drive"] / "detections.parquet"
    )
    hyps: dict[int, list[Detection]] = {}
    for det in detections:
        hyps.setdefault(int(det.timestamp_ns), []).append(det)
    matches = match_sequence(frames, hyps)
    frames_by_ts = {int(frame.timestamp_ns): frame for frame in frames}
    chains = _chain_false_positives(matches, frames_by_ts)
    chains.sort(key=lambda chain: -chain.best()[0].score)
    chosen = chains[:TOP_N]
    verdicts = _existing_verdicts(index_path)
    rows = []
    cards = []
    for rank, chain in enumerate(chosen, start=1):
        det, frame_idx, frame = chain.best()
        frame_key = np.asarray(frame.T_enu_lidar[:2, 3])
        range_m = float(np.linalg.norm(np.asarray(det.center_enu[:2]) - frame_key))
        camera = _visible_camera(dataset, drive, frame, det)
        if camera is None:
            camera_crop = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
            cam_index = -1
        else:
            camera_crop, range_m = _camera_crop(dataset, drive, frame, det, camera)
            cam_index = camera
        lidar_points = dataset.load_lidar(frame)[:, :3]
        points_in_box = _box_inside_lidar(lidar_points, det)
        topdown = _topdown_view(dataset, frame, det, lidar_points)
        card = _card(clip, rank, chain, camera_crop, topdown, range_m, points_in_box, cam_index)
        filename = f"{rank:02d}_{det.cls}_{det.score:.3f}.png"
        cv2.imwrite(str(out / filename), card)
        cards.append(card)
        prior = verdicts.get((str(rank), filename), ("", ""))
        rows.append(
            {
                "rank": rank,
                "file": filename,
                "clip": name,
                "class": det.cls,
                "score": f"{det.score:.6f}",
                "range_m": f"{range_m:.3f}",
                "points_in_box": points_in_box,
                "frames": len(chain.detections),
                "camera": cam_index,
                "frame_idx": frame_idx,
                "timestamp_ns": int(det.timestamp_ns),
                "x_enu": f"{det.center_enu[0]:.3f}",
                "y_enu": f"{det.center_enu[1]:.3f}",
                "chain_length": len(chain.detections),
                "verdict": prior[0],
                "verdict_detail": prior[1],
            }
        )
    _sheet(cards, name, out / "sheet.png")
    with open(index_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"{name}: {len(chains)} chains, wrote {len(rows)} cards + sheet.png + index.csv")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", nargs="?", help="clip name (default all with --all)")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--clip", dest="clip_opt")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--clips", default=str(REPO_ROOT / "configs" / "viz" / "clips.yaml"))
    parser.add_argument("--root", default="/home/kevin/data/snowblind")
    parser.add_argument(
        "--runs-dir", default=str(REPO_ROOT / "runs")
    )
    parser.add_argument("--detect-run", default="clip_l_yfwd")
    parser.add_argument("--out", default=str(REPO_ROOT / "runs" / "viz" / "false_positives"))
    args = parser.parse_args()
    clip_name = args.clip or args.clip_opt
    if not args.all and not clip_name:
        parser.error("give a clip name or --all")
    config = yaml.safe_load(Path(args.clips).read_text()) or {}
    clips = {clip["name"]: clip for clip in config.get("clips", [])}
    selected = list(clips.values()) if args.all else [clips[clip_name]]
    for clip in selected:
        process_clip(
            clip,
            Path(args.root),
            Path(args.runs_dir),
            args.detect_run,
            Path(args.out),
            args.force,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
