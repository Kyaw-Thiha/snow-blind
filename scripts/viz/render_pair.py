"""Clean snow-vs-clear video: two drives aligned by GPS position along the road."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import yaml
from pyproj import Transformer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from snowblind.data import shards  # noqa: E402
from snowblind.data.dataset import SnowblindDataset, select_processed_frames  # noqa: E402
from snowblind.data.geometry import yaw_of  # noqa: E402
from snowblind.predict.base import Forecast, read_forecasts  # noqa: E402
from snowblind.track.base import Track, read_tracks  # noqa: E402
from snowblind.viz import style  # noqa: E402
from snowblind.viz.camera import CameraBox, FrontCamera  # noqa: E402
from snowblind.viz.topdown import TopDownPanel, TopDownView, draw_lidar_points  # noqa: E402
from snowblind.viz.video import VideoWriter, frame_schedule, still_indices, write_png  # noqa: E402

ROOT = Path("/home/kevin/data/snowblind")
RUNS = REPO / "runs"
CLIPS = REPO / "configs" / "viz" / "clips.yaml"
OUT_VIDEO = RUNS / "viz" / "clean_snow_vs_clear.mp4"
STILLS_DIR = RUNS / "viz" / "clean_stills"

WIDTH, HEIGHT = 1920, 1080
HALF = 960
FPS = 30
CAMERA_CROP_Y = 150
CAMERA_CROP_H = 533
CAMERA_W, CAMERA_H = 960, 500
CAMERA_Y = 46
PANEL_W, PANEL_H = 940, 480
PANEL_Y = 552
TOPDOWN_AHEAD_M = 45.0
TOPDOWN_BEHIND_M = 20.0
TOPDOWN_MARGIN = 4.0
TOPDOWN_LIDAR_RANGE_M = 65.0
MAX_GPS_DEVIATION_M = 5.0
FORECAST_HORIZON_NS = 3_000_000_000
MIN_FORECAST_SPEED = 1.0
TRAIL_FRAMES = 6
TEXT_SOFT = (200, 200, 200)
TEXT_DIM = (150, 150, 150)
EGO_SOFT = (200, 200, 200)


@dataclass
class Side:
    dataset_name: str
    drive_id: str
    dataset: SnowblindDataset
    drive: object
    frames: list
    positions: np.ndarray  # UTM metres, shared origin
    tracks_by_ts: dict[int, dict[int, Track]]
    forecasts: dict[tuple[int, int], list[Forecast]]


def _load_positions(root: Path, dataset_name: str, drive_id: str, timestamps: np.ndarray) -> np.ndarray:
    poses_path = root / shards.records_dir(dataset_name, drive_id, "raw_poses") / "poses.parquet"
    rows = pq.read_table(poses_path).to_pydict()
    pose_ts = np.asarray(rows["timestamp_ns"], dtype=np.int64)
    lat = np.asarray(rows["lat"], dtype=np.float64)
    lon = np.asarray(rows["lon"], dtype=np.float64)
    order = np.argsort(pose_ts)
    pose_ts, lat, lon = pose_ts[order], lat[order], lon[order]
    zone = int((float(lon[0]) + 180.0) // 6.0) + 1
    transformer = Transformer.from_crs(
        "EPSG:4326", f"EPSG:{32600 + zone}", always_xy=True
    )
    query_lat = np.interp(timestamps.astype(np.float64), pose_ts.astype(np.float64), lat)
    query_lon = np.interp(timestamps.astype(np.float64), pose_ts.astype(np.float64), lon)
    query_e, query_n = transformer.transform(query_lon, query_lat)
    return np.stack([query_e, query_n], axis=1)


def _load_side(
    root: Path, dataset_name: str, drive_id: str, origin: np.ndarray | None,
    track_run: str = "clip_run3", predict_run: str = "clip_run4",
) -> Side:
    dataset = SnowblindDataset(root, dataset_name, None)
    drive = dataset.drive_info(drive_id)
    frames = select_processed_frames(dataset.frames(drive_id), dataset_name)
    timestamps = np.asarray([int(frame.timestamp_ns) for frame in frames], dtype=np.int64)
    positions = _load_positions(root, dataset_name, drive_id, timestamps)
    if origin is not None:
        positions = positions - origin
    tracks_path = RUNS / "track" / track_run / dataset_name / drive_id / "tracks.parquet"
    forecasts_path = RUNS / "predict" / predict_run / dataset_name / drive_id / "forecasts.parquet"
    if not tracks_path.is_file() or not forecasts_path.is_file():
        raise SystemExit(f"missing run files under {tracks_path.parent} / {forecasts_path.parent}")
    tracks_by_ts: dict[int, dict[int, Track]] = {}
    for track in read_tracks(tracks_path):
        tracks_by_ts.setdefault(int(track.timestamp_ns), {})[int(track.track_id)] = track
    forecasts: dict[tuple[int, int], list[Forecast]] = {}
    for forecast in read_forecasts(forecasts_path):
        forecasts.setdefault(
            (int(forecast.anchor_ns), int(forecast.track_id)), []
        ).append(forecast)
    return Side(
        dataset_name, drive_id, dataset, drive, frames, positions,
        tracks_by_ts, forecasts,
    )


def _project_on_path(points: np.ndarray, path: np.ndarray, path_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Arc length of the nearest point and distance to the polyline for each point."""
    a = path[:-1]
    b = path[1:]
    ab = b - a
    length_sq = (ab * ab).sum(axis=1)
    along = []
    deviation = []
    for point in points:
        t = np.clip(((point - a) * ab).sum(axis=1) / np.maximum(length_sq, 1e-9), 0.0, 1.0)
        nearest = a + t[:, None] * ab
        dist = np.linalg.norm(nearest - point, axis=1)
        index = int(np.argmin(dist))
        along.append(path_s[index] + t[index] * math.sqrt(float(length_sq[index])))
        deviation.append(float(dist[index]))
    return np.asarray(along), np.asarray(deviation)


@dataclass
class PairData:
    letter: str
    snow: Side
    clear: Side
    snow_indices: list[int]
    clear_index: np.ndarray
    snow_s: np.ndarray
    clear_s: np.ndarray
    clear_deviation: np.ndarray


def load_pair(letter: str, track_run: str = "clip_run3", predict_run: str = "clip_run4") -> PairData:
    config = yaml.safe_load(CLIPS.read_text())["clips"]
    snow_spec = next(
        item for item in config
        if item.get("pair") == letter and item["dataset"] == "cadc"
    )
    clear_spec = next(
        item for item in config
        if item.get("pair") == letter and item["dataset"] == "cadc_clear"
    )
    snow = _load_side(
        ROOT, snow_spec["dataset"], snow_spec["drive"], None, track_run, predict_run
    )
    origin = snow.positions[0]
    clear = _load_side(
        ROOT, clear_spec["dataset"], clear_spec["drive"], origin, track_run, predict_run
    )
    snow_path = snow.positions - origin
    seg = np.linalg.norm(np.diff(snow_path, axis=0), axis=1)
    path_s = np.concatenate([[0.0], np.cumsum(seg)])
    snow_s = path_s.copy()
    clear_s, clear_dev = _project_on_path(clear.positions, snow_path, path_s)

    # Both drives must travel the same way along the common path.
    if float(np.mean(np.diff(clear_s))) <= 0.0:
        raise SystemExit(f"pair {letter}: clear drive travels opposite to snow along the path")
    # Keep the longest contiguous clear stretch that lies close to the common path.
    valid = clear_dev <= MAX_GPS_DEVIATION_M
    runs: list[tuple[int, int]] = []
    start = None
    for index, ok in enumerate(valid):
        if ok and start is None:
            start = index
        if not ok and start is not None:
            runs.append((start, index - 1))
            start = None
    if start is not None:
        runs.append((start, len(valid) - 1))
    if not runs:
        raise SystemExit(f"pair {letter}: no clear frames within {MAX_GPS_DEVIATION_M} m of the path")
    valid_lo, valid_hi = max(runs, key=lambda item: item[1] - item[0])
    clear_s_valid = clear_s[valid_lo : valid_hi + 1]
    overlap_lo, overlap_hi = float(clear_s_valid.min()), float(clear_s_valid.max())
    tolerance = 0.5
    snow_indices = [
        index for index in range(len(snow.frames))
        if overlap_lo - tolerance <= snow_s[index] <= overlap_hi + tolerance
    ]
    if not snow_indices:
        raise SystemExit(f"pair {letter}: no overlapping GPS stretch")

    # Invert clear position -> frame index, dropping duplicate positions, then smooth.
    keep = np.concatenate([[True], np.diff(clear_s_valid) > 1e-6])
    unique_s = clear_s_valid[keep]
    unique_index = (np.arange(valid_lo, valid_hi + 1, dtype=np.float64))[keep]
    targets = np.interp(snow_s[snow_indices], unique_s, unique_index)
    if len(targets) >= 5:
        # Linear edge extrapolation keeps the smoothed mapping pinned at both ends.
        left = 2.0 * targets[0] - targets[2::-1]
        right = 2.0 * targets[-1] - targets[:-3:-1]
        padded = np.concatenate([left, targets, right])
    else:
        padded = targets
    smoothed = np.convolve(padded, np.ones(5) / 5.0, mode="valid")
    smoothed = np.maximum.accumulate(smoothed)
    smoothed = np.clip(smoothed, float(valid_lo), float(valid_hi))
    clear_index = np.rint(smoothed).astype(int)
    return PairData(
        letter, snow, clear, snow_indices, clear_index, snow_s, clear_s, clear_dev
    )


def _plain_text(
    image: np.ndarray, text: str, org: tuple[int, int], colour, scale: float, thickness: int = 1
) -> None:
    cv2.putText(
        image, text, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX,
        scale, colour, thickness, cv2.LINE_AA,
    )


def _fade_line(
    panel: TopDownPanel, points_enu: np.ndarray, colour, alpha_start: float, alpha_end: float,
    thickness: int,
) -> None:
    points = np.asarray(points_enu, dtype=np.float64).reshape(-1, 2)
    if len(points) < 2:
        return
    pixels = np.clip(panel.view.pixels(points), -4000, 4000)
    segments = len(pixels) - 1
    for index in range(segments):
        fraction = index / max(1, segments - 1)
        alpha = alpha_start + (alpha_end - alpha_start) * fraction
        cv2.line(
            panel.image,
            (int(round(pixels[index, 0])), int(round(pixels[index, 1]))),
            (int(round(pixels[index + 1, 0])), int(round(pixels[index + 1, 1]))),
            style.blend(colour, alpha), thickness, cv2.LINE_AA,
        )


def _trail(side: Side, frame_index: int, track_id: int) -> np.ndarray:
    points = []
    start = max(0, frame_index - TRAIL_FRAMES + 1)
    for index in range(start, frame_index + 1):
        ts = int(side.frames[index].timestamp_ns)
        track = side.tracks_by_ts.get(ts, {}).get(track_id)
        if track is not None:
            points.append(np.asarray(track.center_enu[:2], dtype=np.float64))
    return np.asarray(points, dtype=np.float64) if len(points) >= 2 else np.empty((0, 2))


def _forecast_path(side: Side, ts: int, track: Track) -> np.ndarray | None:
    modes = side.forecasts.get((ts, int(track.track_id)))
    if not modes or float(np.linalg.norm(track.vel_enu[:2])) <= MIN_FORECAST_SPEED:
        return None
    best = max(modes, key=lambda item: item.prob)
    offsets_ns = best.t_offset_s.astype(np.float64) * 1e9
    keep = offsets_ns <= FORECAST_HORIZON_NS + 1e6
    if not keep.any():
        return None
    centroid = np.asarray(track.center_enu[:2], dtype=np.float64).reshape(1, 2)
    points = np.vstack([centroid, np.asarray(best.xy_enu, dtype=np.float64)[keep]])
    return points


def _render_camera(side: Side, frame, ego_xy: np.ndarray) -> np.ndarray:
    image = side.dataset.load_image(frame, 0)[:, :, ::-1].copy()
    image_h = image.shape[0]
    crop = image[
        CAMERA_CROP_Y : CAMERA_CROP_Y + CAMERA_CROP_H, :
    ]
    resized = cv2.resize(crop, (CAMERA_W, CAMERA_H), interpolation=cv2.INTER_AREA)
    camera = side.drive.calib.cameras[0]
    K = np.asarray(camera.camera_matrix, dtype=np.float64).copy()
    scale_x = CAMERA_W / float(camera.image_width)
    scale_y = (image_h / float(camera.image_height)) * (CAMERA_H / float(CAMERA_CROP_H))
    K[0] *= scale_x
    K[1] *= scale_y
    K[1, 2] -= CAMERA_CROP_Y * (CAMERA_H / float(CAMERA_CROP_H))
    cam = FrontCamera(camera, frame, resized, K=K)
    tracks = side.tracks_by_ts.get(int(frame.timestamp_ns), {})
    for track in tracks.values():
        if float(np.linalg.norm(track.center_enu[:2] - ego_xy)) > 60.0:
            continue
        cam.draw(
            CameraBox(
                track.center_enu, track.size_lwh, track.yaw_enu,
                style.MATCHED, "", 2,
            )
        )
    cam.finish()
    return cam.image


def _render_topdown(side: Side, frame_index: int) -> np.ndarray:
    frame = side.frames[frame_index]
    ts = int(frame.timestamp_ns)
    T = frame.T_enu_lidar
    ego_xy = np.asarray(T[:2, 3], dtype=np.float64)
    scale = (PANEL_H - 2.0 * TOPDOWN_MARGIN) / (TOPDOWN_AHEAD_M + TOPDOWN_BEHIND_M)
    ego_py = TOPDOWN_MARGIN + TOPDOWN_AHEAD_M * scale
    view = TopDownView(
        PANEL_W, PANEL_H, (float(ego_xy[0]), float(ego_xy[1])), yaw_of(T), scale,
        center_px=(PANEL_W / 2.0, ego_py),
    )
    panel = TopDownPanel(view)
    cloud = side.dataset.load_lidar(frame)
    draw_lidar_points(
        panel, cloud[:, :3], T, TOPDOWN_LIDAR_RANGE_M, grey=(58, 58, 58)
    )
    tracks = side.tracks_by_ts.get(ts, {})
    for track_id in tracks:
        trail = _trail(side, frame_index, track_id)
        if len(trail):
            _fade_line(panel, trail, style.MATCHED, 0.15, 0.55, 2)
    for track in tracks.values():
        panel.draw_box(
            track.center_enu, track.size_lwh, track.yaw_enu, style.MATCHED, 2, ""
        )
    for track in tracks.values():
        points = _forecast_path(side, ts, track)
        if points is not None and len(points) >= 2:
            _fade_line(panel, points, style.FORECAST, 0.95, 0.25, 2)
    panel.draw_ego(ego_xy, yaw_of(T), colour=EGO_SOFT)
    return panel.image


def render_pair(data: PairData, snow_position: int) -> np.ndarray:
    snow_frame_index = data.snow_indices[snow_position]
    clear_frame_index = int(data.clear_index[snow_position])
    snow_side, clear_side = data.snow, data.clear
    snow_frame = snow_side.frames[snow_frame_index]
    clear_frame = clear_side.frames[clear_frame_index]

    canvas = style.new_canvas(WIDTH, HEIGHT)
    canvas[CAMERA_Y : CAMERA_Y + CAMERA_H, 0:HALF] = _render_camera(
        snow_side, snow_frame, snow_frame.T_enu_lidar[:2, 3]
    )
    canvas[CAMERA_Y : CAMERA_Y + CAMERA_H, HALF:WIDTH] = _render_camera(
        clear_side, clear_frame, clear_frame.T_enu_lidar[:2, 3]
    )
    left_x = (HALF - PANEL_W) // 2
    canvas[PANEL_Y : PANEL_Y + PANEL_H, left_x : left_x + PANEL_W] = _render_topdown(
        snow_side, snow_frame_index
    )
    canvas[
        PANEL_Y : PANEL_Y + PANEL_H,
        HALF + left_x : HALF + left_x + PANEL_W,
    ] = _render_topdown(clear_side, clear_frame_index)
    cv2.line(canvas, (HALF, CAMERA_Y), (HALF, PANEL_Y + PANEL_H), (55, 55, 55), 1)

    for text, centre in (("Snow", HALF // 2), ("Clear", HALF + HALF // 2)):
        width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.95, 2)[0][0]
        _plain_text(canvas, text, (centre - width // 2, 33), (240, 240, 240), 0.95, 2)
    gps_text = "same place, matched by GPS"
    gps_w = cv2.getTextSize(gps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0][0]
    _plain_text(canvas, gps_text, (WIDTH // 2 - gps_w // 2, 30), TEXT_DIM, 0.48, 1)

    # Small key and credit along the bottom edge.
    key_y = 1050
    label_a = "tracked vehicle or person"
    label_b = "predicted path (3 s)"
    w_a = cv2.getTextSize(label_a, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
    w_b = cv2.getTextSize(label_b, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
    total_w = 22 + 8 + w_a + 36 + 32 + 8 + w_b
    cursor = WIDTH // 2 - total_w // 2
    cv2.rectangle(canvas, (cursor, key_y - 11), (cursor + 18, key_y), style.MATCHED, 2)
    _plain_text(canvas, label_a, (cursor + 26, key_y), TEXT_SOFT, 0.5, 1)
    cursor += 26 + w_a + 36
    cv2.line(canvas, (cursor, key_y - 5), (cursor + 30, key_y - 5), style.FORECAST, 2, cv2.LINE_AA)
    _plain_text(canvas, label_b, (cursor + 38, key_y), TEXT_SOFT, 0.5, 1)
    credit = "Data: CADC (CC BY-NC 4.0), CADC+"
    credit_w = cv2.getTextSize(credit, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0]
    _plain_text(canvas, credit, (WIDTH // 2 - credit_w // 2, 1073), TEXT_DIM, 0.42, 1)
    return canvas


def _stamps(data: PairData, track_run: str, predict_run: str) -> dict:
    stamps = {}
    for side in (data.snow, data.clear):
        for stage, run, filename in (
            ("track", track_run, "meta.json"),
            ("predict", predict_run, "meta.json"),
        ):
            meta_path = RUNS / stage / run / side.dataset_name / side.drive_id / filename
            finished = None
            if meta_path.is_file():
                meta = yaml.safe_load(meta_path.read_text()) or {}
                finished = meta.get("finished")
            stamps[f"{stage}/{run}/{side.dataset_name}/{side.drive_id}"] = {
                "finished": finished
            }
    return stamps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True, choices=("a", "b"))
    parser.add_argument("--stills", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--track-run", default="clip_run3")
    parser.add_argument("--predict-run", default="clip_run4")
    args = parser.parse_args()

    data = load_pair(args.pair, args.track_run, args.predict_run)
    if args.stills > 0:
        picks = still_indices(len(data.snow_indices), args.stills)
        for order, position in enumerate(picks, start=1):
            path = STILLS_DIR / f"pair_{args.pair}_{order:02d}.png"
            write_png(path, render_pair(data, position))
            print(path)
        return

    stamps = _stamps(data, args.track_run, args.predict_run)
    stamps_path = OUT_VIDEO.with_suffix(".stamps.json")
    if (
        OUT_VIDEO.is_file()
        and not args.force
        and stamps_path.is_file()
        and json.loads(stamps_path.read_text()).get("runs") == stamps
    ):
        print(f"skip finished {OUT_VIDEO}")
        return
    timestamps = np.asarray(
        [int(data.snow.frames[index].timestamp_ns) for index in data.snow_indices],
        dtype=np.int64,
    )
    schedule = frame_schedule(timestamps, int(timestamps[0]), int(timestamps[-1]), FPS)
    with VideoWriter(OUT_VIDEO, WIDTH, HEIGHT, FPS) as writer:
        last_position = -1
        last_canvas = None
        for position in schedule:
            position = int(position)
            if position != last_position:
                last_canvas = render_pair(data, position)
                last_position = position
            writer.write(last_canvas)
    stamps_path.write_text(
        json.dumps(
            {"pair": args.pair, "video": OUT_VIDEO.name, "runs": stamps},
            indent=2, sort_keys=True,
        ) + "\n"
    )
    print(f"{OUT_VIDEO} ({len(schedule)} frames, {len(schedule) / FPS:.2f} s)")
    print(
        f"pair {args.pair}: snow frames {len(data.snow_indices)}/{len(data.snow.frames)}, "
        f"clear projection median {np.median(data.clear_deviation):.1f} m, "
        f"max {data.clear_deviation.max():.1f} m"
    )


if __name__ == "__main__":
    main()
