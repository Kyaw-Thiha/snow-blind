"""Render the two K-Radar videos: covered lidar and the whole stack."""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from snowblind.data.dataset import SnowblindDataset  # noqa: E402
from snowblind.data.geometry import box_corners, transform_points, yaw_of  # noqa: E402
from snowblind.detect.base import DETECTIONS_FILE, read_detections  # noqa: E402
from snowblind.predict.base import FORECASTS_FILE, read_forecasts  # noqa: E402
from snowblind.track.base import TRACKS_FILE, read_tracks  # noqa: E402
from snowblind.viz.topdown import TopDownView  # noqa: E402
from snowblind.viz.video import VideoWriter, still_indices, write_png  # noqa: E402

WIDTH, HEIGHT = 1920, 1080
FPS = 10
FPS_NS = 1_000_000_000 // FPS
DEFAULT_ROOT = "/home/kevin/data/snowblind"
DEFAULT_RUNS = REPO / "runs"
DEFAULT_OUT = REPO / "runs" / "kradar" / "videos"
DEFAULT_DETECT_CONFIG = REPO / "configs" / "detector" / "kradar" / "bevfusion_l.yaml"

# Light theme: white panels, dark text, strong outlines.
BG = (247, 247, 249)
PANEL = (255, 255, 255)
HEADER_BG = (232, 236, 242)
BORDER = (180, 186, 198)
GRID = (224, 227, 234)
TEXT = (28, 30, 36)
MUTED = (95, 100, 112)
POINT_LOW = (115, 120, 132)
POINT_HIGH = (12, 14, 45)
CLASS_COLOURS = {
    "Car": (30, 150, 30),
    "Truck": (0, 120, 225),
    "Bus": (0, 120, 225),
    "Pedestrian": (180, 50, 180),
    "Bicycle": (150, 120, 0),
    "ignore": (140, 140, 140),
}
DETECTION = (220, 100, 20)
TRACK = (30, 30, 210)
FORECAST = (170, 60, 170)
TRUE_PATH = (20, 20, 20)
EGO = (0, 200, 255)
EMPTY_AHEAD = (30, 30, 210)
EMPTY_BEHIND = (210, 100, 20)

BREAK_TEXT = {
    "lidar": "Lidar: too few points",
    "detector": "Detector missed it",
    "tracker": "Tracker lost it",
    "track error": "Track was off",
    "donut": "DONUT got it wrong",
    "survived": "Survived",
    "not counted": "Not scored",
}

LEGEND2 = [
    ("dot", POINT_LOW, "Lidar points"),
    ("box", CLASS_COLOURS["Car"], "Label box: car"),
    ("box", CLASS_COLOURS["Truck"], "Label box: truck or bus"),
    ("box", DETECTION, "Detection"),
    ("box", TRACK, "Live track (id)"),
    ("line", FORECAST, "DONUT other paths"),
    ("thick", FORECAST, "DONUT most likely"),
    ("line", TRUE_PATH, "True path"),
    ("triangle", EGO, "Our car"),
]


def text_size(text: str, scale: float = 0.8, thickness: int = 1) -> tuple[int, int]:
    (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    return width, height


def put_text(
    image: np.ndarray,
    text: str,
    org: tuple[int, int],
    colour: tuple[int, int, int] = TEXT,
    scale: float = 0.8,
    thickness: int = 1,
    backing: bool = False,
) -> None:
    x, y = int(org[0]), int(org[1])
    width, height = text_size(text, scale, thickness)
    if backing:
        cv2.rectangle(
            image, (x - 4, y - height - 4), (x + width + 4, y + 6), PANEL, -1
        )
        cv2.rectangle(
            image, (x - 4, y - height - 4), (x + width + 4, y + 6), BORDER, 1
        )
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness, cv2.LINE_AA)


def draw_header(image: np.ndarray, left: str, right: str = "") -> None:
    cv2.rectangle(image, (0, 0), (WIDTH, 60), HEADER_BG, -1)
    cv2.line(image, (0, 60), (WIDTH, 60), BORDER, 2)
    put_text(image, left, (18, 40), TEXT, 0.9)
    if right:
        width, _ = text_size(right, 0.9)
        put_text(image, right, (WIDTH - width - 18, 40), TEXT, 0.9)


def draw_legend_strip(
    image: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    entries: list[tuple[str, tuple[int, int, int], str]],
    scale: float = 0.8,
) -> None:
    cv2.rectangle(image, (x, y), (x + w, y + h), PANEL, -1)
    cv2.rectangle(image, (x, y), (x + w, y + h), BORDER, 2)
    row_h = int(scale * 42)
    cursor_x, cursor_y = x + 14, y + 8
    for kind, colour, label in entries:
        width, _ = text_size(label, scale)
        swatch = 0 if kind == "text" else 34
        entry_w = swatch + width + 22
        if cursor_x + entry_w > x + w - 10:
            cursor_x, cursor_y = x + 14, cursor_y + row_h
        if cursor_y + row_h > y + h - 2:
            return
        baseline = cursor_y + int(scale * 28)
        if kind in ("box", "thin"):
            cv2.rectangle(
                image,
                (cursor_x, baseline - 18),
                (cursor_x + 22, baseline),
                colour,
                2 if kind == "box" else 1,
            )
        elif kind in ("line", "thick"):
            cv2.line(
                image,
                (cursor_x, baseline - 8),
                (cursor_x + 26, baseline - 8),
                colour,
                5 if kind == "thick" else 3,
                cv2.LINE_AA,
            )
        elif kind == "dot":
            cv2.circle(image, (cursor_x + 11, baseline - 8), 5, colour, -1)
        elif kind == "triangle":
            pts = np.array(
                [(cursor_x + 12, baseline - 20), (cursor_x + 2, baseline),
                 (cursor_x + 22, baseline)], dtype=np.int32
            )
            cv2.fillPoly(image, [pts], colour, cv2.LINE_AA)
            cv2.polylines(image, [pts], True, TEXT, 1, cv2.LINE_AA)
        put_text(image, label, (cursor_x + swatch, baseline), TEXT, scale)
        cursor_x += entry_w


def nearest_frame_index(stamps_ns: np.ndarray, target_ns: float) -> int:
    right = int(np.searchsorted(stamps_ns, target_ns, side="left"))
    right = min(max(right, 0), len(stamps_ns) - 1)
    left = max(right - 1, 0)
    if abs(target_ns - stamps_ns[left]) <= abs(stamps_ns[right] - target_ns):
        return left
    return right


def draw_rings(panel: np.ndarray, view: TopDownView) -> None:
    cx, cy = int(round(view.center_px[0])), int(round(view.center_px[1]))
    for meters in (20, 40):
        radius = int(round(meters * view.scale))
        if radius < min(view.width, view.height) * 1.2:
            cv2.circle(panel, (cx, cy), radius, GRID, 1, cv2.LINE_AA)
    cv2.circle(panel, (cx, cy), int(round(50 * view.scale)), GRID, 2, cv2.LINE_AA)


def draw_ego(panel: np.ndarray, view: TopDownView) -> None:
    cx, cy = view.center_px
    pts = np.array([(cx, cy - 20), (cx - 13, cy + 13), (cx + 13, cy + 13)], dtype=np.int32)
    cv2.fillPoly(panel, [pts], EGO, cv2.LINE_AA)
    cv2.polylines(panel, [pts], True, TEXT, 2, cv2.LINE_AA)


def draw_points(
    panel: np.ndarray,
    view: TopDownView,
    points: np.ndarray,
    T_enu_lidar: np.ndarray,
    range_m: float,
) -> None:
    xyz = transform_points(T_enu_lidar, points[:, :3])
    ego = T_enu_lidar[:2, 3]
    z_rel = xyz[:, 2] - T_enu_lidar[2, 3]
    keep = (
        (np.linalg.norm(xyz[:, :2] - ego, axis=1) <= range_m)
        & (z_rel > -3.0)
        & (z_rel < 6.0)
    )
    if not keep.any():
        return
    px = view.pixels(xyz[keep, :2])
    z = z_rel[keep]
    ix = np.round(px[:, 0]).astype(np.int64)
    iy = np.round(px[:, 1]).astype(np.int64)
    value = np.clip((z + 1.5) / 5.5, 0.0, 1.0)[:, None]
    colours = (
        np.asarray(POINT_LOW, dtype=np.float32)[None, :] * (1.0 - value)
        + np.asarray(POINT_HIGH, dtype=np.float32)[None, :] * value
    ).astype(np.uint8)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        x, y = ix + dx, iy + dy
        inside = (x >= 1) & (x < view.width - 1) & (y >= 1) & (y < view.height - 1)
        panel[y[inside], x[inside]] = colours[inside]


def draw_box(
    panel: np.ndarray,
    view: TopDownView,
    center_enu: np.ndarray,
    size: np.ndarray,
    yaw_enu: float,
    colour: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    corners = box_corners(
        np.asarray(center_enu, dtype=np.float64), np.asarray(size, dtype=np.float64), yaw_enu
    )
    pixels = view.pixels(corners[[0, 2, 6, 4], :2])
    if not np.isfinite(pixels).all():
        return
    pts = np.clip(np.round(pixels), -4000, 4000).astype(np.int32)
    cv2.polylines(panel, [pts], True, colour, thickness, cv2.LINE_AA)


def draw_polyline(
    panel: np.ndarray,
    view: TopDownView,
    xy_enu: np.ndarray,
    colour: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    xy = np.asarray(xy_enu, dtype=np.float64).reshape(-1, 2)
    if len(xy) < 2:
        return
    pts = view.pixels(xy)
    if not np.isfinite(pts).all():
        return
    pts = np.clip(np.round(pts), -4000, 4000).astype(np.int32)
    cv2.polylines(panel, [pts], False, colour, thickness, cv2.LINE_AA)


def draw_track_label(
    panel: np.ndarray,
    view: TopDownView,
    center_enu: np.ndarray,
    text: str,
    colour: tuple[int, int, int],
    placed: list[tuple[int, int, int, int]],
) -> None:
    px = view.pixels(np.asarray(center_enu[:2], dtype=np.float64))
    if not (0 <= px[0] < view.width and 0 <= px[1] < view.height):
        return
    width, height = text_size(text, 0.8)
    x = int(np.clip(round(px[0]) - width // 2, 4, max(4, view.width - width - 4)))
    base_y = int(round(px[1])) - 8
    for lift in (0, height + 8, 2 * (height + 8), 3 * (height + 8)):
        y = base_y - lift
        rect = (x - 3, y - height - 4, x + width + 3, y + 5)
        if rect[1] < 34 or rect[3] > view.height - 3:
            continue
        if all(
            rect[2] < other[0] or rect[0] > other[2]
            or rect[3] < other[1] or rect[1] > other[3]
            for other in placed
        ):
            placed.append(rect)
            put_text(panel, text, (x, y), colour, 0.8, backing=True)
            return


def parse_track_ids(value: Any) -> list[int]:
    return [
        int(float(part))
        for part in re.split(r"[,;\s\[\]]+", str(value).strip())
        if part and part.lower() not in ("nan", "none")
    ]


def run_video1(
    dataset: SnowblindDataset, root: Path, runs_dir: Path, out_dir: Path, stills: bool
) -> None:
    drives = ("58", "18")
    labels = {"58": "Drive 58 (heavy snow)", "18": "Drive 18 (clear)"}
    candidates = [
        root / "kradar" / "tables" / "empty_beams_per_frame.csv.gz",
        runs_dir / "kradar" / "start_tables" / "empty_beams_per_frame.csv.gz",
        REPO / "runs" / "kradar" / "start_tables" / "empty_beams_per_frame.csv.gz",
    ]
    empty_path = next((path for path in candidates if path.is_file()), None)
    if empty_path is None:
        raise FileNotFoundError("empty_beams_per_frame.csv.gz not found")
    empty = pd.read_csv(empty_path)
    state: dict[str, Any] = {}
    for drive in drives:
        frames = sorted(dataset.frames(drive), key=lambda frame: frame.timestamp_ns)
        stamps = np.asarray([frame.timestamp_ns for frame in frames], dtype=np.int64)
        origin = int(stamps[0])
        part = empty[empty["drive"].astype(int) == int(drive)]
        ahead_map = dict(
            zip(part["label_index"].astype(int), part["no_return_ahead"].astype(float) * 100.0)
        )
        behind_map = dict(
            zip(part["label_index"].astype(int), part["no_return_behind"].astype(float) * 100.0)
        )
        state[drive] = {
            "frames": frames,
            "stamps": stamps,
            "origin": origin,
            "times": (stamps - origin) / 1e9,
            "ahead": np.array([ahead_map.get(frame.frame_idx, np.nan) for frame in frames]),
            "behind": np.array([behind_map.get(frame.frame_idx, np.nan) for frame in frames]),
        }
    end_s = min(
        float(state[drive]["stamps"][-1] - state[drive]["origin"]) for drive in drives
    ) / 1e9
    total = max(1, int(round(end_s * FPS)))

    def compose(index: int) -> np.ndarray:
        image = np.full((HEIGHT, WIDTH, 3), BG, dtype=np.uint8)
        elapsed = index / FPS
        t_ns = index * FPS_NS
        panel_w, panel_h, panel_y = 930, 640, 74
        panel_x = {"58": 18, "18": 972}
        graph_w, graph_h, graph_y = 930, 240, 726
        for drive in drives:
            info = state[drive]
            frame = info["frames"][nearest_frame_index(info["stamps"], info["origin"] + t_ns)]
            points = dataset.load_lidar(frame)
            panel = np.full((panel_h, panel_w, 3), PANEL, dtype=np.uint8)
            cv2.rectangle(panel, (0, 0), (panel_w - 1, panel_h - 1), BORDER, 2)
            view = TopDownView(
                panel_w,
                panel_h,
                tuple(frame.T_enu_lidar[:2, 3]),
                yaw_of(frame.T_enu_lidar),
                10.0,
                (panel_w / 2.0, panel_h - 120.0),
            )
            draw_rings(panel, view)
            draw_points(panel, view, points, frame.T_enu_lidar, 55.0)
            for box in frame.boxes:
                if box.cls != "ignore":
                    draw_box(
                        panel, view, box.center_enu, box.size, box.yaw_enu,
                        CLASS_COLOURS.get(box.cls, CLASS_COLOURS["ignore"]),
                    )
            draw_ego(panel, view)
            put_text(
                panel,
                f"{labels[drive]}   Frame {frame.frame_idx}   Time {elapsed:.1f} s",
                (12, 34), TEXT, 0.8, backing=True,
            )
            image[panel_y : panel_y + panel_h, panel_x[drive] : panel_x[drive] + panel_w] = panel

            graph = np.full((graph_h, graph_w, 3), PANEL, dtype=np.uint8)
            cv2.rectangle(graph, (0, 0), (graph_w - 1, graph_h - 1), BORDER, 2)
            put_text(graph, f"Empty beams over time - {labels[drive]}", (14, 32), TEXT, 0.8)
            left, right, top, bottom = 86, graph_w - 22, 54, graph_h - 42
            plot_w, plot_h = right - left, bottom - top
            cv2.rectangle(graph, (left, top), (right, bottom), BORDER, 1)
            for value in (0, 50, 100):
                y = int(round(bottom - value / 100.0 * plot_h))
                if 0 < value < 100:
                    cv2.line(graph, (left, y), (right, y), GRID, 1)
                label = f"{value}%"
                tw, _ = text_size(label, 0.8)
                put_text(graph, label, (left - tw - 10, y + 8), TEXT, 0.8)
            for value, text in (
                (0.0, "0 s"), (end_s / 2.0, f"{end_s / 2.0:.0f} s"),
                (end_s, f"{end_s:.0f} s"),
            ):
                x = int(round(left + value / max(end_s, 1e-6) * plot_w))
                tw, _ = text_size(text, 0.8)
                put_text(
                    graph, text,
                    (int(np.clip(x - tw // 2, left - 4, right - tw + 4)), bottom + 32),
                    TEXT, 0.8,
                )
            for values, colour in ((info["ahead"], EMPTY_AHEAD), (info["behind"], EMPTY_BEHIND)):
                pts = [
                    (
                        int(round(left + t / max(end_s, 1e-6) * plot_w)),
                        int(round(bottom - np.clip(value, 0.0, 100.0) / 100.0 * plot_h)),
                    )
                    for t, value in zip(info["times"], values)
                    if np.isfinite(value) and t <= end_s + 1e-6
                ]
                if len(pts) > 1:
                    cv2.polylines(
                        graph, [np.asarray(pts, dtype=np.int32)], False, colour, 3, cv2.LINE_AA
                    )
            now_x = int(
                round(left + min(max(elapsed, 0.0), end_s) / max(end_s, 1e-6) * plot_w)
            )
            cv2.line(graph, (now_x, top - 6), (now_x, bottom + 6), TEXT, 2, cv2.LINE_AA)
            for values, colour in ((info["ahead"], EMPTY_AHEAD), (info["behind"], EMPTY_BEHIND)):
                idx = int(np.searchsorted(info["times"], elapsed, side="left"))
                idx = min(max(idx, 0), len(values) - 1)
                if len(values) and np.isfinite(values[idx]):
                    y = int(round(bottom - np.clip(values[idx], 0.0, 100.0) / 100.0 * plot_h))
                    cv2.circle(graph, (now_x, y), 7, colour, -1, cv2.LINE_AA)
                    cv2.circle(graph, (now_x, y), 7, PANEL, 2, cv2.LINE_AA)
            image[graph_y : graph_y + graph_h, panel_x[drive] : panel_x[drive] + graph_w] = graph
        draw_header(image, "Lidar covered by snow: drive 58 beside drive 18", f"Time {elapsed:.1f} s")
        draw_legend_strip(
            image, 18, 976, WIDTH - 36, 94,
            [
                ("dot", POINT_LOW, "Lidar points"),
                ("box", CLASS_COLOURS["Car"], "Label box: car"),
                ("box", CLASS_COLOURS["Truck"], "Label box: truck or bus"),
                ("triangle", EGO, "Our car"),
                ("line", EMPTY_AHEAD, "Empty beams ahead"),
                ("line", EMPTY_BEHIND, "Empty beams behind"),
            ],
        )
        return image

    out_dir.mkdir(parents=True, exist_ok=True)
    if stills:
        for number, index in enumerate(still_indices(total, 5), 1):
            write_png(out_dir / f"1_lidar_covered_still_{number}.png", compose(index))
        print(f"wrote 5 stills to {out_dir}")
    else:
        path = out_dir / "1_lidar_covered.mp4"
        with VideoWriter(path, WIDTH, HEIGHT, fps=FPS, crf=20, preset="medium") as writer:
            for index in range(total):
                writer.write(compose(index))
        print(f"wrote {path} ({total} frames, {total / FPS:.1f} s)")


class DriveStackData:
    def __init__(
        self,
        dataset: SnowblindDataset,
        runs_dir: Path,
        drive: str,
        detect_run: str,
        track_run: str,
        predict_run: str,
        cutoff: float,
    ):
        self.drive = drive
        self.frames = sorted(dataset.frames(drive), key=lambda frame: frame.timestamp_ns)
        self.stamps = np.asarray([frame.timestamp_ns for frame in self.frames], dtype=np.int64)
        self.origin = int(self.stamps[0])
        self.processed_frames = [item.frame for item in dataset.processed_frames(drive)]
        self.processed_ts = np.asarray(
            [frame.timestamp_ns for frame in self.processed_frames], dtype=np.int64
        )
        self.frame_by_idx = {frame.frame_idx: frame for frame in self.frames}
        self.boxes_by_tid: dict[str, dict[int, Any]] = defaultdict(dict)
        self.class_by_tid: dict[str, str] = {}
        self.series_by_tid: dict[str, list[tuple[int, int, np.ndarray]]] = defaultdict(list)
        for frame in self.frames:
            for box in frame.boxes:
                if box.cls == "ignore" or str(box.track_id).startswith("noid_"):
                    continue
                raw_id = str(box.track_id).split("_")[0]
                self.boxes_by_tid[raw_id][frame.frame_idx] = box
                self.class_by_tid.setdefault(raw_id, box.cls)
                self.series_by_tid[raw_id].append(
                    (int(frame.timestamp_ns), frame.frame_idx, np.asarray(box.center_enu[:2]))
                )
        for series in self.series_by_tid.values():
            series.sort(key=lambda item: item[0])
        self.detections: dict[int, list[Any]] = defaultdict(list)
        path = runs_dir / "detect" / detect_run / "kradar" / drive / DETECTIONS_FILE
        if path.is_file():
            for det in read_detections(path):
                if float(det.score) >= cutoff:
                    self.detections[int(det.timestamp_ns)].append(det)
        self.tracks: dict[int, list[Any]] = defaultdict(list)
        path = runs_dir / "track" / track_run / "kradar" / drive / TRACKS_FILE
        if path.is_file():
            for track in read_tracks(path):
                self.tracks[int(track.timestamp_ns)].append(track)
        self.forecasts: dict[int, dict[int, list[tuple[float, np.ndarray]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        path = runs_dir / "predict" / predict_run / "kradar" / drive / FORECASTS_FILE
        if path.is_file():
            for forecast in read_forecasts(path):
                self.forecasts[int(forecast.anchor_ns)][int(forecast.track_id)].append(
                    (float(forecast.prob), np.asarray(forecast.xy_enu, dtype=np.float64))
                )

    def true_path(self, tid: int, t_ns: float, horizon_s: float = 3.0) -> np.ndarray:
        series = self.series_by_tid.get(str(tid), [])
        if not series:
            return np.zeros((0, 2), dtype=np.float64)
        past = [xy for stamp, _, xy in series if stamp <= t_ns + 1]
        future = [xy for stamp, _, xy in series if t_ns < stamp <= t_ns + horizon_s * 1e9]
        points = ([] if not past else [past[-1]]) + future
        return np.asarray(points, dtype=np.float64) if len(points) >= 2 else np.zeros((0, 2))


def side_panel_lines(
    drive_data: DriveStackData,
    tids: list[int],
    moment_rows: dict[int, list[dict[str, Any]]],
    current_frame: Any,
    t_ns: float,
    last_seen: dict[int, dict[str, Any]],
) -> list[str]:
    lines = []
    for tid in tids:
        raw = str(tid)
        rows = moment_rows.get(tid, [])
        nearest = None
        if rows:
            nearest = min(rows, key=lambda item: abs(item["anchor_ns"] - t_ns))
            if abs(nearest["anchor_ns"] - t_ns) > 1_500_000_000:
                nearest = None
        box = drive_data.boxes_by_tid.get(raw, {}).get(current_frame.frame_idx)
        if box is not None:
            last_seen[tid] = {
                "distance": float(np.linalg.norm(np.asarray(box.center_lidar[:2]))),
                "points": int(box.points_count),
            }
        seen = last_seen.get(tid)
        cls = drive_data.class_by_tid.get(raw)
        cls_word = "Truck" if cls in ("Truck", "Bus") else cls or "Car"
        distance = seen["distance"] if seen is not None else (nearest or {}).get("distance")
        points = seen["points"] if seen is not None else (nearest or {}).get("points")
        raw_break = str((nearest or {}).get("first_break", "not counted")).strip().lower()
        raw_break = raw_break if raw_break and raw_break != "nan" else "not counted"
        break_text = BREAK_TEXT.get(raw_break, raw_break)
        lines.append(
            f"{cls_word} | {f'{distance:.0f} m' if distance is not None else '- m'} | "
            f"{f'{int(points)} points' if points is not None else '- points'} | {break_text}"
        )
    return lines


def run_video2(
    dataset: SnowblindDataset, args: argparse.Namespace, out_dir: Path, stills: bool
) -> None:
    runs_dir = Path(args.runs_dir)
    candidates = ([Path(args.stack_dir)] if args.stack_dir else []) + [
        runs_dir / "kradar" / "stack",
        runs_dir.parent / f"stack_{args.detect_run}",
        runs_dir.parent / "stack",
    ]
    stack_dir = next(
        (
            path for path in candidates
            if (path / "worst_segments_snow.csv").is_file()
            and (path / "moments.csv").is_file()
        ),
        None,
    )
    if stack_dir is None:
        raise FileNotFoundError(
            "worst_segments_snow.csv and moments.csv not found under "
            + ", ".join(str(path) for path in candidates)
        )
    segments = pd.read_csv(stack_dir / "worst_segments_snow.csv")
    moments = pd.read_csv(stack_dir / "moments.csv")
    if args.cutoff is not None:
        cutoff = float(args.cutoff)
    else:
        config_path = Path(args.detect_config)
        config = yaml.safe_load(config_path.read_text()) if config_path.is_file() else {}
        cutoff = float(
            (config or {}).get("score_cutoff")
            if (config or {}).get("score_cutoff") is not None
            else (config or {}).get("score_threshold", 0.05)
        )
    filtered = segments[segments["d"].astype(int).isin({51, 52, 53, 57, 58})].copy()
    segments = (filtered if len(filtered) >= 5 else segments.copy()).head(5).reset_index(drop=True)
    if segments.empty:
        raise SystemExit(f"no segments found in {stack_dir / 'worst_segments_snow.csv'}")

    drive_cache: dict[str, DriveStackData] = {}

    def drive_data(drive: str) -> DriveStackData:
        if drive not in drive_cache:
            drive_cache[drive] = DriveStackData(
                dataset, runs_dir, drive, args.detect_run,
                args.track_run, args.predict_run, cutoff,
            )
        return drive_cache[drive]

    schedule: list[tuple[str, int, int]] = []
    moment_cache: dict[int, dict[int, list[dict[str, Any]]]] = {}
    for seg_index, row in segments.iterrows():
        drive = str(int(row["d"]))
        data = drive_data(drive)
        first_frame = data.frame_by_idx[int(row["first_frame_idx"])]
        last_frame = data.frame_by_idx[int(row["last_frame_idx"])]
        window_start = max(
            int(first_frame.timestamp_ns) - 2_000_000_000, int(data.stamps[0])
        )
        window_end = min(int(last_frame.timestamp_ns) + 3_000_000_000, int(data.stamps[-1]))
        anim_frames = max(1, int(round((window_end - window_start) / FPS_NS)))
        schedule.extend(("card", seg_index, 0) for _ in range(2 * FPS))
        schedule.extend(("anim", seg_index, local) for local in range(anim_frames))

        tids = parse_track_ids(row["track_ids"])
        part = moments[moments["d"].astype(int) == int(drive)]
        per_tid: dict[int, list[dict[str, Any]]] = {}
        for tid in tids:
            entries = []
            for record in part[part["tid"].astype(int) == int(tid)].to_dict("records"):
                distance = pd.to_numeric(record.get("distance"), errors="coerce")
                points = pd.to_numeric(
                    record.get("points_n", record.get("points")), errors="coerce"
                )
                entries.append(
                    {
                        "anchor_ns": int(record["anchor_ns"]),
                        "first_break": str(record.get("first_break", "not counted")),
                        "distance": float(distance) if pd.notna(distance) else None,
                        "points": float(points) if pd.notna(points) else None,
                    }
                )
            entries.sort(key=lambda item: item["anchor_ns"])
            per_tid[tid] = entries
        moment_cache[seg_index] = per_tid

    card_cache: dict[int, np.ndarray] = {}
    side_cache: dict[int, dict[int, dict[str, Any]]] = {}

    def compose(item: tuple[str, int, int]) -> np.ndarray:
        kind, seg_index, local = item
        row = segments.iloc[seg_index]
        drive = str(int(row["d"]))
        data = drive_data(drive)
        tids = parse_track_ids(row["track_ids"])
        first_frame = data.frame_by_idx[int(row["first_frame_idx"])]
        last_frame = data.frame_by_idx[int(row["last_frame_idx"])]
        start_s = (first_frame.timestamp_ns - data.origin) / 1e9
        end_s = (last_frame.timestamp_ns - data.origin) / 1e9
        card_text = (
            f"Segment {seg_index + 1} of 5: drive {int(row['d'])}, "
            f"{start_s:.0f} to {end_s:.0f} s"
        )
        if kind == "card":
            if seg_index not in card_cache:
                image = np.full((HEIGHT, WIDTH, 3), BG, dtype=np.uint8)
                draw_header(image, "How ice on the lidar breaks the stack")
                width, _ = text_size(card_text, 1.45)
                put_text(image, card_text, ((WIDTH - width) // 2, HEIGHT // 2 - 20), TEXT, 1.45)
                subtitle = (
                    "Showing 2 seconds before to 3 seconds after  |  "
                    f"frames {int(row['first_frame_idx'])} to {int(row['last_frame_idx'])}"
                )
                width, _ = text_size(subtitle, 0.9)
                put_text(image, subtitle, ((WIDTH - width) // 2, HEIGHT // 2 + 50), MUTED, 0.9)
                draw_legend_strip(image, 18, 976, WIDTH - 36, 94, LEGEND2)
                card_cache[seg_index] = image
            return card_cache[seg_index].copy()

        window_start = max(
            int(first_frame.timestamp_ns) - 2_000_000_000, int(data.stamps[0])
        )
        window_end = min(int(last_frame.timestamp_ns) + 3_000_000_000, int(data.stamps[-1]))
        t_ns = min(window_start + local * FPS_NS, window_end)
        label_frame = data.frames[nearest_frame_index(data.stamps, t_ns)]
        # Hold detections, tracks and forecasts at the latest processed frame before t_ns.
        processed_index = int(np.searchsorted(data.processed_ts, t_ns, side="right")) - 1
        held_frame = data.processed_frames[
            int(np.clip(processed_index, 0, len(data.processed_frames) - 1))
        ]
        held_ts = int(held_frame.timestamp_ns)
        elapsed = (t_ns - data.origin) / 1e9

        image = np.full((HEIGHT, WIDTH, 3), BG, dtype=np.uint8)
        drive_label = "heavy snow" if int(row["d"]) in (46, 47, 54, 55, 56, 57, 58) else "sleet"
        draw_header(
            image,
            f"Drive {int(row['d'])} ({drive_label})   Frame {label_frame.frame_idx}   "
            f"Time {elapsed:.1f} s",
            f"Segment {seg_index + 1} of 5   {start_s:.0f} to {end_s:.0f} s",
        )
        panel_w, panel_h, panel_x, panel_y = 1240, 892, 18, 74
        panel = np.full((panel_h, panel_w, 3), PANEL, dtype=np.uint8)
        cv2.rectangle(panel, (0, 0), (panel_w - 1, panel_h - 1), BORDER, 2)
        ego_xy = label_frame.T_enu_lidar[:2, 3]
        view = TopDownView(
            panel_w, panel_h, tuple(ego_xy), yaw_of(label_frame.T_enu_lidar), 9.0,
            (panel_w / 2.0, panel_h - 108.0),
        )
        draw_rings(panel, view)
        draw_points(panel, view, dataset.load_lidar(label_frame), label_frame.T_enu_lidar, 75.0)
        live = data.tracks.get(held_ts, [])
        live_by_id = {int(track.track_id): track for track in live}
        for track_id, paths in data.forecasts.get(held_ts, {}).items():
            if track_id not in live_by_id or not paths:
                continue
            track = live_by_id[track_id]
            if float(np.linalg.norm(np.asarray(track.center_enu[:2]) - ego_xy)) > 80.0:
                continue
            best = int(np.argmax([prob for prob, _ in paths]))
            for index, (_, xy) in enumerate(paths):
                if index != best:
                    draw_polyline(panel, view, xy, FORECAST, 2)
            draw_polyline(panel, view, paths[best][1], FORECAST, 5)
        for tid in tids:
            path = data.true_path(tid, t_ns)
            if len(path):
                draw_polyline(panel, view, path, TRUE_PATH, 4)
        for box in label_frame.boxes:
            if box.cls != "ignore":
                draw_box(
                    panel, view, box.center_enu, box.size, box.yaw_enu,
                    CLASS_COLOURS.get(box.cls, CLASS_COLOURS["ignore"]),
                )
        for det in data.detections.get(held_ts, []):
            draw_box(panel, view, det.center_enu, det.size_lwh, det.yaw_enu, DETECTION)
        placed: list[tuple[int, int, int, int]] = []
        for track in live:
            draw_box(panel, view, track.center_enu, track.size_lwh, track.yaw_enu, TRACK)
            draw_track_label(
                panel, view, track.center_enu, f"Track {track.track_id}", TRACK, placed
            )
        draw_ego(panel, view)
        image[panel_y : panel_y + panel_h, panel_x : panel_x + panel_w] = panel

        side_x, side_y, side_w, side_h = 1274, 74, 628, 892
        cv2.rectangle(image, (side_x, side_y), (side_x + side_w, side_y + side_h), PANEL, -1)
        cv2.rectangle(image, (side_x, side_y), (side_x + side_w, side_y + side_h), BORDER, 2)
        put_text(image, "Vehicles in this segment", (side_x + 16, side_y + 42), TEXT, 0.9)
        cv2.line(
            image, (side_x + 14, side_y + 56), (side_x + side_w - 14, side_y + 56), BORDER, 2
        )
        last_seen = side_cache.setdefault(seg_index, {})
        lines = side_panel_lines(
            data, tids, moment_cache[seg_index], label_frame, t_ns, last_seen
        )
        row_gap = min(110, max(38, (side_h - 140) // max(1, len(lines))))
        line_y = side_y + 100
        for line in lines[:20]:
            put_text(image, line, (side_x + 16, line_y), TEXT, 0.8)
            cv2.line(
                image, (side_x + 14, line_y + 18),
                (side_x + side_w - 14, line_y + 18), GRID, 1,
            )
            line_y += row_gap
        draw_legend_strip(image, 18, 976, WIDTH - 36, 94, LEGEND2)
        return image

    out_dir.mkdir(parents=True, exist_ok=True)
    if stills:
        for number, index in enumerate(still_indices(len(schedule), 5), 1):
            write_png(out_dir / f"2_whole_stack_still_{number}.png", compose(schedule[index]))
        print(f"wrote 5 stills to {out_dir}")
    else:
        path = out_dir / "2_whole_stack.mp4"
        with VideoWriter(path, WIDTH, HEIGHT, fps=FPS, crf=20, preset="medium") as writer:
            for item in schedule:
                writer.write(compose(item))
        print(f"wrote {path} ({len(schedule)} frames, {len(schedule) / FPS:.1f} s)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=int, choices=(1, 2), required=True)
    parser.add_argument("--stills", action="store_true")
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS))
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--detect-run", default="kradar_real")
    parser.add_argument("--track-run", default="kradar_real")
    parser.add_argument("--predict-run", default="kradar_real")
    parser.add_argument("--cutoff", type=float, default=None)
    parser.add_argument("--detect-config", default=str(DEFAULT_DETECT_CONFIG))
    parser.add_argument("--stack-dir", default=None)
    args = parser.parse_args()
    dataset = SnowblindDataset(Path(args.root), "kradar", "test", part="labeled")
    if args.video == 1:
        run_video1(dataset, Path(args.root), Path(args.runs_dir), Path(args.out), args.stills)
    else:
        run_video2(dataset, args, Path(args.out), args.stills)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
