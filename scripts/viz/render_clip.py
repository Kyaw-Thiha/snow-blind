"""Render the five debug videos (and stills) for one clip into runs/viz/<clip>/."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from snowblind.data.classes import IGNORE  # noqa: E402
from snowblind.data.dataset import SnowblindDataset, select_processed_frames  # noqa: E402
from snowblind.data.geometry import yaw_of  # noqa: E402
from snowblind.detect.base import read_detections  # noqa: E402
from snowblind.eval.metrics import greedy_match  # noqa: E402
from snowblind.eval.tracking import FrameMatch, match_sequence, moving_track_ids  # noqa: E402
from snowblind.predict.base import Forecast, read_forecasts  # noqa: E402
from snowblind.track.base import read_tracks  # noqa: E402
from snowblind.viz import style  # noqa: E402
from snowblind.viz.camera import CameraBox, FrontCamera, fit_image  # noqa: E402
from snowblind.viz.topdown import TopDownPanel, TopDownView, draw_lidar_points  # noqa: E402
from snowblind.viz.video import VideoWriter, frame_schedule, still_indices, write_png  # noqa: E402

ROOT = Path("/home/kevin/data/snowblind")
RUNS = REPO / "runs"
CLIPS = REPO / "configs" / "viz" / "clips.yaml"
VIZ_OUT = RUNS / "viz"
VIDEOS = ("1_poses", "2_detect", "3_track", "4_predict", "5_all")
WIDTH, HEIGHT = 1920, 1080
FPS = 30
RANGE_M = 60.0
HORIZON_NS = 6_000_000_000
MARK_NS = 3_000_000_000


@dataclass
class ClipData:
    spec: dict
    dataset_name: str
    drive_id: str
    dataset: SnowblindDataset
    drive: object
    frames: list
    raw_frames: list


def detection_thresholds() -> dict[str, float]:
    """Per-class detection score cutoffs from the tracker config's INPUT_SCORE."""
    classes = yaml.safe_load((REPO / "configs" / "data" / "classes.yaml").read_text())
    tracker = yaml.safe_load((REPO / "configs" / "tracker" / "mctrack.yaml").read_text())
    scores = tracker["THRESHOLD"]["INPUT_SCORE"][tracker.get("TRACKING_MODE", "ONLINE")]
    numbers = tracker["CATEGORY_MAP_TO_NUMBER"]
    thresholds: dict[str, float] = {}
    for internal, name in classes["nuscenes"].items():
        if name in numbers:
            thresholds[internal] = float(scores[int(numbers[name])])
    return thresholds


def load_clip(name: str) -> ClipData:
    config = yaml.safe_load(CLIPS.read_text())
    spec = next((item for item in config.get("clips", []) if item.get("name") == name), None)
    if spec is None:
        raise SystemExit(f"clip {name!r} not found in {CLIPS}")
    dataset_name = spec["dataset"]
    drive_id = spec["drive"]
    dataset = SnowblindDataset(ROOT, dataset_name, None)
    drive = dataset.drive_info(drive_id)
    processed = select_processed_frames(dataset.frames(drive_id), dataset_name)
    frames = [
        frame
        for frame in processed
        if spec["first_frame"] <= frame.frame_idx <= spec["last_frame"]
        and spec["first_ns"] <= frame.timestamp_ns <= spec["last_ns"]
    ]
    if not frames:
        raise SystemExit(f"clip {name!r}: no processed frames in range")
    raw_dataset = SnowblindDataset(ROOT, dataset_name, None, part="raw")
    raw_frames = [
        frame
        for frame in raw_dataset.frames(drive_id)
        if spec["first_ns"] <= frame.timestamp_ns <= spec["last_ns"]
    ]
    return ClipData(spec, dataset_name, drive_id, dataset, drive, frames, raw_frames)


def run_path(stage: str, run: str, clip: ClipData, filename: str) -> Path:
    path = RUNS / stage / run / clip.dataset_name / clip.drive_id / filename
    if not path.is_file():
        raise SystemExit(f"missing run file: {path}")
    return path



def upstream_track_run(clip: ClipData, predict_run: str, fallback: str) -> str:
    """Track run that forecast track ids refer to, from the predict run's meta.json."""
    meta_path = RUNS / "predict" / predict_run / clip.dataset_name / clip.drive_id / "meta.json"
    if meta_path.is_file():
        meta = yaml.safe_load(meta_path.read_text()) or {}
        upstream = str(meta.get("upstream", {}).get("track", ""))
        if upstream:
            return Path(upstream).name
    return fallback


def load_hyps(path: Path, reader, clip: ClipData) -> dict[int, list]:
    items = [item for item in reader(path) if clip.spec["first_ns"] <= item.timestamp_ns <= clip.spec["last_ns"]]
    grouped: dict[int, list] = {}
    for item in items:
        grouped.setdefault(int(item.timestamp_ns), []).append(item)
    return grouped


def match_by_timestamp(frames: list, hyps: dict[int, list]) -> dict[int, FrameMatch]:
    return {match.timestamp_ns: match for match in match_sequence(frames, hyps)}


class MatchIndex:
    """Identity-based lookup of a FrameMatch for drawing."""

    def __init__(self, match: FrameMatch | None):
        self.match = match
        self.matched_gt: dict[int, tuple[object, float]] = {}
        self.matched_hyp: dict[int, tuple[object, float]] = {}
        self.false: set[int] = set()
        self.ignored_hyp: set[int] = set()
        self.ignored_gt: set[int] = set()
        self.missed: set[int] = set()
        self.mismatch: dict[int, str] = {}
        if match is None:
            return
        self.matched_gt = {id(box): (hyp, dist) for box, hyp, dist in match.pairs}
        self.matched_hyp = {id(hyp): (box, dist) for box, hyp, dist in match.pairs}
        self.false = {id(hyp) for hyp in match.false_positives}
        self.ignored_hyp = {id(hyp) for hyp in match.ignored_hyps}
        self.ignored_gt = {id(box) for box in match.ignored_boxes}
        self.missed = {id(box) for box in match.misses}
        # A false positive on top of a missed GT box of another class is a class clash.
        for hyp in match.false_positives:
            hyp_xy = np.asarray(hyp.center_enu[:2], dtype=np.float64)
            best_cls, best_dist = None, 2.0
            for box in match.misses:
                if box.cls == hyp.cls:
                    continue
                dist = float(np.linalg.norm(np.asarray(box.center_enu[:2]) - hyp_xy))
                if dist <= best_dist:
                    best_cls, best_dist = box.cls, dist
            if best_cls is not None:
                self.mismatch[id(hyp)] = best_cls


def gt_style(mi: MatchIndex, box) -> tuple[tuple[int, int, int], int]:
    if id(box) in mi.ignored_gt:
        return style.IGNORED, 1
    if id(box) in mi.missed:
        return style.MISSED, 2
    return style.TRUE, 1


def hyp_style(mi: MatchIndex, hyp) -> tuple[tuple[int, int, int], int]:
    if id(hyp) in mi.matched_hyp:
        return style.MATCHED, 2
    if id(hyp) in mi.false:
        return style.FALSE, 2
    if id(hyp) in mi.ignored_hyp:
        return style.IGNORED, 1
    return style.TRUE, 1


def false_positive_class(mi: MatchIndex, hyp) -> str:
    """'Truck? is Car' when a false-positive Truck prediction sits on a missed GT Car."""
    gt_cls = mi.mismatch.get(id(hyp))
    return f"{hyp.cls}? is {gt_cls}" if gt_cls else hyp.cls


def track_hyp_label(mi: MatchIndex, hyp, moving_ids: set[str]) -> str:
    """Label only false positives, moving matched tracks and tracks in an id switch."""
    track_id = getattr(hyp, "track_id", "?")
    if id(hyp) in mi.false:
        name = false_positive_class(mi, hyp)
        return f"#{track_id} {name}" if mi.mismatch.get(id(hyp)) else f"#{track_id}"
    if id(hyp) in mi.matched_hyp:
        box = mi.matched_hyp[id(hyp)][0]
        switched = bool(
            mi.match
            and any(new == track_id for _, _, new in mi.match.switches)
        )
        if box.track_id in moving_ids or switched:
            return f"#{track_id}"
    return ""


def make_ego_panel(size: int, frame) -> TopDownPanel:
    T = frame.T_enu_lidar
    view = TopDownView(
        size, size, (float(T[0, 3]), float(T[1, 3])), yaw_of(T), size / (2.0 * RANGE_M)
    )
    panel = TopDownPanel(view)
    panel.draw_rings(50.0)
    return panel


def place_camera(
    canvas: np.ndarray, clip: ClipData, frame, items: list[CameraBox], rect=(4, 52, 1064, 851)
) -> None:
    x, y, w, h = rect
    image_bgr = clip.dataset.load_image(frame, 0)[:, :, ::-1].copy()
    fitted = fit_image(image_bgr, w, h)
    cam = FrontCamera(clip.drive.calib.cameras[0], frame, fitted)
    for item in items:
        cam.draw(item)
    cam.finish()
    canvas[y : y + h, x : x + w] = cam.image


def gt_camera_items(
    frame, mi: MatchIndex, label_missed: bool, moving_ids: set[str] | None = None
) -> list[CameraBox]:
    items = []
    for box in frame.boxes:
        colour, thickness = gt_style(mi, box)
        label = ""
        if label_missed and id(box) in mi.missed and (
            moving_ids is None or box.track_id in moving_ids
        ):
            label = f"miss {box.cls}"
        items.append(
            CameraBox(box.center_enu, box.size, box.yaw_enu, colour, label, thickness)
        )
    return items


def hyp_camera_items(hyps: list, mi: MatchIndex, label_fn) -> list[CameraBox]:
    items = []
    for hyp in hyps:
        colour, thickness = hyp_style(mi, hyp)
        label = "" if colour == style.IGNORED else label_fn(hyp)
        items.append(
            CameraBox(
                hyp.center_enu, hyp.size_lwh, hyp.yaw_enu, colour, label, thickness,
                priority=1,
            )
        )
    return items


def draw_gt_topdown(
    panel: TopDownPanel,
    frame,
    mi: MatchIndex,
    moving_ids: set[str] | None = None,
    label_missed: bool = True,
) -> None:
    for box in frame.boxes:
        colour, thickness = gt_style(mi, box)
        label = ""
        if label_missed and id(box) in mi.missed and (
            moving_ids is None or box.track_id in moving_ids
        ):
            label = f"miss {box.cls}"
        panel.draw_box(box.center_enu, box.size, box.yaw_enu, colour, thickness, label)


def draw_hyp_topdown(panel: TopDownPanel, hyp, mi: MatchIndex, label_fn) -> None:
    colour, thickness = hyp_style(mi, hyp)
    label = "" if colour == style.IGNORED else label_fn(hyp)
    panel.draw_box(hyp.center_enu, hyp.size_lwh, hyp.yaw_enu, colour, thickness, label)


def draw_tracked_scene(
    panel: TopDownPanel, frame, hyps: list, mi: MatchIndex, moving_ids: set[str]
) -> None:
    """GT boxes plus track hypotheses with moving/false-id labels."""
    draw_gt_topdown(panel, frame, mi, moving_ids, label_missed=True)
    for hyp in hyps:
        draw_hyp_topdown(panel, hyp, mi, lambda h: track_hyp_label(mi, h, moving_ids))


def forecast_scored_agents(frame, hyps: list, ts: int, forecasts: dict, moving_ids: set[str]):
    """Scored moving GT boxes and their class-free forecast track ids (eval matching)."""
    ego = frame.T_enu_lidar[:2, 3]
    agents = [
        box for box in frame.boxes
        if box.cls != IGNORE
        and box.track_id in moving_ids
        and box.points_count >= 1
        and float(np.linalg.norm(box.center_enu[:2] - ego)) <= 50.0
    ]
    predictions = [
        hyp for hyp in hyps
        if (ts, getattr(hyp, "track_id", None)) in forecasts
    ]
    assigned: dict[int, object] = {}
    if agents and predictions:
        gt_xy = np.asarray([box.center_enu[:2] for box in agents], dtype=np.float64)
        pred_xy = np.asarray([hyp.center_enu[:2] for hyp in predictions], dtype=np.float64)
        for gt_index, pred_index in greedy_match(gt_xy, pred_xy, 2.0):
            assigned[gt_index] = getattr(predictions[pred_index], "track_id", None)
    return agents, assigned


def forecast_key_series(clip: ClipData) -> dict[str, list[tuple[int, np.ndarray]]]:
    series: dict[str, list[tuple[int, np.ndarray]]] = {}
    for frame in clip.frames:
        for box in frame.boxes:
            if box.cls != IGNORE:
                series.setdefault(box.track_id, []).append(
                    (int(frame.timestamp_ns), np.asarray(box.center_enu[:2], dtype=np.float64))
                )
    return series


def group_forecasts(forecasts: list[Forecast]) -> dict[tuple[int, int], list[Forecast]]:
    grouped: dict[tuple[int, int], list[Forecast]] = {}
    for forecast in forecasts:
        grouped.setdefault((int(forecast.anchor_ns), int(forecast.track_id)), []).append(forecast)
    return grouped


def _forecast_xy(forecast: Forecast, time_ns: float) -> tuple[float, float]:
    times = forecast.anchor_ns + forecast.t_offset_s.astype(np.float64) * 1e9
    return (
        float(np.interp(time_ns, times, forecast.xy_enu[:, 0])),
        float(np.interp(time_ns, times, forecast.xy_enu[:, 1])),
    )


def draw_forecast_paths(panel: TopDownPanel, anchor_xy: np.ndarray, modes: list[Forecast]) -> None:
    """All forecast modes in one green; opacity=probability, most likely thicker, dot at 3 s."""
    anchor_xy = np.asarray(anchor_xy, dtype=np.float64).reshape(2)
    most_likely = max(modes, key=lambda forecast: forecast.prob)
    for forecast in sorted(modes, key=lambda forecast: forecast.prob):
        offsets_ns = forecast.t_offset_s.astype(np.float64) * 1e9
        keep = offsets_ns <= HORIZON_NS + 1e6
        if not keep.any():
            continue
        xy = np.asarray(forecast.xy_enu, dtype=np.float64).reshape(-1, 2)[keep]
        times = np.concatenate([[0.0], offsets_ns[keep]])
        points = np.vstack([anchor_xy, xy])
        alpha = float(np.clip(forecast.prob, 0.35, 1.0))
        thickness = 3 if forecast is most_likely else 2
        panel.draw_polyline(points, style.FORECAST, thickness, alpha)
        # One 3 s dot per agent on the most likely mode; other modes share the green line.
        if forecast is most_likely and times[0] <= MARK_NS <= times[-1]:
            mark = (
                float(np.interp(MARK_NS, times, points[:, 0])),
                float(np.interp(MARK_NS, times, points[:, 1])),
            )
            panel.draw_marker(mark, style.blend(style.FORECAST, min(1.0, alpha + 0.3)), "dot", 6)


def draw_future_path(
    panel: TopDownPanel, series: dict, gt_id: str, anchor_ns: int, anchor_xy: np.ndarray
) -> None:
    """Real future path in white from the agent, cut at the forecast horizon, dot at 3 s."""
    anchor_xy = np.asarray(anchor_xy, dtype=np.float64).reshape(2)
    points = [anchor_xy]
    times = [0.0]
    for time_ns, xy in series.get(gt_id, []):
        if anchor_ns < time_ns <= anchor_ns + HORIZON_NS:
            points.append(np.asarray(xy, dtype=np.float64).reshape(2))
            times.append(float(time_ns - anchor_ns))
    if len(points) < 2:
        return
    array = np.asarray(points, dtype=np.float64)
    time_array = np.asarray(times, dtype=np.float64)
    panel.draw_polyline(array, style.FUTURE, 2)
    panel.draw_marker(anchor_xy, style.FUTURE, "dot", 3)
    if time_array[0] <= MARK_NS <= time_array[-1]:
        mark = (
            float(np.interp(MARK_NS, time_array, array[:, 0])),
            float(np.interp(MARK_NS, time_array, array[:, 1])),
        )
        panel.draw_marker(mark, style.FUTURE, "dot", 5)


# ---------------------------------------------------------------- event scans


def sequence_events(frames: list, matches: dict[int, FrameMatch], emit) -> None:
    """Report miss runs and false-positive runs lasting at least 3 consecutive frames."""
    miss_runs: dict[str, dict] = {}
    fp_chains: list[dict] = []
    chain_counter = 0
    for frame in frames:
        ts = int(frame.timestamp_ns)
        match = matches.get(ts)
        misses = match.misses if match else []
        false_positives = match.false_positives if match else []

        seen_miss = set()
        for box in misses:
            seen_miss.add(box.track_id)
            run = miss_runs.get(box.track_id)
            if run is None:
                miss_runs[box.track_id] = {"start": ts, "count": 1, "cls": box.cls}
            else:
                run["count"] += 1
        for key in [item for item in miss_runs if item not in seen_miss]:
            run = miss_runs.pop(key)
            if run["count"] >= 3:
                emit(
                    run["start"], "miss_run", "", key, run["cls"],
                    f"missed {run['count']} consecutive frames",
                )

        touched = set()
        for hyp in false_positives:
            cls = hyp.cls
            xy = np.asarray(hyp.center_enu[:2], dtype=np.float64)
            track_id = getattr(hyp, "track_id", None)
            chosen = None
            if track_id is not None:
                for ci, chain in enumerate(fp_chains):
                    if ci not in touched and chain["key"] == ("id", track_id):
                        chosen = ci
                        break
                if chosen is None:
                    fp_chains.append(
                        {"key": ("id", track_id), "cls": cls, "last_xy": xy, "start": ts, "count": 1}
                    )
                    chosen = len(fp_chains) - 1
                else:
                    fp_chains[chosen]["count"] += 1
                    fp_chains[chosen]["last_xy"] = xy
            else:
                best, best_dist = None, 2.5
                for ci, chain in enumerate(fp_chains):
                    if ci in touched or chain["key"][0] != "chain" or chain["cls"] != cls:
                        continue
                    dist = float(np.linalg.norm(chain["last_xy"] - xy))
                    if dist <= best_dist:
                        best, best_dist = ci, dist
                if best is None:
                    fp_chains.append(
                        {"key": ("chain", chain_counter), "cls": cls, "last_xy": xy, "start": ts, "count": 1}
                    )
                    chain_counter += 1
                    chosen = len(fp_chains) - 1
                else:
                    chosen = best
                    fp_chains[chosen]["count"] += 1
                    fp_chains[chosen]["last_xy"] = xy
            touched.add(chosen)

        kept = []
        for ci, chain in enumerate(fp_chains):
            if ci in touched:
                kept.append(chain)
            elif chain["count"] >= 3:
                track_id = chain["key"][1] if chain["key"][0] == "id" else ""
                emit(
                    chain["start"], "false_positive_run", track_id, "", chain["cls"],
                    f"false positive {chain['count']} consecutive frames",
                )
        fp_chains = kept

    for key, run in miss_runs.items():
        if run["count"] >= 3:
            emit(run["start"], "miss_run", "", key, run["cls"], f"missed {run['count']} consecutive frames")
    for chain in fp_chains:
        if chain["count"] >= 3:
            track_id = chain["key"][1] if chain["key"][0] == "id" else ""
            emit(
                chain["start"], "false_positive_run", track_id, "", chain["cls"],
                f"false positive {chain['count']} consecutive frames",
            )


def switch_events(frames: list, matches: dict[int, FrameMatch], emit) -> None:
    for frame in frames:
        ts = int(frame.timestamp_ns)
        match = matches.get(ts)
        if match is None:
            continue
        for gt_id, old_id, new_id in match.switches:
            cls = ""
            for box, hyp, _ in match.pairs:
                if getattr(hyp, "track_id", None) == new_id:
                    cls = box.cls
                    break
            emit(ts, "id_switch", new_id, gt_id, cls, f"id switch {old_id} -> {new_id}")


def forecast_error_events(
    frames: list,
    hyps_by_ts: dict[int, list],
    grouped: dict[tuple[int, int], list[Forecast]],
    moving_ids: set[str],
    series: dict[str, list[tuple[int, np.ndarray]]],
    emit,
) -> None:
    """Emit events where the best forecast mode exceeds 4 m error against the real future."""
    gid_by_anchor_hid: dict[tuple[int, int], tuple[str, str]] = {}
    for frame in frames:
        ts = int(frame.timestamp_ns)
        agents, assigned = forecast_scored_agents(
            frame, hyps_by_ts.get(ts, []), ts, grouped, moving_ids
        )
        for gt_index, hid in assigned.items():
            box = agents[gt_index]
            gid_by_anchor_hid[(ts, int(hid))] = (box.track_id, box.cls)
    for (anchor, hid), modes in sorted(grouped.items()):
        info = gid_by_anchor_hid.get((anchor, hid))
        if info is None:
            continue
        gt_id, cls = info
        if gt_id not in moving_ids:
            continue
        horizon = max(float(f.t_offset_s[-1]) for f in modes) * 1e9
        worst_error, worst_t = 0.0, anchor
        for time_ns, xy in series.get(gt_id, []):
            if time_ns <= anchor or time_ns > anchor + horizon:
                continue
            best = None
            for forecast in modes:
                times = forecast.anchor_ns + forecast.t_offset_s.astype(np.float64) * 1e9
                if not times[0] <= time_ns <= times[-1]:
                    continue
                px, py = _forecast_xy(forecast, time_ns)
                error = float(np.hypot(px - xy[0], py - xy[1]))
                best = error if best is None else min(best, error)
            if best is not None and best > worst_error:
                worst_error, worst_t = best, time_ns
        if worst_error > 4.0:
            emit(
                anchor, "big_forecast_error", hid, gt_id, cls,
                f"best mode error {worst_error:.1f} m at +{(worst_t - anchor) / 1e9:.1f} s",
            )


# ------------------------------------------------------------------ renderers


class BaseRenderer:
    name = ""

    def __init__(self, clip: ClipData):
        self.clip = clip
        self.spec = clip.spec
        self.frames = clip.frames
        self.timestamps = np.asarray([int(f.timestamp_ns) for f in self.frames], dtype=np.int64)
        self.first_ns = int(self.spec["first_ns"])
        self.last_ns = int(self.spec["last_ns"])
        self.clip_name = self.spec["name"]
        self.events: list[dict] = []
        self._cached_index = -1
        self._cached = None

    def emit(self, video: str):
        def emit(ts, kind, track_id="", gt_id="", cls="", text=""):
            self.events.append(
                {
                    "time_s": round((int(ts) - self.first_ns) / 1e9, 3),
                    "video": video,
                    "kind": kind,
                    "track_id": "" if track_id is None else track_id,
                    "gt_id": "" if gt_id is None else gt_id,
                    "cls": cls,
                    "text": text,
                }
            )
        return emit

    def clip_time(self, ts: int) -> float:
        return (int(ts) - self.first_ns) / 1e9

    def put_header(self, canvas: np.ndarray, index: int, video_label: str, right: str) -> None:
        ts = int(self.timestamps[index])
        left = (
            f"{self.clip_name} | {video_label} | frame {index + 1}/{len(self.frames)} | "
            f"t={self.clip_time(ts):5.2f} s"
        )
        style.draw_header(canvas, left, right)

    def render(self, index: int) -> np.ndarray:
        if index == self._cached_index:
            return self._cached
        canvas = self._render(index)
        self._cached_index = index
        self._cached = canvas
        return canvas

    def _render(self, index: int) -> np.ndarray:
        raise NotImplementedError


class PosesRenderer(BaseRenderer):
    """Raw 10 Hz lidar accumulated in a fixed ENU view, with the ego path."""

    name = "1_poses"

    def __init__(self, clip: ClipData):
        super().__init__(clip)
        self.frames = clip.raw_frames
        self.timestamps = np.asarray([int(f.timestamp_ns) for f in self.frames], dtype=np.int64)
        if not len(self.frames):
            raise SystemExit("no raw lidar frames in clip range")
        path = np.asarray(
            [frame.T_enu_lidar[:2, 3] for frame in self.frames], dtype=np.float64
        )
        span = path.max(axis=0) - path.min(axis=0)
        half = max(float(span.max()) / 2.0, 25.0) + 40.0
        center = (path.min(axis=0) + path.max(axis=0)) / 2.0
        self.panel_w, self.panel_h = 1360, 1020
        scale = (self.panel_h - 20.0) / (2.0 * half)
        # ENU map: north up (view yaw pi/2), east right.
        self.view = TopDownView(
            self.panel_w, self.panel_h,
            (float(center[0]), float(center[1])), math.pi / 2.0, scale,
            center_px=(self.panel_w / 2.0, self.panel_h / 2.0),
        )
        self.panel = TopDownPanel(self.view)
        self.path = path
        self._point_index = -1

    def _add_sweep(self, index: int) -> None:
        frame = self.frames[index]
        raw_path = ROOT / frame.lidar_path
        if not raw_path.is_file():
            raise SystemExit(f"missing lidar file: {raw_path}")
        cloud = np.fromfile(raw_path, dtype=np.float32).reshape(-1, 4)
        draw_lidar_points(self.panel, cloud[:, :3], frame.T_enu_lidar, 70.0)

    def _render(self, index: int) -> np.ndarray:
        while self._point_index < index:
            self._point_index += 1
            self._add_sweep(self._point_index)
        frame = self.frames[index]
        canvas = style.new_canvas(WIDTH, HEIGHT)
        work = TopDownPanel(self.view)
        work.image = self.panel.image.copy()
        ego = frame.T_enu_lidar[:2, 3]
        ego_px = work.view.pixels(ego)
        radius_px = int(round(50.0 * work.view.scale))
        cv2.circle(
            work.image,
            (int(round(ego_px[0])), int(round(ego_px[1]))),
            radius_px,
            (120, 120, 120),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            work.image, "50 m",
            (int(round(ego_px[0])) - 16, int(round(ego_px[1])) - radius_px - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 170, 170), 1, cv2.LINE_AA,
        )
        work.draw_polyline(self.path[: index + 1], style.EGO, 2)
        work.draw_ego(ego, yaw_of(frame.T_enu_lidar))
        work.draw_title(f"raw lidar accumulated in ENU ({len(self.path)} sweeps in clip)")
        canvas[52 : 52 + self.panel_h, 10 : 10 + self.panel_w] = work.image
        legend = [
            ("dot", style.LIDAR_ICON, "lidar points accumulated in ENU (points coloured by height: turbo low blue/green to high red; grey icon)"),
            ("line", style.EGO, "ego trajectory so far"),
            ("dot", style.EGO, "ego position and heading (triangle points along ego yaw)"),
            ("line", (150, 150, 150), "50 m ring around the current ego position"),
            (
                "text",
                style.TEXT,
                "ENU view: north up, east right. Raw 10 Hz sweeps are placed by their own poses, so moving-object points may smear.",
            ),
        ]
        style.draw_legend(
            canvas, 1388, 52, 520, 520, legend,
            title="1_poses: raw lidar building up in ENU", scale=0.52,
        )
        ts = int(self.timestamps[index])
        extra = (
            f"Raw sweep {index + 1}/{len(self.frames)}  t={self.clip_time(ts):5.2f} s  "
            f"lidar frame {frame.frame_idx}"
        )
        style.put_text(canvas, extra, (1390, 590), style.TEXT, 0.58, 1)
        self.put_header(
            canvas, index, "1_poses", "raw lidar 10 Hz accumulated in ENU (north up)"
        )
        return canvas


class DetectRenderer(BaseRenderer):
    name = "2_detect"
    PANEL_SIZE = 900
    PANEL_XY = (1010, 52)
    CAMERA_RECT = (4, 52, 1000, 800)
    STRIP = (8, 1000, 1904, 76)

    def __init__(self, clip: ClipData, detect_run: str):
        super().__init__(clip)
        self.detect_run = detect_run
        self.moving_ids = moving_track_ids(clip.frames, clip.dataset_name)
        path = run_path("detect", detect_run, clip, "detections.parquet")
        self.thresholds = detection_thresholds()
        detections = [
            det
            for det in read_detections(path)
            if clip.spec["first_ns"] <= det.timestamp_ns <= clip.spec["last_ns"]
            and det.score > self.thresholds.get(det.cls, 0.0)
        ]
        self.hyps: dict[int, list] = {}
        for det in detections:
            self.hyps.setdefault(int(det.timestamp_ns), []).append(det)
        self.matches = match_by_timestamp(clip.frames, self.hyps)
        sequence_events(clip.frames, self.matches, self.emit("2_detect"))

    def _camera_label(self, mi: MatchIndex, hyp) -> str:
        if id(hyp) in mi.false:
            return f"{false_positive_class(mi, hyp)} {hyp.score:.2f}"
        if id(hyp) in mi.matched_hyp:
            box = mi.matched_hyp[id(hyp)][0]
            if box.track_id in self.moving_ids:
                return f"{hyp.cls} {hyp.score:.2f}"
        return ""

    def _topdown_label(self, mi: MatchIndex, hyp) -> str:
        if id(hyp) in mi.false:
            if id(hyp) in mi.mismatch:
                return f"{false_positive_class(mi, hyp)} {hyp.score:.2f}"
            return f"{hyp.score:.2f}"
        if id(hyp) in mi.matched_hyp:
            box = mi.matched_hyp[id(hyp)][0]
            if box.track_id in self.moving_ids:
                return f"{hyp.score:.2f}"
        return ""

    def _render(self, index: int) -> np.ndarray:
        frame = self.frames[index]
        ts = int(frame.timestamp_ns)
        mi = MatchIndex(self.matches.get(ts))
        hyps = self.hyps.get(ts, [])
        canvas = style.new_canvas(WIDTH, HEIGHT)
        items = gt_camera_items(frame, mi, label_missed=False)
        items += hyp_camera_items(hyps, mi, lambda h: self._camera_label(mi, h))
        place_camera(canvas, self.clip, frame, items, rect=self.CAMERA_RECT)
        panel = make_ego_panel(self.PANEL_SIZE, frame)
        draw_gt_topdown(panel, frame, mi, self.moving_ids, label_missed=False)
        for hyp in hyps:
            draw_hyp_topdown(panel, hyp, mi, lambda h: self._topdown_label(mi, h))
        panel.draw_ego(frame.T_enu_lidar[:2, 3], yaw_of(frame.T_enu_lidar))
        panel.draw_title("top-down: matched / false / missed (scores)")
        px, py = self.PANEL_XY
        canvas[py : py + self.PANEL_SIZE, px : px + self.PANEL_SIZE] = panel.image
        legend = [
            ("thin", style.TRUE, "true box (GT)"),
            ("box", style.MATCHED, "matched detection (labels on moving matches; score on label)"),
            ("box", style.FALSE, "false-positive detection (score on label)"),
            ("box", style.MISSED, "missed GT box"),
            ("thin", style.IGNORED, "ignored by scorer (>50 m, 0 lidar points, ignore class)"),
            ("line", (150, 150, 150), "range rings every 10 m; bold ring = 50 m"),
            (
                "text",
                style.TEXT,
                "score cutoff = MCTrack ONLINE INPUT_SCORE: "
                + ", ".join(
                    f"{name} > {self.thresholds[name]:.2f}"
                    for name in ("Car", "Truck", "Bus", "Pedestrian", "Bicycle")
                    if name in self.thresholds
                ),
            ),
            (
                "text",
                style.TEXT,
                "'Truck? is Car' = false-positive Truck prediction on a missed GT Car",
            ),
        ]
        sx, sy, sw, sh = self.STRIP
        style.draw_strip(canvas, sx, sy, sw, sh, legend, scale=0.52)
        self.put_header(
            canvas, index, "2_detect",
            "front camera + top-down | MCTrack per-class score cutoff (legend) | labels: moving matches, false positives",
        )
        return canvas


class TrackRenderer(BaseRenderer):
    name = "3_track"
    PANEL_SIZE = 940
    STRIP = (8, 993, 1904, 82)

    def __init__(self, clip: ClipData, gt_track_run: str, track_run: str):
        super().__init__(clip)
        self.gt_track_run = gt_track_run
        self.track_run = track_run
        self.moving_ids = moving_track_ids(clip.frames, clip.dataset_name)
        self.runs = [("left", gt_track_run), ("right", track_run)]
        self.hyps = {}
        self.matches = {}
        for side, run in self.runs:
            hyps = load_hyps(run_path("track", run, clip, "tracks.parquet"), read_tracks, clip)
            self.hyps[side] = hyps
            self.matches[side] = match_by_timestamp(clip.frames, hyps)
            emit = self.emit(f"3_track_{side}")
            sequence_events(clip.frames, self.matches[side], emit)
            switch_events(clip.frames, self.matches[side], emit)
        self.trail_history: dict[str, dict] = {"left": {}, "right": {}}
        self.flashes: dict[str, list[dict]] = {"left": [], "right": []}
        self.switches_by_ts = {side: self._collect_switches(side) for side, _ in self.runs}
        self._advance_to = -1

    def _collect_switches(self, side: str) -> dict[int, list[dict]]:
        found: dict[int, list[dict]] = {}
        for frame in self.frames:
            ts = int(frame.timestamp_ns)
            match = self.matches[side].get(ts)
            if match is None or not match.switches:
                continue
            hyps = {getattr(h, "track_id", None): h for h in self.hyps[side].get(ts, [])}
            for gt_id, old_id, new_id in match.switches:
                hyp = hyps.get(new_id)
                if hyp is None:
                    continue
                found.setdefault(ts, []).append(
                    {
                        "text": f"ID SWITCH {old_id} -> {new_id} (gt {gt_id})",
                        "xy": np.asarray(hyp.center_enu[:2], dtype=np.float64),
                        "expire": ts + 0.7 * 1e9,
                    }
                )
        return found

    def _advance(self, index: int) -> None:
        while self._advance_to < index:
            self._advance_to += 1
            ts = int(self.timestamps[self._advance_to])
            for side, _ in self.runs:
                for hyp in self.hyps[side].get(ts, []):
                    track_id = getattr(hyp, "track_id", None)
                    if track_id is None:
                        continue
                    trail = self.trail_history[side].setdefault(track_id, [])
                    trail.append(np.asarray(hyp.center_enu[:2], dtype=np.float64))
                    if len(trail) > 10:
                        del trail[0]
                self.flashes[side] = [
                    flash for flash in self.flashes[side] if flash["expire"] >= ts
                ]
                self.flashes[side].extend(self.switches_by_ts[side].get(ts, []))

    def _draw_side(self, panel: TopDownPanel, side: str, frame, mi: MatchIndex, title: str) -> None:
        ts = int(frame.timestamp_ns)
        hyps = self.hyps[side].get(ts, [])
        live_ids = {getattr(hyp, "track_id", None) for hyp in hyps}
        for track_id in live_ids:
            trail = self.trail_history[side].get(track_id)
            if trail and len(trail) >= 2:
                panel.draw_polyline(
                    np.asarray(trail, dtype=np.float64), style.track_colour(track_id), 2, 0.8
                )
        draw_tracked_scene(panel, frame, hyps, mi, self.moving_ids)
        flashes = [flash for flash in self.flashes[side] if flash["expire"] >= ts]
        if flashes:
            cv2.rectangle(
                panel.image, (2, 2),
                (panel.view.width - 3, panel.view.height - 3), (0, 255, 255), 5,
            )
            for order, flash in enumerate(flashes):
                px = panel.view.pixels(flash["xy"])
                cv2.circle(
                    panel.image, (int(round(px[0])), int(round(px[1]))), 30,
                    (0, 255, 255), 3, cv2.LINE_AA,
                )
                style.put_text(
                    panel.image, flash["text"], (12, 50 + 20 * order), (0, 255, 255), 0.58, 1
                )
        panel.draw_title(title)
        panel.draw_ego(frame.T_enu_lidar[:2, 3], yaw_of(frame.T_enu_lidar))

    def _render(self, index: int) -> np.ndarray:
        self._advance(index)
        frame = self.frames[index]
        ts = int(frame.timestamp_ns)
        canvas = style.new_canvas(WIDTH, HEIGHT)
        titles = {
            "left": f"left: true boxes -> MCTrack (run {self.gt_track_run})",
            "right": f"right: real detections -> MCTrack (run {self.track_run})",
        }
        for order, (side, _) in enumerate(self.runs):
            panel = make_ego_panel(self.PANEL_SIZE, frame)
            mi = MatchIndex(self.matches[side].get(ts))
            self._draw_side(panel, side, frame, mi, titles[side])
            x = 10 + order * 960
            canvas[50 : 50 + self.PANEL_SIZE, x : x + self.PANEL_SIZE] = panel.image
        legend = [
            ("thin", style.TRUE, "true box (GT)"),
            ("box", style.MATCHED, "matched track"),
            ("box", style.FALSE, "false-positive track"),
            ("box", style.MISSED, "missed GT (label on moving only)"),
            ("thin", style.IGNORED, "ignored by scorer (>50 m, 0 points, ignore class)"),
            ("line", style.track_colour(7), "trail colour = track id"),
            ("line", (0, 255, 255), "yellow flash = id switch"),
            (
                "text",
                style.TEXT,
                "labels: moving tracks, false positives, id switches; 'Truck? is Car' = false-positive Truck prediction on missed GT Car; match <= 2 m same class",
            ),
        ]
        sx, sy, sw, sh = self.STRIP
        style.draw_strip(canvas, sx, sy, sw, sh, legend, scale=0.50)
        self.put_header(
            canvas, index, "3_track", "left: true-box run | right: real-detection run",
        )
        return canvas


class PredictRenderer(BaseRenderer):
    name = "4_predict"
    PANEL_SIZE = 940
    STRIP = (8, 993, 1904, 82)

    def __init__(
        self,
        clip: ClipData,
        gt_track_run: str,
        gt_predict_run: str,
        track_run: str,
        predict_run: str,
    ):
        super().__init__(clip)
        self.gt_predict_run = gt_predict_run
        self.predict_run = predict_run
        left_track = upstream_track_run(clip, gt_predict_run, gt_track_run)
        right_track = upstream_track_run(clip, predict_run, track_run)
        self.left_track_run = left_track
        self.right_track_run = right_track
        self.sides = [("left", left_track, gt_predict_run), ("right", right_track, predict_run)]
        self.moving_ids = moving_track_ids(clip.frames, clip.dataset_name)
        self.series = forecast_key_series(clip)
        self.hyps = {}
        self.matches = {}
        self.forecasts = {}
        for side, track_name, predict_name in self.sides:
            hyps = load_hyps(run_path("track", track_name, clip, "tracks.parquet"), read_tracks, clip)
            self.hyps[side] = hyps
            self.matches[side] = match_by_timestamp(clip.frames, hyps)
            forecasts = [
                item
                for item in read_forecasts(run_path("predict", predict_name, clip, "forecasts.parquet"))
                if clip.spec["first_ns"] <= item.anchor_ns <= clip.spec["last_ns"]
            ]
            self.forecasts[side] = group_forecasts(forecasts)
            forecast_error_events(
                clip.frames, hyps, self.forecasts[side],
                self.moving_ids, self.series, self.emit(f"4_predict_{side}"),
            )

    def _draw_side(self, panel: TopDownPanel, side: str, frame, mi: MatchIndex, title: str) -> None:
        ts = int(frame.timestamp_ns)
        hyps = self.hyps[side].get(ts, [])
        draw_tracked_scene(panel, frame, hyps, mi, self.moving_ids)
        forecasts = self.forecasts[side]
        agents, assigned = forecast_scored_agents(
            frame, hyps, ts, forecasts, self.moving_ids
        )
        for gt_index, box in enumerate(agents):
            track_id = assigned.get(gt_index)
            modes = forecasts.get((ts, track_id)) if track_id is not None else None
            if not modes:
                panel.draw_marker(box.center_enu[:2], style.MISSED, "diamond", 8)
                continue
            anchor_xy = np.asarray(box.center_enu[:2], dtype=np.float64)
            draw_forecast_paths(panel, anchor_xy, modes)
            draw_future_path(panel, self.series, box.track_id, ts, anchor_xy)
        panel.draw_ego(frame.T_enu_lidar[:2, 3], yaw_of(frame.T_enu_lidar))
        panel.draw_title(title)

    def _render(self, index: int) -> np.ndarray:
        frame = self.frames[index]
        ts = int(frame.timestamp_ns)
        canvas = style.new_canvas(WIDTH, HEIGHT)
        titles = {
            "left": f"left: true tracks ({self.left_track_run}) -> DONUT ({self.gt_predict_run})",
            "right": f"right: full chain ({self.right_track_run}) -> DONUT ({self.predict_run})",
        }
        for order, (side, _, _) in enumerate(self.sides):
            panel = make_ego_panel(self.PANEL_SIZE, frame)
            mi = MatchIndex(self.matches[side].get(ts))
            self._draw_side(panel, side, frame, mi, titles[side])
            x = 10 + order * 960
            canvas[50 : 50 + self.PANEL_SIZE, x : x + self.PANEL_SIZE] = panel.image
        legend = [
            ("thin", style.TRUE, "true box (GT)"),
            ("box", style.MATCHED, "matched track"),
            ("box", style.FALSE, "false-positive track"),
            ("box", style.MISSED, "missed GT"),
            ("thin", style.IGNORED, "ignored by scorer"),
            ("line", style.FUTURE, "real future path (white, starts at agent, cut at 6 s; dot = 3 s)"),
            ("line", style.FORECAST, "forecast (green; all modes; opacity = probability; thick = most likely; dot = 3 s; cut at 6 s)"),
            ("dot", style.MISSED, "orange diamond = moving agent without a forecast"),
            ("text", style.TEXT, "moving agents only; labels: moving tracks, false positives"),
        ]
        sx, sy, sw, sh = self.STRIP
        style.draw_strip(canvas, sx, sy, sw, sh, legend, scale=0.50)
        self.put_header(
            canvas, index, "4_predict",
            "moving agents only | forecasts vs what really happened | 6 s horizon",
        )
        return canvas


class AllRenderer(BaseRenderer):
    name = "5_all"
    PANEL_SIZE = 900
    PANEL_XY = (1010, 52)
    CAMERA_RECT = (4, 52, 1000, 800)
    STRIP = (8, 1000, 1904, 76)

    def __init__(self, clip: ClipData, track_run: str, predict_run: str):
        super().__init__(clip)
        track_run = upstream_track_run(clip, predict_run, track_run)
        self.track_run = track_run
        self.predict_run = predict_run
        self.hyps = load_hyps(run_path("track", track_run, clip, "tracks.parquet"), read_tracks, clip)
        self.matches = match_by_timestamp(clip.frames, self.hyps)
        forecasts = [
            item
            for item in read_forecasts(run_path("predict", predict_run, clip, "forecasts.parquet"))
            if clip.spec["first_ns"] <= item.anchor_ns <= clip.spec["last_ns"]
        ]
        self.forecasts = group_forecasts(forecasts)
        self.moving_ids = moving_track_ids(clip.frames, clip.dataset_name)
        self.series = forecast_key_series(clip)
        emit = self.emit("5_all")
        sequence_events(clip.frames, self.matches, emit)
        switch_events(clip.frames, self.matches, emit)
        forecast_error_events(
            clip.frames, self.hyps, self.forecasts, self.moving_ids, self.series, emit
        )
        self.trail_history: dict = {}
        self.flashes: list[dict] = []
        self.switches_by_ts = self._collect_switches()
        self._advance_to = -1

    def _collect_switches(self) -> dict[int, list[dict]]:
        found: dict[int, list[dict]] = {}
        for frame in self.frames:
            ts = int(frame.timestamp_ns)
            match = self.matches.get(ts)
            if match is None or not match.switches:
                continue
            hyps = {getattr(h, "track_id", None): h for h in self.hyps.get(ts, [])}
            for gt_id, old_id, new_id in match.switches:
                hyp = hyps.get(new_id)
                if hyp is None:
                    continue
                found.setdefault(ts, []).append(
                    {
                        "text": f"ID SWITCH {old_id} -> {new_id} (gt {gt_id})",
                        "xy": np.asarray(hyp.center_enu[:2], dtype=np.float64),
                        "expire": ts + 0.7 * 1e9,
                    }
                )
        return found

    def _advance(self, index: int) -> None:
        while self._advance_to < index:
            self._advance_to += 1
            ts = int(self.timestamps[self._advance_to])
            for hyp in self.hyps.get(ts, []):
                track_id = getattr(hyp, "track_id", None)
                if track_id is None:
                    continue
                trail = self.trail_history.setdefault(track_id, [])
                trail.append(np.asarray(hyp.center_enu[:2], dtype=np.float64))
                if len(trail) > 10:
                    del trail[0]
            self.flashes = [flash for flash in self.flashes if flash["expire"] >= ts]
            self.flashes.extend(self.switches_by_ts.get(ts, []))

    def _draw_lidar(self, panel: TopDownPanel, frame) -> None:
        cloud = self.clip.dataset.load_lidar(frame)
        draw_lidar_points(
            panel, cloud[:, :3], frame.T_enu_lidar, 65.0, brightness=0.8
        )

    def _render(self, index: int) -> np.ndarray:
        self._advance(index)
        frame = self.frames[index]
        ts = int(frame.timestamp_ns)
        mi = MatchIndex(self.matches.get(ts))
        hyps = self.hyps.get(ts, [])
        canvas = style.new_canvas(WIDTH, HEIGHT)
        items = gt_camera_items(frame, mi, label_missed=True, moving_ids=self.moving_ids)
        items += hyp_camera_items(
            hyps, mi, lambda h: track_hyp_label(mi, h, self.moving_ids)
        )
        place_camera(canvas, self.clip, frame, items, rect=self.CAMERA_RECT)
        panel = make_ego_panel(self.PANEL_SIZE, frame)
        self._draw_lidar(panel, frame)
        live_ids = {getattr(hyp, "track_id", None) for hyp in hyps}
        for track_id in live_ids:
            trail = self.trail_history.get(track_id)
            if trail and len(trail) >= 2:
                panel.draw_polyline(
                    np.asarray(trail, dtype=np.float64), style.track_colour(track_id), 2, 0.8
                )
        draw_tracked_scene(panel, frame, hyps, mi, self.moving_ids)
        agents, assigned = forecast_scored_agents(
            frame, hyps, ts, self.forecasts, self.moving_ids
        )
        for gt_index, box in enumerate(agents):
            track_id = assigned.get(gt_index)
            modes = self.forecasts.get((ts, track_id)) if track_id is not None else None
            if not modes:
                panel.draw_marker(box.center_enu[:2], style.MISSED, "diamond", 7)
                continue
            anchor_xy = np.asarray(box.center_enu[:2], dtype=np.float64)
            draw_forecast_paths(panel, anchor_xy, modes)
            draw_future_path(panel, self.series, box.track_id, ts, anchor_xy)
        if self.flashes:
            cv2.rectangle(
                panel.image, (2, 2),
                (panel.view.width - 3, panel.view.height - 3), (0, 255, 255), 4,
            )
            for order, flash in enumerate(self.flashes):
                px = panel.view.pixels(flash["xy"])
                cv2.circle(
                    panel.image, (int(round(px[0])), int(round(px[1]))), 26,
                    (0, 255, 255), 3, cv2.LINE_AA,
                )
                style.put_text(
                    panel.image, flash["text"], (10, 46 + 18 * order), (0, 255, 255), 0.5, 1
                )
        panel.draw_ego(frame.T_enu_lidar[:2, 3], yaw_of(frame.T_enu_lidar))
        panel.draw_title("top-down: lidar + tracks + forecasts")
        px, py = self.PANEL_XY
        canvas[py : py + self.PANEL_SIZE, px : px + self.PANEL_SIZE] = panel.image
        legend = [
            ("thin", style.TRUE, "true box (GT)"),
            ("box", style.MATCHED, "matched track"),
            ("box", style.FALSE, "false-positive track"),
            ("box", style.MISSED, "missed GT"),
            ("thin", style.IGNORED, "ignored by scorer (>50 m, 0 points, ignore class)"),
            ("dot", style.LIDAR_ICON, "lidar point (points coloured by height; grey icon)"),
            ("line", style.track_colour(7), "trail colour = track id"),
            ("line", style.FUTURE, "real future path (white, from agent, cut 6 s; dot = 3 s)"),
            ("line", style.FORECAST, "forecast (green; opacity = probability; thick = most likely; dot = 3 s; cut 6 s)"),
            ("dot", style.MISSED, "orange diamond = moving agent without a forecast"),
            ("line", (150, 150, 150), "range rings every 10 m; bold ring = 50 m"),
            ("text", style.TEXT, "labels: moving tracks, false positives, id switches; 'Truck? is Car' = false-positive Truck prediction on missed GT Car"),
        ]
        sx, sy, sw, sh = self.STRIP
        style.draw_strip(canvas, sx, sy, sw, sh, legend, scale=0.52)
        self.put_header(
            canvas, index, "5_all", "left: front camera | right: lidar + tracks + forecasts",
        )
        return canvas


# ------------------------------------------------------------------------ CLI


def video_runs(video: str, clip: ClipData, args) -> list[tuple[str, str]]:
    """Runs whose outputs a video displays, in the order the renderer reads them."""
    if video == "1_poses":
        return []
    if video == "2_detect":
        return [("detect", args.detect_run)]
    if video == "3_track":
        return [("track", args.gt_track_run), ("track", args.track_run)]
    if video == "4_predict":
        return [
            ("track", upstream_track_run(clip, args.gt_predict_run, args.gt_track_run)),
            ("predict", args.gt_predict_run),
            ("track", upstream_track_run(clip, args.predict_run, args.track_run)),
            ("predict", args.predict_run),
        ]
    return [
        ("track", upstream_track_run(clip, args.predict_run, args.track_run)),
        ("predict", args.predict_run),
    ]


def video_stamps(clip: ClipData, runs: list[tuple[str, str]]) -> dict[str, dict]:
    """meta.json finished stamps of the runs a video depends on."""
    stamps: dict[str, dict] = {}
    for stage, run in runs:
        meta_path = RUNS / stage / run / clip.dataset_name / clip.drive_id / "meta.json"
        finished = None
        if meta_path.is_file():
            meta = yaml.safe_load(meta_path.read_text()) or {}
            finished = meta.get("finished")
        stamps[f"{stage}/{run}"] = {"finished": finished}
    return stamps


def build_renderer(video: str, clip: ClipData, args) -> BaseRenderer:
    if video == "1_poses":
        return PosesRenderer(clip)
    if video == "2_detect":
        return DetectRenderer(clip, args.detect_run)
    if video == "3_track":
        return TrackRenderer(clip, args.gt_track_run, args.track_run)
    if video == "4_predict":
        return PredictRenderer(
            clip, args.gt_track_run, args.gt_predict_run, args.track_run, args.predict_run
        )
    if video == "5_all":
        return AllRenderer(clip, args.track_run, args.predict_run)
    raise ValueError(video)


EVENT_VIDEOS = {
    "1_poses": [],
    "2_detect": ["2_detect"],
    "3_track": ["3_track_left", "3_track_right"],
    "4_predict": ["4_predict_left", "4_predict_right"],
    "5_all": ["5_all"],
}


def write_events(path: Path, events: list[dict], labels: list[str]) -> None:
    existing: list[dict] = []
    if path.is_file():
        with open(path, newline="") as handle:
            existing = list(csv.DictReader(handle))
    fields = ["time_s", "video", "kind", "track_id", "gt_id", "cls", "text"]
    rows = [
        {field: str(row.get(field, "")) for field in fields}
        for row in existing
        if row.get("video") not in labels
    ]
    rows += [row for row in events if row["video"] in labels]
    rows.sort(key=lambda row: (float(row["time_s"]), row["video"], row["kind"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", required=True, help="clip name from configs/viz/clips.yaml")
    parser.add_argument("--video", required=True, choices=(*VIDEOS, "all"))
    parser.add_argument("--stills", type=int, default=0, help="write N PNG stills per video")
    parser.add_argument("--force", action="store_true", help="re-render finished videos")
    parser.add_argument("--detect-run", default="clip_l_yfwd")
    parser.add_argument("--track-run", default="clip_run3")
    parser.add_argument("--gt-track-run", default="clip_run1")
    parser.add_argument("--predict-run", default="clip_run4")
    parser.add_argument("--gt-predict-run", default="clip_run2")
    args = parser.parse_args()

    clip = load_clip(args.clip)
    out_dir = VIZ_OUT / args.clip
    stills_dir = out_dir / "stills"
    selected = list(VIDEOS) if args.video == "all" else [args.video]
    all_events: list[dict] = []
    replaced_labels: list[str] = []

    for video in selected:
        out_path = out_dir / f"{video}.mp4"
        stamps_path = out_dir / f"{video}.stamps.json"
        current_stamps = video_stamps(clip, video_runs(video, clip, args))
        if args.stills <= 0 and out_path.is_file() and not args.force:
            stored = None
            if stamps_path.is_file():
                stored = json.loads(stamps_path.read_text()).get("runs")
            if stored == current_stamps:
                print(f"skip finished {out_path}")
                continue
            print(f"stale runs for {out_path}; re-rendering")
        renderer = build_renderer(video, clip, args)
        all_events.extend(renderer.events)
        replaced_labels.extend(EVENT_VIDEOS[video])
        if args.stills > 0:
            picks = still_indices(len(renderer.frames), args.stills)
            for order, index in enumerate(picks, start=1):
                canvas = renderer.render(index)
                still_path = stills_dir / f"{video}_{order:02d}.png"
                write_png(still_path, canvas)
                print(still_path)
            continue
        schedule = frame_schedule(renderer.timestamps, renderer.first_ns, renderer.last_ns, FPS)
        with VideoWriter(out_path, WIDTH, HEIGHT, FPS) as writer:
            for index in schedule:
                writer.write(renderer.render(int(index)))
        stamps_path.write_text(
            json.dumps(
                {"clip": args.clip, "video": video, "runs": current_stamps},
                indent=2, sort_keys=True,
            ) + "\n"
        )
        print(f"{out_path} ({len(schedule)} frames, {len(schedule) / FPS:.2f} s)")

    write_events(out_dir / "events.csv", all_events, replaced_labels)


if __name__ == "__main__":
    main()
