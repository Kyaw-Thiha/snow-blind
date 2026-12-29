"""Render half-speed videos of the worst snow segments (missed agents and bad forecasts)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "viz"), str(REPO / "scripts" / "eval" / "forecast")]

import render_clip as rc  # noqa: E402
from worst_segments import limit_m  # noqa: E402
from snowblind.data.classes import IGNORE  # noqa: E402
from snowblind.data.dataset import SnowblindDataset, select_processed_frames  # noqa: E402
from snowblind.data.geometry import yaw_of  # noqa: E402
from snowblind.predict.base import read_forecasts  # noqa: E402
from snowblind.track.base import read_tracks  # noqa: E402
from snowblind.viz import style  # noqa: E402
from snowblind.viz.camera import CameraBox  # noqa: E402
from snowblind.viz.topdown import draw_lidar_points  # noqa: E402
from snowblind.viz.video import VideoWriter, frame_schedule, still_indices, write_png  # noqa: E402

ROOT = Path("/home/kevin/data/snowblind")
RUNS = REPO / "runs"
ARM = "filter_on"
SEG_DIR = RUNS / "eval" / "worst_segments"
OUT_DIR = RUNS / "viz" / "worst_segments"
WIDTH, HEIGHT = 1920, 1080
FPS = 30
PANEL_SIZE = 900
PANEL_XY = (1010, 52)
CAMERA_RECT = (4, 52, 1000, 800)
STRIP = (8, 1000, 1904, 76)
INFO_RECT = (4, 856, 1000, 140)
BAD = (0, 0, 255)
SEGMENT = (0, 255, 255)
CUTOFF_NS = 1_000_000_000


class SegmentRenderer:
    """Draws one window of a drive around one segment, at half speed when written."""

    def __init__(self, row: dict, kind: str, drive_data: dict, agents: pd.DataFrame, limit: float):
        self.row = row
        self.kind = kind
        self.limit = limit
        self.segment_id = str(row["segment_id"])
        self.start_ns = int(row["start_ns"])
        self.end_ns = int(row["end_ns"])
        self.drive_data = drive_data
        self.clip: rc.ClipData = drive_data["clip"]
        processed = self.clip.frames
        drive_start, drive_end = processed[0].timestamp_ns, processed[-1].timestamp_ns
        window_start = max(self.start_ns - CUTOFF_NS, drive_start)
        window_end = min(self.end_ns + CUTOFF_NS, drive_end)
        self.frames = [f for f in processed if window_start <= f.timestamp_ns <= window_end]
        if not self.frames:
            raise ValueError(f"{self.segment_id}: no processed frames in the video window")
        self.timestamps = np.asarray([int(f.timestamp_ns) for f in self.frames], dtype=np.int64)
        self.first_ns, self.last_ns = int(self.timestamps[0]), int(self.timestamps[-1])
        self.tracks = drive_data["tracks"]
        self.forecasts = drive_data["forecasts"]
        self.series = drive_data["series"]

        subset = agents[(agents.dataset == row["dataset"]) & (agents.drive == row["drive"])]
        self.agents_by_ts: dict[int, list[dict]] = {}
        for ts, group in subset.groupby("timestamp_ns"):
            self.agents_by_ts[int(ts)] = group.to_dict("records")

        if kind == "miss":
            missed = int(row.get("missed", 0))
            total = int(row.get("agents", 0))
            self.header_right = (
                f"share missed {missed}/{total} = {float(row.get('missed_share', missed / max(1, total))):.1%}"
            )
            self.title = "top-down: lidar + filter_on tracks"
        else:
            judged = int(row.get("judged", 0))
            bad = int(row.get("bad", 0))
            share = float(row.get("bad_share", bad / max(1, judged)))
            self.header_right = f"share bad {bad}/{judged} = {share:.1%}"
            self.title = "top-down: lidar + filter_on tracks + DONUT forecasts"
        self.legend = (
            [
                ("box", style.MISSED, "missed strict moving agent (orange; text: id class range lidar points)"),
                ("thin", style.TRUE, "detected strict moving agent (quiet)"),
                ("thin", style.MATCHED, "filter_on track"),
                ("thin", style.IGNORED, "other GT box"),
            ]
            if kind == "miss"
            else [
                ("line", style.FORECAST, "DONUT forecast, 6 modes (opacity = prob; thick = most likely; dot = 3 s)"),
                ("line", style.FUTURE, "real future path (white; dot = 3 s)"),
                ("box", BAD, "bad forecast (ADE > limit; red box + ADE text)"),
                ("thin", style.TRUE, "good forecast (quiet grey box + ADE)"),
                ("thin", style.MATCHED, "filter_on track"),
                ("thin", style.IGNORED, "other GT box"),
            ]
        ) + [
            ("dot", style.LIDAR_ICON, "lidar points (colour by height)"),
            ("line", (150, 150, 150), "rings every 10 m; bold ring = 50 m"),
            ("text", SEGMENT, "yellow border + badge = 3 s segment running; bottom bar = clip window"),
        ]
        self._cached_index = -1
        self._cached: np.ndarray | None = None

    def render(self, index: int) -> np.ndarray:
        if index == self._cached_index and self._cached is not None:
            return self._cached
        self._cached = self._render(index)
        self._cached_index = index
        return self._cached

    def _render(self, index: int) -> np.ndarray:
        frame = self.frames[index]
        ts = int(frame.timestamp_ns)
        ego = frame.T_enu_lidar[:2, 3]
        canvas = style.new_canvas(WIDTH, HEIGHT)
        panel = rc.make_ego_panel(PANEL_SIZE, frame)
        cloud = self.clip.dataset.load_lidar(frame)
        draw_lidar_points(panel, cloud[:, :3], frame.T_enu_lidar, 65.0, brightness=0.8)

        agent_rows = self.agents_by_ts.get(ts, [])
        agents_by_track = {str(item["track_id"]): item for item in agent_rows}
        box_by_track = {box.track_id: box for box in frame.boxes}
        camera_items: list[CameraBox] = []

        # Filter-on tracks are quiet context; camera and top-down share the same boxes.
        for hyp in self.tracks.get(ts, []):
            if float(np.linalg.norm(hyp.center_enu[:2] - ego)) > 55.0:
                continue
            panel.draw_box(hyp.center_enu, hyp.size_lwh, hyp.yaw_enu, style.MATCHED, 1)
            camera_items.append(
                CameraBox(hyp.center_enu, hyp.size_lwh, hyp.yaw_enu, style.MATCHED, "", 1)
            )

        for box in frame.boxes:
            if box.cls == IGNORE or box.track_id in agents_by_track:
                continue
            if float(np.linalg.norm(box.center_enu[:2] - ego)) <= 60.0:
                panel.draw_box(box.center_enu, box.size, box.yaw_enu, style.IGNORED, 1)
                camera_items.append(
                    CameraBox(box.center_enu, box.size, box.yaw_enu, style.IGNORED, "", 1)
                )

        high_items: list[tuple[object, tuple[int, int, int], int, str]] = []
        if self.kind == "forecast":
            # Paths go under the boxes so the agent boxes stay readable.
            for track_id, item in agents_by_track.items():
                ade = item.get("ade")
                if not bool(item.get("judged")) or pd.isna(ade):
                    continue
                box = box_by_track.get(track_id)
                pred_id = item.get("pred_track_id")
                if box is None or pd.isna(pred_id):
                    continue
                modes = self.forecasts.get((ts, int(pred_id)))
                anchor_xy = np.asarray(box.center_enu[:2], dtype=np.float64)
                if modes:
                    rc.draw_forecast_paths(panel, anchor_xy, modes)
                rc.draw_future_path(panel, self.series, track_id, ts, anchor_xy)

        for track_id, item in agents_by_track.items():
            box = box_by_track.get(track_id)
            if box is None:
                continue
            cls = item.get("cls", box.cls)
            if self.kind == "miss":
                if not bool(item.get("detected")):
                    label = (
                        f"#{track_id[:6]} {cls} {float(item['range_m']):.0f}m "
                        f"{int(item['points'])}pts"
                    )
                    high_items.append((box, style.MISSED, 3, label))
                else:
                    high_items.append((box, style.TRUE, 1, ""))
            else:
                ade = item.get("ade")
                if bool(item.get("judged")) and not pd.isna(ade):
                    bad = float(ade) > self.limit
                    label = (
                        f"BAD #{track_id[:6]} {cls} ADE {float(ade):.2f}m"
                        if bad
                        else f"{cls} {float(ade):.2f}m"
                    )
                    high_items.append((box, BAD if bad else style.TRUE, 3 if bad else 1, label))
                else:
                    high_items.append((box, style.TRUE, 1, ""))
        for box, colour, thickness, label in high_items:
            panel.draw_box(box.center_enu, box.size, box.yaw_enu, colour, thickness, label)
            camera_items.append(
                CameraBox(box.center_enu, box.size, box.yaw_enu, colour, label, thickness,
                          priority=2 if label else 1)
            )

        panel.draw_ego(ego, yaw_of(frame.T_enu_lidar))
        panel.draw_title(self.title)
        px, py = PANEL_XY
        canvas[py : py + PANEL_SIZE, px : px + PANEL_SIZE] = panel.image
        rc.place_camera(canvas, self.clip, frame, camera_items, rect=CAMERA_RECT)

        self._draw_info(canvas, ts, agent_rows)
        sx, sy, sw, sh = STRIP
        style.draw_strip(canvas, sx, sy, sw, sh, self.legend, scale=0.48)

        in_segment = self.start_ns <= ts <= self.end_ns
        left = f"{self.segment_id} | {self.row['drive']} | {self.row['start_utc']} UTC"
        elapsed = (ts - self.start_ns) / 1e9
        right = f"{self.header_right} | t {elapsed:+.2f} s"
        style.draw_header(canvas, left, right)
        if in_segment:
            # A thick yellow frame plus a badge marks the 3 s segment itself.
            cv2.rectangle(canvas, (3, 3), (WIDTH - 4, HEIGHT - 4), SEGMENT, 6)
            bx = WIDTH // 2 - 130
            cv2.rectangle(canvas, (bx, 8), (bx + 260, 40), SEGMENT, -1)
            cv2.putText(
                canvas, "3 s SEGMENT RUNNING", (bx + 13, 31), cv2.FONT_HERSHEY_SIMPLEX,
                0.68, (0, 0, 0), 2, cv2.LINE_AA,
            )
        return canvas

    def _draw_info(self, canvas: np.ndarray, ts: int, agent_rows: list[dict]) -> None:
        x, y, w, h = INFO_RECT
        cv2.rectangle(canvas, (x, y), (x + w, y + h), style.PANEL, -1)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (70, 70, 70), 1)
        text_x = x + 10
        if self.kind == "miss":
            missed = [item for item in agent_rows if not bool(item.get("detected"))]
            missed.sort(key=lambda item: float(item["range_m"]))
            line = (
                f"strict moving agents this frame: {len(agent_rows)}   missed: {len(missed)}   "
                f"(segment: {self.header_right})"
            )
            style.put_text(canvas, line, (text_x, y + 22), style.TEXT, 0.58, 1)
            for order, item in enumerate(missed[:4]):
                text = (
                    f"MISSED #{str(item['track_id'])[:6]} {item.get('cls', '')} "
                    f"{float(item['range_m']):.0f} m  {int(item['points'])} lidar pts"
                )
                style.put_text(canvas, text, (text_x, y + 46 + 20 * order), style.MISSED, 0.55, 1)
            if len(missed) > 4:
                style.put_text(
                    canvas, f"... +{len(missed) - 4} more", (text_x, y + 46 + 80),
                    style.MISSED, 0.55, 1,
                )
        else:
            judged = [
                item for item in agent_rows
                if bool(item.get("judged")) and not pd.isna(item.get("ade"))
            ]
            bad = sorted(
                (item for item in judged if float(item["ade"]) > self.limit),
                key=lambda item: -float(item["ade"]),
            )
            line = (
                f"judged forecasts this frame: {len(judged)}   bad (ADE > {self.limit:.3f} m): "
                f"{len(bad)}   (segment: {self.header_right})"
            )
            style.put_text(canvas, line, (text_x, y + 22), style.TEXT, 0.58, 1)
            for order, item in enumerate(bad[:4]):
                text = (
                    f"BAD #{str(item['track_id'])[:6]} {item.get('cls', '')} "
                    f"ADE {float(item['ade']):.2f} m  {float(item['range_m']):.0f} m"
                )
                style.put_text(canvas, text, (text_x, y + 46 + 20 * order), BAD, 0.55, 1)
            if len(bad) > 4:
                style.put_text(
                    canvas, f"... +{len(bad) - 4} more bad", (text_x, y + 46 + 80),
                    BAD, 0.55, 1,
                )

        # Clip timeline: the yellow block is the segment, the white tick the current frame.
        bar_x0, bar_x1 = x + 10, x + w - 10
        bar_y0, bar_y1 = y + h - 22, y + h - 10
        cv2.rectangle(canvas, (bar_x0, bar_y0), (bar_x1, bar_y1), (48, 48, 48), -1)
        span = max(1.0, float(self.last_ns - self.first_ns))

        def bar_x(time_ns: int) -> int:
            return bar_x0 + int(round((time_ns - self.first_ns) / span * (bar_x1 - bar_x0)))

        cv2.rectangle(
            canvas,
            (bar_x(max(self.start_ns, self.first_ns)), bar_y0),
            (bar_x(min(self.end_ns, self.last_ns)), bar_y1),
            SEGMENT,
            -1,
        )
        now_x = bar_x(ts)
        cv2.line(canvas, (now_x, bar_y0 - 3), (now_x, bar_y1 + 3), style.TEXT, 2, cv2.LINE_AA)


def load_drive_data(root: Path, dataset_name: str, drive_id: str, cache: dict) -> dict:
    key = (dataset_name, drive_id)
    if key in cache:
        return cache[key]
    dataset = SnowblindDataset(root, dataset_name, None)
    info = dataset.drive_info(drive_id)
    processed = select_processed_frames(dataset.frames(drive_id), dataset_name)
    spec = {
        "name": drive_id,
        "first_ns": int(processed[0].timestamp_ns),
        "last_ns": int(processed[-1].timestamp_ns),
    }
    clip = rc.ClipData(spec, dataset_name, drive_id, dataset, info, processed, [])
    tracks = rc.load_hyps(
        rc.run_path("track", ARM, clip, "tracks.parquet"), read_tracks, clip
    )
    forecasts = rc.group_forecasts(
        [
            item
            for item in read_forecasts(rc.run_path("predict", ARM, clip, "forecasts.parquet"))
            if clip.spec["first_ns"] <= item.anchor_ns <= clip.spec["last_ns"]
        ]
    )
    data = {
        "clip": clip,
        "tracks": tracks,
        "forecasts": forecasts,
        "series": rc.forecast_key_series(clip),
    }
    cache[key] = data
    return data


def select_segments(inputs: Path, wanted: list[str] | None) -> tuple[list[tuple[dict, str]], list[tuple[str, str]]]:
    """Rows to render, plus (segment_id, reason) for requested ids that are not in the CSVs."""
    frames = []
    for kind, name in (("miss", "missed_segments.csv"), ("forecast", "forecast_segments.csv")):
        path = inputs / name
        if not path.is_file():
            raise SystemExit(f"missing segment list: {path}")
        table = pd.read_csv(path)
        for row in table.to_dict("records"):
            frames.append((row, kind))
    if wanted:
        found, skipped = [], []
        by_id = {str(row["segment_id"]): (row, kind) for row, kind in frames}
        for segment_id in wanted:
            if segment_id in by_id:
                found.append(by_id[segment_id])
            else:
                skipped.append((segment_id, "segment_id not found in either segment CSV"))
        return found, skipped
    chosen = []
    for row, kind in frames:
        if str(row.get("weather")) == "snow" and int(row.get("rank", 999)) <= 5:
            chosen.append((row, kind))
    chosen.sort(key=lambda item: (item[1], int(item[0].get("rank", 999))))
    return chosen, []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments", nargs="+", default=None,
                        help="segment_ids to render (default: snow ranks 1-5 of both lists)")
    parser.add_argument("--stills", type=int, default=0, help="write N PNG stills per segment")
    parser.add_argument("--stills-dir", default=None, help="folder for stills")
    parser.add_argument("--root", default=str(ROOT), help="dataset root with raw drives")
    parser.add_argument("--inputs", default=str(SEG_DIR), help="folder with the CSVs and agents.parquet")
    parser.add_argument("--out", default=str(OUT_DIR), help="output folder for mp4 files")
    args = parser.parse_args()
    root = Path(args.root)

    limit = limit_m()
    print(f"[limit] LIMIT = 90th percentile best-of-six 3 s ADE, detected cadc_clear filter_off agents = {limit:.3f} m")
    inputs = Path(args.inputs)
    agents_path = inputs / "agents.parquet"
    if not agents_path.is_file():
        raise SystemExit(f"missing agents table: {agents_path}")
    agents = pd.read_parquet(agents_path)
    selected, skipped = select_segments(inputs, args.segments)
    for segment_id, reason in skipped:
        print(f"skip {segment_id}: {reason}")
    skipped_count = len(skipped)

    out_dir = Path(args.out)
    stills_dir = Path(args.stills_dir) if args.stills_dir else out_dir / "stills"
    drive_cache: dict = {}
    rendered = 0
    for row, kind in selected:
        segment_id = str(row["segment_id"])
        dataset_name, drive_id = str(row["dataset"]), str(row["drive"])
        labeled = root / dataset_name / drive_id / "labeled"
        lidar, camera = labeled / "lidar_points" / "data", labeled / "image_00" / "data"
        # Raw lidar and camera frames must be on disk to render this drive.
        if not (lidar.is_dir() and any(lidar.iterdir()) and camera.is_dir() and any(camera.iterdir())):
            print(f"skip {segment_id}: raw camera + lidar not on disk for {dataset_name} {drive_id}")
            skipped_count += 1
            continue
        track_file = RUNS / "track" / ARM / dataset_name / drive_id / "tracks.parquet"
        predict_file = RUNS / "predict" / ARM / dataset_name / drive_id / "forecasts.parquet"
        if not track_file.is_file() or not predict_file.is_file():
            missing = track_file if not track_file.is_file() else predict_file
            print(f"skip {segment_id}: missing filter_on run file {missing}")
            skipped_count += 1
            continue
        drive_data = load_drive_data(root, dataset_name, drive_id, drive_cache)
        renderer = SegmentRenderer(row, kind, drive_data, agents, limit)
        covered = (renderer.last_ns - renderer.first_ns) / 1e9
        if args.stills > 0:
            picks = still_indices(len(renderer.frames), args.stills)
            for order, index in enumerate(picks, start=1):
                still_path = stills_dir / f"{segment_id}_{order:02d}.png"
                write_png(still_path, renderer.render(index))
                print(f"still {still_path}")
            rendered += 1
            continue
        out_path = out_dir / f"{segment_id}.mp4"
        # Sampling at 2 * FPS while writing at FPS halves playback speed.
        schedule = frame_schedule(renderer.timestamps, renderer.first_ns, renderer.last_ns, 2 * FPS)
        with VideoWriter(out_path, WIDTH, HEIGHT, FPS) as writer:
            for index in schedule:
                writer.write(renderer.render(int(index)))
        print(
            f"{out_path} ({len(schedule)} frames, {len(schedule) / FPS:.2f} s = 2 x {covered:.2f} s covered)"
        )
        rendered += 1
    print(f"rendered {rendered} segment(s), skipped {skipped_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
