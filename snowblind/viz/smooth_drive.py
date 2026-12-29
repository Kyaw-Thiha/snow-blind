"""Continuous-time drive state: poses, lidar, boxes, forecasts and pair timing."""

from __future__ import annotations

import math
import sys
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.viz.render_pair import load_pair  # noqa: E402
from snowblind.data.classes import IGNORE  # noqa: E402
from snowblind.data.dataset import SnowblindDataset, select_processed_frames  # noqa: E402
from snowblind.eval.tracking import match_sequence  # noqa: E402
from snowblind.predict.base import read_forecasts  # noqa: E402
from snowblind.track.base import read_tracks  # noqa: E402
from snowblind.viz.smooth_camera import SmoothCamera  # noqa: E402

ROOT = Path("/home/kevin/data/snowblind")
RUNS = REPO / "runs"
CLIPS = REPO / "configs" / "viz" / "clips.yaml"

FADE_NS = 250_000_000
TRAIL_NS = 2_000_000_000
TRAIL_STEP_NS = 100_000_000
HORIZON_NS = 3_000_000_000
PATH_STEP_NS = 100_000_000
MIN_PATH_SPEED = 1.0
MAX_BRIDGE_FRAMES = 2


@dataclass
class SmoothTrack:
    track_id: int
    cls: str
    center_enu: np.ndarray
    size_lwh: np.ndarray
    yaw_enu: float
    speed_mps: float
    alpha: float
    trail: np.ndarray
    path: np.ndarray | None


@dataclass
class MissedBox:
    center_enu: np.ndarray
    size_lwh: np.ndarray
    yaw_enu: float
    cls: str
    alpha: float


def _missed_box(box, alpha: float = 1.0) -> MissedBox:
    return MissedBox(
        np.asarray(box.center_enu, dtype=np.float64),
        np.asarray(box.size, dtype=np.float64),
        float(box.yaw_enu), str(box.cls), alpha,
    )


@dataclass
class _Life:
    track_id: int
    cls: str
    times: np.ndarray
    centers: np.ndarray
    sizes: np.ndarray
    yaws: np.ndarray
    speeds: np.ndarray
    vels: np.ndarray
    coeffs: np.ndarray
    fade_in_ns: int
    fade_out_ns: int
    t_start: int
    t_last: int
    t_end: int


@dataclass
class _MissedSegment:
    cls: str
    coeffs: np.ndarray
    size0: np.ndarray
    size1: np.ndarray
    yaw0: float
    yaw1: float


@dataclass
class _ForecastAnchor:
    time_ns: int
    offsets_s: np.ndarray
    xy: np.ndarray
    center: np.ndarray
    vel: np.ndarray
    path_xy: np.ndarray


def _yaw_delta(delta: float) -> float:
    """Box heading is symmetric under a 180 degree turn; fold deltas modulo pi."""
    return (delta + math.pi / 2.0) % math.pi - math.pi / 2.0


def _unwrap_yaws(yaws: np.ndarray) -> np.ndarray:
    out = np.empty(len(yaws), dtype=np.float64)
    out[0] = yaws[0]
    for i in range(1, len(yaws)):
        out[i] = out[i - 1] + _yaw_delta(float(yaws[i]) - out[i - 1])
    return out


def _fit_center(times: np.ndarray, centers: np.ndarray, vels: np.ndarray) -> np.ndarray:
    """Per-segment cubic Hermite coefficients, falling back to linear on overshoot."""
    segs = max(0, len(times) - 1)
    coeffs = np.empty((segs, 3, 4), dtype=np.float64)
    for k in range(segs):
        dt = (float(times[k + 1]) - float(times[k])) * 1e-9
        p0 = centers[k]
        p1 = centers[k + 1]
        v0 = vels[k]
        v1 = vels[k + 1]
        a = 2.0 * (p0 - p1) + dt * (v0 + v1)
        b = 3.0 * (p1 - p0) - dt * (2.0 * v0 + v1)
        c = dt * v0
        d = p0
        lo = np.minimum(p0, p1) - 1e-6
        hi = np.maximum(p0, p1) + 1e-6
        # Check the cubic's interior extrema against the endpoint range.
        ok = True
        for axis in range(3):
            aa, bb, cc = a[axis], b[axis], c[axis]
            roots = []
            if abs(aa) > 1e-12:
                disc = bb * bb - 4.0 * aa * cc
                if disc >= 0.0:
                    root = math.sqrt(disc)
                    roots = [(-bb - root) / (2.0 * aa), (-bb + root) / (2.0 * aa)]
            elif abs(bb) > 1e-12:
                roots = [-cc / (2.0 * bb)]
            for s in roots:
                if 0.0 < s < 1.0:
                    val = ((aa * s + bb) * s + cc) * s + d[axis]
                    if val < lo[axis] or val > hi[axis]:
                        ok = False
                        break
            if not ok:
                break
        if ok:
            coeffs[k, :, 0] = a
            coeffs[k, :, 1] = b
            coeffs[k, :, 2] = c
            coeffs[k, :, 3] = d
        else:
            coeffs[k, :, 0] = 0.0
            coeffs[k, :, 1] = 0.0
            coeffs[k, :, 2] = p1 - p0
            coeffs[k, :, 3] = p0
    return coeffs


def _anchor_xy(anchor: _ForecastAnchor, tau_s: np.ndarray) -> np.ndarray:
    """Extrapolate behind the anchor, bridge to its first point, then interpolate."""
    offsets = anchor.offsets_s
    xy = anchor.xy
    out = np.empty((len(tau_s), 2), dtype=np.float64)
    neg = tau_s < 0.0
    if neg.any():
        out[neg] = anchor.center + tau_s[neg, None] * anchor.vel
    first = float(offsets[0]) if len(offsets) else 0.1
    lead = (tau_s >= 0.0) & (tau_s < first)
    if lead.any():
        w = (tau_s[lead] / first)[:, None]
        out[lead] = anchor.center * (1.0 - w) + xy[0] * w
    rest = tau_s >= first
    if rest.any():
        tau = np.minimum(tau_s[rest], offsets[-1])
        out[rest, 0] = np.interp(tau, offsets, xy[:, 0])
        out[rest, 1] = np.interp(tau, offsets, xy[:, 1])
    return out


class SmoothDrive:
    """Time-continuous view of one clip's ego motion, lidar, boxes and forecasts."""

    def __init__(self, clip_name: str, track_run: str = "clip_run3",
                 predict_run: str = "clip_run4"):
        config = yaml.safe_load(CLIPS.read_text())["clips"]
        spec = next((item for item in config if item.get("name") == clip_name), None)
        if spec is None:
            raise SystemExit(f"clip {clip_name!r} not found in {CLIPS}")
        self.clip = spec
        dataset_name = spec["dataset"]
        drive_id = spec["drive"]

        dataset = SnowblindDataset(ROOT, dataset_name, None)
        self.drive = dataset.drive_info(drive_id)
        proc_all = select_processed_frames(dataset.frames(drive_id), dataset_name)
        self.first_ns = int(spec["first_ns"])
        self.last_ns = int(spec["last_ns"])
        frames = [
            frame for frame in proc_all
            if spec["first_ns"] <= frame.timestamp_ns <= spec["last_ns"]
            and spec["first_frame"] <= frame.frame_idx <= spec["last_frame"]
        ]
        if not frames:
            raise SystemExit(f"clip {clip_name!r}: no processed frames in range")
        self._times = np.asarray([int(f.timestamp_ns) for f in frames], dtype=np.int64)
        proc_times_all = np.asarray([int(f.timestamp_ns) for f in proc_all], dtype=np.int64)

        self.camera = SmoothCamera(dataset_name, drive_id, self.drive.calib.cameras[0])

        # Raw 10 Hz poses: monotone cubic position and slerp heading.
        raw_dataset = SnowblindDataset(ROOT, dataset_name, None, part="raw")
        self._raw_frames = raw_dataset.frames(drive_id)
        self._raw_dataset = raw_dataset
        raw_times = np.asarray([int(f.timestamp_ns) for f in self._raw_frames], dtype=np.int64)
        self._raw_times = raw_times
        self._raw_t0 = int(raw_times[0])
        self._raw_t_end = (int(raw_times[-1]) - self._raw_t0) * 1e-9
        t_rel = (raw_times - self._raw_t0) * 1e-9
        transforms = np.asarray([f.T_enu_lidar for f in self._raw_frames], dtype=np.float64)
        self._pos_seq = PchipInterpolator(t_rel, transforms[:, :3, 3], axis=0)
        self._vel_seq = self._pos_seq.derivative()
        rotations = Rotation.from_matrix(transforms[:, :3, :3])
        self._rot_seq = Slerp(t_rel, rotations)
        self._lidar_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        # Tracks, grouped by frame and then by track id into continuous lives.
        tracks_path = RUNS / "track" / track_run / dataset_name / drive_id / "tracks.parquet"
        forecasts_path = RUNS / "predict" / predict_run / dataset_name / drive_id / "forecasts.parquet"
        if not tracks_path.is_file() or not forecasts_path.is_file():
            raise SystemExit(f"missing run files under {tracks_path.parent} / {forecasts_path.parent}")
        tracks = read_tracks(tracks_path)
        tracks_by_ts: dict[int, dict[int, object]] = {}
        for track in tracks:
            tracks_by_ts.setdefault(int(track.timestamp_ns), {})[int(track.track_id)] = track

        obs: dict[int, list[tuple[int, object]]] = {}
        for position, frame in enumerate(proc_all):
            for track in tracks_by_ts.get(int(frame.timestamp_ns), {}).values():
                obs.setdefault(int(track.track_id), []).append((position, track))
        self._lives: list[_Life] = []
        for track_id, items in sorted(obs.items()):
            items.sort(key=lambda item: item[0])
            start = 0
            for i in range(1, len(items) + 1):
                split = i == len(items) or items[i][0] - items[i - 1][0] > MAX_BRIDGE_FRAMES + 1
                if not split:
                    continue
                group = items[start:i]
                start = i
                times = np.asarray([int(t.timestamp_ns) for _, t in group], dtype=np.int64)
                centers = np.asarray([t.center_enu for _, t in group], dtype=np.float64)
                sizes = np.asarray([t.size_lwh for _, t in group], dtype=np.float64)
                yaws = _unwrap_yaws(np.asarray([float(t.yaw_enu) for _, t in group], dtype=np.float64))
                vels = np.zeros((len(group), 3), dtype=np.float64)
                vels[:, :2] = np.asarray([t.vel_enu for _, t in group], dtype=np.float64)
                speeds = np.linalg.norm(vels[:, :2], axis=1)
                # Parked objects wobble in the tracker; smooth centres and headings over 1 s.
                span = float(np.linalg.norm(centers.max(axis=0) - centers.min(axis=0)))
                if (len(group) >= 4 and speeds.max() < 0.5
                        and np.linalg.norm(centers[-1] - centers[0]) < 1.0
                        and span < 1.5):
                    t_sec = (times - int(times[0])) * 1e-9
                    weights = np.exp(-0.5 * ((t_sec[:, None] - t_sec[None, :]) / 1.0) ** 2)
                    weights /= weights.sum(axis=1, keepdims=True)
                    centers = weights @ centers
                    doubled = 2.0 * yaws
                    smooth = 0.5 * np.arctan2(
                        weights @ np.sin(doubled), weights @ np.cos(doubled)
                    )
                    yaws = _unwrap_yaws(smooth)
                    vels[:, :2] = 0.0
                coeffs = _fit_center(times, centers, vels)
                # Shorten the fades so they finish before the next processed frame.
                nxt = bisect_right(proc_times_all, int(times[0]))
                fade_in = FADE_NS if nxt >= len(proc_times_all) else min(
                    FADE_NS, int(proc_times_all[nxt]) - int(times[0])
                )
                nxt = bisect_right(proc_times_all, int(times[-1]))
                fade_out = FADE_NS if nxt >= len(proc_times_all) else min(
                    FADE_NS, int(proc_times_all[nxt]) - int(times[-1])
                )
                fade_in = max(1, fade_in)
                fade_out = max(1, fade_out)
                self._lives.append(_Life(
                    track_id=track_id, cls=str(group[0][1].cls), times=times,
                    centers=centers, sizes=sizes, yaws=yaws, speeds=speeds, vels=vels,
                    coeffs=coeffs, fade_in_ns=fade_in, fade_out_ns=fade_out,
                    t_start=int(times[0]), t_last=int(times[-1]),
                    t_end=int(times[-1]) + fade_out,
                ))

        # Forecasts per track id: keep the most likely mode at each anchor.
        forecasts = read_forecasts(forecasts_path)
        modes: dict[tuple[int, int], list] = {}
        for forecast in forecasts:
            modes.setdefault((int(forecast.anchor_ns), int(forecast.track_id)), []).append(forecast)
        anchors_by_id: dict[int, list[_ForecastAnchor]] = {}
        for (anchor_ns, track_id), options in sorted(modes.items()):
            best = max(options, key=lambda item: float(item.prob))
            anchor_track = tracks_by_ts.get(anchor_ns, {}).get(track_id)
            xy = np.asarray(best.xy_enu, dtype=np.float64).reshape(-1, 2)
            if anchor_track is not None:
                center = np.asarray(anchor_track.center_enu[:2], dtype=np.float64)
                vel = np.asarray(anchor_track.vel_enu[:2], dtype=np.float64)
            else:
                center = xy[0] if len(xy) else np.zeros(2)
                vel = np.zeros(2)
            offsets = np.asarray(best.t_offset_s, dtype=np.float64)
            path_count = int(np.searchsorted(offsets, HORIZON_NS * 1e-9 + 1e-6))
            anchors_by_id.setdefault(track_id, []).append(_ForecastAnchor(
                time_ns=anchor_ns, offsets_s=offsets, xy=xy,
                center=center, vel=vel, path_xy=xy[:path_count],
            ))
        self._forecast_lookup = {
            (track_id, anchor.time_ns): anchor
            for track_id, anchors in anchors_by_id.items()
            for anchor in anchors
        }

        # Missed GT boxes from CLEAR-MOT matching, plus false ids and counts per frame.
        hyps_by_ts = {ts: list(items.values()) for ts, items in tracks_by_ts.items()}
        matches = {
            int(m.timestamp_ns): m
            for m in match_sequence(frames, hyps_by_ts, per_class=False)
        }
        self._false_ids: list[frozenset[int]] = []
        self._counts: list[tuple[int, int]] = []
        self._missed_frames: list[dict[str, object]] = []
        for frame in frames:
            match = matches.get(int(frame.timestamp_ns))
            if match is None:
                self._false_ids.append(frozenset())
                self._counts.append((0, 0))
                self._missed_frames.append({})
                continue
            false = set()
            for hyp in match.false_positives:
                track_id = getattr(hyp, "track_id", None)
                if track_id is not None:
                    false.add(int(track_id))
            self._false_ids.append(frozenset(false))
            self._counts.append((len(match.pairs), len(match.misses)))
            self._missed_frames.append(
                {str(box.track_id): box for box in match.misses}
            )
        self._build_missed(proc_all)

    def _build_missed(self, proc_all: list) -> None:
        # Label velocities come from each box's own neighbours across processed frames.
        label_obs: dict[str, list[tuple[int, np.ndarray]]] = {}
        for frame in proc_all:
            for box in frame.boxes:
                if box.cls == IGNORE:
                    continue
                label_obs.setdefault(str(box.track_id), []).append(
                    (int(frame.timestamp_ns), np.asarray(box.center_enu, dtype=np.float64))
                )
        for items in label_obs.values():
            items.sort(key=lambda item: item[0])

        def velocity(track_id: str, ts: int) -> np.ndarray:
            labels = label_obs.get(track_id, [])
            moments = [time for time, _ in labels]
            j = bisect_left(moments, ts)
            out = np.zeros(3, dtype=np.float64)
            if j < len(labels) and labels[j][0] == ts:
                if 0 < j < len(labels) - 1:
                    prev_t, prev_p = labels[j - 1]
                    next_t, next_p = labels[j + 1]
                    out[:2] = (next_p[:2] - prev_p[:2]) / ((next_t - prev_t) * 1e-9)
                elif j + 1 < len(labels):
                    next_t, next_p = labels[j + 1]
                    out[:2] = (next_p[:2] - labels[j][1][:2]) / ((next_t - ts) * 1e-9)
                elif j > 0:
                    prev_t, prev_p = labels[j - 1]
                    out[:2] = (labels[j][1][:2] - prev_p[:2]) / ((ts - prev_t) * 1e-9)
            return out

        self._missed_segments: list[dict[str, _MissedSegment]] = []
        for i in range(len(self._times) - 1):
            left = self._missed_frames[i]
            right = self._missed_frames[i + 1]
            t0, t1 = int(self._times[i]), int(self._times[i + 1])
            segments: dict[str, _MissedSegment] = {}
            for track_id, box in left.items():
                if track_id not in right:
                    continue
                other = right[track_id]
                times = np.asarray([t0, t1], dtype=np.int64)
                centers = np.asarray([box.center_enu, other.center_enu], dtype=np.float64)
                vels = np.asarray(
                    [velocity(track_id, t0), velocity(track_id, t1)], dtype=np.float64
                )
                yaw0 = float(box.yaw_enu)
                yaw1 = yaw0 + _yaw_delta(float(other.yaw_enu) - yaw0)
                segments[track_id] = _MissedSegment(
                    cls=str(box.cls),
                    coeffs=_fit_center(times, centers, vels)[0],
                    size0=np.asarray(box.size, dtype=np.float64),
                    size1=np.asarray(other.size, dtype=np.float64),
                    yaw0=yaw0,
                    yaw1=yaw1,
                )
            self._missed_segments.append(segments)

    def pose(self, t_ns: int) -> np.ndarray:
        tr = float(np.clip((int(t_ns) - self._raw_t0) * 1e-9, 0.0, self._raw_t_end))
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self._rot_seq([tr])[0].as_matrix()
        T[:3, 3] = self._pos_seq(tr)
        return T

    def lidar(self, t_ns: int) -> tuple[np.ndarray, np.ndarray]:
        index = int(bisect_right(self._raw_times, int(t_ns))) - 1
        index = min(max(index, 0), len(self._raw_frames) - 1)
        cached = self._lidar_cache.get(index)
        if cached is None:
            frame = self._raw_frames[index]
            cloud = self._raw_dataset.load_lidar(frame)
            xyz = np.ascontiguousarray(cloud[:, :3], dtype=np.float32)
            cached = (xyz, np.asarray(frame.T_enu_lidar, dtype=np.float64))
            self._lidar_cache[index] = cached
        return cached

    def ego_speed(self, t_ns: int) -> float:
        tr = float(np.clip((int(t_ns) - self._raw_t0) * 1e-9, 0.0, self._raw_t_end))
        return float(np.linalg.norm(self._vel_seq(tr)[:2]))

    def _trail(self, life: _Life, t_ns: int, center: np.ndarray) -> np.ndarray:
        start = max(t_ns - TRAIL_NS, life.t_start)
        count = int((t_ns - start) // TRAIL_STEP_NS) + 1
        count = min(count, TRAIL_NS // TRAIL_STEP_NS + 1)
        if count <= 1:
            return center[:2].reshape(1, 2).copy()
        times = life.times
        n_times = len(times)
        last_t = int(times[-1])
        index = bisect_right(times, start) - 1
        if index < 0:
            index = 0
        points = np.empty((count, 2), dtype=np.float64)
        for k in range(count - 1):
            sample = t_ns - (count - 1 - k) * TRAIL_STEP_NS
            while index < n_times - 1 and int(times[index + 1]) <= sample:
                index += 1
            if index >= n_times - 1:
                dt = (sample - last_t) * 1e-9
                points[k] = life.centers[-1, :2] + life.vels[-1, :2] * dt
            else:
                s = (sample - int(times[index])) / float(int(times[index + 1]) - int(times[index]))
                c = life.coeffs[index]
                points[k, 0] = c[0, 3] + s * (c[0, 2] + s * (c[0, 1] + s * c[0, 0]))
                points[k, 1] = c[1, 3] + s * (c[1, 2] + s * (c[1, 1] + s * c[1, 0]))
        points[-1] = center[:2]
        return points

    def _forecast_points_at(self, anchor: _ForecastAnchor, t_ns: int) -> np.ndarray:
        horizon = np.arange(PATH_STEP_NS, HORIZON_NS + 1, PATH_STEP_NS, dtype=np.int64)
        query_s = (t_ns - anchor.time_ns) * 1e-9 + horizon * 1e-9
        return _anchor_xy(anchor, query_s)

    def _path(self, life: _Life, t_ns: int, center: np.ndarray,
              speed: float) -> np.ndarray | None:
        if speed <= MIN_PATH_SPEED:
            return None
        track_id = life.track_id
        frames = self._times
        pos = int(np.searchsorted(frames, t_ns))
        if pos < len(frames) and int(frames[pos]) == t_ns:
            anchor = self._forecast_lookup.get((track_id, t_ns))
            if anchor is None:
                return None
            # Shift saved points onto the interpolated box centre (usually zero).
            shift = center[:2] - anchor.center[:2]
            return np.vstack([center[:2], anchor.path_xy + shift])
        if pos <= 0 or pos >= len(frames):
            edge = int(frames[0]) if pos <= 0 else int(frames[-1])
            anchor = self._forecast_lookup.get((track_id, edge))
            if anchor is None:
                return None
            return np.vstack([center[:2], self._forecast_points_at(anchor, t_ns)])
        t0, t1 = int(frames[pos - 1]), int(frames[pos])
        a0 = self._forecast_lookup.get((track_id, t0))
        a1 = self._forecast_lookup.get((track_id, t1))
        if a0 is not None and a1 is not None:
            # Blend the two neighbouring anchors with smoothstep.
            p0 = self._forecast_points_at(a0, t_ns)
            p1 = self._forecast_points_at(a1, t_ns)
            frac = (t_ns - t0) / float(t1 - t0)
            frac = min(max(frac, 0.0), 1.0)
            weight = frac * frac * (3.0 - 2.0 * frac)
            points = (1.0 - weight) * p0 + weight * p1
            return np.vstack([center[:2], points])
        mid = (t0 + t1) // 2
        if a0 is not None and t_ns < mid:
            return np.vstack([center[:2], self._forecast_points_at(a0, t_ns)])
        if a1 is not None and t_ns > mid:
            return np.vstack([center[:2], self._forecast_points_at(a1, t_ns)])
        return None

    def tracks(self, t_ns: int) -> list[SmoothTrack]:
        t_ns = int(t_ns)
        out: list[SmoothTrack] = []
        for life in self._lives:
            if t_ns < life.t_start or t_ns >= life.t_end:
                continue
            times = life.times
            n_times = len(times)
            index = bisect_right(times, t_ns) - 1
            if t_ns > life.t_last:
                dt = (t_ns - life.t_last) * 1e-9
                center = life.centers[-1].copy()
                center[:2] += life.vels[-1, :2] * dt
                size = life.sizes[-1]
                yaw = float(life.yaws[-1])
                speed = float(life.speeds[-1])
            elif index >= n_times - 1:
                center = life.centers[-1]
                size = life.sizes[-1]
                yaw = float(life.yaws[-1])
                speed = float(life.speeds[-1])
            else:
                if index < 0:
                    index = 0
                s = (t_ns - int(times[index])) / float(int(times[index + 1]) - int(times[index]))
                c = life.coeffs[index]
                center = c[:, 3] + s * (c[:, 2] + s * (c[:, 1] + s * c[:, 0]))
                size = life.sizes[index] + (life.sizes[index + 1] - life.sizes[index]) * s
                yaw = float(life.yaws[index] + (life.yaws[index + 1] - life.yaws[index]) * s)
                speed = float(life.speeds[index] + (life.speeds[index + 1] - life.speeds[index]) * s)
            alpha_in = min(1.0, (t_ns - life.t_start) / float(life.fade_in_ns))
            alpha_out = 1.0
            if t_ns > life.t_last:
                alpha_out = max(0.0, 1.0 - (t_ns - life.t_last) / float(life.fade_out_ns))
            alpha = max(0.0, min(1.0, min(alpha_in, alpha_out)))
            trail = self._trail(life, t_ns, center)
            path = self._path(life, t_ns, center, speed)
            out.append(SmoothTrack(
                track_id=life.track_id,
                cls=life.cls,
                center_enu=np.asarray(center, dtype=np.float64),
                size_lwh=np.asarray(size, dtype=np.float64),
                yaw_enu=float((yaw + math.pi) % (2.0 * math.pi) - math.pi),
                speed_mps=speed,
                alpha=float(alpha),
                trail=trail,
                path=path,
            ))
        return out

    def missed(self, t_ns: int) -> list[MissedBox]:
        t_ns = int(t_ns)
        if t_ns <= int(self._times[0]):
            if t_ns < int(self._times[0]):
                return []
            return [_missed_box(box) for box in self._missed_frames[0].values()]
        if t_ns >= int(self._times[-1]):
            if t_ns > int(self._times[-1]):
                return []
            return [_missed_box(box) for box in self._missed_frames[-1].values()]
        i = int(np.searchsorted(self._times, t_ns))
        if int(self._times[i]) == t_ns:
            return [_missed_box(box) for box in self._missed_frames[i].values()]
        i -= 1
        t0, t1 = int(self._times[i]), int(self._times[i + 1])
        mid = (t0 + t1) // 2
        left = self._missed_frames[i]
        right = self._missed_frames[i + 1]
        segments = self._missed_segments[i]
        out: list[MissedBox] = []
        for track_id, box in left.items():
            if track_id in right:
                segment = segments[track_id]
                s = (t_ns - t0) / float(t1 - t0)
                c = segment.coeffs
                center = c[:, 3] + s * (c[:, 2] + s * (c[:, 1] + s * c[:, 0]))
                size = segment.size0 + (segment.size1 - segment.size0) * s
                yaw = segment.yaw0 + (segment.yaw1 - segment.yaw0) * s
                out.append(MissedBox(
                    np.asarray(center, dtype=np.float64),
                    np.asarray(size, dtype=np.float64),
                    float((yaw + math.pi) % (2.0 * math.pi) - math.pi),
                    segment.cls, 1.0,
                ))
            elif t_ns < mid:
                alpha = float((mid - t_ns) / (mid - t0))
                if alpha > 0.0:
                    out.append(_missed_box(box, alpha))
        for track_id, box in right.items():
            if track_id in left or t_ns <= mid:
                continue
            alpha = float((t_ns - mid) / (t1 - mid))
            if alpha > 0.0:
                out.append(_missed_box(box, alpha))
        return out

    def _nearest_frame_index(self, t_ns: int) -> int:
        t_ns = int(t_ns)
        i = int(np.searchsorted(self._times, t_ns))
        if i <= 0:
            return 0
        if i >= len(self._times):
            return len(self._times) - 1
        return i - 1 if t_ns - int(self._times[i - 1]) <= int(self._times[i]) - t_ns else i

    def false_ids(self, t_ns: int) -> set[int]:
        return set(self._false_ids[self._nearest_frame_index(t_ns)])

    def counts(self, t_ns: int) -> dict[str, int]:
        tracked, missed = self._counts[self._nearest_frame_index(t_ns)]
        return {"tracked": int(tracked), "missed": int(missed)}


class PairClock:
    """Smooth, strictly increasing snow time to clear time map for one pair."""

    def __init__(self, letter: str, track_run: str = "clip_run3",
                 predict_run: str = "clip_run4"):
        data = load_pair(letter, track_run, predict_run)
        config = yaml.safe_load(CLIPS.read_text())["clips"]
        snow_spec = next(
            item for item in config
            if item.get("pair") == letter and item["dataset"] == "cadc"
        )
        clear_spec = next(
            item for item in config
            if item.get("pair") == letter and item["dataset"] == "cadc_clear"
        )
        self.snow = SmoothDrive(snow_spec["name"], track_run, predict_run)
        self.clear = SmoothDrive(clear_spec["name"], track_run, predict_run)

        snow_indices = np.asarray(data.snow_indices, dtype=np.int64)
        clear_index = np.asarray(data.clear_index, dtype=np.int64)[:len(snow_indices)]
        snow_times = np.asarray(
            [int(data.snow.frames[int(i)].timestamp_ns) for i in snow_indices],
            dtype=np.int64,
        )
        clear_frame_times = np.asarray(
            [int(frame.timestamp_ns) for frame in data.clear.frames],
            dtype=np.int64,
        )
        clear_times = clear_frame_times[clear_index]
        mask = (
            (snow_times >= self.snow.first_ns)
            & (snow_times <= self.snow.last_ns)
            & (clear_times >= self.clear.first_ns)
            & (clear_times <= self.clear.last_ns)
        )
        if not mask.any():
            raise SystemExit(f"pair {letter}: no matched snow/clear frames in clip range")
        snow_times = snow_times[mask]
        clear_index = clear_index[mask]
        self.first_ns = int(snow_times[0])
        self.last_ns = int(snow_times[-1])

        # One anchor per clear frame: the mean snow time of its rounded matching plateau.
        anchor_x = []
        anchor_y = []
        for c in np.unique(clear_index):
            chosen = snow_times[clear_index == c]
            anchor_x.append(float(np.mean(chosen)))
            anchor_y.append(float(clear_frame_times[int(c)]))
        xs = np.asarray(anchor_x, dtype=np.float64)
        ys = np.asarray(anchor_y, dtype=np.float64)
        # Soften interior anchors with a [1, 2, 1] kernel when ordering survives.
        if len(xs) > 2:
            smooth_x = xs.copy()
            smooth_y = ys.copy()
            smooth_x[1:-1] = (xs[:-2] + 2.0 * xs[1:-1] + xs[2:]) / 4.0
            smooth_y[1:-1] = (ys[:-2] + 2.0 * ys[1:-1] + ys[2:]) / 4.0
            if np.all(np.diff(smooth_x) > 0.0) and np.all(np.diff(smooth_y) > 0.0):
                xs, ys = smooth_x, smooth_y
        self._origin_clear = int(self.clear.first_ns)
        self._map = PchipInterpolator(
            (xs - self.first_ns) * 1e-9,
            (ys - self._origin_clear) * 1e-9,
            extrapolate=True,
        )

    def clear_time(self, t_snow_ns: int) -> int:
        x = (int(t_snow_ns) - self.first_ns) * 1e-9
        value = self._origin_clear + float(self._map(x)) * 1e9
        return int(round(value))
