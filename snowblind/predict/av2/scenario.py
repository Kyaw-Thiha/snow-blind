"""Export Snowblind tracks and ego poses to Argoverse 2 scenario parquet for DONUT."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from snowblind.data.classes import IGNORE, load_classes
from snowblind.data.geometry import wrap_yaw, yaw_of
from snowblind.data.records import DriveInfo, Frame

HISTORY_STEPS = 50
FUTURE_STEPS = 60
STEP_S = 0.1
FOCAL_TRACK = 3
SCORED_TRACK = 2
UNSCORED_TRACK = 1
MOVING_SPEED_MPS = 0.5
GAP_NS = 1_000_000_000

# DONUT's `_agent_types` list; the Argoverse 2 sensor class vocabulary has no
# truck agent type, so TRUCK shares "vehicle".
_AGENT_TYPE_BY_AV2_CLASS = {
    "CAR": "vehicle",
    "TRUCK": "vehicle",
    "BUS": "bus",
    "PEDESTRIAN": "pedestrian",
    "BICYCLE": "cyclist",
}

AV2_SCHEMA = pa.schema(
    [
        ("observed", pa.bool_()),
        ("track_id", pa.string()),
        ("object_type", pa.string()),
        ("object_category", pa.int64()),
        ("timestep", pa.int64()),
        ("position_x", pa.float64()),
        ("position_y", pa.float64()),
        ("heading", pa.float64()),
        ("velocity_x", pa.float64()),
        ("velocity_y", pa.float64()),
        ("scenario_id", pa.string()),
        ("start_timestamp", pa.int64()),
        ("end_timestamp", pa.int64()),
        ("num_timestamps", pa.int64()),
        ("focal_track_id", pa.string()),
        ("city", pa.string()),
    ]
)


@dataclass
class ScenarioBox:
    """Minimal box view over a track row for scenario export."""

    track_id: str
    cls: str
    center_enu: np.ndarray
    yaw_enu: float


def _resample_observations(
    observations: Sequence[tuple[int, float, float, float]],
    grid_ns: np.ndarray,
    frame_ns: np.ndarray,
    *,
    min_step: int = 0,
    max_step: int | None = None,
    max_gap_ns: int | None = None,
) -> list[tuple[int, float, float, float, float, float]]:
    """Interpolate observations onto the grid; returns (step, x, y, heading, vx, vy)."""
    if not observations:
        return []
    # Keep tracks separate across a pause over max_gap_ns (e.g. drive 47's hole).
    splits = (
        [
            index + 1
            for index in range(len(observations) - 1)
            if observations[index + 1][0] - observations[index][0] > max_gap_ns
        ]
        if max_gap_ns is not None
        else []
    )
    if splits:
        rows = []
        for start, end in zip([0, *splits], [*splits, len(observations)]):
            rows.extend(
                _resample_observations(
                    observations[start:end],
                    grid_ns,
                    frame_ns,
                    min_step=min_step,
                    max_step=max_step,
                    max_gap_ns=max_gap_ns,
                )
            )
        return rows
    obs_ns = np.array([obs[0] for obs in observations], dtype=np.int64)
    xs = np.array([obs[1] for obs in observations], dtype=np.float64)
    ys = np.array([obs[2] for obs in observations], dtype=np.float64)
    yaws = np.unwrap(np.array([obs[3] for obs in observations], dtype=np.float64))

    mask = (grid_ns >= obs_ns[0]) & (grid_ns <= obs_ns[-1])
    steps = np.nonzero(mask)[0]
    if len(steps) == 0:
        return []
    times = grid_ns[steps].astype(np.float64)
    px = np.interp(times, obs_ns.astype(np.float64), xs)
    py = np.interp(times, obs_ns.astype(np.float64), ys)
    heading = np.interp(times, obs_ns.astype(np.float64), yaws)
    if len(steps) >= 2:
        # Finite differences over actual resampled timestamps, in metres/second.
        dt = np.gradient(times) * 1e-9
        vx = np.gradient(px) / dt
        vy = np.gradient(py) / dt
    else:
        vx = np.zeros_like(px)
        vy = np.zeros_like(py)

    # Drop grid steps between observations that skip an intermediate labeled frame.
    prev = np.clip(
        np.searchsorted(obs_ns, grid_ns[steps], side="right") - 1, 0, len(obs_ns) - 1
    )
    nxt = np.minimum(prev + 1, len(obs_ns) - 1)
    between = (
        (prev + 1 < len(obs_ns))
        & (grid_ns[steps] != obs_ns[prev])
        & (
            np.searchsorted(frame_ns, obs_ns[nxt], side="left")
            > np.searchsorted(frame_ns, obs_ns[prev], side="right")
        )
    )
    keep = ~between
    if max_step is not None:
        keep &= steps <= max_step
    keep &= steps >= min_step

    rows = []
    for i, step in enumerate(steps):
        if not keep[i]:
            continue
        rows.append(
            (
                int(step),
                float(px[i]),
                float(py[i]),
                wrap_yaw(float(heading[i])),
                float(vx[i]),
                float(vy[i]),
            )
        )
    return rows


def _is_moving(
    observations: Sequence[tuple[int, float, float, float]],
    stationary_flags: Sequence[bool],
    max_gap_ns: int | None = None,
) -> bool:
    """True when any box is annotated moving or the observed track travels."""
    if stationary_flags:
        if any(flag is False for flag in stationary_flags):
            return True
        if all(flag is True for flag in stationary_flags):
            return False
    for (t0, x0, y0, _), (t1, x1, y1, _) in zip(observations, observations[1:]):
        dt_ns = t1 - t0
        if max_gap_ns is not None and dt_ns > max_gap_ns:
            continue
        dt = dt_ns * 1e-9
        if dt > 0 and np.hypot(x1 - x0, y1 - y0) / dt > MOVING_SPEED_MPS:
            return True
    return False


def _position_at(
    observations: Sequence[tuple[int, float, float, float]],
    timestamp_ns: int,
    max_gap_ns: int | None = None,
) -> np.ndarray | None:
    """Interpolated xy at timestamp_ns, or None outside the observed span."""
    if not observations:
        return None
    stamps = np.array([obs[0] for obs in observations], dtype=np.int64)
    if timestamp_ns < stamps[0] or timestamp_ns > stamps[-1]:
        return None
    right = min(int(np.searchsorted(stamps, timestamp_ns, side="left")), len(stamps) - 1)
    left = max(right - 1, 0)
    if (
        max_gap_ns is not None
        and stamps[right] != timestamp_ns
        and stamps[right] - stamps[left] > max_gap_ns
    ):
        return None
    return np.array(
        [
            np.interp(timestamp_ns, stamps, [obs[1] for obs in observations]),
            np.interp(timestamp_ns, stamps, [obs[2] for obs in observations]),
        ],
        dtype=np.float64,
    )


def build_scenario(
    frames: Sequence[Frame],
    anchor_frame: Frame,
    scenario_id: str,
    classes: dict[str, Any] | None = None,
    *,
    step_s: float = STEP_S,
    history_steps: int = HISTORY_STEPS,
    future_steps: int = FUTURE_STEPS,
    city: str = "TORONTO",
    max_gap_ns: int | None = None,
) -> list[dict[str, Any]]:
    """Build Argoverse 2 scenario rows anchored at `anchor_frame.timestamp_ns`."""
    config = classes or load_classes()
    ordered = sorted(frames, key=lambda frame: frame.timestamp_ns)
    step_ns = int(round(step_s * 1e9))
    offsets = np.arange(-(history_steps - 1), future_steps + 1, dtype=np.int64)
    grid_ns = anchor_frame.timestamp_ns + offsets * step_ns

    anchor_ns = anchor_frame.timestamp_ns
    frame_ns = np.array(
        [frame.timestamp_ns for frame in ordered if frame.is_labeled], dtype=np.int64
    )
    if len(frame_ns) == 0:
        frame_ns = np.array([frame.timestamp_ns for frame in ordered], dtype=np.int64)

    # Ego pose comes from each frame's lidar origin and x-axis in T_enu_lidar.
    ego_obs = [
        (
            frame.timestamp_ns,
            float(frame.T_enu_lidar[0, 3]),
            float(frame.T_enu_lidar[1, 3]),
            float(yaw_of(frame.T_enu_lidar)),
        )
        for frame in ordered
    ]
    box_obs: dict[str, list[tuple[int, float, float, float]]] = {}
    track_type: dict[str, str] = {}
    stationary_flags: dict[str, list[tuple[int, bool]]] = {}
    for frame in ordered:
        for box in frame.boxes:
            if box.cls == IGNORE:
                continue
            if box.track_id not in track_type:
                av2_class = config["argoverse2"][box.cls]
                track_type[box.track_id] = _AGENT_TYPE_BY_AV2_CLASS[av2_class]
            box_obs.setdefault(box.track_id, []).append(
                (
                    frame.timestamp_ns,
                    float(box.center_enu[0]),
                    float(box.center_enu[1]),
                    float(box.yaw_enu),
                )
            )
            flag = getattr(box, "stationary", None)
            if flag is not None:
                stationary_flags.setdefault(box.track_id, []).append(
                    (frame.timestamp_ns, bool(flag))
                )

    for track_id in box_obs:
        box_obs[track_id].sort(key=lambda item: item[0])

    ego_xy = np.array(
        [anchor_frame.T_enu_lidar[0, 3], anchor_frame.T_enu_lidar[1, 3]],
        dtype=np.float64,
    )
    # A scenario's history must not depend on frames after the anchor.
    history_obs = {
        track_id: [obs for obs in observations if obs[0] <= anchor_ns]
        for track_id, observations in box_obs.items()
    }
    future_obs = {
        track_id: [obs for obs in observations if obs[0] >= anchor_ns]
        for track_id, observations in box_obs.items()
    }
    moving = {
        track_id: _is_moving(
            history_obs[track_id],
            [
                flag
                for stamp, flag in stationary_flags.get(track_id, [])
                if stamp <= anchor_ns
            ],
            max_gap_ns=max_gap_ns,
        )
        for track_id in box_obs
    }
    anchor_xy = {
        track_id: _position_at(history_obs[track_id], anchor_ns, max_gap_ns=max_gap_ns)
        for track_id in box_obs
    }
    candidates = [
        track_id
        for track_id, xy in anchor_xy.items()
        if xy is not None and moving[track_id]
    ]
    if not candidates:
        candidates = [track_id for track_id, xy in anchor_xy.items() if xy is not None]
    # Focal is the nearest moving track, else the nearest observed track.
    focal = (
        min(
            candidates,
            key=lambda track_id: float(np.linalg.norm(anchor_xy[track_id] - ego_xy)),
        )
        if candidates
        else None
    )

    rows: list[dict[str, Any]] = []

    def add_track(track_id: str, object_type: str, category: int, history, future):
        samples = _resample_observations(
            history,
            grid_ns,
            frame_ns,
            max_step=history_steps - 1,
            max_gap_ns=max_gap_ns,
        ) + _resample_observations(
            future, grid_ns, frame_ns, min_step=history_steps, max_gap_ns=max_gap_ns
        )
        for step, x, y, heading, vx, vy in samples:
            rows.append(
                {
                    "observed": bool(step < history_steps),
                    "track_id": track_id,
                    "object_type": object_type,
                    "object_category": category,
                    "timestep": step,
                    "position_x": x,
                    "position_y": y,
                    "heading": heading,
                    "velocity_x": vx,
                    "velocity_y": vy,
                    "scenario_id": scenario_id,
                    "start_timestamp": int(grid_ns[0]),
                    "end_timestamp": int(grid_ns[-1]),
                    "num_timestamps": int(len(grid_ns)),
                    "focal_track_id": str(focal) if focal is not None else "",
                    "city": city,
                }
            )

    add_track(
        "AV",
        "vehicle",
        UNSCORED_TRACK,
        [obs for obs in ego_obs if obs[0] <= anchor_ns],
        [obs for obs in ego_obs if obs[0] >= anchor_ns],
    )
    for track_id in box_obs:
        if track_id == focal:
            category = FOCAL_TRACK
        elif moving[track_id]:
            category = SCORED_TRACK
        else:
            category = UNSCORED_TRACK
        add_track(
            track_id,
            track_type[track_id],
            category,
            history_obs[track_id],
            future_obs[track_id],
        )

    rows.sort(key=lambda row: (row["track_id"] != "AV", row["track_id"], row["timestep"]))
    return rows


def scenario_id_for(drive_id: str, frame: Frame) -> str:
    """Stable AV2 scenario id for a drive frame."""
    return f"{drive_id.replace('/', '_')}_{frame.frame_idx:06d}"


def write_scenarios(
    out_dir: str | Path,
    drive: DriveInfo,
    frames: Sequence[Frame],
    anchor_frames: Sequence[Frame] | None = None,
    classes: dict[str, Any] | None = None,
    *,
    map_lanes: Sequence[dict[str, Any]] | None = None,
    map_free: bool = False,
    map_radius_m: float = 120.0,
    dummy_far_lane: bool = True,
    map_lane_width: float = 3.5,
    **kwargs: Any,
) -> list[Path]:
    """Write one AV2 scenario directory per anchor labeled frame."""
    config = classes or load_classes()
    anchors = (
        list(anchor_frames)
        if anchor_frames is not None
        else [frame for frame in frames if frame.is_labeled]
    )
    root = Path(out_dir)
    written = []
    for anchor in anchors:
        scenario_id = scenario_id_for(drive.drive_id, anchor)
        rows = build_scenario(frames, anchor, scenario_id, config, **kwargs)
        scenario_dir = root / scenario_id
        scenario_dir.mkdir(parents=True, exist_ok=True)
        path = scenario_dir / f"scenario_{scenario_id}.parquet"
        table = pa.Table.from_pylist(rows, schema=AV2_SCHEMA)
        pq.write_table(table, path)
        if map_lanes is not None or map_free:
            from snowblind.predict.av2 import map as av2_map

            map_data = av2_map.build_map_json(
                map_lanes or [],
                center_xy=anchor.T_enu_lidar[:2, 3],
                radius_m=map_radius_m,
                map_free=map_free,
                dummy_far_lane=dummy_far_lane,
                lane_width=map_lane_width,
            )
            av2_map.write_map_json(
                scenario_dir / f"log_map_archive_{scenario_id}.json", map_data
            )
        written.append(path)
    return written
