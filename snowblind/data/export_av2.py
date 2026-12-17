"""Export Snowblind tracks and ego poses to Argoverse 2 scenario parquet for DONUT.

Rows use DONUT's column schema: 50 history and 60 future steps at 10 Hz in drive ENU.
"""

from __future__ import annotations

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
UNSCORED_TRACK = 1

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
        ("scenario_id", pa.string()),
        ("city", pa.string()),
        ("track_id", pa.string()),
        ("timestep", pa.int64()),
        ("object_type", pa.string()),
        ("object_category", pa.int64()),
        ("position_x", pa.float64()),
        ("position_y", pa.float64()),
        ("heading", pa.float64()),
        ("velocity_x", pa.float64()),
        ("velocity_y", pa.float64()),
    ]
)


def _resample_observations(
    observations: Sequence[tuple[int, float, float, float]],
    grid_ns: np.ndarray,
) -> list[tuple[int, float, float, float, float, float]]:
    """Interpolate (timestamp_ns, x, y, yaw) observations onto the grid.

    Only bracketed grid times are emitted; returns (step, x, y, heading, vx, vy).
    """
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

    rows = []
    for i, step in enumerate(steps):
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
) -> list[dict[str, Any]]:
    """Build Argoverse 2 scenario rows anchored at `anchor_frame.timestamp_ns`.

    Ego uses every frame; object tracks are interpolated by timestamp onto the `step_s` grid.
    """
    config = classes or load_classes()
    ordered = sorted(frames, key=lambda frame: frame.timestamp_ns)
    step_ns = int(round(step_s * 1e9))
    offsets = np.arange(-(history_steps - 1), future_steps, dtype=np.int64)
    grid_ns = anchor_frame.timestamp_ns + offsets * step_ns

    # Ego observations from every frame's T_enu_lidar; the lidar frame origin
    # and x-axis give the ego track position and heading.
    ego_obs = [
        (
            frame.timestamp_ns,
            float(frame.T_enu_lidar[0, 3]),
            float(frame.T_enu_lidar[1, 3]),
            float(yaw_of(frame.T_enu_lidar)),
        )
        for frame in ordered
    ]
    # Box observations grouped by persistent track id.
    box_obs: dict[str, list[tuple[int, float, float, float]]] = {}
    track_type: dict[str, str] = {}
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

    rows: list[dict[str, Any]] = []

    def add_track(track_id: str, object_type: str, category: int, observations):
        for step, x, y, heading, vx, vy in _resample_observations(
            sorted(observations), grid_ns
        ):
            rows.append(
                {
                    "scenario_id": scenario_id,
                    "city": city,
                    "track_id": track_id,
                    "timestep": step,
                    "object_type": object_type,
                    "object_category": category,
                    "position_x": x,
                    "position_y": y,
                    "heading": heading,
                    "velocity_x": vx,
                    "velocity_y": vy,
                }
            )

    add_track("AV", "vehicle", UNSCORED_TRACK, ego_obs)
    for track_id, observations in box_obs.items():
        add_track(track_id, track_type[track_id], FOCAL_TRACK, observations)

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
        # TODO: write log_map_archive_<scenario_id>.json here in step 9 (OSM lanes).
        written.append(path)
    return written
