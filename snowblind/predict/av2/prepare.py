"""Shared helpers for forecast adapters: track frames, anchors, scenario files and checkpoints."""

from __future__ import annotations

import hashlib
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from snowblind.data.classes import IGNORE, load_classes
from snowblind.data.records import Frame
from snowblind.predict.av2.map import cached_lanes
from snowblind.predict.av2.scenario import (
    FUTURE_STEPS,
    GAP_NS,
    STEP_S,
    ScenarioBox,
    scenario_id_for,
    write_scenarios,
)
from snowblind.track.base import read_tracks

MIN_HISTORY_S = 2.0
DEFAULT_CKPT_DIR = "~/.cache/snowblind/ckpt"
DEFAULT_OSM_CACHE = "~/.cache/snowblind/osm"


def track_frames(ctx) -> list[Frame]:
    """Frames of the drive carrying upstream tracker boxes as scenario inputs."""
    path = Path(ctx.upstream) / ctx.drive.dataset / ctx.drive.drive_id / "tracks.parquet"
    rows = read_tracks(path)
    by_timestamp: dict[int, list[ScenarioBox]] = {}
    for track in rows:
        if track.cls == IGNORE:
            continue
        by_timestamp.setdefault(track.timestamp_ns, []).append(
            ScenarioBox(
                track_id=str(track.track_id),
                cls=track.cls,
                center_enu=np.asarray(track.center_enu, dtype=np.float64),
                yaw_enu=float(track.yaw_enu),
            )
        )
    frames = [
        replace(pf.frame, boxes=by_timestamp.get(pf.frame.timestamp_ns, []))
        for pf in ctx.frames
    ]
    return sorted(frames, key=lambda frame: frame.timestamp_ns)


def select_anchors(frames: list[Frame], min_history_s: float = MIN_HISTORY_S) -> list[Frame]:
    """Labeled frames at least min_history_s into the drive with a track to predict."""
    if not frames:
        return []
    start_ns = min(frame.timestamp_ns for frame in frames)
    threshold = int(round(min_history_s * 1e9))
    return [
        frame
        for frame in sorted(frames, key=lambda item: item.timestamp_ns)
        if frame.timestamp_ns - start_ns >= threshold
        and any(box.cls != IGNORE for box in frame.boxes)
    ]


def write_drive_scenarios(
    ctx, frames: list[Frame], anchors: list[Frame], root: str | Path, classes=None
) -> list[tuple[Frame, str, Path]]:
    """Write scenario parquet and map JSON for every anchor under root/<scenario_id>."""
    config = classes or load_classes()
    map_cfg = ctx.config.get("map") or {}
    mode = str(map_cfg.get("mode", "osm"))
    map_free = mode == "map_free"
    radius_m = float(map_cfg.get("radius_m", 120.0))
    dummy_far_lane = bool(map_cfg.get("dummy_far_lane", True))
    lane_width = float(map_cfg.get("lane_width", 3.5))
    lanes: list[dict[str, Any]] | None = None
    if not map_free:
        cache_dir = os.path.expanduser(
            os.environ.get("SNOWBLIND_OSM_CACHE")
            or str(map_cfg.get("cache_dir", DEFAULT_OSM_CACHE))
        )
        lanes = cached_lanes(
            ctx.drive,
            frames,
            cache_dir,
            refresh=bool(map_cfg.get("refresh", False)),
            lane_width=lane_width,
        )
    # K-Radar's drive 47 has a 33 s hole; CADC keeps its existing resampling.
    max_gap_ns = GAP_NS if ctx.drive.dataset == "kradar" else None
    scenarios = []
    for anchor in anchors:
        scenario_id = scenario_id_for(ctx.drive.drive_id, anchor)
        write_scenarios(
            root,
            ctx.drive,
            frames,
            [anchor],
            config,
            map_lanes=lanes,
            map_free=map_free,
            map_radius_m=radius_m,
            dummy_far_lane=dummy_far_lane,
            map_lane_width=lane_width,
            max_gap_ns=max_gap_ns,
        )
        scenario_dir = Path(root) / scenario_id
        scenarios.append((anchor, scenario_id, scenario_dir))
    return scenarios


def forecast_t_offsets() -> np.ndarray:
    """Future timestamps in seconds at the 10 Hz prediction grid."""
    return (np.arange(1, FUTURE_STEPS + 1, dtype=np.float32) * STEP_S).astype(np.float32)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_checkpoint(config: dict[str, Any], default_name: str) -> Path:
    """Local checkpoint path from config; download from R2 when absent."""
    base = Path(
        os.path.expanduser(
            os.environ.get("SNOWBLIND_CKPT_DIR")
            or str(config.get("checkpoint_dir", DEFAULT_CKPT_DIR))
        )
    )
    spec = config.get("checkpoint")
    expected_sha = None
    if isinstance(spec, dict):
        name = spec.get("name", default_name)
        expected_sha = spec.get("sha256")
        path = base / name
    elif spec:
        path = Path(os.path.expanduser(str(spec)))
        if not path.is_absolute():
            path = path if path.is_file() else base / path
    else:
        path = base / default_name
    if not path.is_file():
        from snowblind.data.r2 import R2Client

        R2Client().download_file(f"snowblind/ckpt/{path.name}", path)
    if expected_sha and _sha256(path) != expected_sha:
        raise ValueError(f"checkpoint sha256 mismatch for {path}")
    return path
