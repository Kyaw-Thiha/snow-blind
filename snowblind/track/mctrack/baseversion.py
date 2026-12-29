"""Export Snowblind frames and detections to MCTrack frame dicts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from snowblind.data.classes import IGNORE, load_classes
from snowblind.data.geometry import invert, wrap_yaw
from snowblind.data.records import Box, DriveInfo, Frame

if TYPE_CHECKING:
    from snowblind.detect.base import Detection


def _track_kinematics(
    frames: Sequence[Frame],
) -> dict[tuple[int, str], tuple[list[float], list[float]]]:
    """Per (frame position, track id) ENU velocity and acceleration."""
    tracks: dict[str, list[tuple[int, int, np.ndarray]]] = {}
    for frame_pos, frame in enumerate(frames):
        for box in frame.boxes:
            if box.cls == IGNORE:
                continue
            tracks.setdefault(box.track_id, []).append(
                (frame_pos, frame.timestamp_ns, np.asarray(box.center_enu, dtype=np.float64)[:2])
            )

    velocities: dict[tuple[int, str], list[float]] = {}
    accelerations: dict[tuple[int, str], list[float]] = {}
    for track_id, obs in tracks.items():
        obs.sort(key=lambda item: item[1])
        vel_by_obs: list[np.ndarray] = []
        for i, (_, timestamp_ns, position) in enumerate(obs):
            prev = obs[i - 1] if i > 0 else None
            nxt = obs[i + 1] if i + 1 < len(obs) else None
            if prev is not None and nxt is not None:
                vel_by_obs.append((nxt[2] - prev[2]) / ((nxt[1] - prev[1]) * 1e-9))
            elif nxt is not None:
                vel_by_obs.append((nxt[2] - position) / ((nxt[1] - timestamp_ns) * 1e-9))
            elif prev is not None:
                vel_by_obs.append((position - prev[2]) / ((timestamp_ns - prev[1]) * 1e-9))
            else:
                vel_by_obs.append(np.zeros(2))
        for i, (frame_pos, _, _) in enumerate(obs):
            if 0 < i < len(obs) - 1:
                acc = (vel_by_obs[i + 1] - vel_by_obs[i - 1]) / (
                    (obs[i + 1][1] - obs[i - 1][1]) * 1e-9
                )
            else:
                acc = np.zeros(2)
            velocities[(frame_pos, track_id)] = [float(v) for v in vel_by_obs[i]]
            accelerations[(frame_pos, track_id)] = [float(a) for a in acc]

    return {
        key: (velocities[key], accelerations[key]) for key in velocities
    }


def _camera_transforms(drive: DriveInfo, frame: Frame) -> dict[str, dict[str, Any]]:
    cameras: dict[str, dict[str, Any]] = {}
    for index, cam in enumerate(drive.calib.cameras):
        camera2image = np.eye(4, dtype=np.float64)
        camera2image[:3, :3] = cam.camera_matrix
        cameras[cam.name] = {
            "image_shape": [int(cam.image_width), int(cam.image_height)],
            # The lidar frame is the ego frame in Snowblind records.
            "ego2camera": cam.T_cam_lidar.tolist(),
            "camera2image": camera2image.tolist(),
            "lidar2camera": cam.T_cam_lidar.tolist(),
            "camera_token": None,
            "camera_path": frame.camera_paths[index] if index < len(frame.camera_paths) else None,
        }
    return cameras


def _bbox(
    box: Box,
    category: str,
    velocity: list[float],
    acceleration: list[float],
) -> dict[str, Any]:
    # MCTrack uses pyquaternion order [w, x, y, z].
    half = 0.5 * float(box.yaw_enu)
    return {
        "detection_score": 1.0,
        "category": category,
        "global_xyz": [float(v) for v in box.center_enu],
        "global_orientation": [float(np.cos(half)), 0.0, 0.0, float(np.sin(half))],
        "global_yaw": wrap_yaw(float(box.yaw_enu)),
        "lwh": [float(v) for v in box.size],
        "global_velocity": velocity,
        "global_acceleration": acceleration,
        "bbox_image": {"camera_type": None, "x1y1x2y2": [0.0, 0.0, 0.0, 0.0]},
    }


def export_baseversion(
    drive: DriveInfo,
    frames: Sequence[Frame],
    classes: dict[str, Any] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Export one drive's frames to a MCTrack BaseVersion scene mapping."""
    config = classes or load_classes()
    nuscenes = config["nuscenes"]
    ordered = sorted(frames, key=lambda frame: frame.timestamp_ns)
    kinematics = _track_kinematics(ordered)

    scene: list[dict[str, Any]] = []
    for frame_pos, frame in enumerate(ordered):
        bboxes = []
        for box in frame.boxes:
            if box.cls == IGNORE:
                continue
            category = nuscenes[box.cls]
            velocity, acceleration = kinematics[(frame_pos, box.track_id)]
            bboxes.append(_bbox(box, category, velocity, acceleration))

        T_global_ego = invert(frame.T_enu_lidar)
        ego2lidar = np.eye(4)
        scene.append(
            {
                "frame_id": frame_pos,
                "cur_sample_token": f"{drive.drive_id}/{frame.frame_idx}",
                # nuScenes samples store integer microseconds since epoch.
                "timestamp": int(round(frame.timestamp_ns / 1000)),
                "bboxes": bboxes,
                "transform_matrix": {
                    "global2ego": T_global_ego.tolist(),
                    "ego2lidar": ego2lidar.tolist(),
                    "global2lidar": T_global_ego.tolist(),
                    "cameras_transform_matrix": _camera_transforms(drive, frame),
                },
            }
        )
    return {drive.drive_id: scene}


def write_baseversion(
    path: str | Path,
    drive: DriveInfo,
    frames: Sequence[Frame],
    classes: dict[str, Any] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Write MCTrack BaseVersion JSON for one drive and return the mapping."""
    data = export_baseversion(drive, frames, classes=classes)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as handle:
        json.dump(data, handle)
    return data


def detection_bbox(
    detection: "Detection",
    nuscenes: dict[str, str],
) -> dict[str, Any]:
    """Export one detection as an MCTrack bbox dict in the drive ENU frame."""
    # MCTrack uses pyquaternion order [w, x, y, z].
    half = 0.5 * float(detection.yaw_enu)
    return {
        "detection_score": float(detection.score),
        "category": nuscenes[detection.cls],
        "global_xyz": [float(v) for v in detection.center_enu],
        "global_orientation": [float(np.cos(half)), 0.0, 0.0, float(np.sin(half))],
        "global_yaw": wrap_yaw(float(detection.yaw_enu)),
        "lwh": [float(v) for v in detection.size_lwh],
        "global_velocity": [float(v) for v in detection.vel_enu],
        "global_acceleration": [0.0, 0.0],
        "bbox_image": {},
    }


def export_frame(
    frame_id: int,
    frame: Frame,
    detections: Sequence["Detection"],
    classes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export one processed frame and its detections as an MCTrack frame dict."""
    config = classes or load_classes()
    nuscenes = config["nuscenes"]
    return {
        "frame_id": int(frame_id),
        "timestamp": float(frame.timestamp_ns) * 1e-9,
        "transform_matrix": np.asarray(frame.T_enu_lidar, dtype=np.float64)
        .reshape(4, 4)
        .tolist(),
        "bboxes": [detection_bbox(det, nuscenes) for det in detections],
    }


def export_detections(
    frames: Sequence[Frame],
    detections: Sequence["Detection"],
    classes: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Export time-ordered frames and detections to MCTrack frame dicts."""
    config = classes or load_classes()
    by_timestamp: dict[int, list[Any]] = {}
    for detection in detections:
        by_timestamp.setdefault(int(detection.timestamp_ns), []).append(detection)
    ordered = sorted(frames, key=lambda frame: frame.timestamp_ns)
    return [
        export_frame(
            frame_id,
            frame,
            by_timestamp.get(int(frame.timestamp_ns), []),
            classes=config,
        )
        for frame_id, frame in enumerate(ordered)
    ]
