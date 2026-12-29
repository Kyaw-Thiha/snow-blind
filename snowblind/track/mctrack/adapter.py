"""Run MCTrack over upstream detections and write track rows plus KF embeddings."""

from __future__ import annotations

import copy

import numpy as np

from snowblind.data.classes import load_classes
from snowblind.data.geometry import wrap_yaw
from snowblind.detect.base import DETECTIONS_FILE, read_detections
from snowblind.track.base import Embedding, Track, write_embedding, write_tracks
from snowblind.track.mctrack.baseversion import export_frame

KF_EMBEDDING_NAME = "track_kf"


def _filter_state(filter_obj) -> np.ndarray:
    return np.asarray(filter_obj.x, dtype=np.float32).reshape(-1)


def _filter_cov_diag(filter_obj) -> np.ndarray:
    return np.asarray(filter_obj.P, dtype=np.float32).diagonal().reshape(-1)


def run(ctx) -> None:
    """Track one drive's processed frames with MCTrack and write stage outputs."""
    # MCTrack lives on PYTHONPATH only in the track environment.
    from tracker.base_tracker import Base3DTracker
    from tracker.bbox import BBox
    from tracker.frame import Frame as MCTrackFrame
    from utils.nusc_utils import filter_bboxes_with_nms

    if ctx.upstream is None:
        raise ValueError("track adapter mctrack requires --upstream detect run")

    detections = read_detections(
        ctx.upstream / ctx.dataset.dataset / ctx.drive.drive_id / DETECTIONS_FILE
    )
    classes = load_classes()
    by_timestamp: dict[int, list] = {}
    for detection in detections:
        by_timestamp.setdefault(int(detection.timestamp_ns), []).append(detection)

    ordered = sorted(ctx.frames, key=lambda item: item.frame.timestamp_ns)
    stamps = np.asarray([item.frame.timestamp_ns for item in ordered], dtype=np.int64)
    cfg = copy.deepcopy(ctx.config)
    if len(stamps) > 1:
        # Mean rate seeds the filters; per-frame dt below overrides it.
        cfg["FRAME_RATE"] = float(len(stamps) - 1) * 1e9 / float(stamps[-1] - stamps[0])
    else:
        cfg["FRAME_RATE"] = float(cfg.get("FRAME_RATE", 1.0))

    tracker = Base3DTracker(cfg)

    input_score = cfg["THRESHOLD"]["INPUT_SCORE"][cfg["TRACKING_MODE"]]
    category_number = cfg["CATEGORY_MAP_TO_NUMBER"]
    nuscenes_to_internal = {name: internal for internal, name in classes["nuscenes"].items()}

    rows: list[Track] = []
    embedding_rows: list[np.ndarray] = []
    embedding_timestamps: list[int] = []
    embedding_track_ids: list[int] = []

    for frame_id, item in enumerate(ordered):
        frame = item.frame
        if frame_id == 0:
            dt = 1.0 / float(cfg["FRAME_RATE"])
        else:
            dt = (frame.timestamp_ns - ordered[frame_id - 1].frame.timestamp_ns) * 1e-9
            if dt > 1.0 and ctx.dataset.dataset == "kradar":
                # Fresh tracker across K-Radar's pauses over 1 s; ids keep counting up.
                previous = tracker
                tracker = Base3DTracker(cfg)
                tracker.track_id_counter = previous.track_id_counter
        dets = [
            det
            for det in by_timestamp.get(int(frame.timestamp_ns), [])
            if classes["nuscenes"][det.cls] in category_number
            and det.score > input_score[category_number[classes["nuscenes"][det.cls]]]
        ]
        exported = export_frame(frame_id, frame, dets, classes=classes)
        bbox_dicts = exported["bboxes"]
        for bbox_dict in bbox_dicts:
            bbox_dict["dt"] = dt
            bbox_dict["timestamp"] = exported["timestamp"]
        if bbox_dicts:
            ids_by_dict = {id(bbox): det.det_id for bbox, det in zip(bbox_dicts, dets)}
            bbox_dicts = filter_bboxes_with_nms(bbox_dicts, cfg)

        mctrack_frame = MCTrackFrame(
            frame_id=exported["frame_id"],
            timestamp=exported["timestamp"],
            transform_matrix=exported["transform_matrix"],
        )
        for bbox_dict in bbox_dicts:
            bbox = BBox(exported["frame_id"], bbox_dict)
            bbox.det_id = ids_by_dict[id(bbox_dict)]
            mctrack_frame.bboxes.append(bbox)

        outputs = tracker.track_single_frame(mctrack_frame)
        for track_id, bbox in sorted(outputs.items()):
            traj = tracker.all_trajs[track_id]
            fusion = np.asarray(bbox.global_xyz_lwh_yaw_fusion, dtype=np.float64)
            center = np.asarray([fusion[0], fusion[1], bbox.global_xyz[2]], dtype=np.float64)
            size = np.asarray(getattr(bbox, "lwh_fusion", bbox.lwh), dtype=np.float32)
            yaw = wrap_yaw(float(getattr(bbox, "global_yaw_fusion", bbox.global_yaw)))
            velocity = np.asarray(
                getattr(bbox, "global_velocity_fusion", bbox.global_velocity),
                dtype=np.float32,
            )
            pose_state = _filter_state(traj.kalman_filter_pose)
            yaw_state = _filter_state(traj.kalman_filter_yaw)
            size_state = _filter_state(traj.kalman_filter_size)
            pose_cov = _filter_cov_diag(traj.kalman_filter_pose)
            yaw_cov = _filter_cov_diag(traj.kalman_filter_yaw)
            size_cov = _filter_cov_diag(traj.kalman_filter_size)
            kf_cov_diag = np.concatenate([pose_cov[:4], yaw_cov[:2]])

            rows.append(
                Track(
                    timestamp_ns=int(frame.timestamp_ns),
                    frame_idx=int(frame.frame_idx),
                    track_id=int(track_id),
                    det_id=None if bbox.is_fake else getattr(bbox, "det_id", None),
                    cls=nuscenes_to_internal[bbox.category],
                    score=float(bbox.det_score),
                    center_enu=center,
                    size_lwh=size,
                    yaw_enu=yaw,
                    vel_enu=velocity,
                    age=int(frame_id - traj.first_updated_frame),
                    hits=int(traj.track_length),
                    misses=int(traj.unmatch_length),
                    kf_cov_diag=[float(v) for v in kf_cov_diag],
                )
            )
            embedding_rows.append(
                np.concatenate(
                    [pose_state, yaw_state, size_state, pose_cov, yaw_cov, size_cov]
                ).astype(np.float32)
            )
            embedding_timestamps.append(int(frame.timestamp_ns))
            embedding_track_ids.append(int(track_id))

    write_tracks(ctx.out_dir / "tracks.parquet", rows)
    array = (
        np.stack(embedding_rows).astype(np.float32)
        if embedding_rows
        else np.zeros((0, 20), dtype=np.float32)
    )
    write_embedding(
        ctx.out_dir,
        KF_EMBEDDING_NAME,
        Embedding(
            array=array,
            timestamp_ns=np.asarray(embedding_timestamps, dtype=np.int64),
            track_id=np.asarray(embedding_track_ids, dtype=np.int64),
        ),
    )
