"""Gate 7: exporter schemas for MCTrack, DONUT/Argoverse 2 and BEVFusion."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from snowblind.data.cadc import load_drive
from snowblind.data.classes import IGNORE, load_classes
from snowblind.data.geometry import invert, transform_points, wrap_yaw, yaw_of
from snowblind.detect.bevfusion.view import build_views
from snowblind.predict.av2.scenario import (
    AV2_SCHEMA,
    build_scenario,
    scenario_id_for,
    write_scenarios,
)
from snowblind.track.mctrack.baseversion import export_baseversion

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CADC_DRIVE = "2019_02_27/0027"
CLEAR_DRIVE = "2018_04_02/0070"

# Upstream schema: MCTrack preprocess/convert_nuscenes.py (`scene_data`,
# `convert_baseversion_bboxes`, `load_camera_info`) and tracker/bbox.py.
MCTRACK_FRAME_KEYS = {
    "frame_id",
    "cur_sample_token",
    "timestamp",
    "bboxes",
    "transform_matrix",
}
MCTRACK_BBOX_KEYS = {
    "detection_score",
    "category",
    "global_xyz",
    "global_orientation",
    "global_yaw",
    "lwh",
    "global_velocity",
    "global_acceleration",
    "bbox_image",
}
MCTRACK_TRANSFORM_KEYS = {
    "global2ego",
    "ego2lidar",
    "global2lidar",
    "cameras_transform_matrix",
}
MCTRACK_CAMERA_KEYS = {
    "image_shape",
    "ego2camera",
    "camera2image",
    "lidar2camera",
    "camera_token",
    "camera_path",
}

# Upstream schema: DONUT datasets/argoverse_v2_dataset.py (get_agent_features,
# get_scenario_id, get_city) reads these columns from scenario_*.parquet.
AV2_COLUMNS = [
    "observed",
    "track_id",
    "object_type",
    "object_category",
    "timestep",
    "position_x",
    "position_y",
    "heading",
    "velocity_x",
    "velocity_y",
    "scenario_id",
    "start_timestamp",
    "end_timestamp",
    "num_timestamps",
    "focal_track_id",
    "city",
]
# Upstream DONUT datasets/argoverse_v2_dataset.py `_agent_types`.
DONUT_AGENT_TYPES = {
    "vehicle",
    "pedestrian",
    "motorcyclist",
    "cyclist",
    "bus",
    "static",
    "background",
    "construction",
    "riderless_bicycle",
    "unknown",
}


def test_mctrack_export_matches_baseversion_schema():
    drive, labeled = load_drive(FIXTURES, "cadc", CADC_DRIVE, part="labeled")
    config = load_classes()

    exported = export_baseversion(drive, labeled)
    assert list(exported) == [drive.drive_id]
    scene = exported[drive.drive_id]
    assert len(scene) == len(labeled) == 3

    for frame_record, frame_record_out in zip(labeled, scene):
        assert set(frame_record_out) == MCTRACK_FRAME_KEYS
        assert isinstance(frame_record_out["frame_id"], int)
        assert isinstance(frame_record_out["cur_sample_token"], str)
        assert isinstance(frame_record_out["timestamp"], int)
        assert frame_record_out["timestamp"] == round(frame_record.timestamp_ns / 1000)

        transforms = frame_record_out["transform_matrix"]
        assert set(transforms) == MCTRACK_TRANSFORM_KEYS
        assert np.allclose(transforms["global2ego"], invert(frame_record.T_enu_lidar))
        assert np.allclose(transforms["ego2lidar"], np.eye(4))
        assert np.allclose(transforms["global2lidar"], transforms["global2ego"])
        for matrix in ("global2ego", "ego2lidar", "global2lidar"):
            assert np.asarray(transforms[matrix]).shape == (4, 4)

        cameras = transforms["cameras_transform_matrix"]
        assert set(cameras) == {cam.name for cam in drive.calib.cameras}
        for cam, path in zip(drive.calib.cameras, frame_record.camera_paths):
            entry = cameras[cam.name]
            assert set(entry) == MCTRACK_CAMERA_KEYS
            assert entry["image_shape"] == [cam.image_width, cam.image_height]
            assert np.asarray(entry["ego2camera"]).shape == (4, 4)
            assert np.asarray(entry["camera2image"]).shape == (4, 4)
            assert np.allclose(np.asarray(entry["camera2image"])[:3, :3], cam.camera_matrix)
            assert np.allclose(entry["lidar2camera"], cam.T_cam_lidar)
            assert entry["camera_path"] == path

        expected_boxes = [box for box in frame_record.boxes if box.cls != IGNORE]
        assert len(frame_record_out["bboxes"]) == len(expected_boxes)
        for box, bbox in zip(expected_boxes, frame_record_out["bboxes"]):
            assert set(bbox) == MCTRACK_BBOX_KEYS
            assert isinstance(bbox["detection_score"], float)
            assert bbox["category"] == config["nuscenes"][box.cls]
            assert np.allclose(bbox["global_xyz"], box.center_enu)
            assert np.allclose(bbox["lwh"], box.size)
            assert bbox["global_yaw"] == wrap_yaw(float(box.yaw_enu))
            half = bbox["global_yaw"] / 2
            assert np.allclose(
                bbox["global_orientation"],
                [np.cos(half), 0.0, 0.0, np.sin(half)],
            )
            assert len(bbox["global_velocity"]) == 2
            assert len(bbox["global_acceleration"]) == 2
            assert all(np.isfinite(bbox["global_velocity"] + bbox["global_acceleration"]))
            assert set(bbox["bbox_image"]) == {"camera_type", "x1y1x2y2"}
            assert len(bbox["bbox_image"]["x1y1x2y2"]) == 4

    # Central-difference velocity of a track seen in all three frames.
    track_ids = [set(b.track_id for b in f.boxes if b.cls != IGNORE) for f in labeled]
    common = sorted(track_ids[0] & track_ids[1] & track_ids[2])
    assert common
    track_id = common[0]
    centers = []
    for frame_record in labeled:
        box = next(b for b in frame_record.boxes if b.track_id == track_id)
        centers.append(box.center_enu[:2])
    dt = (labeled[2].timestamp_ns - labeled[0].timestamp_ns) * 1e-9
    expected_velocity = (centers[2] - centers[0]) / dt
    middle_bbox = next(b for b in scene[1]["bboxes"] if b["global_xyz"][:2] == centers[1].tolist())
    assert np.allclose(middle_bbox["global_velocity"], expected_velocity, atol=1e-6)


def test_av2_scenario_matches_donut_schema_and_resampling(tmp_path):
    drive, raw = load_drive(FIXTURES, "cadc", CADC_DRIVE, part="raw")
    _, labeled = load_drive(FIXTURES, "cadc", CADC_DRIVE, part="labeled")
    config = load_classes()
    anchor = labeled[1]
    scenario_id = scenario_id_for(drive.drive_id, anchor)

    rows = build_scenario(raw, anchor, scenario_id, config)
    assert rows
    scenario_ids = {row["scenario_id"] for row in rows}
    cities = {row["city"] for row in rows}
    assert scenario_ids == {scenario_id}
    assert len(cities) == 1

    table = pa.Table.from_pylist(rows, schema=AV2_SCHEMA)
    assert table.schema.names == AV2_COLUMNS
    types = dict(zip(table.schema.names, table.schema.types))
    for name in ("scenario_id", "city", "track_id", "object_type"):
        assert types[name].equals(AV2_SCHEMA.field(name).type)
    for name in ("timestep", "object_category"):
        assert types[name].equals(AV2_SCHEMA.field(name).type)
    for name in ("position_x", "position_y", "heading", "velocity_x", "velocity_y"):
        assert types[name].equals(AV2_SCHEMA.field(name).type)
    for name in ("start_timestamp", "end_timestamp", "num_timestamps"):
        assert types[name].equals(AV2_SCHEMA.field(name).type)
    assert types["observed"].equals(AV2_SCHEMA.field("observed").type)
    for name in ("focal_track_id",):
        assert types[name].equals(AV2_SCHEMA.field(name).type)

    assert all(0 <= row["timestep"] <= 109 for row in rows)
    assert all(row["object_type"] in DONUT_AGENT_TYPES for row in rows)
    track_ids = {row["track_id"] for row in rows}
    assert "AV" in track_ids

    # AV track timestep 49 is the anchor frame's ego pose.
    av_rows = {row["timestep"]: row for row in rows if row["track_id"] == "AV"}
    assert 49 in av_rows
    assert np.allclose(
        [av_rows[49]["position_x"], av_rows[49]["position_y"]],
        anchor.T_enu_lidar[:3, 3][:2],
        atol=1e-6,
    )
    assert abs(wrap_yaw(av_rows[49]["heading"] - yaw_of(anchor.T_enu_lidar))) < 1e-6

    # Object types come from classes.yaml; moving agents are scored and the
    # track nearest to the ego at the anchor is focal.
    by_id = {box.track_id: box for frame_record in labeled for box in frame_record.boxes}
    moving_ids = {
        row["track_id"]
        for row in rows
        if row["track_id"] != "AV" and row["object_category"] >= 2
    }
    ego_xy = anchor.T_enu_lidar[:2, 3]
    distances = {
        box.track_id: float(
            np.linalg.norm(box.center_enu[:2] - ego_xy)
        )
        for box in anchor.boxes
        if box.cls != IGNORE and not box.stationary
    }
    focal_id = min(distances, key=distances.get)
    for row in rows:
        assert row["observed"] == (row["timestep"] < 50)
        if row["track_id"] == "AV":
            assert row["object_category"] == 1
            continue
        assert row["object_type"] in DONUT_AGENT_TYPES
        box = by_id[row["track_id"]]
        av2_class = config["argoverse2"][box.cls]
        assert row["object_type"] in ("vehicle", "bus", "pedestrian", "cyclist")
        if row["track_id"] == focal_id:
            assert row["object_category"] == 3
        elif row["track_id"] in moving_ids:
            assert row["object_category"] == 2
        else:
            assert row["object_category"] == 1
        assert row["focal_track_id"] == focal_id
        if av2_class in ("CAR", "TRUCK"):
            assert row["object_type"] == "vehicle"

    # A track observed at labeled[1] and labeled[2] is resampled onto the 10 Hz
    # grid (0.1 s steps anchored at anchor.timestamp_ns) by timestamp.
    anchor_ids = {b.track_id for b in labeled[1].boxes if b.cls != IGNORE}
    next_ids = {b.track_id for b in labeled[2].boxes if b.cls != IGNORE}
    shared = sorted(anchor_ids & next_ids)
    assert shared
    track_id = shared[0]
    box_a = next(b for b in labeled[1].boxes if b.track_id == track_id)
    box_b = next(b for b in labeled[2].boxes if b.track_id == track_id)
    track_rows = {r["timestep"]: r for r in rows if r["track_id"] == track_id}
    assert 49 in track_rows
    # Labeled spacing is measured (~0.2999 s), so the grid point at +0.3 s can
    # fall just past the next observation and is not extrapolated.
    dt_ns = labeled[2].timestamp_ns - labeled[1].timestamp_ns
    last_step = 49 + dt_ns // 100_000_000
    assert max(track_rows) == last_step
    assert min(track_rows) <= 47 <= last_step
    assert np.allclose(
        [track_rows[49]["position_x"], track_rows[49]["position_y"]],
        box_a.center_enu[:2],
        atol=1e-6,
    )
    grid_ns = labeled[1].timestamp_ns + (last_step - 49) * 100_000_000
    fraction = (grid_ns - labeled[1].timestamp_ns) / dt_ns
    expected_pos = box_a.center_enu[:2] + fraction * (
        box_b.center_enu[:2] - box_a.center_enu[:2]
    )
    assert np.allclose(
        [track_rows[last_step]["position_x"], track_rows[last_step]["position_y"]],
        expected_pos,
        atol=1e-6,
    )
    expected_v = (box_b.center_enu[:2] - box_a.center_enu[:2]) / (dt_ns * 1e-9)
    assert np.allclose(
        [track_rows[50]["velocity_x"], track_rows[50]["velocity_y"]],
        expected_v,
        atol=1e-2,
    )

    paths = write_scenarios(tmp_path, drive, raw, [anchor], config)
    assert paths == [tmp_path / scenario_id / f"scenario_{scenario_id}.parquet"]
    written = pq.read_table(paths[0])
    assert written.schema.names == AV2_COLUMNS
    assert written.num_rows == len(rows)


def test_bevfusion_input_from_raw_and_labeled_frames():
    assert "torch" not in sys.modules

    drive, raw = load_drive(FIXTURES, "cadc", CADC_DRIVE, part="raw")
    _, labeled = load_drive(FIXTURES, "cadc", CADC_DRIVE, part="labeled")
    views = build_views(drive, raw, labeled)
    assert len(views) == len(labeled) == 3
    labeled_by_ts = {f.timestamp_ns: f for f in labeled}
    raw_by_ts = {f.timestamp_ns: f for f in raw}

    for view in views:
        frame_record = labeled_by_ts[view.timestamp_ns]
        assert view.lidar_path == frame_record.lidar_path
        assert view.frame_idx == frame_record.frame_idx
        assert len(view.boxes) == len(frame_record.boxes)
        assert len(view.cameras) == 8
        for cam_view, cam, path in zip(
            view.cameras, drive.calib.cameras, frame_record.camera_paths
        ):
            assert cam_view.name == cam.name
            assert cam_view.path == path
            assert cam_view.image_width == cam.image_width
            assert cam_view.image_height == cam.image_height
            assert np.allclose(cam_view.camera_matrix, cam.camera_matrix)
            assert np.allclose(cam_view.distortion_coefficients, cam.distortion_coefficients)
            assert np.allclose(cam_view.T_cam_lidar, cam.T_cam_lidar)

        ordered_raw = sorted(raw, key=lambda f: f.timestamp_ns)
        current_pos = next(
            i for i, f in enumerate(ordered_raw) if f.timestamp_ns == view.timestamp_ns
        )
        expected_past = ordered_raw[max(0, current_pos - 9):current_pos]
        assert [s.timestamp_ns for s in view.sweeps] == [f.timestamp_ns for f in expected_past]
        for sweep in view.sweeps:
            past = raw_by_ts[sweep.timestamp_ns]
            assert sweep.lidar_path == past.lidar_path
            expected = invert(frame_record.T_enu_lidar) @ past.T_enu_lidar
            assert np.allclose(sweep.T_lidar_now_lidar_past, expected)
            # Sweep transform maps past lidar points into the current lidar frame.
            point_past = np.array([[1.0, 2.0, -0.5]])
            in_current = transform_points(sweep.T_lidar_now_lidar_past, point_past)
            in_past_enu = transform_points(past.T_enu_lidar, point_past)
            in_current_enu = transform_points(frame_record.T_enu_lidar, in_current)
            assert np.allclose(in_past_enu, in_current_enu)

    # Configurable sweep window on the 15-frame CADC-clear raw sequence.
    clear_drive, clear_raw = load_drive(FIXTURES, "cadc_clear", CLEAR_DRIVE, part="raw")
    _, clear_labeled = load_drive(FIXTURES, "cadc_clear", CLEAR_DRIVE, part="labeled")
    views9 = build_views(clear_drive, clear_raw, clear_labeled)
    views3 = build_views(clear_drive, clear_raw, clear_labeled, num_sweeps=3)
    assert max(len(v.sweeps) for v in views9) == 9
    assert max(len(v.sweeps) for v in views3) == 3
    assert len(views9) == len(clear_labeled) == 11
