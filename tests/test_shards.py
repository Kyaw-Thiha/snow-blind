"""Gate 5: pack a fixture drive into shards, unpack them, and verify records and files."""

import hashlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from snowblind.data import cadc, shards
from snowblind.data.records import read_tables

FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures"
DATASET = "cadc"
DRIVE_ID = "2019_02_27/0027"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_same_records(drives_a, frames_a, drives_b, frames_b, part):
    assert len(drives_a) == len(drives_b) == 1
    drive_a, drive_b = drives_a[0], drives_b[0]
    assert drive_a.dataset == drive_b.dataset
    assert drive_a.drive_id == drive_b.drive_id
    assert drive_a.split == drive_b.split
    assert drive_a.snowfall_level == drive_b.snowfall_level
    assert drive_a.road_snow_cover == drive_b.road_snow_cover
    assert drive_a.paired_drive_ids == drive_b.paired_drive_ids
    np.testing.assert_array_equal(drive_a.enu_origin, drive_b.enu_origin)
    np.testing.assert_array_equal(drive_a.calib.T_imu_lidar, drive_b.calib.T_imu_lidar)
    assert len(drive_a.calib.cameras) == len(drive_b.calib.cameras)
    for cam_a, cam_b in zip(drive_a.calib.cameras, drive_b.calib.cameras):
        assert cam_a.name == cam_b.name
        assert cam_a.image_width == cam_b.image_width
        assert cam_a.image_height == cam_b.image_height
        np.testing.assert_array_equal(cam_a.camera_matrix, cam_b.camera_matrix)
        np.testing.assert_array_equal(
            cam_a.distortion_coefficients, cam_b.distortion_coefficients
        )
        np.testing.assert_array_equal(cam_a.T_cam_lidar, cam_b.T_cam_lidar)

    assert len(frames_a) == len(frames_b) > 0
    for fa, fb in zip(frames_a, frames_b):
        assert fa.drive_id == fb.drive_id
        assert fa.frame_idx == fb.frame_idx
        assert fa.timestamp_ns == fb.timestamp_ns
        assert fa.is_labeled == fb.is_labeled
        assert fa.labeled_idx == fb.labeled_idx
        np.testing.assert_array_equal(fa.T_enu_lidar, fb.T_enu_lidar)
        assert fa.lidar_path == fb.lidar_path
        if part == "labeled":
            expected_cameras = [
                shards._shard_camera_path(path) for path in fa.camera_paths
            ]
            assert fb.camera_paths == expected_cameras
        else:
            assert fb.camera_paths == []
        assert len(fa.boxes) == len(fb.boxes)
        for ba, bb in zip(fa.boxes, fb.boxes):
            assert ba.track_id == bb.track_id
            assert ba.cls == bb.cls
            assert ba.raw_label == bb.raw_label
            np.testing.assert_array_equal(ba.center_lidar, bb.center_lidar)
            np.testing.assert_array_equal(ba.size, bb.size)
            assert ba.yaw_lidar == bb.yaw_lidar
            np.testing.assert_array_equal(ba.center_enu, bb.center_enu)
            assert ba.yaw_enu == bb.yaw_enu
            assert ba.stationary == bb.stationary
            assert ba.points_count == bb.points_count


def _assert_members_on_disk(manifest, dest_root):
    for entry in manifest["members"]:
        path = dest_root / entry["path"]
        assert path.is_file(), entry["path"]
        assert path.stat().st_size == entry["size"]
        assert _sha256(path) == entry["sha256"]


def test_shard_round_trip(tmp_path):
    drive, frames = cadc.load_drive(FIXTURE_ROOT, DATASET, DRIVE_ID, part="labeled")

    # labeled: lidar, camera JPEGs and the three record tables.
    labeled_dir = tmp_path / "labeled"
    packed = shards.pack_shard(
        FIXTURE_ROOT, DATASET, DRIVE_ID, "labeled", labeled_dir / "labeled.tar", [drive], frames=frames
    )
    assert packed["manifest"]["tar_key"] == shards.shard_key(DATASET, "labeled", DRIVE_ID)
    assert packed["manifest"]["tar_key"] == "snowblind/v1/cadc/labeled/2019_02_27/0027.tar"
    assert packed["size"] == (labeled_dir / "labeled.tar").stat().st_size
    assert packed["sha256"] == _sha256(labeled_dir / "labeled.tar")
    assert shards.read_manifest(labeled_dir / "labeled.tar") == packed["manifest"]

    labeled_root = tmp_path / "unpacked_labeled"
    manifest = shards.unpack_shard(labeled_dir / "labeled.tar", labeled_root)
    assert manifest == packed["manifest"]
    _assert_members_on_disk(manifest, labeled_root)

    records_dir = labeled_root / manifest["records_dir"]
    unpacked_drives, unpacked_frames = read_tables(records_dir)
    _assert_same_records([drive], frames, unpacked_drives, unpacked_frames, "labeled")

    for original_frame, frame in zip(frames, unpacked_frames):
        source = FIXTURE_ROOT / original_frame.lidar_path
        shard_file = labeled_root / frame.lidar_path
        assert _sha256(source) == _sha256(shard_file)
        np.testing.assert_array_equal(
            np.fromfile(source, dtype=np.float32), np.fromfile(shard_file, dtype=np.float32)
        )
    camera_entries = [
        entry["path"] for entry in manifest["members"] if entry["path"].endswith(".jpg")
    ]
    assert camera_entries
    for path in camera_entries:
        with Image.open(labeled_root / path) as image:
            assert image.format == "JPEG"
            assert max(image.size) <= shards.CAMERA_LONG_SIDE
    source_camera = frames[0].camera_paths[0]
    assert source_camera.endswith(".png") and (FIXTURE_ROOT / source_camera).is_file()
    assert (labeled_root / shards._shard_camera_path(source_camera)).is_file()

    # raw_lidar: raw-frame corrected lidar and the tables.
    raw_drive, raw_frames = cadc.load_drive(FIXTURE_ROOT, DATASET, DRIVE_ID, part="raw")
    raw_path = tmp_path / "raw_lidar.tar"
    shards.pack_shard(
        FIXTURE_ROOT, DATASET, DRIVE_ID, "raw_lidar", raw_path, [raw_drive], frames=raw_frames
    )
    raw_root = tmp_path / "unpacked_raw_lidar"
    raw_manifest = shards.unpack_shard(raw_path, raw_root)
    _assert_members_on_disk(raw_manifest, raw_root)
    raw_drives, raw_unpacked = read_tables(raw_root / raw_manifest["records_dir"])
    _assert_same_records([raw_drive], raw_frames, raw_drives, raw_unpacked, "raw_lidar")
    assert all(
        not entry["path"].endswith((".png", ".jpg"))
        for entry in raw_manifest["members"]
    )
    for original_frame, frame in zip(raw_frames, raw_unpacked):
        np.testing.assert_array_equal(
            np.fromfile(FIXTURE_ROOT / original_frame.lidar_path, dtype=np.float32),
            np.fromfile(raw_root / frame.lidar_path, dtype=np.float32),
        )

    # raw_poses: raw Novatel rows converted to ENU poses.
    poses = shards.novatel_poses(
        FIXTURE_ROOT, DATASET, DRIVE_ID, drive.enu_origin, drive.calib.T_imu_lidar
    )
    assert poses.num_rows > 0
    poses_path = tmp_path / "raw_poses.tar"
    shards.pack_shard(
        FIXTURE_ROOT, DATASET, DRIVE_ID, "raw_poses", poses_path, [drive], poses=poses
    )
    poses_root = tmp_path / "unpacked_raw_poses"
    poses_manifest = shards.unpack_shard(poses_path, poses_root)
    _assert_members_on_disk(poses_manifest, poses_root)
    restored = pq.read_table(poses_root / poses_manifest["records_dir"] / "poses.parquet")
    assert restored.to_pylist() == poses.to_pylist()
    pose_drives = pq.read_table(poses_root / poses_manifest["records_dir"] / "drives.parquet")
    np.testing.assert_array_equal(pose_drives.to_pylist()[0]["enu_origin"], drive.enu_origin)
