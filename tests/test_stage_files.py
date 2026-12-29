"""Gate 8: stage files and embedding index round trip with exact data and dtypes."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from snowblind import run_one_stage
from snowblind.data import cadc
from snowblind.data.classes import IGNORE, load_classes
from snowblind.data.dataset import SnowblindDataset
from snowblind.data.geometry import invert
from snowblind.data.splits import load_split_entries
from snowblind.detect import base as detect_base
from snowblind.predict import base as predict_base
from snowblind.run_detect_track_predict import REGISTRY
from snowblind.track import base as track_base

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
CADC_DRIVE = "2019_02_27/0027"
CLEAR_DRIVE = "2018_04_02/0070"


def _assert_arrays_equal(left: np.ndarray, right: np.ndarray) -> None:
    assert isinstance(left, np.ndarray) and isinstance(right, np.ndarray)
    assert left.dtype == right.dtype
    np.testing.assert_array_equal(left, right)


def _detection(det_id: int, frame_idx: int) -> detect_base.Detection:
    return detect_base.Detection(
        timestamp_ns=1_550_000_000_000_000_000 + frame_idx * 300_000_000,
        frame_idx=frame_idx,
        det_id=det_id,
        cls="Car",
        cls_src="car",
        score=0.5,
        center_enu=np.array([1.5 + det_id, -2.25, 0.125], dtype=np.float64),
        size_lwh=np.array([4.5, 1.75, 1.5], dtype=np.float32),
        yaw_enu=0.75,
        vel_enu=np.array([1.25, -0.5], dtype=np.float32),
        center_lidar=np.array([3.0, 0.5, -1.5], dtype=np.float32),
        yaw_lidar=-1.0,
    )


def _track(track_id: int, det_id: int | None) -> track_base.Track:
    return track_base.Track(
        timestamp_ns=1_550_000_000_000_000_000 + track_id * 300_000_000,
        frame_idx=track_id,
        track_id=track_id,
        det_id=det_id,
        cls="Truck",
        score=0.75,
        center_enu=np.array([-4.0, 8.5, 0.25], dtype=np.float64),
        size_lwh=np.array([8.0, 2.5, 3.25], dtype=np.float32),
        yaw_enu=-0.5,
        vel_enu=np.array([0.25, 2.5], dtype=np.float32),
        age=1,
        hits=2,
        misses=0,
        kf_cov_diag=[0.5, 0.25, 0.0, 1.0, 0.125, 0.0],
    )


def _forecast(track_id: int, steps: int) -> predict_base.Forecast:
    xy = np.array(
        [[1.25 + i, -2.5 * i] for i in range(steps)], dtype=np.float64
    ).reshape(steps, 2)
    t_offset = np.array([1.5 * i for i in range(steps)], dtype=np.float32)
    return predict_base.Forecast(
        anchor_ns=1_550_000_000_000_000_000,
        track_id=track_id,
        mode=1,
        prob=0.5,
        xy_enu=xy,
        t_offset_s=t_offset,
    )


def test_detections_round_trip(tmp_path):
    detections = [_detection(1, 0), _detection(2, 1)]
    path = tmp_path / "detections.parquet"
    detect_base.write_detections(path, detections)

    table = pq.read_table(path)
    assert table.schema.equals(detect_base.DETECTIONS_SCHEMA)
    types = {field.name: field.type for field in table.schema}
    assert types == {
        "timestamp_ns": pa.int64(),
        "frame_idx": pa.int32(),
        "det_id": pa.int64(),
        "cls": pa.string(),
        "cls_src": pa.string(),
        "score": pa.float32(),
        "center_enu": pa.list_(pa.float64(), 3),
        "size_lwh": pa.list_(pa.float32(), 3),
        "yaw_enu": pa.float32(),
        "vel_enu": pa.list_(pa.float32(), 2),
        "center_lidar": pa.list_(pa.float32(), 3),
        "yaw_lidar": pa.float32(),
    }

    restored = detect_base.read_detections(path)
    assert len(restored) == len(detections)
    for before, after in zip(detections, restored):
        assert type(after) is detect_base.Detection
        assert before.timestamp_ns == after.timestamp_ns
        assert before.frame_idx == after.frame_idx
        assert before.det_id == after.det_id
        assert before.cls == after.cls
        assert before.cls_src == after.cls_src
        assert before.score == after.score
        assert before.yaw_enu == after.yaw_enu
        assert before.yaw_lidar == after.yaw_lidar
        _assert_arrays_equal(before.center_enu, after.center_enu)
        _assert_arrays_equal(before.size_lwh, after.size_lwh)
        _assert_arrays_equal(before.vel_enu, after.vel_enu)
        _assert_arrays_equal(before.center_lidar, after.center_lidar)


def test_tracks_round_trip(tmp_path):
    tracks = [_track(1, 5), _track(2, None)]
    path = tmp_path / "tracks.parquet"
    track_base.write_tracks(path, tracks)

    table = pq.read_table(path)
    assert table.schema.equals(track_base.TRACKS_SCHEMA)
    types = {field.name: field.type for field in table.schema}
    assert types == {
        "timestamp_ns": pa.int64(),
        "frame_idx": pa.int32(),
        "track_id": pa.int64(),
        "det_id": pa.int64(),
        "cls": pa.string(),
        "score": pa.float32(),
        "center_enu": pa.list_(pa.float64(), 3),
        "size_lwh": pa.list_(pa.float32(), 3),
        "yaw_enu": pa.float32(),
        "vel_enu": pa.list_(pa.float32(), 2),
        "age": pa.int32(),
        "hits": pa.int32(),
        "misses": pa.int32(),
        "kf_cov_diag": pa.list_(pa.float32()),
    }

    restored = track_base.read_tracks(path)
    assert len(restored) == len(tracks)
    for before, after in zip(tracks, restored):
        assert type(after) is track_base.Track
        assert before.timestamp_ns == after.timestamp_ns
        assert before.frame_idx == after.frame_idx
        assert before.track_id == after.track_id
        assert before.det_id == after.det_id
        assert before.cls == after.cls
        assert before.score == after.score
        assert before.yaw_enu == after.yaw_enu
        assert before.age == after.age
        assert before.hits == after.hits
        assert before.misses == after.misses
        assert before.kf_cov_diag == after.kf_cov_diag
        _assert_arrays_equal(before.center_enu, after.center_enu)
        _assert_arrays_equal(before.size_lwh, after.size_lwh)
        _assert_arrays_equal(before.vel_enu, after.vel_enu)
    assert restored[1].det_id is None


def test_forecasts_round_trip(tmp_path):
    forecasts = [_forecast(7, 3), _forecast(8, 2)]
    path = tmp_path / "forecasts.parquet"
    predict_base.write_forecasts(path, forecasts)

    table = pq.read_table(path)
    assert table.schema.equals(predict_base.FORECASTS_SCHEMA)
    types = {field.name: field.type for field in table.schema}
    assert types == {
        "anchor_ns": pa.int64(),
        "track_id": pa.int64(),
        "mode": pa.int8(),
        "prob": pa.float32(),
        "xy_enu": pa.list_(pa.list_(pa.float64(), 2)),
        "t_offset_s": pa.list_(pa.float32()),
    }

    restored = predict_base.read_forecasts(path)
    assert len(restored) == len(forecasts)
    for before, after in zip(forecasts, restored):
        assert type(after) is predict_base.Forecast
        assert before.anchor_ns == after.anchor_ns
        assert before.track_id == after.track_id
        assert before.mode == after.mode
        assert before.prob == after.prob
        _assert_arrays_equal(before.xy_enu, after.xy_enu)
        _assert_arrays_equal(before.t_offset_s, after.t_offset_s)


def test_embedding_index_round_trip(tmp_path):
    detect_dir = tmp_path / "detect"
    pooled = detect_base.Embedding(
        array=np.arange(8, dtype=np.float32).reshape(2, 4),
        timestamp_ns=np.array([10, 20], dtype=np.int64),
        det_id=np.array([1, 2], dtype=np.int64),
    )
    detect_base.write_embedding(detect_dir, "bev_pooled", pooled)
    sparse = detect_base.Embedding(
        array=np.arange(18, dtype=np.float16).reshape(1, 2, 3, 3),
        timestamp_ns=np.array([10], dtype=np.int64),
        det_id=np.array([1], dtype=np.int64),
    )
    detect_base.write_embedding(detect_dir, "bev_ds4", sparse)
    index_table = pq.read_table(
        detect_dir / "emb" / "bev_pooled_index.parquet"
    )
    assert index_table.schema.names == ["timestamp_ns", "det_id"]
    assert index_table.schema.field("timestamp_ns").type == pa.int64()
    assert index_table.schema.field("det_id").type == pa.int64()
    restored_pooled = detect_base.read_embedding(detect_dir, "bev_pooled")
    _assert_arrays_equal(pooled.array, restored_pooled.array)
    _assert_arrays_equal(pooled.timestamp_ns, restored_pooled.timestamp_ns)
    _assert_arrays_equal(pooled.det_id, restored_pooled.det_id)
    restored_sparse = detect_base.read_embedding(detect_dir, "bev_ds4")
    _assert_arrays_equal(sparse.array, restored_sparse.array)
    assert restored_sparse.array.dtype == np.float16

    track_dir = tmp_path / "track"
    track_emb = track_base.Embedding(
        array=np.arange(6, dtype=np.float32).reshape(2, 3),
        timestamp_ns=np.array([30, 40], dtype=np.int64),
        track_id=np.array([5, 6], dtype=np.int64),
    )
    track_base.write_embedding(track_dir, "track_kf", track_emb)
    track_table = pq.read_table(track_dir / "emb" / "track_kf_index.parquet")
    assert track_table.schema.names == ["timestamp_ns", "track_id"]
    assert track_table.schema.field("track_id").type == pa.int64()
    restored_track = track_base.read_embedding(track_dir, "track_kf")
    _assert_arrays_equal(track_emb.array, restored_track.array)
    _assert_arrays_equal(track_emb.timestamp_ns, restored_track.timestamp_ns)
    _assert_arrays_equal(track_emb.track_id, restored_track.track_id)

    predict_dir = tmp_path / "predict"
    agent_emb = predict_base.Embedding(
        array=np.arange(10, dtype=np.float32).reshape(2, 5),
        timestamp_ns=np.array([50, 60], dtype=np.int64),
        track_id=np.array([7, 8], dtype=np.int64),
    )
    predict_base.write_embedding(predict_dir, "agent_feat", agent_emb)
    predict_table = pq.read_table(
        predict_dir / "emb" / "agent_feat_index.parquet"
    )
    assert predict_table.schema.names == ["timestamp_ns", "track_id"]
    assert predict_table.schema.field("track_id").type == pa.int64()
    restored_agent = predict_base.read_embedding(predict_dir, "agent_feat")
    _assert_arrays_equal(agent_emb.array, restored_agent.array)
    _assert_arrays_equal(agent_emb.timestamp_ns, restored_agent.timestamp_ns)
    _assert_arrays_equal(agent_emb.track_id, restored_agent.track_id)
    assert "torch" not in sys.modules


def test_base_modules_are_torch_free():
    code = (
        "import sys; import snowblind.detect.base, snowblind.track.base, "
        "snowblind.predict.base; assert 'torch' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_processed_frames_have_four_previous_sweeps():
    split = load_split_entries("cadc")[CADC_DRIVE]["split"]
    dataset = SnowblindDataset(FIXTURES, "cadc", split, part="labeled")
    processed = dataset.processed_frames(CADC_DRIVE)
    assert len(processed) == 3
    for item in processed:
        frame = item.frame
        assert 0 < len(item.sweeps) <= 4
        stamps = [sweep.frame.timestamp_ns for sweep in item.sweeps]
        assert stamps == sorted(stamps)
        assert all(stamp < frame.timestamp_ns for stamp in stamps)
        for sweep in item.sweeps:
            expected = invert(frame.T_enu_lidar) @ sweep.frame.T_enu_lidar
            assert sweep.T_lidar_now_lidar_past.shape == (4, 4)
            np.testing.assert_allclose(sweep.T_lidar_now_lidar_past, expected, atol=1e-12)


def test_cadc_clear_subsampled_to_three_hz():
    split = load_split_entries("cadc_clear")[CLEAR_DRIVE]["split"]
    dataset = SnowblindDataset(FIXTURES, "cadc_clear", split, part="labeled")
    processed = dataset.processed_frames(CLEAR_DRIVE)
    assert [item.frame.frame_idx for item in processed] == [0, 3, 7, 10]
    for item in processed:
        assert len(item.sweeps) <= 4
        for sweep in item.sweeps:
            assert sweep.frame.timestamp_ns < item.frame.timestamp_ns


def test_gt_oracles_match_boxes_and_velocities():
    drive, frames = cadc.load_drive(FIXTURES, "cadc", CADC_DRIVE, part="labeled")
    classes = load_classes()
    expected = [
        box for frame in frames for box in frame.boxes if box.cls != IGNORE
    ]
    detections = detect_base.gt_detections(drive, frames)
    assert len(detections) == len(expected)
    assert [d.det_id for d in detections] == list(range(1, len(detections) + 1))
    assert len({d.det_id for d in detections}) == len(detections)
    for detection, box in zip(detections, expected):
        assert detection.cls == box.cls
        assert detection.cls_src == classes["nuscenes"][box.cls]
        assert detection.score == 1.0
        np.testing.assert_array_equal(detection.center_enu, box.center_enu)
        np.testing.assert_allclose(detection.size_lwh, box.size, atol=1e-6)
        np.testing.assert_allclose(detection.center_lidar, box.center_lidar, atol=1e-5)
        assert abs(detection.yaw_enu - box.yaw_enu) < 1e-6
        assert abs(detection.yaw_lidar - box.yaw_lidar) < 1e-6
        assert detection.vel_enu.dtype == np.float32
        assert np.all(np.isfinite(detection.vel_enu))

    # A track seen in all three frames gets central-difference velocity in the middle.
    occurrences: dict[str, list] = {}
    for frame in frames:
        for box in frame.boxes:
            if box.cls != IGNORE:
                occurrences.setdefault(box.track_id, []).append((frame, box))
    shared = next(obs for obs in occurrences.values() if len(obs) == 3)
    (f0, b0), (f1, b1), (f2, b2) = shared
    dt = (f2.timestamp_ns - f0.timestamp_ns) * 1e-9
    expected_velocity = (b2.center_enu[:2] - b0.center_enu[:2]) / dt
    row = next(
        d
        for d in detections
        if d.timestamp_ns == f1.timestamp_ns and np.allclose(d.center_enu, b1.center_enu)
    )
    np.testing.assert_allclose(row.vel_enu, expected_velocity, rtol=1e-5, atol=1e-4)

    # Single-frame oracle velocity is zero.
    single = detect_base.gt_detections(drive, frames[:1])
    assert all(not d.vel_enu.any() for d in single)

    tracks = track_base.gt_tracks(drive, frames)
    assert len(tracks) == len(expected)
    assert [t.det_id for t in tracks] == [d.det_id for d in detections]
    by_track: dict[int, list] = {}
    for track in tracks:
        by_track.setdefault(track.track_id, []).append(track)
    for observations in by_track.values():
        assert [t.hits for t in observations] == list(range(1, len(observations) + 1))
        assert [t.age for t in observations] == list(range(len(observations)))
        assert all(t.misses == 0 for t in observations)
        assert all(t.score == 1.0 for t in observations)
        assert all(len(t.kf_cov_diag) == track_base.KF_COV_DIAG_LEN for t in observations)


def test_run_stage_detect_oracle_and_skip(tmp_path):
    runs_dir = tmp_path / "runs"
    config = tmp_path / "oracle.yaml"
    config.write_text("checkpoint: null\n")
    cmd = [
        sys.executable,
        "-m",
        "snowblind.run_one_stage",
        "--stage",
        "detect",
        "--oracle",
        "--config",
        str(config),
        "--dataset",
        "cadc",
        "--split",
        "test",
        "--drives",
        CADC_DRIVE,
        "--root",
        str(FIXTURES),
        "--runs-dir",
        str(runs_dir),
    ]
    result = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

    out_dir = runs_dir / "detect" / "oracle_gt" / "cadc" / CADC_DRIVE
    meta_path = out_dir / "meta.json"
    assert (out_dir / "detections.parquet").is_file()
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text())
    assert set(meta) == {
        "stage",
        "adapter",
        "run_name",
        "config",
        "config_sha",
        "checkpoint",
        "upstream",
        "repo_state",
        "pixi_lock_sha",
        "host",
        "started",
        "finished",
        "n_frames",
    }
    assert meta["stage"] == "detect"
    assert meta["adapter"] == "oracle_gt"
    assert meta["run_name"] == "oracle_gt"
    assert meta["config"] == str(config)
    assert meta["config_sha"] == hashlib.sha256(config.read_bytes()).hexdigest()
    assert meta["checkpoint"] == {"name": None, "sha256": None}
    assert meta["upstream"] == {}
    assert meta["n_frames"] == 3
    assert meta["host"] == "local" or meta["host"].startswith("vast:")
    assert meta["finished"]
    assert "skip" not in result.stdout

    drive, frames = cadc.load_drive(FIXTURES, "cadc", CADC_DRIVE, part="labeled")
    expected = detect_base.gt_detections(drive, frames)
    restored = detect_base.read_detections(out_dir / "detections.parquet")
    assert [d.det_id for d in restored] == [d.det_id for d in expected]
    np.testing.assert_allclose(
        np.stack([d.center_enu for d in restored]),
        np.stack([d.center_enu for d in expected]),
    )

    # A finished drive is skipped unless --force.
    meta_before = meta_path.read_text()
    skipped = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    assert skipped.returncode == 0, skipped.stderr
    assert "skip" in skipped.stdout
    assert meta_path.read_text() == meta_before

    forced = subprocess.run(cmd + ["--force"], cwd=REPO_ROOT, capture_output=True, text=True)
    assert forced.returncode == 0, forced.stderr
    assert "skip" not in forced.stdout
    assert (out_dir / "detections.parquet").is_file()


def test_run_stage_adapter_protocol(tmp_path, monkeypatch):
    calls = []

    class FakeAdapter:
        @staticmethod
        def run(ctx):
            calls.append(ctx)
            assert len(ctx.frames) == 3
            assert all(len(item.sweeps) <= 4 for item in ctx.frames)
            assert ctx.upstream is None
            assert ctx.out_dir.is_dir()
            assert ctx.run_name == "fake"
            assert ctx.config == {"setting": 1}
            rows = detect_base.gt_detections(
                ctx.drive, [item.frame for item in ctx.frames]
            )
            detect_base.write_detections(ctx.out_dir / "detections.parquet", rows)

    fake_module = type(sys)("fake_adapter_module")
    fake_module.run = FakeAdapter.run
    monkeypatch.setitem(sys.modules, "fake_adapter_module", fake_module)
    monkeypatch.setitem(REGISTRY["detect"], "fake", "fake_adapter_module:run")

    config = tmp_path / "fake.yaml"
    config.write_text("setting: 1\n")
    runs_dir = tmp_path / "runs"
    status = run_one_stage.main(
        [
            "--config",
            str(config),
            "--stage",
            "detect",
            "--dataset",
            "cadc",
            "--split",
            "test",
            "--drives",
            CADC_DRIVE,
            "--root",
            str(FIXTURES),
            "--runs-dir",
            str(runs_dir),
        ]
    )
    assert status == 0
    assert len(calls) == 1
    out_dir = runs_dir / "detect" / "fake" / "cadc" / CADC_DRIVE
    assert (out_dir / "detections.parquet").is_file()
    meta = json.loads((out_dir / "meta.json").read_text())
    assert meta["adapter"] == "fake"
    assert meta["run_name"] == "fake"
    assert meta["n_frames"] == 3
