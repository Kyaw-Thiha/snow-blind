"""Gate 9: CADC boxes round-trip through the mmdet3d LiDARInstance3DBoxes convention."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from snowblind.data.cadc import load_drive
from snowblind.data.geometry import box_corners, wrap_yaw
from snowblind.detect.bevfusion import view

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CADC_DRIVE = "2019_02_27/0027"


def _lidar_instance_corners(boxes: np.ndarray) -> np.ndarray:
    """Torch-free re-implementation of mmdet3d LiDARInstance3DBoxes.corners."""
    boxes = np.asarray(boxes, dtype=np.float64)
    dims = boxes[:, 3:6]
    corners_norm = np.stack(np.unravel_index(np.arange(8), [2, 2, 2]), axis=1)
    corners_norm = corners_norm[[0, 1, 3, 2, 4, 5, 7, 6]].astype(np.float64)
    # Relative origin (0.5, 0.5, 0): bottom centre of the box.
    corners = (corners_norm - np.array([0.5, 0.5, 0.0])) * dims[:, None, :]
    cos_yaw, sin_yaw = np.cos(boxes[:, 6]), np.sin(boxes[:, 6])
    rotation = np.zeros((len(boxes), 3, 3), dtype=np.float64)
    rotation[:, 0, 0] = cos_yaw
    rotation[:, 0, 1] = -sin_yaw
    rotation[:, 1, 0] = sin_yaw
    rotation[:, 1, 1] = cos_yaw
    rotation[:, 2, 2] = 1.0
    corners = np.einsum("nij,nkj->nki", rotation, corners)
    return corners + boxes[:, :3][:, None, :]


def _sorted_rows(array: np.ndarray) -> np.ndarray:
    flat = np.asarray(array, dtype=np.float64).reshape(-1, 3)
    return flat[np.lexsort((flat[:, 2], flat[:, 1], flat[:, 0]))]


def _fixture_boxes():
    _, frames = load_drive(FIXTURES, "cadc", CADC_DRIVE)
    boxes = [box for frame in frames for box in frame.boxes]
    assert len(boxes) >= 4
    return boxes


def test_box_round_trip_in_lidar_convention():
    for box in _fixture_boxes():
        row = view.box_to_lidar(box)
        assert row.shape == (9,)
        length, width, height = (float(value) for value in box.size)
        # (x, y, bottom-centre z, l, w, h, yaw, vx, vy) with the nuScenes z shift.
        assert row[0] == pytest.approx(box.center_lidar[0], abs=1e-4)
        assert row[1] == pytest.approx(box.center_lidar[1], abs=1e-4)
        assert row[2] == pytest.approx(
            box.center_lidar[2] - height / 2.0 + view.GROUND_Z_SHIFT, abs=1e-4
        )
        assert np.allclose(row[3:6], [length, width, height], atol=1e-5)
        assert row[6] == pytest.approx(wrap_yaw(float(box.yaw_lidar)), abs=1e-6)

        center, size, yaw = view.lidar_to_box(row)
        assert np.linalg.norm(center - box.center_lidar) < 1e-3
        assert np.allclose(size, box.size, atol=1e-5)
        assert abs(wrap_yaw(yaw - float(box.yaw_lidar))) < 1e-6


def test_lidar_convention_corners_match_geometry():
    boxes = _fixture_boxes()
    rows = np.stack([view.box_to_lidar(box) for box in boxes])
    lidar_corners = _lidar_instance_corners(rows)
    assert lidar_corners.shape == (len(boxes), 8, 3)
    for index, box in enumerate(boxes):
        expected = box_corners(box.center_lidar, box.size, float(box.yaw_lidar))
        expected[:, 2] += view.GROUND_Z_SHIFT  # same lidar z shift as the rows
        np.testing.assert_allclose(
            _sorted_rows(lidar_corners[index]), _sorted_rows(expected), atol=1e-5
        )
        # Bottom-centre convention: lowest corners sit on z_bottom.
        assert lidar_corners[index, :, 2].min() == pytest.approx(
            rows[index, 2], abs=1e-5
        )


def test_gt_velocity_from_finite_differences():
    drive, raw = load_drive(FIXTURES, "cadc", CADC_DRIVE, part="raw")
    _, labeled = load_drive(FIXTURES, "cadc", CADC_DRIVE, part="labeled")
    views = view.build_views(drive, raw, labeled, num_sweeps=view.NUM_SWEEPS)
    assert all(not view_frame.box_vel_enu for view_frame in views) is False
    for view_frame in views:
        assert len(view_frame.box_vel_enu) == len(view_frame.boxes)
        assert len(view_frame.box_vel_lidar) == len(view_frame.boxes)

    ordered = sorted(views, key=lambda item: item.timestamp_ns)
    positions: dict[str, list[tuple[int, int, int, np.ndarray]]] = {}
    for frame_pos, view_frame in enumerate(ordered):
        for box_pos, box in enumerate(view_frame.boxes):
            positions.setdefault(box.track_id, []).append(
                (view_frame.timestamp_ns, frame_pos, box_pos,
                 np.asarray(box.center_enu[:2], dtype=np.float64))
            )
    checked_middle = False
    for observations in positions.values():
        observations.sort(key=lambda item: item[0])
        for pos, (stamp, frame_pos, box_pos, xy) in enumerate(observations):
            if len(observations) == 1:
                expected = np.zeros(2)
            elif pos == 0:
                expected = (observations[1][3] - xy) / (
                    (observations[1][0] - stamp) * 1e-9
                )
            elif pos == len(observations) - 1:
                expected = (xy - observations[pos - 1][3]) / (
                    (stamp - observations[pos - 1][0]) * 1e-9
                )
            else:
                expected = (observations[pos + 1][3] - observations[pos - 1][3]) / (
                    (observations[pos + 1][0] - observations[pos - 1][0]) * 1e-9
                )
                if abs(expected).max() > 0.1:
                    checked_middle = True
            frame_view = ordered[frame_pos]
            assert np.allclose(
                frame_view.box_vel_enu[box_pos], expected.astype(np.float32), atol=1e-4
            )
            if frame_view.T_enu_lidar is not None:
                rotated = np.asarray(frame_view.T_enu_lidar)[:3, :3].T @ np.array(
                    [expected[0], expected[1], 0.0]
                )
                assert np.allclose(
                    frame_view.box_vel_lidar[box_pos],
                    rotated[:2].astype(np.float32),
                    atol=1e-4,
                )
    assert checked_middle

    # Rows carry the lidar-frame velocity in the last two columns.
    rows = view.lidar_box_rows(ordered[1])
    assert rows.shape == (len(ordered[1].boxes), 9)
    for row, velocity in zip(rows, ordered[1].box_vel_lidar):
        assert np.allclose(row[7:9], velocity, atol=1e-6)


def test_lidar_convention_matches_mmdet3d():
    torch = pytest.importorskip("torch")
    from mmdet3d.structures import LiDARInstance3DBoxes

    boxes = _fixture_boxes()
    rows = np.stack([view.box_to_lidar(box) for box in boxes])
    mmdet_boxes = LiDARInstance3DBoxes(torch.from_numpy(rows), box_dim=9)
    ours = _lidar_instance_corners(rows)
    theirs = mmdet_boxes.corners.numpy()
    np.testing.assert_allclose(
        _sorted_rows(ours), _sorted_rows(theirs), atol=1e-4
    )
    for box, row in zip(boxes, mmdet_boxes.tensor.numpy()):
        center, size, yaw = view.lidar_to_box(row)
        assert np.linalg.norm(center - box.center_lidar) < 1e-3
        assert abs(wrap_yaw(yaw - float(box.yaw_lidar))) < 1e-6
        assert np.allclose(size, box.size, atol=1e-5)
