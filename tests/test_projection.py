"""Gate 2: a fixture box's 8 corners project into the expected camera image."""

from pathlib import Path

import numpy as np

from snowblind.data.cadc import load_drive
from snowblind.data.geometry import transform_points

FIXTURES = Path(__file__).resolve().parent / "fixtures"
IMAGE_SCALE = 0.375  # fixture PNGs are 1280x1024 resized to 480x384

# Undistorted pinhole projections of this box's corners on the 480x384 fixture image
# using the direct T_LIDAR_CAM07 extrinsic; a swapped extrinsic lands off-image and
# applying plumb_bob distortion shifts these corners by up to 27 px.
EXPECTED_CORNERS = np.array(
    [
        [459.5457, 215.3275],
        [459.5074, 199.8032],
        [442.8167, 215.2423],
        [442.7880, 199.7171],
        [428.9511, 212.5342],
        [428.9333, 199.1363],
        [414.5119, 212.4605],
        [414.5012, 199.0620],
    ]
)


def test_box_corners_project_into_camera_image():
    drive, frames = load_drive(FIXTURES, "cadc", "2019_02_27/0027", part="labeled")
    frame = frames[0]
    box = next(b for b in frame.boxes if b.track_id == "de39fd70-3233-4555-8d85-56adf25d7e79")
    camera = drive.calib.cameras[7]

    length, width, height = box.size
    local = np.array(
        [
            [x, y, z]
            for x in (-length / 2, length / 2)
            for y in (-width / 2, width / 2)
            for z in (-height / 2, height / 2)
        ]
    )
    cos_yaw, sin_yaw = np.cos(box.yaw_lidar), np.sin(box.yaw_lidar)
    rotation = np.array(
        [[cos_yaw, -sin_yaw, 0.0], [sin_yaw, cos_yaw, 0.0], [0.0, 0.0, 1.0]]
    )
    corners_lidar = local @ rotation.T + box.center_lidar

    K = camera.camera_matrix.copy()
    K[:2] *= IMAGE_SCALE  # fixture images are downscaled
    corners_cam = transform_points(camera.T_cam_lidar, corners_lidar)
    assert (corners_cam[:, 2] > 0).all()
    projected = corners_cam @ K.T
    pixels = projected[:, :2] / projected[:, 2:3]

    assert (pixels[:, 0] >= 0).all() and (pixels[:, 0] < 480).all()
    assert (pixels[:, 1] >= 0).all() and (pixels[:, 1] < 384).all()
    assert np.allclose(pixels, EXPECTED_CORNERS, atol=0.5)
