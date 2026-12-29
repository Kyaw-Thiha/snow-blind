"""Project 3D boxes onto the front camera image."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from snowblind.data.geometry import box_corners, compose, invert, transform_points
from snowblind.viz import style

EDGES = [
    (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
    (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
]
NEAR_DEPTH_M = 0.2


@dataclass
class CameraBox:
    """One box to draw in the camera image, given in drive ENU."""

    center_enu: np.ndarray
    size: np.ndarray
    yaw_enu: float
    colour: tuple[int, int, int]
    label: str = ""
    thickness: int = 2
    priority: int = 0


def project_box(
    T_cam_enu: np.ndarray,
    K: np.ndarray,
    center_enu: np.ndarray,
    size: np.ndarray,
    yaw_enu: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Camera-frame depth per box corner and their pixel coordinates."""
    corners = box_corners(center_enu, size, yaw_enu)
    cam = transform_points(T_cam_enu, corners)
    projected = cam @ np.asarray(K, dtype=np.float64).T
    safe = np.where(np.abs(projected[:, 2:3]) < 1e-6, 1e-6, projected[:, 2:3])
    return cam[:, 2], projected[:, :2] / safe


class FrontCamera:
    """Front camera image with its scaled intrinsics and ENU-to-camera transform."""

    def __init__(self, camera, frame, image_bgr: np.ndarray, K: np.ndarray | None = None):
        self.image = image_bgr.copy()
        height, width = image_bgr.shape[:2]
        self.width = width
        self.height = height
        if K is None:
            # Labeled images are 1024x819 while calibration is for 1280x1024.
            self.K = np.asarray(camera.camera_matrix, dtype=np.float64).copy()
            self.K[0] *= width / camera.image_width
            self.K[1] *= height / camera.image_height
        else:
            self.K = np.asarray(K, dtype=np.float64).copy()
        self.T_cam_enu = compose(camera.T_cam_lidar, invert(frame.T_enu_lidar))
        self._labels: list[tuple[int, int, int, str, tuple[int, int, int]]] = []

    def draw(self, box: CameraBox) -> None:
        depth, uv = project_box(
            self.T_cam_enu, self.K, box.center_enu, box.size, box.yaw_enu
        )
        top = None
        for start, end in EDGES:
            if depth[start] <= NEAR_DEPTH_M or depth[end] <= NEAR_DEPTH_M:
                continue
            p0 = np.clip(uv[start], -8000, 8000).round().astype(int)
            p1 = np.clip(uv[end], -8000, 8000).round().astype(int)
            cv2.line(
                self.image, tuple(p0), tuple(p1), box.colour, box.thickness, cv2.LINE_AA
            )
            for point in (p0, p1):
                if -50 <= point[0] <= self.width + 50 and -50 <= point[1] <= self.height + 50:
                    if top is None or point[1] < top[1] or (
                        point[1] == top[1] and point[0] < top[0]
                    ):
                        top = (int(point[0]), int(point[1]))
        if top is not None and box.label:
            self._labels.append((box.priority, top[0], top[1], box.label, box.colour))

    def finish(self) -> None:
        """Place non-overlapping labels, higher priority boxes first."""
        placed: list[tuple[int, int, int, int]] = []
        for _, top_x, top_y, label, colour in sorted(self._labels, key=lambda item: -item[0]):
            text_w, text_h = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1
            )[0]
            x = int(np.clip(top_x, 4, max(4, self.width - text_w - 4)))
            base_y = int(np.clip(top_y - 6, text_h + 4, self.height - 4))
            chosen = None
            for lift in (0, 16, 32, 48):
                y = base_y - lift
                if y - text_h < 4:
                    continue
                rect = (x, y - text_h, x + text_w, y + 3)
                if all(
                    rect[2] < other[0] or rect[0] > other[2]
                    or rect[3] < other[1] or rect[1] > other[3]
                    for other in placed
                ):
                    chosen = (y, rect)
                    break
            if chosen is None:
                continue
            placed.append(chosen[1])
            style.put_text(self.image, label, (x, chosen[0]), colour, 0.48, 1)


def fit_image(image_bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize preserving aspect and centre on a background of the target size."""
    h, w = image_bgr.shape[:2]
    scale = min(width / w, height / h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    out = np.full((height, width, 3), style.BACKGROUND, dtype=np.uint8)
    x = (width - new_w) // 2
    y = (height - new_h) // 2
    out[y : y + new_h, x : x + new_w] = resized
    return out
