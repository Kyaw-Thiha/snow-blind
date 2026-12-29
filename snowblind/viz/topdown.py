"""Top-down (bird's-eye) drawing in drive ENU coordinates."""

from __future__ import annotations

import math

import cv2
import numpy as np

from snowblind.data.geometry import box_corners, transform_points

# Turbo lookup for lidar height, low near ground, high on objects.
_LIDAR_LUT = cv2.applyColorMap(
    np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO
).reshape(256, 3)


class TopDownView:
    """Maps ENU metre coordinates into a square top-down panel; screen up is `yaw`."""

    def __init__(
        self,
        width: int,
        height: int,
        center_xy: tuple[float, float],
        yaw: float,
        pixels_per_metre: float,
        center_px: tuple[float, float] | None = None,
    ):
        self.width = width
        self.height = height
        self.center_xy = np.asarray(center_xy, dtype=np.float64).reshape(2)
        self.yaw = float(yaw)
        self.scale = float(pixels_per_metre)
        self.center_px = center_px if center_px is not None else (width / 2.0, height / 2.0)

    def pixels(self, xy_enu: np.ndarray) -> np.ndarray:
        """Project (2,) or (N,2) ENU coordinates to pixel (x, y) floats."""
        xy = np.asarray(xy_enu, dtype=np.float64)
        single = xy.ndim == 1
        xy = xy.reshape(-1, 2)
        delta = xy - self.center_xy
        forward = delta[:, 0] * math.cos(self.yaw) + delta[:, 1] * math.sin(self.yaw)
        right = delta[:, 0] * math.sin(self.yaw) - delta[:, 1] * math.cos(self.yaw)
        px = self.center_px[0] + right * self.scale
        py = self.center_px[1] - forward * self.scale
        out = np.stack([px, py], axis=1)
        return out[0] if single else out

class TopDownPanel:
    """A canvas plus its view, with helpers for rings, lidar, boxes and paths."""

    def __init__(self, view: TopDownView):
        self.view = view
        self.image = np.full((view.height, view.width, 3), 16, dtype=np.uint8)
        cv2.rectangle(
            self.image, (0, 0), (view.width - 1, view.height - 1), (60, 60, 60), 1
        )
        self._label_rects: list[tuple[int, int, int, int]] = []

    def _free_label_rect(
        self, x: int, baseline_y: int, w: int, text_h: int
    ) -> tuple[int, int] | None:
        for lift in (0, 16, 32, 48):
            baseline = baseline_y - lift
            candidate = (x, baseline - text_h - 2, x + w, baseline + 3)
            if candidate[1] < 32 or candidate[3] > self.view.height - 2:
                continue
            if all(
                candidate[2] < other[0] or candidate[0] > other[2]
                or candidate[3] < other[1] or candidate[1] > other[3]
                for other in self._label_rects
            ):
                self._label_rects.append(candidate)
                return x, baseline
        return None

    def draw_rings(self, ring_m: float = 50.0) -> None:
        center = (int(round(self.view.center_px[0])), int(round(self.view.center_px[1])))
        for meters in (10, 20, 30, 40):
            cv2.circle(
                self.image, center, int(round(meters * self.view.scale)), (48, 48, 48), 1,
                cv2.LINE_AA,
            )
        radius = int(round(ring_m * self.view.scale))
        cv2.circle(self.image, center, radius, (105, 105, 105), 2, cv2.LINE_AA)
        label_pos = (center[0] - 18, max(14, center[1] - radius - 5))
        cv2.putText(
            self.image, f"{int(ring_m)} m", label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.42,
            (150, 150, 150), 1, cv2.LINE_AA,
        )

    def draw_points(
        self,
        xy_enu: np.ndarray,
        height: np.ndarray,
        z_range: tuple[float, float] = (-1.5, 4.0),
        brightness: float = 1.0,
        grey: tuple[int, int, int] | None = None,
    ) -> None:
        """Paint lidar points, coloured by height above the lidar or a neutral grey."""
        xy = np.asarray(xy_enu, dtype=np.float64).reshape(-1, 2)
        z = np.asarray(height, dtype=np.float64).reshape(-1)
        if not len(xy):
            return
        px = self.view.pixels(xy)
        ix = np.round(px[:, 0]).astype(np.int64)
        iy = np.round(px[:, 1]).astype(np.int64)
        low, high = z_range
        value = np.clip((z - low) / (high - low) * 255.0, 0, 255).astype(np.uint8)
        if grey is not None:
            colours = np.tile(np.asarray(grey, dtype=np.uint8), (len(value), 1))
        else:
            colours = _LIDAR_LUT[value]
            if brightness != 1.0:
                colours = np.clip(colours.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
        # 2x2 pixel splat so sparse points stay visible at panel scale.
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            x = ix + dx
            y = iy + dy
            inside = (x >= 0) & (x < self.view.width) & (y >= 0) & (y < self.view.height)
            self.image[y[inside], x[inside]] = colours[inside]

    def _clip_segment(self, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
        """Clip a pixel segment to a slightly expanded panel; None if outside."""
        x_min, y_min = -200.0, -200.0
        x_max, y_max = self.view.width + 200.0, self.view.height + 200.0
        # Liang-Barsky clipping; keeps huge far-away boxes from drawing wild lines.
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        t0, t1 = 0.0, 1.0
        for p, q in (
            (-dx, p0[0] - x_min), (dx, x_max - p0[0]),
            (-dy, p0[1] - y_min), (dy, y_max - p0[1]),
        ):
            if abs(p) < 1e-9:
                if q < 0:
                    return None
                continue
            r = q / p
            if p < 0:
                if r > t1:
                    return None
                t0 = max(t0, r)
            else:
                if r < t0:
                    return None
                t1 = min(t1, r)
        start = p0 + t0 * (p1 - p0)
        end = p0 + t1 * (p1 - p0)
        return np.array([start, end])

    def draw_box(
        self,
        center_enu: np.ndarray,
        size: np.ndarray,
        yaw_enu: float,
        colour: tuple[int, int, int],
        thickness: int = 2,
        label: str = "",
        label_colour: tuple[int, int, int] | None = None,
    ) -> None:
        corners = box_corners(center_enu, size, yaw_enu)
        footprint = corners[[0, 2, 6, 4], :2]
        pts = np.round(self.view.pixels(footprint)).astype(np.int32)
        cv2.polylines(self.image, [pts], True, colour, thickness, cv2.LINE_AA)
        # Heading tick from centre to the front edge.
        center = np.asarray(center_enu, dtype=np.float64).reshape(3)
        cos_yaw, sin_yaw = math.cos(yaw_enu), math.sin(yaw_enu)
        front = center[:2] + np.array(
            [cos_yaw * float(size[0]) / 2.0, sin_yaw * float(size[0]) / 2.0]
        )
        p0 = self.view.pixels(center[:2])
        p1 = self.view.pixels(front)
        tick = self._clip_segment(p0, p1)
        if tick is not None:
            cv2.line(
                self.image,
                tuple(np.round(tick[0]).astype(int)),
                tuple(np.round(tick[1]).astype(int)),
                colour, thickness, cv2.LINE_AA,
            )
        if label:
            anchor = pts[np.argmin(pts[:, 1])]
            text_w, text_h = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1
            )[0]
            x = int(np.clip(int(anchor[0]) - 12, 3, max(3, self.view.width - text_w - 3)))
            y = int(np.clip(int(anchor[1]) - 7, 34, self.view.height - 4))
            spot = self._free_label_rect(x, y, text_w, text_h)
            if spot is not None:
                cv2.putText(
                    self.image, label, spot, cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (0, 0, 0), 3, cv2.LINE_AA,
                )
                cv2.putText(
                    self.image, label, spot, cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    label_colour or colour, 1, cv2.LINE_AA,
                )

    def draw_polyline(
        self,
        points_enu: np.ndarray,
        colour: tuple[int, int, int],
        thickness: int = 2,
        alpha: float = 1.0,
    ) -> None:
        pts = np.asarray(points_enu, dtype=np.float64).reshape(-1, 2)
        if len(pts) < 2:
            return
        raw = self.view.pixels(pts)
        raw = np.clip(raw, -4000, 4000).round().astype(np.int32)
        if alpha >= 0.999:
            cv2.polylines(self.image, [raw], False, colour, thickness, cv2.LINE_AA)
            return
        x0 = int(max(0, raw[:, 0].min() - thickness))
        y0 = int(max(0, raw[:, 1].min() - thickness))
        x1 = int(min(self.view.width, raw[:, 0].max() + thickness + 1))
        y1 = int(min(self.view.height, raw[:, 1].max() + thickness + 1))
        if x1 <= x0 or y1 <= y0:
            return
        roi = self.image[y0:y1, x0:x1]
        overlay = roi.copy()
        shifted = raw - np.array([x0, y0], dtype=np.int32)
        cv2.polylines(overlay, [shifted], False, colour, thickness, cv2.LINE_AA)
        cv2.addWeighted(overlay, float(alpha), roi, 1.0 - float(alpha), 0, dst=roi)

    def draw_marker(
        self, xy_enu: np.ndarray, colour: tuple[int, int, int], kind: str = "dot", radius: int = 6
    ) -> None:
        px = self.view.pixels(np.asarray(xy_enu, dtype=np.float64).reshape(2))
        center = (int(round(px[0])), int(round(px[1])))
        if kind == "diamond":
            r = radius
            pts = np.array(
                [
                    (center[0], center[1] - r), (center[0] + r, center[1]),
                    (center[0], center[1] + r), (center[0] - r, center[1]),
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(self.image, [pts], colour, cv2.LINE_AA)
        else:
            cv2.circle(self.image, center, radius, colour, -1, cv2.LINE_AA)

    def draw_ego(self, center_xy: np.ndarray, yaw_enu: float, colour=(255, 255, 0)) -> None:
        px = self.view.pixels(np.asarray(center_xy, dtype=np.float64).reshape(2))
        theta = float(yaw_enu) - self.view.yaw
        # Pixel-space heading vector: forward is up at theta=0, rotates CCW to the left.
        forward = (-math.sin(theta), -math.cos(theta))
        right = (math.cos(theta), -math.sin(theta))
        cx, cy = px
        tip = (cx + 14 * forward[0], cy + 14 * forward[1])
        left = (
            cx - 7 * forward[0] - 6 * right[0],
            cy - 7 * forward[1] - 6 * right[1],
        )
        right_pt = (
            cx - 7 * forward[0] + 6 * right[0],
            cy - 7 * forward[1] + 6 * right[1],
        )
        pts = np.array([tip, left, right_pt], dtype=np.int32)
        cv2.fillPoly(self.image, [pts], colour, cv2.LINE_AA)

    def draw_title(self, text: str) -> None:
        """Panel caption in the top-left corner with a backing strip."""
        width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)[0][0] + 14
        cv2.rectangle(self.image, (1, 1), (min(width, self.view.width - 2), 29), (28, 28, 28), -1)
        cv2.putText(
            self.image, text, (7, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1,
            cv2.LINE_AA,
        )



def draw_lidar_points(
    panel: TopDownPanel,
    points_xyz: np.ndarray,
    T_enu_lidar: np.ndarray,
    range_m: float,
    *,
    grey: tuple[int, int, int] | None = None,
    brightness: float = 1.0,
) -> None:
    """Transform lidar points into ENU and draw the near, ground-relative ones."""
    T = np.asarray(T_enu_lidar, dtype=np.float64)
    xyz_enu = transform_points(T, points_xyz)
    ego = T[:2, 3]
    z_rel = xyz_enu[:, 2] - T[2, 3]
    keep = (
        (np.linalg.norm(xyz_enu[:, :2] - ego, axis=1) <= range_m)
        & (z_rel > -3.0)
        & (z_rel < 6.0)
    )
    panel.draw_points(xyz_enu[keep, :2], z_rel[keep], grey=grey, brightness=brightness)
