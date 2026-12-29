"""Film-quality scene frames: the all-in-one drive view and the clear/snow comparison."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from snowblind.data.geometry import compose, invert, transform_points, yaw_of
from snowblind.viz import style as data_style
from snowblind.viz.camera import EDGES, NEAR_DEPTH_M, project_box
from snowblind.viz.film.style import Style
from snowblind.viz.topdown import TopDownView

REPO = Path(__file__).resolve().parents[2]
STYLE_PATH = REPO / "configs" / "viz" / "film_style.yaml"

WIDTH, HEIGHT = 1920, 1080
HALF = 960

SHIFT = 4
ONE = 1 << SHIFT

CAMERA_RANGE_M = 60.0
TRACK_COLOUR = data_style.MATCHED
PATH_COLOUR = data_style.FORECAST
MISSED_COLOUR = data_style.MISSED
FALSE_COLOUR = data_style.FALSE
LIDAR_COLOUR = (162, 156, 150)  # neutral grey, BGR
PANEL_BG = (26, 20, 18)  # panel_bg (18, 20, 26) RGB, BGR for cv2
RING_COLOUR = (60, 56, 52)
RING_STRONG = (86, 80, 74)
CHART_BORDER = (96, 90, 90)


class _Text:
    """PIL text rendered once per string and blended onto BGR frames as cached images."""

    def __init__(self, style: Style):
        self.style = style
        self._cache: dict[tuple, tuple[np.ndarray, np.ndarray, int, int, int, int]] = {}

    def _entry(self, text: str, size: int, colour_rgb: tuple[int, int, int], bold: bool):
        key = (text, int(size), bool(bold), tuple(int(c) for c in colour_rgb[:3]))
        if key not in self._cache:
            font = self.style.font(int(size), bool(bold))
            left, top, right, bottom = font.getbbox(text, anchor="ls")
            pad = 3
            w = max(1, right - left) + 2 * pad
            h = max(1, bottom - top) + 2 * pad
            img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            ImageDraw.Draw(img).text(
                (pad - left, pad - top), text, font=font, fill=(*key[3], 255), anchor="ls"
            )
            arr = np.asarray(img)
            bgr = np.ascontiguousarray(arr[..., 2::-1])
            alpha = arr[..., 3:4].astype(np.float32) / 255.0
            self._cache[key] = (bgr, alpha, left - pad, top - pad, right - left, bottom - top)
        return self._cache[key]

    def width(self, text: str, size: int, bold: bool = False) -> int:
        return self._entry(text, size, (0, 0, 0), bold)[4]

    def put(
        self, canvas: np.ndarray, text: str, x: float, baseline: float, size: int,
        colour_rgb: tuple[int, int, int], bold: bool = False, alpha: float = 1.0,
        align: str = "left",
    ) -> None:
        bgr, a, dx, dy, w, _ = self._entry(text, size, colour_rgb, bold)
        if align == "right":
            x = x - w
        elif align == "center":
            x = x - w / 2.0
        x0 = int(round(x + dx))
        y0 = int(round(baseline + dy))
        h, w = a.shape[:2]
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(canvas.shape[1], x0 + w), min(canvas.shape[0], y0 + h)
        if cx1 <= cx0 or cy1 <= cy0:
            return
        sub = (slice(cy0 - y0, cy1 - y0), slice(cx0 - x0, cx1 - x0))
        roi = canvas[cy0:cy1, cx0:cx1]
        aa = a[sub] * float(alpha)
        roi[:] = (
            roi.astype(np.float32) * (1.0 - aa) + bgr[sub].astype(np.float32) * aa
        ).astype(np.uint8)


def _bgr(rgb: tuple[int, ...]) -> tuple[int, int, int]:
    return int(rgb[2]), int(rgb[1]), int(rgb[0])


def _rgb(colour: tuple[int, int, int]) -> tuple[int, int, int]:
    return int(colour[2]), int(colour[1]), int(colour[0])


def _fill(
    canvas: np.ndarray, x0: float, y0: float, x1: float, y1: float,
    colour_bgr: tuple[int, int, int], alpha: float,
) -> None:
    x0, y0 = max(0, int(round(x0))), max(0, int(round(y0)))
    x1, y1 = min(canvas.shape[1], int(round(x1))), min(canvas.shape[0], int(round(y1)))
    if x1 <= x0 or y1 <= y0:
        return
    roi = canvas[y0:y1, x0:x1]
    colour = np.asarray(colour_bgr, dtype=np.float32)
    roi[:] = (roi.astype(np.float32) * (1.0 - alpha) + colour * alpha).astype(np.uint8)


def _shift(pts: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(pts, dtype=np.float64) * ONE).astype(np.int32)


def _clipped_roi(
    image: np.ndarray, xs: np.ndarray, ys: np.ndarray, thickness: int, clip: tuple[int, int, int, int] | None
):
    pad = thickness + 2
    x0 = int(math.floor(float(xs.min()))) - pad
    y0 = int(math.floor(float(ys.min()))) - pad
    x1 = int(math.ceil(float(xs.max()))) + pad + 1
    y1 = int(math.ceil(float(ys.max()))) + pad + 1
    if clip is not None:
        x0, y0 = max(x0, clip[0]), max(y0, clip[1])
        x1, y1 = min(x1, clip[2]), min(y1, clip[3])
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(image.shape[1], x1), min(image.shape[0], y1)
    return x0, y0, x1, y1


def _polyline(
    image: np.ndarray, px: np.ndarray, colour: tuple[int, int, int], thickness: int,
    alpha: float = 1.0, closed: bool = False, clip: tuple[int, int, int, int] | None = None,
) -> None:
    px = np.asarray(px, dtype=np.float64).reshape(-1, 2)
    if len(px) < 2:
        return
    pts = _shift(px)
    if alpha >= 0.999:
        cv2.polylines(image, [pts], closed, colour, thickness, cv2.LINE_AA, SHIFT)
        return
    x0, y0, x1, y1 = _clipped_roi(image, px[:, 0], px[:, 1], thickness, clip)
    if x1 <= x0 or y1 <= y0:
        return
    roi = image[y0:y1, x0:x1]
    overlay = roi.copy()
    shifted = pts - np.array([x0 * ONE, y0 * ONE], dtype=np.int32)
    cv2.polylines(overlay, [shifted], closed, colour, thickness, cv2.LINE_AA, SHIFT)
    cv2.addWeighted(overlay, float(alpha), roi, 1.0 - float(alpha), 0, dst=roi)


def _dim(colour: tuple[int, int, int], alpha: float) -> tuple[int, int, int]:
    """Blend a data colour toward the panel background for fades drawn opaque."""
    alpha = min(1.0, max(0.0, float(alpha)))
    return tuple(int(round(b + (c - b) * alpha)) for c, b in zip(colour, PANEL_BG))


def _gradient_polyline(
    image: np.ndarray, px: np.ndarray, colour: tuple[int, int, int], thickness: int,
    alpha_start: float, alpha_end: float, clip: tuple[int, int, int, int] | None = None,
    chunks: int = 6,
) -> None:
    pts = np.asarray(px, dtype=np.float64).reshape(-1, 2)
    segments = len(pts) - 1
    if segments < 1:
        return
    count = min(chunks, segments)
    for k in range(count):
        i0 = int(round(k * segments / count))
        i1 = int(round((k + 1) * segments / count))
        if i1 <= i0:
            continue
        alpha = alpha_start + (alpha_end - alpha_start) * ((k + 0.5) / count)
        _polyline(image, pts[i0 : i1 + 1], _dim(colour, alpha), thickness, 1.0, False, clip)


def _filled_polygon(
    image: np.ndarray, px: np.ndarray, colour: tuple[int, int, int], alpha: float = 1.0,
    clip: tuple[int, int, int, int] | None = None,
) -> None:
    px = np.asarray(px, dtype=np.float64).reshape(-1, 2)
    if len(px) < 3:
        return
    pts = _shift(px)
    if alpha >= 0.999:
        cv2.fillPoly(image, [pts], colour, cv2.LINE_AA, SHIFT)
        return
    x0, y0, x1, y1 = _clipped_roi(image, px[:, 0], px[:, 1], 0, clip)
    if x1 <= x0 or y1 <= y0:
        return
    roi = image[y0:y1, x0:x1]
    overlay = roi.copy()
    shifted = pts - np.array([x0 * ONE, y0 * ONE], dtype=np.int32)
    cv2.fillPoly(overlay, [shifted], colour, cv2.LINE_AA, SHIFT)
    cv2.addWeighted(overlay, float(alpha), roi, 1.0 - float(alpha), 0, dst=roi)


def _circle(
    image: np.ndarray, center: tuple[float, float], radius: float,
    colour: tuple[int, int, int], thickness: int = -1, alpha: float = 1.0,
) -> None:
    cx, cy = center
    centre_shift = (int(round(cx * ONE)), int(round(cy * ONE)))
    radius_shift = int(round(radius * ONE))
    if alpha >= 0.999:
        cv2.circle(image, centre_shift, radius_shift, colour, thickness, cv2.LINE_AA, SHIFT)
        return
    x0 = max(0, int(math.floor(cx - radius)) - 2)
    y0 = max(0, int(math.floor(cy - radius)) - 2)
    x1 = min(image.shape[1], int(math.ceil(cx + radius)) + 3)
    y1 = min(image.shape[0], int(math.ceil(cy + radius)) + 3)
    if x1 <= x0 or y1 <= y0:
        return
    roi = image[y0:y1, x0:x1]
    overlay = roi.copy()
    local_centre = centre_shift[0] - x0 * ONE, centre_shift[1] - y0 * ONE
    cv2.circle(overlay, local_centre, radius_shift, colour, thickness, cv2.LINE_AA, SHIFT)
    cv2.addWeighted(overlay, float(alpha), roi, 1.0 - float(alpha), 0, dst=roi)


# --------------------------------------------------------------------- camera

def _camera_frame(
    drive, pose: np.ndarray, t_ns: int, width: int, height: int,
    crop_y: int | None = None, crop_h: int | None = None,
):
    raw = drive.camera.at(t_ns)  # BGR 819x1024, rectified
    calib = drive.drive.calib.cameras[0]
    T_cam_enu = compose(calib.T_cam_lidar, invert(pose))
    K = np.asarray(calib.camera_matrix, dtype=np.float64).copy()
    if crop_y is None:
        image = cv2.resize(raw, (width, height), interpolation=cv2.INTER_AREA)
        K[0] *= width / float(calib.image_width)
        K[1] *= height / float(calib.image_height)
    else:
        crop = raw[crop_y : crop_y + crop_h, :]
        image = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
        # Scale intrinsics into the cropped, resized frame.
        image_h = raw.shape[0]
        K[0] *= width / float(calib.image_width)
        K[1] *= (image_h / float(calib.image_height)) * (height / float(crop_h))
        K[1, 2] -= crop_y * (height / float(crop_h))
    return image, T_cam_enu, K


def _draw_projected_edges(
    overlay: np.ndarray, T_cam_enu: np.ndarray, K: np.ndarray, ego_xy: np.ndarray,
    center_enu: np.ndarray, size: np.ndarray, yaw_enu: float,
    colour: tuple[int, int, int], thickness: int,
) -> None:
    center = np.asarray(center_enu, dtype=np.float64).reshape(3)
    dx, dy = float(center[0] - ego_xy[0]), float(center[1] - ego_xy[1])
    if dx * dx + dy * dy > CAMERA_RANGE_M * CAMERA_RANGE_M:
        return
    T = T_cam_enu
    depth_z = float(T[2, 0] * center[0] + T[2, 1] * center[1] + T[2, 2] * center[2] + T[2, 3])
    if depth_z <= 0.5:
        return  # boxes behind the camera never paint over the bonnet
    depth, uv = project_box(T, K, center, size, yaw_enu)
    for start, end in EDGES:
        if depth[start] <= NEAR_DEPTH_M or depth[end] <= NEAR_DEPTH_M:
            continue
        u0 = min(8000.0, max(-8000.0, float(uv[start, 0])))
        v0 = min(8000.0, max(-8000.0, float(uv[start, 1])))
        u1 = min(8000.0, max(-8000.0, float(uv[end, 0])))
        v1 = min(8000.0, max(-8000.0, float(uv[end, 1])))
        cv2.line(
            overlay, (int(round(u0 * ONE)), int(round(v0 * ONE))),
            (int(round(u1 * ONE)), int(round(v1 * ONE))), colour, thickness, cv2.LINE_AA, SHIFT,
        )


def _blend_projected_box(
    image: np.ndarray, T_cam_enu: np.ndarray, K: np.ndarray, ego_xy: np.ndarray,
    center_enu: np.ndarray, size: np.ndarray, yaw_enu: float,
    colour: tuple[int, int, int], thickness: int, alpha: float,
) -> None:
    center = np.asarray(center_enu, dtype=np.float64).reshape(3)
    dx, dy = float(center[0] - ego_xy[0]), float(center[1] - ego_xy[1])
    if dx * dx + dy * dy > CAMERA_RANGE_M * CAMERA_RANGE_M:
        return
    T = T_cam_enu
    if float(T[2, 0] * center[0] + T[2, 1] * center[1] + T[2, 2] * center[2] + T[2, 3]) <= 0.5:
        return
    depth, uv = project_box(T, K, center, size, yaw_enu)
    segments = []
    for start, end in EDGES:
        if depth[start] <= NEAR_DEPTH_M or depth[end] <= NEAR_DEPTH_M:
            continue
        segments.extend((uv[start], uv[end]))
    if not segments:
        return
    coords = np.clip(np.asarray(segments, dtype=np.float64), -8000.0, 8000.0)
    x0, y0, x1, y1 = _clipped_roi(image, coords[:, 0], coords[:, 1], thickness, None)
    if x1 <= x0 or y1 <= y0:
        return
    roi = image[y0:y1, x0:x1]
    overlay = roi.copy()
    offset = np.array([x0 * ONE, y0 * ONE], dtype=np.int64)
    for index in range(0, len(coords), 2):
        a = _shift(coords[index]) - offset
        b = _shift(coords[index + 1]) - offset
        cv2.line(overlay, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), colour, thickness, cv2.LINE_AA, SHIFT)
    cv2.addWeighted(overlay, float(alpha), roi, 1.0 - float(alpha), 0, dst=roi)


def _draw_boxes_on_camera(
    image: np.ndarray, pose: np.ndarray, tracks, missed, false: set[int],
    T_cam_enu: np.ndarray, K: np.ndarray,
) -> None:
    ego_xy = np.asarray(pose[:2, 3], dtype=np.float64)
    overlay = image.copy()
    faded = []
    for box in missed:
        alpha = float(box.alpha)
        if alpha <= 0.02:
            continue
        if alpha < 0.98:
            faded.append((box.center_enu, box.size_lwh, box.yaw_enu, MISSED_COLOUR, 1, 0.9 * alpha))
        else:
            _draw_projected_edges(
                overlay, T_cam_enu, K, ego_xy, box.center_enu, box.size_lwh, box.yaw_enu,
                MISSED_COLOUR, 1,
            )
    for track in tracks:
        alpha = float(track.alpha)
        if alpha <= 0.02:
            continue
        colour = FALSE_COLOUR if track.track_id in false else TRACK_COLOUR
        if alpha < 0.98:
            faded.append((track.center_enu, track.size_lwh, track.yaw_enu, colour, 2, 0.92 * alpha))
        else:
            _draw_projected_edges(
                overlay, T_cam_enu, K, ego_xy, track.center_enu, track.size_lwh, track.yaw_enu,
                colour, 2,
            )
    cv2.addWeighted(overlay, 0.9, image, 0.1, 0, dst=image)
    for center, size, yaw, colour, thickness, alpha in faded:
        _blend_projected_box(image, T_cam_enu, K, ego_xy, center, size, yaw, colour, thickness, alpha)


# -------------------------------------------------------------------- top-down

def _draw_lidar(
    panel: np.ndarray, view: TopDownView, xyz_lidar: np.ndarray, T_enu_lidar: np.ndarray,
    range_m: float = 65.0, alpha: float = 0.9, stride: int = 1,
) -> None:
    xyz = np.asarray(xyz_lidar, dtype=np.float64)
    if stride > 1:
        xyz = xyz[::stride]
    # Cheap range and height gate in the lidar frame before any matrix work.
    r2 = xyz[:, 0] ** 2 + xyz[:, 1] ** 2
    keep = (r2 <= (range_m + 1.0) ** 2) & (xyz[:, 2] > -3.0) & (xyz[:, 2] < 6.0)
    if not keep.any():
        return
    xyz = xyz[keep]
    z = xyz[:, 2]
    world = transform_points(T_enu_lidar, xyz)
    px = view.pixels(world[:, :2])
    lx, ly = px[:, 0], px[:, 1]
    h, w = panel.shape[:2]
    inside = (lx >= 1) & (lx < w - 2) & (ly >= 1) & (ly < h - 2)
    if not inside.any():
        return
    lx, ly, z = lx[inside], ly[inside], z[inside]
    ix = np.floor(lx).astype(np.int64)
    iy = np.floor(ly).astype(np.int64)
    fx, fy = lx - ix, ly - iy
    # Points on taller objects read slightly brighter, still neutral grey.
    weight = 0.6 + 0.4 * np.clip((z + 1.0) / 3.5, 0.0, 1.0)
    base = weight[:, None] * np.asarray(LIDAR_COLOUR, dtype=np.float32) * (2.4 * alpha)
    # Bilinear sub-pixel splat: intensity follows the fractional position, so dots drift smoothly.
    taps = (
        (iy, ix, (1 - fx) * (1 - fy)),
        (iy, ix + 1, fx * (1 - fy)),
        (iy + 1, ix, (1 - fx) * fy),
        (iy + 1, ix + 1, fx * fy),
    )
    for rows, cols, fraction in taps:
        panel[rows, cols] = np.clip(base * fraction[:, None], 0.0, 255.0).astype(np.uint8)


def _draw_rings(
    panel: np.ndarray, view: TopDownView, text: _Text, style: Style,
    label_rings: tuple[float, ...] = (25.0, 50.0),
) -> None:
    cx, cy = view.center_px
    for metres in (10, 20, 25, 30, 40, 50):
        radius = metres * view.scale
        if cy - radius < 0 or cy - radius > panel.shape[0] or cy + radius < 0:
            continue
        strong = metres in label_rings
        _circle(panel, (cx, cy), radius, RING_STRONG if strong else RING_COLOUR, 1)
    for metres in label_rings:
        radius = metres * view.scale
        top = cy - radius
        if 10 < top < panel.shape[0] - 20:
            text.put(
                panel, f"{int(metres)} m", cx + 8, top - 7, 17,
                style.colour("text_faint"),
            )


def _draw_topdown(
    panel: np.ndarray, view: TopDownView, xyz, sweep_T: np.ndarray, tracks, missed, false: set[int],
    text: _Text, style: Style, label_rings: tuple[float, ...] = (25.0, 50.0), lidar_stride: int = 1,
) -> None:
    clip = (0, 0, panel.shape[1], panel.shape[0])
    _draw_rings(panel, view, text, style, label_rings)
    _draw_lidar(panel, view, xyz, sweep_T, 65.0, 0.9, lidar_stride)

    for track in tracks:
        trail = np.asarray(track.trail, dtype=np.float64).reshape(-1, 2)
        if len(trail) < 2 or float(track.alpha) <= 0.05:
            continue
        px = view.pixels(trail)
        # Skip polylines entirely outside the panel.
        if not (
            px[:, 0].max() >= clip[0] and px[:, 0].min() <= clip[2]
            and px[:, 1].max() >= clip[1] and px[:, 1].min() <= clip[3]
        ):
            continue
        colour = FALSE_COLOUR if track.track_id in false else TRACK_COLOUR
        _polyline(panel, px, _dim(colour, 0.5 * float(track.alpha)), 2, 1.0, False, clip)

    for track in tracks:
        if track.path is None or float(track.alpha) <= 0.05:
            continue
        path = np.asarray(track.path, dtype=np.float64).reshape(-1, 2)
        if len(path) < 2:
            continue
        px = view.pixels(path)
        if not (
            px[:, 0].max() >= clip[0] and px[:, 0].min() <= clip[2]
            and px[:, 1].max() >= clip[1] and px[:, 1].min() <= clip[3]
        ):
            continue
        _gradient_polyline(panel, px, PATH_COLOUR, 2, 0.92, 0.18, clip)

    def draw_box(center, size, yaw, colour, thickness, alpha):
        c, s = math.cos(yaw), math.sin(yaw)
        hl, hw = float(size[0]) / 2.0, float(size[1]) / 2.0
        cx0, cy0 = float(center[0]), float(center[1])
        corners = np.array(
            [
                (cx0 - c * hl + s * hw, cy0 - s * hl - c * hw),   # (-hl, -hw)
                (cx0 - c * hl - s * hw, cy0 - s * hl + c * hw),   # (-hl, +hw)
                (cx0 + c * hl - s * hw, cy0 + s * hl + c * hw),   # (+hl, +hw)
                (cx0 + c * hl + s * hw, cy0 + s * hl - c * hw),   # (+hl, -hw)
                (cx0, cy0),
                (cx0 + c * hl, cy0 + s * hl),
            ],
            dtype=np.float64,
        )
        px = view.pixels(corners)
        _polyline(panel, px[:4], colour, thickness, alpha, closed=True, clip=clip)
        _polyline(panel, px[4:6], colour, thickness, alpha, closed=False, clip=clip)

    for missed_box in missed:
        alpha = float(missed_box.alpha)
        if alpha > 0.05:
            draw_box(
                missed_box.center_enu, missed_box.size_lwh, missed_box.yaw_enu,
                MISSED_COLOUR, 2, min(1.0, alpha),
            )

    for track in tracks:
        alpha = float(track.alpha)
        if alpha <= 0.05:
            continue
        colour = FALSE_COLOUR if track.track_id in false else TRACK_COLOUR
        draw_box(track.center_enu, track.size_lwh, track.yaw_enu, colour, 2, min(1.0, alpha))

    cx, cy = view.center_px
    ego_rgb = _bgr(style.colour("text"))
    triangle = np.array(
        [(cx, cy - 15.0), (cx - 9.0, cy + 10.0), (cx + 9.0, cy + 10.0)], dtype=np.float64
    )
    _filled_polygon(panel, triangle, ego_rgb, 1.0, clip)


# -------------------------------------------------------------------- legends

def _draw_legend(
    canvas: np.ndarray, text: _Text, style: Style,
    items: list[tuple[str, tuple[int, int, int], str]], centre_x: float, baseline: float,
    backing_bgr: tuple[int, int, int],
) -> None:
    size = 21
    gap, swatch_gap, box_w, line_w = 28, 9, 22, 26
    widths = []
    for kind, _, label in items:
        swatch = line_w if kind == "line" else box_w
        widths.append(swatch + swatch_gap + text.width(label, size))
    total = sum(widths) + gap * (len(items) - 1)
    x = centre_x - total / 2.0
    _fill(canvas, x - 18, baseline - 19, x + total + 18, baseline + 8, backing_bgr, 0.72)
    rgb_dim = style.colour("text_dim")
    for (kind, colour, label), width in zip(items, widths):
        if kind == "line":
            cv2.line(
                canvas, (int(round(x)), int(round(baseline - 7))),
                (int(round(x + line_w)), int(round(baseline - 7))),
                colour, 2, cv2.LINE_AA,
            )
            x += line_w + swatch_gap
        else:
            cv2.rectangle(
                canvas, (int(round(x)), int(round(baseline - 14))),
                (int(round(x + box_w)), int(round(baseline - 1))),
                colour, 2, cv2.LINE_AA,
            )
            x += box_w + swatch_gap
        text.put(canvas, label, x, baseline, size, rgb_dim)
        x += text.width(label, size) + gap


# -------------------------------------------------------------------- AllScene

class AllScene:
    """Left: front camera and data strip. Right: LiDAR top-down with tracks and forecasts."""

    def __init__(self, drive, style: Style | None = None):
        self.drive = drive
        self.style = style or Style(STYLE_PATH)
        self.text = _Text(self.style)
        self.first_ns = int(drive.first_ns)
        self.last_ns = int(drive.last_ns)
        self.duration_s = max(0.0, (self.last_ns - self.first_ns) * 1e-9)
        self._bg = _bgr(self.style.colour("panel_bg"))
        self._card = _bgr(self.style.colour("card_bg"))
        self._accent_soft = _bgr(self.style.colour("accent_soft"))
        self._divider = (48, 44, 38)
        self._times, self._tracked, self._missed = self._precompute_counts()

    def _precompute_counts(self):
        count = max(2, int(math.ceil(self.duration_s * 20.0)) + 1)
        times = np.linspace(self.first_ns, self.last_ns, count).astype(np.int64)
        tracked = np.zeros(count, dtype=np.float64)
        missed = np.zeros(count, dtype=np.float64)
        for index, ts in enumerate(times):
            counts = self.drive.counts(int(ts))
            tracked[index] = counts["tracked"]
            missed[index] = counts["missed"]
        return times, tracked, missed

    def _draw_strip(self, canvas: np.ndarray, t_ns: int) -> None:
        text = self.text
        rgb_text = self.style.colour("text")
        rgb_dim = self.style.colour("text_dim")
        rgb_faint = self.style.colour("text_faint")

        cv2.line(canvas, (HALF, 768), (HALF, HEIGHT), self._divider, 1, cv2.LINE_AA)
        text.put(canvas, "Ego speed and counts within 50 m", 24, 792, 23, rgb_text)

        speed_kmh = self.drive.ego_speed(t_ns) * 3.6
        counts = self.drive.counts(t_ns)
        rows = (
            ("ego speed", f"{speed_kmh:.0f}", rgb_text, "km/h"),
            ("tracked now", str(int(counts["tracked"])), _rgb(TRACK_COLOUR), ""),
            ("missed now", str(int(counts["missed"])), _rgb(MISSED_COLOUR), ""),
        )
        for index, (label, value, colour, unit) in enumerate(rows):
            y = 858 + 72 * index
            text.put(canvas, label, 24, y - 4, 20, rgb_dim)
            text.put(canvas, value, 168, y, 52, colour, bold=True)
            if unit:
                value_w = text.width(value, 52, bold=True)
                text.put(canvas, unit, 168 + value_w + 10, y - 2, 22, rgb_dim)

        x0, x1, top, bottom = 404, 940, 804, 1058
        span = max(1e-9, float(self.last_ns - self.first_ns))
        vmax = float(max(2, int(math.ceil(max(self._tracked.max(), self._missed.max(), 0.0)))))
        frac = float(np.clip((t_ns - self.first_ns) / span, 0.0, 1.0))

        cv2.rectangle(canvas, (x0, top), (x1, bottom), CHART_BORDER, 1, cv2.LINE_AA)
        text.put(canvas, "0 s", x0 + 10, top + 21, 18, rgb_dim)
        text.put(canvas, f"{self.duration_s:.1f} s", x1 - 10, top + 21, 18, rgb_dim, align="right")
        legend_items = [("line", TRACK_COLOUR, "tracked"), ("line", MISSED_COLOUR, "missed")]
        l_size, l_gap, l_line = 18, 22, 20
        l_widths = [l_line + 7 + text.width(label, l_size) for _, _, label in legend_items]
        cursor = (x0 + x1) / 2.0 - (sum(l_widths) + l_gap) / 2.0
        for (_, colour, label), width in zip(legend_items, l_widths):
            cv2.line(
                canvas, (int(round(cursor)), top + 15), (int(round(cursor + l_line)), top + 15),
                colour, 2, cv2.LINE_AA,
            )
            text.put(canvas, label, cursor + l_line + 7, top + 21, l_size, rgb_dim)
            cursor += width + l_gap
        text.put(canvas, f"0 to {int(vmax)}", x0 + 10, top + 44, 17, rgb_faint)

        px0, px1, py0, py1 = x0 + 12, x1 - 12, top + 54, bottom - 8
        x_now = px0 + frac * (px1 - px0)
        if len(self._times) >= 2:
            upto = int(np.searchsorted(self._times, t_ns, side="right"))
            if upto >= 1:
                xs = px0 + (self._times[:upto] - self.first_ns) / span * (px1 - px0)
                for values, colour in ((self._tracked, TRACK_COLOUR), (self._missed, MISSED_COLOUR)):
                    ys = py1 - values[:upto] / vmax * (py1 - py0)
                    pts = np.stack([xs, ys], axis=1)
                    if len(pts) == 1:
                        _circle(canvas, (pts[0, 0], pts[0, 1]), 3.0, colour, -1)
                    else:
                        _polyline(canvas, pts, colour, 3, 1.0)
        _polyline(canvas, np.array([[x_now, py0 - 4], [x_now, py1 + 4]]), self._accent_soft, 2, 1.0)
        for value, colour in ((counts["tracked"], TRACK_COLOUR), (counts["missed"], MISSED_COLOUR)):
            y_now = py1 - float(value) / vmax * (py1 - py0)
            _circle(canvas, (x_now, y_now), 5.0, colour, -1)

    def frame(self, t_s: float) -> np.ndarray:
        t_ns = int(round(self.first_ns + float(t_s) * 1e9))
        t_ns = min(max(t_ns, self.first_ns), self.last_ns)
        canvas = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
        canvas[:] = self._bg

        drive = self.drive
        pose = drive.pose(t_ns)
        tracks = drive.tracks(t_ns)
        missed = drive.missed(t_ns)
        false = drive.false_ids(t_ns)
        image, T_cam_enu, K = _camera_frame(drive, pose, t_ns, 960, 768)
        _draw_boxes_on_camera(image, pose, tracks, missed, false, T_cam_enu, K)
        canvas[0:768, 0:960] = image
        _fill(canvas, 0, 0, 960, 42, self._card, 0.66)
        self.text.put(
            canvas, "Front camera | tracked and missed boxes", 16, 29, 23,
            self.style.colour("text"),
        )
        self._draw_strip(canvas, t_ns)

        panel = np.empty((HEIGHT, HALF, 3), dtype=np.uint8)
        panel[:] = self._bg
        ego_xy = (float(pose[0, 3]), float(pose[1, 3]))
        ego_py = 0.65 * HEIGHT
        view = TopDownView(
            HALF, HEIGHT, ego_xy, yaw_of(pose), ego_py / 55.0, center_px=(HALF / 2.0, ego_py)
        )
        xyz, sweep_T = drive.lidar(t_ns)
        _draw_topdown(panel, view, xyz, sweep_T, tracks, missed, false, self.text, self.style, (25.0, 50.0))
        _fill(panel, 0, 0, HALF, 42, self._card, 0.62)
        self.text.put(
            panel, "LiDAR, tracks and 3 s forecast | front is up", 30, 29, 23,
            self.style.colour("text"),
        )
        canvas[0:HEIGHT, HALF:WIDTH] = panel

        _draw_legend(
            canvas, self.text, self.style,
            [
                ("box", TRACK_COLOUR, "tracked"),
                ("line", PATH_COLOUR, "predicted path"),
                ("box", MISSED_COLOUR, "missed"),
                ("box", FALSE_COLOUR, "false"),
            ],
            centre_x=HALF + HALF / 2.0, baseline=1014, backing_bgr=self._card,
        )
        return canvas


# ----------------------------------------------------------------- CompareScene

class CompareScene:
    """Clear on the left, snow on the right: camera above, LiDAR top-down below."""

    def __init__(self, pair, style: Style | None = None):
        self.pair = pair
        self.style = style or Style(STYLE_PATH)
        self.text = _Text(self.style)
        self.first_ns = int(pair.first_ns)
        self.last_ns = int(pair.last_ns)
        self.duration_s = max(0.0, (self.last_ns - self.first_ns) * 1e-9)
        self._bg = _bgr(self.style.colour("panel_bg"))
        self._card = _bgr(self.style.colour("card_bg"))
        self._divider = (48, 44, 38)

    def _draw_side(self, canvas: np.ndarray, x_off: int, drive, t_ns: int) -> None:
        pose = drive.pose(t_ns)
        tracks = drive.tracks(t_ns)
        missed = drive.missed(t_ns)
        false = drive.false_ids(t_ns)
        image, T_cam_enu, K = _camera_frame(drive, pose, t_ns, 960, 540, crop_y=128, crop_h=576)
        _draw_boxes_on_camera(image, pose, tracks, missed, false, T_cam_enu, K)
        canvas[0:540, x_off : x_off + 960] = image

        panel = np.empty((496, 960, 3), dtype=np.uint8)
        panel[:] = self._bg
        ego_xy = (float(pose[0, 3]), float(pose[1, 3]))
        ego_py = 0.65 * 496.0
        view = TopDownView(
            960, 496, ego_xy, yaw_of(pose), ego_py / 45.0, center_px=(480.0, ego_py)
        )
        xyz, sweep_T = drive.lidar(t_ns)
        _draw_topdown(panel, view, xyz, sweep_T, tracks, missed, false, self.text, self.style, (20.0, 40.0), 2)
        canvas[540:1036, x_off : x_off + 960] = panel

    def frame(self, t_s: float) -> np.ndarray:
        t_ns = int(round(self.first_ns + float(t_s) * 1e9))
        t_ns = min(max(t_ns, self.first_ns), self.last_ns)
        clear_ns = int(self.pair.clear_time(t_ns))
        canvas = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
        canvas[:] = self._bg

        self._draw_side(canvas, 0, self.pair.clear, clear_ns)
        self._draw_side(canvas, HALF, self.pair.snow, t_ns)
        cv2.line(canvas, (HALF, 0), (HALF, 1036), self._divider, 1, cv2.LINE_AA)

        _draw_legend(
            canvas, self.text, self.style,
            [
                ("box", TRACK_COLOUR, "tracked"),
                ("line", PATH_COLOUR, "predicted path"),
                ("box", MISSED_COLOUR, "missed"),
                ("box", FALSE_COLOUR, "false"),
            ],
            centre_x=WIDTH / 2.0, baseline=1068, backing_bgr=self._card,
        )
        return canvas
