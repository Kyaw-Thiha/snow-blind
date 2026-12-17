"""Project lidar points and ground-truth boxes onto a labeled frame's 8 cameras.

Labeled images are undistorted, so projection uses the scaled pinhole matrix only.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from snowblind.data.cadc import load_drive  # noqa: E402
from snowblind.data.geometry import transform_points  # noqa: E402


def box_corners(center: np.ndarray, size: np.ndarray, yaw: float) -> np.ndarray:
    length, width, height = size
    local = np.array(
        [
            [x, y, z]
            for x in (-length / 2, length / 2)
            for y in (-width / 2, width / 2)
            for z in (-height / 2, height / 2)
        ]
    )
    cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
    rotation = np.array(
        [[cos_yaw, -sin_yaw, 0.0], [sin_yaw, cos_yaw, 0.0], [0.0, 0.0, 1.0]]
    )
    return local @ rotation.T + center


EDGES = [
    (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
    (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.environ.get("SNOWBLIND_DATA_ROOT", "/home/kevin/data/snowblind"))
    parser.add_argument("--dataset", default="cadc", choices=["cadc", "cadc_clear"])
    parser.add_argument("--drive", required=True, help="drive id YYYY_MM_DD/NNNN")
    parser.add_argument("--frame", type=int, default=0, help="labeled frame index")
    parser.add_argument("--out", default="/home/kevin/data/snowblind/checks")
    parser.add_argument("--cameras", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--max-depth", type=float, default=70.0)
    args = parser.parse_args()

    root = Path(args.root)
    drive, frames = load_drive(root, args.dataset, args.drive, part="labeled")
    frame = next((item for item in frames if item.frame_idx == args.frame), None)
    if frame is None:
        raise SystemExit(f"labeled frame {args.frame} not found")

    points = np.fromfile(root / frame.lidar_path, dtype=np.float32).reshape(-1, 4)
    xyz = points[:, :3].astype(np.float64)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Turbo colormap lookup, near points blue-green, far points red.
    lut = cv2.applyColorMap(
        np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO
    ).reshape(256, 3)

    date, sequence = args.drive.split("/")
    for camera_index in [int(value) for value in args.cameras.split(",") if value.strip()]:
        camera = drive.calib.cameras[camera_index]
        image_path = root / frame.camera_paths[camera_index]
        if not image_path.is_file():
            print(f"missing image: {image_path}")
            continue
        image = np.asarray(Image.open(image_path).convert("RGB"))[:, :, ::-1].copy()
        height, width = image.shape[:2]
        K = camera.camera_matrix.copy()
        K[0] *= width / camera.image_width
        K[1] *= height / camera.image_height

        cam_points = transform_points(camera.T_cam_lidar, xyz)
        depth = cam_points[:, 2]
        visible = (depth > 0.5) & (depth < args.max_depth) & np.isfinite(xyz).all(axis=1)
        projected = cam_points[visible] @ K.T
        uv = projected[:, :2] / projected[:, 2:3]
        depths = depth[visible]
        inside = (
            (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
        )
        uv = uv[inside]
        depths = depths[inside]
        # Far-to-near overwrite approximates a z-buffer without per-point draws.
        order = np.argsort(depths)[::-1]
        colors = lut[np.clip((depths[order] / args.max_depth * 255), 0, 255).astype(np.uint8)]
        pixels = np.round(uv[order]).astype(np.int32)
        valid = (
            (pixels[:, 0] >= 0) & (pixels[:, 0] < width)
            & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
        )
        image[pixels[valid, 1], pixels[valid, 0]] = colors[valid]

        for box in frame.boxes:
            corners = box_corners(box.center_lidar, box.size, box.yaw_lidar)
            cam_box = transform_points(camera.T_cam_lidar, corners)
            if (cam_box[:, 2] <= 0.2).any():
                continue
            box_proj = cam_box @ K.T
            box_uv = box_proj[:, :2] / box_proj[:, 2:3]
            if (
                (box_uv[:, 0] < -width) | (box_uv[:, 0] > 2 * width)
                | (box_uv[:, 1] < -height) | (box_uv[:, 1] > 2 * height)
            ).all():
                continue
            pts2d = np.round(box_uv).astype(np.int32)
            color = (0, 255, 255) if box.cls != "ignore" else (128, 128, 128)
            for start, end in EDGES:
                cv2.line(image, tuple(pts2d[start]), tuple(pts2d[end]), color, 1, cv2.LINE_AA)
            anchor = (int(pts2d[:, 0].min()), max(10, int(pts2d[:, 1].min()) - 3))
            cv2.putText(
                image, box.cls, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA
            )

        out_path = out_dir / f"{args.dataset}_{date}_{sequence}_labeled{frame.frame_idx:04d}_cam{camera_index:02d}.png"
        cv2.imwrite(str(out_path), image)
        print(out_path)


if __name__ == "__main__":
    main()
