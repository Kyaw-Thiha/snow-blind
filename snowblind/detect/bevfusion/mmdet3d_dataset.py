"""mmdet3d Det3DDataset for BEVFusion fed from torch-free view records."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from PIL import Image

from snowblind.data.geometry import invert
from snowblind.data.records import DriveInfo
from snowblind.detect.bevfusion.view import (
    BEVFusionFrame,
    GROUND_Z_SHIFT,
    INTENSITY_SCALE,
    LIDAR_Y_FORWARD_ROTATION,
    build_views,
)

NU_SCENES_CLASSES = (
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
)
META_KEYS = (
    "cam2img",
    "ori_cam2img",
    "lidar2cam",
    "lidar2img",
    "cam2lidar",
    "ori_lidar2img",
    "img_aug_matrix",
    "lidar_aug_matrix",
    "box_type_3d",
    "box_mode_3d",
    "sample_idx",
    "lidar_path",
    "img_path",
    "num_pts_feats",
)


def resize_crop_image(
    image: np.ndarray, final_dim: tuple[int, int] = (256, 704)
) -> tuple[np.ndarray, np.ndarray]:
    """Resize/crop to final_dim like BEVFusion ImageAug3D, using the actual image width."""
    height, width = image.shape[:2]
    out_height, out_width = int(final_dim[0]), int(final_dim[1])
    resize = max(out_width / width, out_height / height)
    new_width, new_height = int(width * resize), int(height * resize)
    if new_width < out_width or new_height < out_height:
        raise ValueError(
            f"resized image {new_width}x{new_height} smaller than final_dim "
            f"{out_width}x{out_height}"
        )
    crop_w = int(max(0, new_width - out_width) / 2)
    crop_h = new_height - out_height
    pil = Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB")
    resized = pil.resize((new_width, new_height))
    cropped = np.asarray(
        resized.crop((crop_w, crop_h, crop_w + out_width, crop_h + out_height))
    )
    img_aug = np.eye(4, dtype=np.float32)
    img_aug[0, 0] = img_aug[1, 1] = np.float32(resize)
    img_aug[0, 3] = np.float32(-crop_w)
    img_aug[1, 3] = np.float32(-crop_h)
    return cropped, img_aug


def load_frame_points(
    data_info: dict,
    y_forward: bool = False,
    drop_near_snow: bool = False,
    z_shift: float = GROUND_Z_SHIFT,
    intensity_scale: float = INTENSITY_SCALE,
    intensity_max: float | None = None,
    row_step: int = 1,
) -> np.ndarray:
    """Load the keyframe and sweep lidar scans as (N, 5) nuScenes-convention features."""
    from snowblind.detect.bevfusion.view import (
        lidar_point_features,
        near_snow_mask,
        row_mask,
    )

    timestamp = float(data_info["timestamp"])
    current = np.fromfile(data_info["lidar_points"]["lidar_path"], dtype=np.float32)
    current = current.reshape(-1, 4)
    current = current[row_mask(current, row_step)]
    if drop_near_snow:
        current = current[~near_snow_mask(current)]
    points = [
        lidar_point_features(
            current,
            z_shift=z_shift,
            intensity_scale=intensity_scale,
            intensity_max=intensity_max,
            y_forward=y_forward,
        )
    ]
    for sweep in data_info.get("lidar_sweeps", []):
        raw = np.fromfile(
            sweep["lidar_points"]["lidar_path"], dtype=np.float32
        ).reshape(-1, 4)
        # Row selection uses each scan's own elevation angles before it is moved.
        raw = raw[row_mask(raw, row_step)]
        # Same close-range filter as LoadPointsFromMultiSweeps (|x|, |y| < 1 m).
        raw = raw[~((np.abs(raw[:, 0]) < 1.0) & (np.abs(raw[:, 1]) < 1.0))]
        lidar2sensor = np.asarray(
            sweep["lidar_points"]["lidar2sensor"], dtype=np.float32
        )
        xyz = raw[:, :3] @ lidar2sensor[:3, :3] - lidar2sensor[:3, 3]
        aligned = np.column_stack([xyz, raw[:, 3]]).astype(np.float32)
        if drop_near_snow:
            aligned = aligned[~near_snow_mask(aligned)]
        features = lidar_point_features(
            aligned,
            z_shift=z_shift,
            intensity_scale=intensity_scale,
            intensity_max=intensity_max,
            time_offset_s=timestamp - float(sweep["timestamp"]),
            y_forward=y_forward,
        )
        points.append(features)
    return np.ascontiguousarray(np.concatenate(points, axis=0), dtype=np.float32)


def _stack_transforms(images: dict, key: str) -> np.ndarray:
    return np.stack([np.asarray(item[key], dtype=np.float32) for item in images.values()])


class SnowblindLoadFrame:
    """Pipeline transform: load points and images, resize/crop to final_dim, set meta keys."""

    def __init__(
        self,
        final_dim: tuple[int, int] = (256, 704),
        load_images: bool = True,
        y_forward: bool = False,
        drop_near_snow: bool = False,
        z_shift: float = GROUND_Z_SHIFT,
        intensity_scale: float = INTENSITY_SCALE,
        intensity_max: float | None = None,
        row_step: int = 1,
    ):
        self.final_dim = (int(final_dim[0]), int(final_dim[1]))
        self.load_images = load_images
        self.y_forward = bool(y_forward)
        self.drop_near_snow = bool(drop_near_snow)
        self.z_shift = float(z_shift)
        self.intensity_scale = float(intensity_scale)
        self.intensity_max = None if intensity_max is None else float(intensity_max)
        self.row_step = int(row_step)

    def __call__(self, results: dict) -> dict:
        import torch

        results["points"] = torch.from_numpy(
            load_frame_points(
                results,
                self.y_forward,
                self.drop_near_snow,
                z_shift=self.z_shift,
                intensity_scale=self.intensity_scale,
                intensity_max=self.intensity_max,
                row_step=self.row_step,
            )
        )
        results["lidar_aug_matrix"] = np.eye(4, dtype=np.float32)
        results["lidar_path"] = results["lidar_points"]["lidar_path"]
        results["num_pts_feats"] = int(results["lidar_points"]["num_pts_feats"])
        if self.load_images:
            images = []
            aug_matrices = []
            img_paths = []
            for cam_info in results["images"].values():
                with Image.open(cam_info["img_path"]) as image:
                    pixels = np.asarray(image.convert("RGB"))
                resized, img_aug = resize_crop_image(pixels, self.final_dim)
                images.append(resized.astype(np.float32))
                aug_matrices.append(img_aug)
                img_paths.append(cam_info["img_path"])
            cam2img = _stack_transforms(results["images"], "cam2img4")
            results["img"] = images
            results["img_aug_matrix"] = np.stack(aug_matrices, axis=0)
            results["cam2img"] = cam2img
            results["ori_cam2img"] = cam2img.copy()
            results["lidar2cam"] = _stack_transforms(results["images"], "lidar2cam")
            results["cam2lidar"] = _stack_transforms(results["images"], "cam2lidar")
            results["lidar2img"] = _stack_transforms(results["images"], "lidar2img")
            results["ori_lidar2img"] = results["lidar2img"].copy()
            results["img_path"] = img_paths
        return results


def build_pipeline(
    final_dim: tuple[int, int] = (256, 704),
    use_camera: bool = True,
    y_forward: bool = False,
    drop_near_snow: bool = False,
    z_shift: float = GROUND_Z_SHIFT,
    intensity_scale: float = INTENSITY_SCALE,
    intensity_max: float | None = None,
    row_step: int = 1,
) -> list:
    """The BEVFusion test pipeline for snowblind records."""
    from mmdet3d.datasets.transforms import Pack3DDetInputs

    keys = ["img", "points"] if use_camera else ["points"]
    return [
        SnowblindLoadFrame(
            final_dim,
            use_camera,
            y_forward,
            drop_near_snow,
            z_shift=z_shift,
            intensity_scale=intensity_scale,
            intensity_max=intensity_max,
            row_step=row_step,
        ),
        Pack3DDetInputs(keys=keys, meta_keys=(*META_KEYS,)),
    ]


def raw_frames_from_context(ctx) -> list:
    """Raw lidar frames covering every processed frame and its sweeps."""
    by_stamp = {}
    for processed in ctx.frames:
        by_stamp[int(processed.frame.timestamp_ns)] = processed.frame
        for sweep in processed.sweeps:
            by_stamp[int(sweep.frame.timestamp_ns)] = sweep.frame
    return [by_stamp[stamp] for stamp in sorted(by_stamp)]


def build_views_from_context(ctx, num_sweeps: int = 4) -> list[BEVFusionFrame]:
    """Build BEVFusion views from the stage run context's processed frames."""
    raw_frames = raw_frames_from_context(ctx)
    labeled = [processed.frame for processed in ctx.frames]
    return build_views(ctx.drive, raw_frames, labeled, num_sweeps=num_sweeps)


_DATASET_CLASS = None


def _make_dataset_class():
    global _DATASET_CLASS
    if _DATASET_CLASS is not None:
        return _DATASET_CLASS
    from mmdet3d.datasets import Det3DDataset
    from mmdet3d.registry import DATASETS

    @DATASETS.register_module()
    class SnowblindBEVFusionDataset(Det3DDataset):
        """Det3DDataset exposing one data_info per view.py BEVFusionFrame."""

        METAINFO: ClassVar[dict] = {"classes": NU_SCENES_CLASSES}

        def __init__(
            self,
            drive: DriveInfo,
            views: Sequence[BEVFusionFrame],
            data_root: str | Path,
            final_dim: tuple[int, int] = (256, 704),
            modality: dict | None = None,
            pipeline: list | None = None,
            y_forward: bool = False,
            drop_near_snow: bool = False,
            z_shift: float = GROUND_Z_SHIFT,
            intensity_scale: float = INTENSITY_SCALE,
            intensity_max: float | None = None,
            row_step: int = 1,
            **kwargs: Any,
        ) -> None:
            self.drive = drive
            self.views = list(views)
            self.root = Path(data_root)
            self.final_dim = (int(final_dim[0]), int(final_dim[1]))
            self.y_forward = bool(y_forward)
            self._image_sizes: dict[str, tuple[int, int]] = {}
            if modality is None:
                modality = {"use_lidar": True, "use_camera": False}
            self.use_camera = bool(modality.get("use_camera", False))
            if pipeline is None:
                pipeline = build_pipeline(
                    self.final_dim,
                    use_camera=self.use_camera,
                    y_forward=self.y_forward,
                    drop_near_snow=drop_near_snow,
                    z_shift=z_shift,
                    intensity_scale=intensity_scale,
                    intensity_max=intensity_max,
                    row_step=row_step,
                )
            super().__init__(
                data_root=str(self.root),
                ann_file="",
                pipeline=pipeline,
                modality=modality,
                box_type_3d="LiDAR",
                test_mode=True,
                filter_empty_gt=False,
                load_eval_anns=False,
                serialize_data=False,
                **kwargs,
            )

        def load_data_list(self) -> list[dict]:
            return [{"sample_idx": index} for index in range(len(self.views))]

        def get_data_info(self, index: int) -> dict:
            return self.parse_data_info(super().get_data_info(index))

        def _image_size(self, path: Path) -> tuple[int, int]:
            key = str(path)
            if key not in self._image_sizes:
                with Image.open(path) as image:
                    width, height = image.size
                self._image_sizes[key] = (width, height)
            return self._image_sizes[key]

        def parse_data_info(self, info: dict) -> dict:
            view = self.views[int(info["sample_idx"])]
            timestamp_s = view.timestamp_ns * 1e-9
            net_from_cadc = None
            if self.y_forward:
                net_from_cadc = np.eye(4, dtype=np.float32)
                net_from_cadc[:3, :3] = LIDAR_Y_FORWARD_ROTATION
            images: dict[str, dict] = {}
            for camera in view.cameras if self.use_camera else ():
                image_path = self.root / camera.path
                width, height = self._image_size(image_path)
                intrinsic = np.asarray(camera.camera_matrix, dtype=np.float64).copy()
                intrinsic[0, :] *= width / camera.image_width
                intrinsic[1, :] *= height / camera.image_height
                cam2img = intrinsic.astype(np.float32)
                cam2img4 = np.eye(4, dtype=np.float32)
                cam2img4[:3, :3] = cam2img
                lidar2cam = np.asarray(camera.T_cam_lidar, dtype=np.float32)
                if net_from_cadc is not None:
                    # Network lidar -> CADC lidar -> camera.
                    lidar2cam = (lidar2cam @ net_from_cadc.T).astype(np.float32)
                images[camera.name] = {
                    "img_path": str(image_path),
                    "cam2img": cam2img,
                    "cam2img4": cam2img4,
                    "lidar2cam": lidar2cam,
                    "cam2lidar": invert(lidar2cam).astype(np.float32),
                    "lidar2img": (cam2img4 @ lidar2cam).astype(np.float32),
                    "ori_shape": (height, width),
                    "img_shape": (height, width),
                    "timestamp": timestamp_s,
                }
            sweeps = []
            for sweep in view.sweeps:
                transform = np.asarray(sweep.T_lidar_now_lidar_past, dtype=np.float32)
                # LoadPointsFromMultiSweeps maps p with p @ R^T - t; solve for that matrix.
                lidar2sensor = np.eye(4, dtype=np.float32)
                lidar2sensor[:3, :3] = transform[:3, :3].T
                lidar2sensor[:3, 3] = -transform[:3, 3]
                sweeps.append(
                    {
                        "lidar_points": {
                            "lidar_path": str(self.root / sweep.lidar_path),
                            "lidar2sensor": lidar2sensor,
                        },
                        "timestamp": sweep.timestamp_ns * 1e-9,
                    }
                )
            return {
                "sample_idx": int(info["sample_idx"]),
                "timestamp": timestamp_s,
                "lidar_points": {
                    "lidar_path": str(self.root / view.lidar_path),
                    "num_pts_feats": 5,
                },
                "lidar_sweeps": sweeps,
                "images": images,
                "img_path": [entry["img_path"] for entry in images.values()],
                "ego2global": np.asarray(view.T_enu_lidar, dtype=np.float32),
                "instances": [],
            }

    _DATASET_CLASS = SnowblindBEVFusionDataset
    return _DATASET_CLASS


def build_dataset(
    drive: DriveInfo,
    views: Sequence[BEVFusionFrame],
    data_root: str | Path,
    final_dim: tuple[int, int] = (256, 704),
    y_forward: bool = False,
    **kwargs: Any,
):
    """Instantiate SnowblindBEVFusionDataset (needs the detect environment)."""
    dataset_class = _make_dataset_class()
    return dataset_class(
        drive=drive,
        views=views,
        data_root=data_root,
        final_dim=final_dim,
        y_forward=y_forward,
        **kwargs,
    )
