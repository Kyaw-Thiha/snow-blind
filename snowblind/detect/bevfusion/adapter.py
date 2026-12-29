"""BEVFusion detector adapter: mmdet3d model + nuScenes checkpoint -> detections and embeddings."""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

from snowblind.data.classes import IGNORE, load_classes
from snowblind.data.geometry import transform_box, wrap_yaw
from snowblind.detect.base import (
    DETECTIONS_FILE,
    Detection,
    Embedding,
    write_detections,
    write_embedding,
)
from snowblind.detect.bevfusion import view as bev_view
from snowblind.detect.bevfusion.mmdet3d_dataset import (
    build_dataset,
    build_views_from_context,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MMDET3D_ROOT = REPO_ROOT / "third_party" / "mmdetection3d"
R2_CHECKPOINT_PREFIX = "snowblind/ckpt"
DEFAULT_SCORE_THRESHOLD = 0.05
EMBEDDING_NAMES = ("bev_pooled", "bev_ds4", "bev_near", "bev_box", "det_query")
BEV_RANGE_M = 54.0
PROPOSAL_DIM = 128  # TransFusion query_feat hidden channel


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _download_url(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response, open(target, "wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)


def _checkpoint_path(spec) -> Path:
    """Resolve the checkpoint from config (local path or {name, sha256, r2_key, url})."""
    if isinstance(spec, dict):
        if spec.get("path"):
            given = Path(str(spec["path"])).expanduser()
            if given.is_file():
                return given
        name = spec["name"]
        expected = spec.get("sha256")
        r2_key = spec.get("r2_key", f"{R2_CHECKPOINT_PREFIX}/{name}")
        url = spec.get("url")
    else:
        given = Path(str(spec)).expanduser()
        if given.is_file():
            return given
        name = given.name
        expected = None
        r2_key = f"{R2_CHECKPOINT_PREFIX}/{name}"
        url = None

    cache = Path(
        os.path.expanduser(os.environ.get("SNOWBLIND_CKPT_DIR", "~/.cache/snowblind/ckpt"))
    )
    target = cache / name
    if not target.is_file():
        downloaded = False
        try:
            from snowblind.data.r2 import R2Client

            R2Client().download_file(r2_key, target)
            downloaded = target.is_file()
        except Exception:  # noqa: BLE001 - fall back to the public URL below
            downloaded = False
        if not downloaded:
            if target.exists():
                target.unlink()
            if not url:
                raise FileNotFoundError(
                    f"checkpoint {name} not in {cache} and no R2/url source"
                )
            _download_url(url, target)
    if expected:
        actual = _sha256(target)
        if actual != expected:
            raise ValueError(
                f"checkpoint {target} sha256 {actual} does not match config {expected}"
            )
    return target


def _ensure_mmdet3d_path() -> None:
    if str(MMDET3D_ROOT) not in sys.path:
        sys.path.insert(0, str(MMDET3D_ROOT))


def _mmdet3d_config(config: dict):
    from mmengine.config import Config

    # custom_imports in the mmdet3d config imports projects.BEVFusion.bevfusion.
    _ensure_mmdet3d_path()
    config_path = Path(str(config["mmdet3d_config"]))
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path
    cfg = Config.fromfile(str(config_path))
    # The full checkpoint is loaded after building; skip pretrained backbone downloads.
    cfg.model.init_cfg = None
    if cfg.model.get("img_backbone") is not None:
        cfg.model.img_backbone.init_cfg = None
    cfg.model.train_cfg = None
    return cfg


def _build_model(cfg, checkpoint_path: Path, device: str):
    import torch

    _ensure_mmdet3d_path()
    import projects.BEVFusion.bevfusion  # noqa: F401 registers BEVFusion modules
    from mmdet3d.registry import MODELS
    from mmdet3d.utils import register_all_modules

    register_all_modules(init_default_scope=True)
    model = MODELS.build(cfg.model)
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    # mmcv sparse convs store [kD, kH, kW, in, out]; nuScenes checkpoints use [out, kD, kH, kW, in].
    state_dict = {
        key: value.permute(1, 2, 3, 4, 0).contiguous()
        if isinstance(value, torch.Tensor) and value.ndim == 5
        else value
        for key, value in state_dict.items()
    }
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def _class_names(cfg) -> list[str]:
    metainfo = cfg.get("metainfo")
    if metainfo and "classes" in metainfo:
        return list(metainfo["classes"])
    if cfg.get("class_names") is not None:
        return list(cfg.class_names)
    raise ValueError("mmdet3d config has no metainfo.classes or class_names")


def _as_tensor(output):
    if isinstance(output, (list, tuple)):
        return _as_tensor(output[0])
    return output


def _unwrap_head_output(output: dict) -> dict:
    """Unwrap multi_apply output of TransFusionHead.forward to one layer dict."""
    value = output
    if isinstance(value, (list, tuple)):
        value = value[0]
    if isinstance(value, (list, tuple)):
        value = value[0]
    return value


def _extract_feat(model, inputs: dict, metas: list[dict]):
    """BEVFusion.extract_feat, releasing CUDA cache between camera and lidar branches."""
    import torch

    imgs = inputs.get("imgs", None)
    points = inputs.get("points", None)
    features = []
    if imgs is not None:
        imgs = imgs.contiguous()
        img_feature = model.extract_img_feat(
            imgs,
            [point.clone() for point in points],
            imgs.new_tensor(np.asarray([meta["lidar2img"] for meta in metas])),
            imgs.new_tensor(np.asarray([meta["cam2img"] for meta in metas])),
            imgs.new_tensor(np.asarray([meta["cam2lidar"] for meta in metas])),
            imgs.new_tensor(
                np.asarray([meta.get("img_aug_matrix", np.eye(4)) for meta in metas])
            ),
            imgs.new_tensor(
                np.asarray([meta.get("lidar_aug_matrix", np.eye(4)) for meta in metas])
            ),
            metas,
        )
        features.append(img_feature)
        if imgs.is_cuda:
            torch.cuda.empty_cache()
    features.append(model.extract_pts_feat(inputs))
    x = model.fusion_layer(features) if model.fusion_layer is not None else features[0]
    x = model.pts_backbone(x)
    x = model.pts_neck(x)
    return x


def _region_pools(bev, detections: list[Detection], y_forward: bool) -> tuple[np.ndarray, np.ndarray]:
    """BEV mean within NEAR_SNOW_RADIUS_M of the car, and the 3x3-cell mean at each box centre."""
    import torch

    size = bev.shape[-1]
    cell = 2 * BEV_RANGE_M / size
    # The encoder grid is indexed [x, y] in the network lidar frame.
    centres = (torch.arange(size, device=bev.device) + 0.5) * cell - BEV_RANGE_M
    near = torch.hypot(centres[:, None], centres[None, :]) <= bev_view.NEAR_SNOW_RADIUS_M
    near_mean = bev[0][:, near].mean(dim=1).cpu().numpy().astype(np.float32)
    if not detections:
        return near_mean, np.zeros((0, bev.shape[1]), dtype=np.float16)
    xy = np.stack([det.center_lidar[:2] for det in detections]).astype(np.float64)
    if y_forward:
        xy = xy @ bev_view.LIDAR_Y_FORWARD_ROTATION[:2, :2].T
    index = np.clip(((xy + BEV_RANGE_M) / cell).astype(np.int64), 0, size - 1)
    smooth = torch.nn.functional.avg_pool2d(bev, 3, stride=1, padding=1, count_include_pad=False)[0]
    boxes = smooth[:, index[:, 0], index[:, 1]].T
    return near_mean, boxes.to(torch.float16).cpu().numpy()


def _decode_proposals(head, preds_dicts: dict) -> dict[str, np.ndarray]:
    """Decode all 200 TransFusion proposals (unfiltered) in proposal order."""
    import torch.nn.functional as F

    preds = _unwrap_head_output(preds_dicts)
    num_proposals = head.num_proposals
    batch_score = preds["heatmap"][..., -num_proposals:].sigmoid()
    one_hot = F.one_hot(head.query_labels, num_classes=head.num_classes).permute(
        0, 2, 1
    )
    batch_score = batch_score * preds["query_heatmap_score"] * one_hot.to(
        batch_score.device
    )
    decoded = head.bbox_coder.decode(
        batch_score,
        preds["rot"][..., -num_proposals:],
        preds["dim"][..., -num_proposals:],
        preds["center"][..., -num_proposals:],
        preds["height"][..., -num_proposals:],
        preds["vel"][..., -num_proposals:],
        filter=False,
    )[0]
    return {
        "boxes": decoded["bboxes"].detach().float().cpu().numpy().astype(np.float64),
        "scores": decoded["scores"].detach().float().cpu().numpy().astype(np.float64),
        "labels": decoded["labels"].detach().cpu().numpy().astype(np.int64),
    }


def _frame_detections(
    view,
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    query_feat: np.ndarray,
    class_names: list[str],
    nuscenes_to_internal: dict[str, str],
    score_threshold: float,
    post_center_range: np.ndarray,
    start_det_id: int,
    y_forward: bool = False,
    z_shift: float = bev_view.GROUND_Z_SHIFT,
):
    """Filter proposals, map classes, convert to CADC lidar + ENU; return rows and queries."""
    in_range = (boxes[:, :3] >= post_center_range[:3]).all(axis=1) & (
        boxes[:, :3] <= post_center_range[3:]
    ).all(axis=1)
    keep = np.flatnonzero(in_range & (scores >= score_threshold))
    keep = keep[np.argsort(-scores[keep], kind="stable")]

    detections: list[Detection] = []
    queries: list[np.ndarray] = []
    det_ids: list[int] = []
    det_id = start_det_id
    T_enu_lidar = np.asarray(view.T_enu_lidar, dtype=np.float64)
    for proposal in keep:
        src_name = class_names[int(labels[proposal])]
        internal = nuscenes_to_internal.get(src_name)
        if internal is None:
            continue
        x, y, z_bottom, length, width, height, yaw, vx, vy = boxes[proposal][:9]
        if y_forward:
            # Undo network y-forward rotation back to the CADC lidar frame.
            rotation = bev_view.LIDAR_Y_FORWARD_ROTATION[:2, :2]
            xy = rotation.T @ np.array([x, y], dtype=np.float64)
            x, y = float(xy[0]), float(xy[1])
            yaw = wrap_yaw(float(yaw) - np.pi / 2.0)
            velocity = rotation.T @ np.array([vx, vy], dtype=np.float64)
            vx, vy = float(velocity[0]), float(velocity[1])
        center_lidar = np.array(
            [x, y, z_bottom + height / 2.0 - z_shift],
            dtype=np.float64,
        )
        yaw_lidar = wrap_yaw(float(yaw))
        center_enu, yaw_enu = transform_box(T_enu_lidar, center_lidar, yaw_lidar)
        vel_enu = T_enu_lidar[:3, :3] @ np.array([vx, vy, 0.0], dtype=np.float64)
        det_id += 1
        detections.append(
            Detection(
                timestamp_ns=int(view.timestamp_ns),
                frame_idx=int(view.frame_idx),
                det_id=int(det_id),
                cls=str(internal),
                cls_src=str(src_name),
                score=float(scores[proposal]),
                center_enu=center_enu,
                size_lwh=np.array([length, width, height], dtype=np.float32),
                yaw_enu=float(yaw_enu),
                vel_enu=vel_enu[:2].astype(np.float32),
                center_lidar=center_lidar.astype(np.float32),
                yaw_lidar=float(yaw_lidar),
            )
        )
        queries.append(query_feat[:, proposal])
        det_ids.append(int(det_id))
    return detections, queries, det_ids, det_id


def run(ctx) -> None:
    """Run BEVFusion inference over one drive's processed frames."""
    import torch
    from mmengine.dataset import pseudo_collate

    config = ctx.config
    modality = config.get("input_modality") or {"use_lidar": True, "use_camera": True}
    use_camera = bool(modality.get("use_camera", False))
    y_forward = bool(config.get("lidar_y_forward", False))
    final_dim = tuple(int(value) for value in config.get("final_dim", (256, 704)))
    score_threshold = float(config.get("score_threshold", DEFAULT_SCORE_THRESHOLD))
    z_shift = config.get("z_shift")
    z_shift = float(bev_view.GROUND_Z_SHIFT if z_shift is None else z_shift)
    intensity_scale = config.get("intensity_scale")
    intensity_scale = float(bev_view.INTENSITY_SCALE if intensity_scale is None else intensity_scale)
    intensity_max = config.get("intensity_max")
    intensity_max = None if intensity_max is None else float(intensity_max)
    row_step = config.get("row_step")
    row_step = int(1 if row_step is None else row_step)
    extra_classes = {
        str(source): str(internal) for source, internal in (config.get("extra_classes") or {}).items()
    }
    device = config.get("device", "auto")
    if device == "auto" or device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint_path = _checkpoint_path(config["checkpoint"])
    mmdet_cfg = _mmdet3d_config(config)
    model = _build_model(mmdet_cfg, checkpoint_path, device)
    class_names = _class_names(mmdet_cfg)
    classes = load_classes()
    nuscenes_to_internal = {
        src: internal
        for internal, src in classes["nuscenes"].items()
        if internal != IGNORE
    }
    nuscenes_to_internal.update(extra_classes)
    post_center_range = np.asarray(
        model.bbox_head.bbox_coder.post_center_range
        or [-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],
        dtype=np.float64,
    )

    views = build_views_from_context(ctx, num_sweeps=int(config.get("num_sweeps", 4)))
    dataset = build_dataset(
        ctx.drive,
        views,
        ctx.dataset.root,
        final_dim=final_dim,
        modality=modality,
        y_forward=y_forward,
        drop_near_snow=bool(config.get("drop_near_snow", False)),
        z_shift=z_shift,
        intensity_scale=intensity_scale,
        intensity_max=intensity_max,
        row_step=row_step,
    )

    captured: dict[str, object] = {}
    handles = []

    def _capture(name: str):
        def hook(_module, _inputs, output):
            captured[name] = output

        return hook

    bev_module_name = config.get("bev_module", "fusion_layer" if use_camera else "pts_middle_encoder")
    bev_module = getattr(model, bev_module_name)
    handles.append(bev_module.register_forward_hook(_capture("bev")))
    handles.append(model.bbox_head.register_forward_hook(_capture("head")))
    handles.append(model.bbox_head.decoder[0].register_forward_hook(_capture("query")))

    detections: list[Detection] = []
    next_det_id = 0
    pooled_rows: list[np.ndarray] = []
    pooled_stamps: list[int] = []
    save_feature_map = bool(config.get("save_feature_map", True))
    pool_regions = bool(config.get("pool_regions", False))
    near_rows: list[np.ndarray] = []
    box_rows: list[np.ndarray] = []
    ds4_rows: list[np.ndarray] = []
    ds4_stamps: list[int] = []
    query_rows: list[np.ndarray] = []
    query_stamps: list[int] = []
    query_det_ids: list[int] = []

    try:
        for index in range(len(dataset)):
            packed = dataset[index]
            collate = pseudo_collate([packed])
            with torch.no_grad():
                data = model.data_preprocessor(collate, False)
                inputs = data["inputs"]
                data_samples = data["data_samples"]
                metas = [sample.metainfo for sample in data_samples]
                feats = _extract_feat(model, inputs, metas)
                model.bbox_head(feats, metas)  # hooks capture head output and query_feat

            bev = _as_tensor(captured["bev"]).detach().float()
            if bev.dim() == 3:
                bev = bev.unsqueeze(0)
            if bev.shape[1] != int(config.get("bev_channels", 256)):
                raise ValueError(
                    f"bev_module {bev_module_name!r} gave {bev.shape[1]} channels, "
                    f"expected {config.get('bev_channels', 256)}"
                )
            pooled_rows.append(bev.mean(dim=(2, 3))[0].cpu().numpy().astype(np.float32))
            pooled_stamps.append(int(views[index].timestamp_ns))
            if save_feature_map:
                ds4 = torch.nn.functional.avg_pool2d(bev, kernel_size=4, stride=4)
                ds4_rows.append(ds4[0].to(torch.float16).cpu().numpy())
                ds4_stamps.append(int(views[index].timestamp_ns))

            query_feat = _as_tensor(captured["query"]).detach()
            query_feat = query_feat[0].float().cpu().numpy()  # (128, P)
            decoded = _decode_proposals(model.bbox_head, captured["head"])
            frame_dets, queries, det_ids, next_det_id = _frame_detections(
                views[index],
                decoded["boxes"],
                decoded["scores"],
                decoded["labels"],
                query_feat,
                class_names,
                nuscenes_to_internal,
                score_threshold,
                post_center_range,
                next_det_id,
                y_forward=y_forward,
                z_shift=z_shift,
            )
            detections.extend(frame_dets)
            if pool_regions:
                near_mean, box_means = _region_pools(bev, frame_dets, y_forward)
                near_rows.append(near_mean)
                box_rows.append(box_means)
            for query, det_id in zip(queries, det_ids):
                if query.shape[0] != PROPOSAL_DIM:
                    raise ValueError(
                        f"query_feat has {query.shape[0]} channels, expected {PROPOSAL_DIM}"
                    )
                query_rows.append(query.astype(np.float32))
                query_stamps.append(int(views[index].timestamp_ns))
                query_det_ids.append(int(det_id))
    finally:
        for handle in handles:
            handle.remove()

    write_detections(ctx.out_dir / DETECTIONS_FILE, detections)
    fr_ts = np.asarray(pooled_stamps, dtype=np.int64)
    frame_det_ids = np.full(len(pooled_stamps), -1, dtype=np.int64)
    write_embedding(
        ctx.out_dir,
        "bev_pooled",
        Embedding(
            array=np.stack(pooled_rows).astype(np.float32)
            if pooled_rows
            else np.zeros((0, 256), dtype=np.float32),
            timestamp_ns=fr_ts,
            det_id=frame_det_ids,
        ),
    )
    if save_feature_map:
        write_embedding(
            ctx.out_dir,
            "bev_ds4",
            Embedding(
                array=np.stack(ds4_rows).astype(np.float16)
                if ds4_rows
                else np.zeros((0, 256, 45, 45), dtype=np.float16),
                timestamp_ns=np.asarray(ds4_stamps, dtype=np.int64),
                det_id=frame_det_ids,
            ),
        )
    if pool_regions and near_rows:
        write_embedding(ctx.out_dir, "bev_near", Embedding(np.stack(near_rows), fr_ts, frame_det_ids))
        write_embedding(
            ctx.out_dir,
            "bev_box",
            Embedding(
                np.concatenate(box_rows),
                np.asarray(query_stamps, dtype=np.int64),
                np.asarray(query_det_ids, dtype=np.int64),
            ),
        )
    write_embedding(
        ctx.out_dir,
        "det_query",
        Embedding(
            array=np.stack(query_rows).astype(np.float32)
            if query_rows
            else np.zeros((0, PROPOSAL_DIM), dtype=np.float32),
            timestamp_ns=np.asarray(query_stamps, dtype=np.int64),
            det_id=np.asarray(query_det_ids, dtype=np.int64),
        ),
    )
