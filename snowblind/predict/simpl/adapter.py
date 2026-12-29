"""SIMPL forecaster adapter: AV2 scenario files through SIMPL's preprocess and model."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

from snowblind.data.classes import load_classes
from snowblind.predict.av2.prepare import (
    forecast_t_offsets,
    resolve_checkpoint,
    select_anchors,
    track_frames,
    write_drive_scenarios,
)
from snowblind.predict.base import (
    Forecast,
    Embedding,
    write_embedding,
    write_forecasts,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SIMPL_ROOT = REPO_ROOT / "third_party" / "SIMPL"
_SIMPL_PATHS = (SIMPL_ROOT, SIMPL_ROOT / "data_av2")
_MODEL_CACHE: dict[tuple[str, str], object] = {}


def _activate_simpl() -> None:
    """Put SIMPL's top-level packages where DONUT's generic names cannot shadow them."""
    sys.path[:] = [
        path
        for path in sys.path
        if not (
            path
            and ("third_party/DONUT" in path or "third_party/SIMPL" in path)
        )
    ]
    for path in reversed(_SIMPL_PATHS):
        sys.path.insert(0, str(path))
    for name in list(sys.modules):
        if name.split(".")[0] in {"utils", "simpl", "config", "av2_preprocess"}:
            del sys.modules[name]


def _device(torch, config: dict) -> str:
    requested = str(config.get("device", "auto"))
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"device {requested!r} requested but CUDA is unavailable")
    return requested


def _load_model(checkpoint_path: Path, device: str):
    import torch

    key = (str(checkpoint_path), device)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    _activate_simpl()
    from config.simpl_av2_cfg import AdvCfg
    from simpl.simpl import Simpl

    cfg = AdvCfg().get_net_cfg()
    model = Simpl(cfg, torch.device(device))
    checkpoint = torch.load(
        str(checkpoint_path), map_location="cpu", weights_only=False
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    model.to(device)
    _MODEL_CACHE[key] = model
    return model


def _scenario_outputs(scenario_dir: Path, scenario_id: str, preproc, model, device: str):
    import pandas as pd
    import torch
    from av2.datasets.motion_forecasting import scenario_serialization
    from av2.map.map_api import ArgoverseStaticMap
    from simpl.av2_dataset import AV2Dataset

    full_path = scenario_dir / f"scenario_{scenario_id}.parquet"
    history_path = scenario_dir / f"scenario_history_{scenario_id}.parquet"
    df = pd.read_parquet(full_path)
    # The model only sees history; future GT stays in the full scoring scenario.
    df[df["timestep"] < 50].to_parquet(history_path, index=False)
    scenario = scenario_serialization.load_argoverse_scenario_parquet(history_path)
    static_map = ArgoverseStaticMap.from_json(
        scenario_dir / f"log_map_archive_{scenario_id}.json"
    )
    data, headers = preproc.process(scenario_id, scenario, static_map)
    row = data[0]
    orig = np.asarray(row[2], dtype=np.float64)
    rot = np.asarray(row[3], dtype=np.float64)
    trajs = row[4]

    feature_dir = scenario_dir / "features" / "val"
    feature_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data, columns=headers).to_pickle(feature_dir / f"{scenario_id}.pkl")
    dataset = AV2Dataset(
        str(feature_dir), mode="test", obs_len=50, pred_len=60
    )
    batch = dataset.collate_fn([dataset[0]])
    captured: dict[str, torch.Tensor] = {}

    def _capture(module, inputs, output):
        captured["feature"] = inputs[0].detach()

    handle = model.pred_net.register_forward_hook(_capture)
    try:
        with torch.no_grad():
            out = model(model.pre_process(batch))
    finally:
        handle.remove()
    res_cls, res_reg, _ = out
    probs = res_cls[0].detach().cpu().numpy().astype(np.float64)
    reg = res_reg[0].detach().cpu().numpy().astype(np.float64)
    feature = captured["feature"].detach().cpu().numpy().astype(np.float32)

    ctrs = np.asarray(trajs["trajs_ctrs"], dtype=np.float64)
    vecs = np.asarray(trajs["trajs_vecs"], dtype=np.float64)
    xy_by_agent = []
    for index in range(len(trajs["trajs_tid"])):
        cos, sin = float(vecs[index, 0]), float(vecs[index, 1])
        rot_act = np.array([[cos, -sin], [sin, cos]])
        p_seq = reg[index] @ rot_act.T + ctrs[index]
        xy_by_agent.append(p_seq @ rot.T + orig)
    return list(trajs["trajs_tid"]), xy_by_agent, probs, feature


def run(ctx) -> None:
    """Predict forecasts for one drive and write forecasts.parquet + agent_feat."""
    import torch

    config = ctx.config
    device = _device(torch, config)
    checkpoint_path = resolve_checkpoint(config, "simpl_av2_bezier_ckpt-fix.tar")
    _activate_simpl()
    model = _load_model(checkpoint_path, device)
    from av2_preprocess import ArgoPreprocAV2

    preproc = ArgoPreprocAV2(
        argparse.Namespace(
            obs_len=50, pred_len=60, mode="test", debug=False, viz=False
        ),
        verbose=False,
    )
    frames = track_frames(ctx)
    anchors = select_anchors(frames, float(config.get("min_history_s", 2.0)))
    classes = load_classes()
    offsets = forecast_t_offsets()
    forecasts: list[Forecast] = []
    embedding_rows: list[np.ndarray] = []
    embedding_stamps: list[int] = []
    embedding_ids: list[int] = []

    with tempfile.TemporaryDirectory(prefix=".simpl_", dir=ctx.out_dir) as tmp:
        scenarios = write_drive_scenarios(ctx, frames, anchors, tmp, classes)
        for anchor, scenario_id, scenario_dir in scenarios:
            agent_ids, xy_by_agent, probs, feature = _scenario_outputs(
                scenario_dir, scenario_id, preproc, model, device
            )
            for index, agent_id in enumerate(agent_ids):
                if agent_id == "AV":
                    continue
                track_id = int(agent_id)
                xy = xy_by_agent[index]
                for mode in range(xy.shape[0]):
                    forecasts.append(
                        Forecast(
                            anchor_ns=anchor.timestamp_ns,
                            track_id=track_id,
                            mode=mode,
                            prob=float(probs[index, mode]),
                            xy_enu=xy[mode],
                            t_offset_s=offsets,
                        )
                    )
                embedding_rows.append(feature[index])
                embedding_stamps.append(anchor.timestamp_ns)
                embedding_ids.append(track_id)

    write_forecasts(ctx.out_dir / "forecasts.parquet", forecasts)
    array = (
        np.stack(embedding_rows).astype(np.float32)
        if embedding_rows
        else np.zeros((0, 128), dtype=np.float32)
    )
    write_embedding(
        ctx.out_dir,
        "agent_feat",
        Embedding(
            array=array,
            timestamp_ns=np.asarray(embedding_stamps, dtype=np.int64),
            track_id=np.asarray(embedding_ids, dtype=np.int64),
        ),
    )
