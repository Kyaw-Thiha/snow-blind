"""DONUT forecaster adapter: AV2 scenario files through DONUT's dataset and model."""

from __future__ import annotations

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
DONUT_ROOT = REPO_ROOT / "third_party" / "DONUT"
_MODEL_KWARGS = {
    "t_per_tok": 10,
    "t_hist": 50,
    "t_pred": 60,
    "num_modes": 6,
    "refine": 1,
    "over_predict": 1,
    "hidden_dim": 128,
    "edge_limit": 0.9999,
    "map_enc_radius": 50,
    "map_enc_layers": 1,
    "dec_attn_order": "trsm",
    "dec_attn_repetitions": 2,
    "dec_radius_r": 50,
    "dec_radius_s": 50,
    "lr": 5e-4,
    "weight_decay": 1e-4,
    "decay_epochs": 64,
}
_MODEL_CACHE: dict[tuple[str, str], object] = {}


def _activate_donut() -> None:
    """Put DONUT's top-level packages ahead of SIMPL's colliding names."""
    root = str(DONUT_ROOT)
    sys.path[:] = [
        path
        for path in sys.path
        if not (
            path
            and ("third_party/DONUT" in path or "third_party/SIMPL" in path)
        )
    ]
    if root not in sys.path:
        sys.path.insert(0, root)
    for name in list(sys.modules):
        if name.split(".")[0] in {
            "utils",
            "datasets",
            "predictors",
            "modules",
            "layers",
            "losses",
            "metrics",
        }:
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
    _activate_donut()
    from predictors import Donut

    model = Donut(**_MODEL_KWARGS)
    checkpoint = torch.load(
        str(checkpoint_path), map_location="cpu", weights_only=False
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    model.to(device)
    _MODEL_CACHE[key] = model
    return model


def _build_batch(scenario_dir: Path, scenario_id: str):
    import pandas as pd
    import torch
    from av2.map.map_api import ArgoverseStaticMap
    from av2.map.map_primitives import Polyline
    from av2.utils.io import read_json_file
    from datasets import ArgoverseV2Dataset
    from torch_geometric.data import Batch, HeteroData

    class _InMemoryDataset(ArgoverseV2Dataset):
        def _download(self):
            pass

        def _process(self):
            pass

    scenario_path = scenario_dir / f"scenario_{scenario_id}.parquet"
    map_path = scenario_dir / f"log_map_archive_{scenario_id}.json"
    df = pd.read_parquet(scenario_path)
    # The model only sees the history; future GT rows stay out of agent tensors.
    history = df[df["timestep"] < 50]
    map_data = read_json_file(map_path)
    centerlines = {
        lane["id"]: Polyline.from_json_data(lane["centerline"])
        for lane in map_data["lane_segments"].values()
    }
    map_api = ArgoverseStaticMap.from_json(map_path)
    dataset = _InMemoryDataset(
        root=str(scenario_dir.parent),
        split="val",
        raw_dir=str(scenario_dir.parent),
        processed_dir=str(scenario_dir / "processed_unused"),
        predict_unseen_agents=True,
    )
    agent = dataset.get_agent_features(history)
    anchor_tracks = set(
        history.loc[history["timestep"] == dataset.num_historical_steps - 1, "track_id"]
    )
    # Only agents observed at the anchor step get forecasts.
    present_at_anchor = [track_id in anchor_tracks for track_id in agent["id"]]
    map_features = dataset.get_map_features(map_api, centerlines)
    data = HeteroData()
    for key, value in agent.items():
        data["agent"][key] = value
    for group in ("map_polygon", "map_point"):
        for key, value in map_features[group].items():
            data[group][key] = value
    for edge_type in (
        ("map_point", "to", "map_polygon"),
        ("map_polygon", "to", "map_polygon"),
    ):
        for key, value in map_features[edge_type].items():
            data[edge_type][key] = value
    return Batch.from_data_list([data]), list(agent["id"]), present_at_anchor


def run(ctx) -> None:
    """Predict forecasts for one drive and write forecasts.parquet + agent_feat."""
    import torch

    config = ctx.config
    device = _device(torch, config)
    checkpoint_path = resolve_checkpoint(config, "donut.ckpt")
    _activate_donut()
    model = _load_model(checkpoint_path, device)
    frames = track_frames(ctx)
    anchors = select_anchors(frames, float(config.get("min_history_s", 2.0)))
    classes = load_classes()
    offsets = forecast_t_offsets()
    forecasts: list[Forecast] = []
    embedding_rows: list[np.ndarray] = []
    embedding_stamps: list[int] = []
    embedding_ids: list[int] = []

    with tempfile.TemporaryDirectory(prefix=".donut_", dir=ctx.out_dir) as tmp:
        scenarios = write_drive_scenarios(ctx, frames, anchors, tmp, classes)
        for anchor, scenario_id, scenario_dir in scenarios:
            batch, agent_ids, present_at_anchor = _build_batch(scenario_dir, scenario_id)
            batch = batch.to(device)
            captured: dict[str, torch.Tensor] = {}

            def _capture(module, inputs, output):
                captured["feature"] = inputs[0].detach()

            handle = model.to_pi.register_forward_hook(_capture)
            try:
                with torch.no_grad():
                    pred, pi = model(batch)
            finally:
                handle.remove()
            positions = pred[-1]["pos"][0].detach().cpu().numpy().astype(np.float64)
            probs = (
                torch.softmax(pi, dim=-1).detach().cpu().numpy().astype(np.float64)
            )
            feature = captured["feature"].detach().cpu().numpy().astype(np.float32)
            feature = feature.reshape(feature.shape[0], -1, feature.shape[-1]).mean(axis=1)
            for index, agent_id in enumerate(agent_ids):
                if agent_id == "AV" or not present_at_anchor[index]:
                    continue
                track_id = int(agent_id)
                for mode in range(positions.shape[1]):
                    forecasts.append(
                        Forecast(
                            anchor_ns=anchor.timestamp_ns,
                            track_id=track_id,
                            mode=mode,
                            prob=float(probs[index, mode]),
                            xy_enu=positions[index, mode],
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
