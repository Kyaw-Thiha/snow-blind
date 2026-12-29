"""Forecast rows, Parquet IO and embeddings (torch-free)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from snowblind.data.dataset import ProcessedFrame
from snowblind.data.records import DriveInfo

FORECASTS_FILE = "forecasts.parquet"

FORECASTS_SCHEMA = pa.schema(
    [
        ("anchor_ns", pa.int64()),
        ("track_id", pa.int64()),
        ("mode", pa.int8()),
        ("prob", pa.float32()),
        ("xy_enu", pa.list_(pa.list_(pa.float64(), 2))),
        ("t_offset_s", pa.list_(pa.float32())),
    ]
)

EMBEDDING_INDEX_SCHEMA = pa.schema(
    [
        ("timestamp_ns", pa.int64()),
        ("track_id", pa.int64()),
    ]
)


@dataclass
class Forecast:
    """One future trajectory for one track at one anchor frame."""

    anchor_ns: int
    track_id: int
    mode: int
    prob: float
    xy_enu: np.ndarray  # (T, 2) float64
    t_offset_s: np.ndarray  # (T,) float32


@dataclass
class Embedding:
    """Prediction-stage embedding rows aligned to the index."""

    array: np.ndarray
    timestamp_ns: np.ndarray  # (N,) int64
    track_id: np.ndarray  # (N,) int64


@dataclass
class RunContext:
    """Everything one adapter run needs for a single drive."""

    dataset: Any  # SnowblindDataset
    drive: DriveInfo
    frames: list[ProcessedFrame]
    upstream: Path | None
    out_dir: Path
    config: dict[str, Any]
    config_path: str
    run_name: str


class Forecaster(Protocol):
    """Stage adapter protocol: write forecasts.parquet into ctx.out_dir."""

    def __call__(self, ctx: RunContext) -> None: ...


def _forecast_row(forecast: Forecast) -> dict[str, Any]:
    return {
        "anchor_ns": int(forecast.anchor_ns),
        "track_id": int(forecast.track_id),
        "mode": int(forecast.mode),
        "prob": float(forecast.prob),
        "xy_enu": np.asarray(forecast.xy_enu, dtype=np.float64)
        .reshape(-1, 2)
        .tolist(),
        "t_offset_s": np.asarray(forecast.t_offset_s, dtype=np.float32)
        .reshape(-1)
        .tolist(),
    }


def write_forecasts(path: str | Path, forecasts: Sequence[Forecast]) -> Path:
    """Write forecasts to a Parquet file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(
        [_forecast_row(forecast) for forecast in forecasts], schema=FORECASTS_SCHEMA
    )
    pq.write_table(table, out)
    return out


def read_forecasts(path: str | Path) -> list[Forecast]:
    """Read forecasts from a Parquet file."""
    rows = pq.read_table(path).to_pylist()
    return [
        Forecast(
            anchor_ns=int(row["anchor_ns"]),
            track_id=int(row["track_id"]),
            mode=int(row["mode"]),
            prob=float(row["prob"]),
            xy_enu=np.asarray(row["xy_enu"], dtype=np.float64).reshape(-1, 2),
            t_offset_s=np.asarray(row["t_offset_s"], dtype=np.float32).reshape(-1),
        )
        for row in rows
    ]


def write_embedding(out_dir: str | Path, name: str, embedding: Embedding) -> None:
    """Write emb/{name}.npy and emb/{name}_index.parquet under out_dir."""
    emb_dir = Path(out_dir) / "emb"
    emb_dir.mkdir(parents=True, exist_ok=True)
    np.save(emb_dir / f"{name}.npy", np.asarray(embedding.array))
    table = pa.Table.from_pydict(
        {
            "timestamp_ns": np.asarray(embedding.timestamp_ns, dtype=np.int64),
            "track_id": np.asarray(embedding.track_id, dtype=np.int64),
        },
        schema=EMBEDDING_INDEX_SCHEMA,
    )
    pq.write_table(table, emb_dir / f"{name}_index.parquet")


def read_embedding(out_dir: str | Path, name: str) -> Embedding:
    """Read emb/{name}.npy and its index table under out_dir."""
    emb_dir = Path(out_dir) / "emb"
    array = np.load(emb_dir / f"{name}.npy", allow_pickle=False)
    table = pq.read_table(emb_dir / f"{name}_index.parquet")
    return Embedding(
        array=array,
        timestamp_ns=table["timestamp_ns"].to_numpy().astype(np.int64, copy=False),
        track_id=table["track_id"].to_numpy().astype(np.int64, copy=False),
    )
