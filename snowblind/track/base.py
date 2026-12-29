"""Track rows, Parquet IO, GT oracle and embeddings (torch-free)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from snowblind.data.classes import IGNORE
from snowblind.data.dataset import ProcessedFrame
from snowblind.data.geometry import wrap_yaw
from snowblind.data.records import DriveInfo, Frame

TRACKS_FILE = "tracks.parquet"
KF_COV_DIAG_LEN = 6

TRACKS_SCHEMA = pa.schema(
    [
        ("timestamp_ns", pa.int64()),
        ("frame_idx", pa.int32()),
        ("track_id", pa.int64()),
        ("det_id", pa.int64()),
        ("cls", pa.string()),
        ("score", pa.float32()),
        ("center_enu", pa.list_(pa.float64(), 3)),
        ("size_lwh", pa.list_(pa.float32(), 3)),
        ("yaw_enu", pa.float32()),
        ("vel_enu", pa.list_(pa.float32(), 2)),
        ("age", pa.int32()),
        ("hits", pa.int32()),
        ("misses", pa.int32()),
        ("kf_cov_diag", pa.list_(pa.float32())),
    ]
)

EMBEDDING_INDEX_SCHEMA = pa.schema(
    [
        ("timestamp_ns", pa.int64()),
        ("track_id", pa.int64()),
    ]
)


@dataclass
class Track:
    """One live track in one processed frame."""

    timestamp_ns: int
    frame_idx: int
    track_id: int
    det_id: int | None
    cls: str  # internal class
    score: float
    center_enu: np.ndarray  # (3,) float64
    size_lwh: np.ndarray  # (3,) float32
    yaw_enu: float
    vel_enu: np.ndarray  # (2,) float32
    age: int
    hits: int
    misses: int
    kf_cov_diag: list[float]


@dataclass
class Embedding:
    """Track-stage embedding rows aligned to the index."""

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


class Tracker(Protocol):
    """Stage adapter protocol: write tracks.parquet into ctx.out_dir."""

    def __call__(self, ctx: RunContext) -> None: ...


def _track_row(track: Track) -> dict[str, Any]:
    return {
        "timestamp_ns": int(track.timestamp_ns),
        "frame_idx": int(track.frame_idx),
        "track_id": int(track.track_id),
        "det_id": int(track.det_id) if track.det_id is not None else None,
        "cls": str(track.cls),
        "score": float(track.score),
        "center_enu": np.asarray(track.center_enu, dtype=np.float64).reshape(3).tolist(),
        "size_lwh": np.asarray(track.size_lwh, dtype=np.float32).reshape(3).tolist(),
        "yaw_enu": float(track.yaw_enu),
        "vel_enu": np.asarray(track.vel_enu, dtype=np.float32).reshape(2).tolist(),
        "age": int(track.age),
        "hits": int(track.hits),
        "misses": int(track.misses),
        "kf_cov_diag": [float(v) for v in track.kf_cov_diag],
    }


def write_tracks(path: str | Path, tracks: Sequence[Track]) -> Path:
    """Write tracks to a Parquet file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist([_track_row(track) for track in tracks], schema=TRACKS_SCHEMA)
    pq.write_table(table, out)
    return out


def read_tracks(path: str | Path) -> list[Track]:
    """Read tracks from a Parquet file."""
    rows = pq.read_table(path).to_pylist()
    return [
        Track(
            timestamp_ns=int(row["timestamp_ns"]),
            frame_idx=int(row["frame_idx"]),
            track_id=int(row["track_id"]),
            det_id=int(row["det_id"]) if row["det_id"] is not None else None,
            cls=row["cls"],
            score=float(row["score"]),
            center_enu=np.asarray(row["center_enu"], dtype=np.float64),
            size_lwh=np.asarray(row["size_lwh"], dtype=np.float32),
            yaw_enu=float(row["yaw_enu"]),
            vel_enu=np.asarray(row["vel_enu"], dtype=np.float32),
            age=int(row["age"]),
            hits=int(row["hits"]),
            misses=int(row["misses"]),
            kf_cov_diag=[float(v) for v in row["kf_cov_diag"]],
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


def gt_tracks(drive: DriveInfo, frames: Sequence[Frame]) -> list[Track]:
    """Oracle tracks from GT boxes; track ids count up by first appearance."""
    ordered = sorted(frames, key=lambda frame: frame.timestamp_ns)

    observations: dict[str, list[tuple[int, np.ndarray]]] = {}
    for frame in ordered:
        for box in frame.boxes:
            if box.cls != IGNORE and not box.track_id.startswith("noid_"):
                observations.setdefault(box.track_id, []).append(
                    (int(frame.timestamp_ns), np.asarray(box.center_enu[:2], dtype=np.float64))
                )

    velocities: dict[tuple[str, int], np.ndarray] = {}
    for track_id, obs in observations.items():
        obs.sort(key=lambda item: item[0])
        for index, (stamp, xy) in enumerate(obs):
            if len(obs) == 1:
                velocities[(track_id, stamp)] = np.zeros(2, dtype=np.float32)
                continue
            if index == 0:
                dt = (obs[1][0] - stamp) * 1e-9
                velocity = (obs[1][1] - xy) / dt
            elif index == len(obs) - 1:
                dt = (stamp - obs[index - 1][0]) * 1e-9
                velocity = (xy - obs[index - 1][1]) / dt
            else:
                dt = (obs[index + 1][0] - obs[index - 1][0]) * 1e-9
                velocity = (obs[index + 1][1] - obs[index - 1][1]) / dt
            velocities[(track_id, stamp)] = velocity

    track_ids: dict[str, int] = {}
    counts: dict[str, int] = {}
    tracks: list[Track] = []
    det_id = 0
    for frame in ordered:
        for box in frame.boxes:
            if box.cls == IGNORE or box.track_id.startswith("noid_"):
                continue
            det_id += 1
            if box.track_id not in track_ids:
                track_ids[box.track_id] = len(track_ids) + 1
            counts[box.track_id] = counts.get(box.track_id, 0) + 1
            hits = counts[box.track_id]
            tracks.append(
                Track(
                    timestamp_ns=int(frame.timestamp_ns),
                    frame_idx=int(frame.frame_idx),
                    track_id=track_ids[box.track_id],
                    det_id=det_id,
                    cls=box.cls,
                    score=1.0,
                    center_enu=np.asarray(box.center_enu, dtype=np.float64).reshape(3),
                    size_lwh=np.asarray(box.size, dtype=np.float32).reshape(3),
                    yaw_enu=wrap_yaw(float(box.yaw_enu)),
                    vel_enu=np.asarray(
                        velocities[(box.track_id, int(frame.timestamp_ns))],
                        dtype=np.float32,
                    ),
                    age=hits - 1,
                    hits=hits,
                    misses=0,
                    kf_cov_diag=[0.0] * KF_COV_DIAG_LEN,
                )
            )
    return tracks
