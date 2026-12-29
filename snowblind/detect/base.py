"""Detection rows, Parquet IO, GT oracle and embeddings (torch-free)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from snowblind.data.classes import IGNORE, load_classes
from snowblind.data.dataset import ProcessedFrame
from snowblind.data.geometry import wrap_yaw
from snowblind.data.records import DriveInfo, Frame

DETECTIONS_FILE = "detections.parquet"

DETECTIONS_SCHEMA = pa.schema(
    [
        ("timestamp_ns", pa.int64()),
        ("frame_idx", pa.int32()),
        ("det_id", pa.int64()),
        ("cls", pa.string()),
        ("cls_src", pa.string()),
        ("score", pa.float32()),
        ("center_enu", pa.list_(pa.float64(), 3)),
        ("size_lwh", pa.list_(pa.float32(), 3)),
        ("yaw_enu", pa.float32()),
        ("vel_enu", pa.list_(pa.float32(), 2)),
        ("center_lidar", pa.list_(pa.float32(), 3)),
        ("yaw_lidar", pa.float32()),
    ]
)

EMBEDDING_INDEX_SCHEMA = pa.schema(
    [
        ("timestamp_ns", pa.int64()),
        ("det_id", pa.int64()),
    ]
)


@dataclass
class Detection:
    """One detection box in one processed frame."""

    timestamp_ns: int
    frame_idx: int
    det_id: int
    cls: str  # internal class
    cls_src: str  # nuScenes class name
    score: float
    center_enu: np.ndarray  # (3,) float64
    size_lwh: np.ndarray  # (3,) float32
    yaw_enu: float
    vel_enu: np.ndarray  # (2,) float32
    center_lidar: np.ndarray  # (3,) float32
    yaw_lidar: float


@dataclass
class Embedding:
    """Detection-stage embedding rows aligned to the index."""

    array: np.ndarray
    timestamp_ns: np.ndarray  # (N,) int64
    det_id: np.ndarray  # (N,) int64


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


class Detector(Protocol):
    """Stage adapter protocol: write detections.parquet into ctx.out_dir."""

    def __call__(self, ctx: RunContext) -> None: ...


def _detection_row(detection: Detection) -> dict[str, Any]:
    return {
        "timestamp_ns": int(detection.timestamp_ns),
        "frame_idx": int(detection.frame_idx),
        "det_id": int(detection.det_id),
        "cls": str(detection.cls),
        "cls_src": str(detection.cls_src),
        "score": float(detection.score),
        "center_enu": np.asarray(detection.center_enu, dtype=np.float64)
        .reshape(3)
        .tolist(),
        "size_lwh": np.asarray(detection.size_lwh, dtype=np.float32)
        .reshape(3)
        .tolist(),
        "yaw_enu": float(detection.yaw_enu),
        "vel_enu": np.asarray(detection.vel_enu, dtype=np.float32).reshape(2).tolist(),
        "center_lidar": np.asarray(detection.center_lidar, dtype=np.float32)
        .reshape(3)
        .tolist(),
        "yaw_lidar": float(detection.yaw_lidar),
    }


def write_detections(path: str | Path, detections: Sequence[Detection]) -> Path:
    """Write detections to a Parquet file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(
        [_detection_row(detection) for detection in detections],
        schema=DETECTIONS_SCHEMA,
    )
    pq.write_table(table, out)
    return out


def read_detections(path: str | Path) -> list[Detection]:
    """Read detections from a Parquet file."""
    rows = pq.read_table(path).to_pylist()
    return [
        Detection(
            timestamp_ns=int(row["timestamp_ns"]),
            frame_idx=int(row["frame_idx"]),
            det_id=int(row["det_id"]),
            cls=row["cls"],
            cls_src=row["cls_src"],
            score=float(row["score"]),
            center_enu=np.asarray(row["center_enu"], dtype=np.float64),
            size_lwh=np.asarray(row["size_lwh"], dtype=np.float32),
            yaw_enu=float(row["yaw_enu"]),
            vel_enu=np.asarray(row["vel_enu"], dtype=np.float32),
            center_lidar=np.asarray(row["center_lidar"], dtype=np.float32),
            yaw_lidar=float(row["yaw_lidar"]),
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
            "det_id": np.asarray(embedding.det_id, dtype=np.int64),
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
        det_id=table["det_id"].to_numpy().astype(np.int64, copy=False),
    )


def gt_detections(drive: DriveInfo, frames: Sequence[Frame]) -> list[Detection]:
    """Oracle detections from GT boxes, with finite-difference track velocities."""
    classes = load_classes()
    ordered = sorted(frames, key=lambda frame: frame.timestamp_ns)

    observations: dict[str, list[tuple[int, np.ndarray]]] = {}
    for frame in ordered:
        for box in frame.boxes:
            if box.cls != IGNORE:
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

    detections: list[Detection] = []
    det_id = 0
    for frame in ordered:
        for box in frame.boxes:
            if box.cls == IGNORE:
                continue
            det_id += 1
            detections.append(
                Detection(
                    timestamp_ns=int(frame.timestamp_ns),
                    frame_idx=int(frame.frame_idx),
                    det_id=det_id,
                    cls=box.cls,
                    cls_src=classes["nuscenes"][box.cls],
                    score=1.0,
                    center_enu=np.asarray(box.center_enu, dtype=np.float64).reshape(3),
                    size_lwh=np.asarray(box.size, dtype=np.float32).reshape(3),
                    yaw_enu=wrap_yaw(float(box.yaw_enu)),
                    vel_enu=np.asarray(
                        velocities[(box.track_id, int(frame.timestamp_ns))],
                        dtype=np.float32,
                    ),
                    center_lidar=np.asarray(box.center_lidar, dtype=np.float32).reshape(3),
                    yaw_lidar=wrap_yaw(float(box.yaw_lidar)),
                )
            )
    return detections
