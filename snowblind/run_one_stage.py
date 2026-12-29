#!/usr/bin/env python3
"""Run one stage (detect, track or predict) over drives and write stage files plus meta.json."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
from snowblind.data.dataset import DATASETS, SnowblindDataset
from snowblind.detect import base as detect_base
from snowblind.predict import base as predict_base
from snowblind.run_detect_track_predict import REGISTRY, load_adapter
from snowblind.track import base as track_base

STAGE_BASES = {
    "detect": detect_base,
    "track": track_base,
    "predict": predict_base,
}
STAGE_FILES = {
    "detect": detect_base.DETECTIONS_FILE,
    "track": track_base.TRACKS_FILE,
    "predict": predict_base.FORECASTS_FILE,
}
UPSTREAM_STAGE = {"track": "detect", "predict": "track"}
UPSTREAM_FILE = {"track": "detections.parquet", "predict": "tracks.parquet"}
DEFAULT_ROOT = "/home/kevin/data/snowblind"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _repo_state() -> str:
    try:
        result = subprocess.run(
            ["git", "describe", "--dirty", "--always"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _host() -> str:
    for key in ("VAST_INSTANCE_ID", "VAST_ID", "CONTAINER_ID"):
        value = os.environ.get(key)
        if value:
            return f"vast:{value}"
    return "local"


def _checkpoint_meta(config: dict[str, Any], config_path: str) -> dict[str, Any]:
    spec = config.get("checkpoint")
    if spec is None:
        return {"name": None, "sha256": None}
    if isinstance(spec, dict):
        return {"name": spec.get("name"), "sha256": spec.get("sha256")}
    path = Path(str(spec))
    candidates = [path] if path.is_absolute() else [REPO_ROOT / path, Path(config_path).resolve().parent / path]
    existing = next((candidate for candidate in candidates if candidate.is_file()), None)
    if existing is not None:
        return {"name": existing.name, "sha256": sha256_file(existing)}
    return {"name": path.name, "sha256": None}


def _upstream_value(upstream: str) -> str:
    path = Path(upstream)
    absolute = path if path.is_absolute() else Path.cwd() / path
    try:
        return absolute.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _drive_finished(meta_path: Path) -> bool:
    if not meta_path.is_file():
        return False
    try:
        return bool(json.loads(meta_path.read_text()).get("finished"))
    except (OSError, ValueError):
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=tuple(STAGE_BASES))
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--split", required=True, choices=("all", "test", "train", "val"))
    parser.add_argument("--drives", nargs="+", default=None)
    parser.add_argument("--upstream", default=None)
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--root", default=os.environ.get("SNOWBLIND_DATA_ROOT", DEFAULT_ROOT)
    )
    parser.add_argument(
        "--runs-dir",
        default=os.environ.get("SNOWBLIND_RUNS_DIR", str(REPO_ROOT / "runs")),
    )
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args(argv)

    if args.oracle and args.stage == "predict":
        parser.error("predict has no ground-truth oracle")
    config_path = Path(args.config)
    if not config_path.is_file():
        parser.error(f"config not found: {config_path}")
    config = yaml.safe_load(config_path.read_text()) or {}
    if not isinstance(config, dict):
        parser.error(f"config must be a mapping: {config_path}")

    stage_base = STAGE_BASES[args.stage]
    if args.oracle:
        adapter_name = "oracle_gt"
        run_name = "oracle_gt"
    else:
        adapter_name = config_path.stem
        run_name = args.run_name or adapter_name
        if adapter_name not in REGISTRY[args.stage]:
            parser.error(
                f"no {args.stage} adapter named {adapter_name!r} "
                f"(known: {', '.join(sorted(REGISTRY[args.stage]))})"
            )

    upstream = Path(args.upstream) if args.upstream else None
    if args.stage != "detect" and not args.oracle and upstream is None:
        parser.error(f"--upstream is required for {args.stage}")
    if upstream is not None and not args.oracle and not upstream.is_dir():
        parser.error(f"upstream run directory not found: {upstream}")

    dataset = SnowblindDataset(
        args.root, args.dataset, None if args.split == "all" else args.split, part="labeled"
    )
    available = dataset.drives()
    drive_ids = args.drives or available
    unknown = [drive_id for drive_id in drive_ids if drive_id not in available]
    if unknown:
        parser.error(
            f"drives not available for {args.dataset}/{args.split}: {', '.join(unknown)}"
        )

    runs_dir = Path(args.runs_dir)
    config_sha = sha256_file(config_path)
    checkpoint = _checkpoint_meta(config, str(config_path))
    upstream_meta = (
        {UPSTREAM_STAGE[args.stage]: _upstream_value(args.upstream)}
        if args.stage in UPSTREAM_STAGE and args.upstream
        else {}
    )
    repo_state = _repo_state()
    lock_file = REPO_ROOT / "pixi.lock"
    pixi_lock_sha = sha256_file(lock_file) if lock_file.is_file() else None
    host = _host()

    for drive_id in drive_ids:
        out_dir = runs_dir / args.stage / run_name / args.dataset / drive_id
        meta_path = out_dir / "meta.json"
        if not args.force and _drive_finished(meta_path):
            print(f"[{args.stage}] skip {drive_id}: finished", flush=True)
            continue
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)

        if args.stage in UPSTREAM_FILE and not args.oracle:
            upstream_file = upstream / args.dataset / drive_id / UPSTREAM_FILE[args.stage]
            if not upstream_file.is_file():
                raise FileNotFoundError(f"upstream stage file not found: {upstream_file}")

        started = _utc_now()
        t0 = time.perf_counter()
        drive = dataset.drive_info(drive_id)
        selected = dataset.processed_frames(drive_id)
        frames = [item.frame for item in selected]

        if args.oracle:
            rows = (
                detect_base.gt_detections(drive, frames)
                if args.stage == "detect"
                else track_base.gt_tracks(drive, frames)
            )
            writer = detect_base.write_detections if args.stage == "detect" else track_base.write_tracks
            writer(out_dir / STAGE_FILES[args.stage], rows)
        else:
            ctx = stage_base.RunContext(
                dataset=dataset,
                drive=drive,
                frames=selected,
                upstream=upstream,
                out_dir=out_dir,
                config=config,
                config_path=str(args.config),
                run_name=run_name,
            )
            load_adapter(args.stage, adapter_name)(ctx)

        stage_file = out_dir / STAGE_FILES[args.stage]
        if not stage_file.is_file():
            raise RuntimeError(
                f"adapter {adapter_name!r} did not write {stage_file}"
            )
        elapsed = time.perf_counter() - t0
        meta = {
            "stage": args.stage,
            "adapter": adapter_name,
            "run_name": run_name,
            "config": str(args.config),
            "config_sha": config_sha,
            "checkpoint": checkpoint,
            "upstream": upstream_meta,
            "repo_state": repo_state,
            "pixi_lock_sha": pixi_lock_sha,
            "host": host,
            "started": started,
            "finished": _utc_now(),
            "n_frames": len(frames),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        print(
            f"[{args.stage}] {drive_id}: {len(frames)} frames in {elapsed:.2f}s "
            f"-> {out_dir}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
