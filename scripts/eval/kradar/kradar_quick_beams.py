#!/usr/bin/env python3
"""Rebuild K-Radar Test 2 beam-loss maps, tables, plots and timing."""

from __future__ import annotations

import os

# Single-threaded numeric work by default; timing pins one CPU core as well.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.cluster import KMeans

from snowblind.data.kradar_beams import (
    COL_CENTRES_DEG,
    LOW_ROWS,
    N_COLS,
    N_ROWS,
    beam_grid,
    empty_share,
)
from snowblind.eval import kradar

REPO = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = Path("/home/kevin/data/snowblind")
DEFAULT_OUT = REPO / "runs/kradar/quick/test2"
START_TABLE = REPO / "runs/kradar/start_tables/empty_beams_per_frame.csv.gz"

CLEAR_DRIVES = (5, 9, 18)
SNOW_DRIVES = (51, 52, 53, 57, 58)
ALL_DRIVES = CLEAR_DRIVES + SNOW_DRIVES
AZ_BIN_DEG = 5.0
N_AZ = 72
AZ_CENTRES_DEG = -180.0 + (np.arange(N_AZ) + 0.5) * AZ_BIN_DEG
PACKED_BYTES = N_ROWS * N_COLS // 8

# Native columns grouped into 5-degree azimuth cells.
NATIVE_AZ_BINS = (
    np.floor((COL_CENTRES_DEG + 180.0) / AZ_BIN_DEG).astype(int) % N_AZ
)
BIN_STARTS = np.searchsorted(NATIVE_AZ_BINS, np.arange(N_AZ))
BIN_BEAMS = np.bincount(NATIVE_AZ_BINS, minlength=N_AZ).astype(np.float64)

SECTOR_BINS = {
    "front": np.abs(AZ_CENTRES_DEG) <= 45.0,
    "sides": (np.abs(AZ_CENTRES_DEG) > 45.0) & (np.abs(AZ_CENTRES_DEG) <= 135.0),
    "rear": np.abs(AZ_CENTRES_DEG) > 135.0,
}
SECTOR_COLS = {
    "front": np.abs(COL_CENTRES_DEG) <= 45.0,
    "sides": (np.abs(COL_CENTRES_DEG) > 45.0) & (np.abs(COL_CENTRES_DEG) <= 135.0),
    "rear": np.abs(COL_CENTRES_DEG) > 135.0,
}
# Rear columns wrap across +-180; connect them in circular order.
REAR_INDEX = np.concatenate([
    np.flatnonzero(AZ_CENTRES_DEG > 135.0),
    np.flatnonzero(AZ_CENTRES_DEG < -135.0),
])
SECTOR_GROUPS = {
    "front": [np.flatnonzero(SECTOR_BINS["front"])],
    "sides": [
        np.flatnonzero(SECTOR_BINS["sides"] & (AZ_CENTRES_DEG < 0.0)),
        np.flatnonzero(SECTOR_BINS["sides"] & (AZ_CENTRES_DEG > 0.0)),
    ],
    "rear": [REAR_INDEX],
}
SECTORS = ("front", "sides", "rear")
COVERED_AHEAD_SHARE = 0.40
N_PATTERNS = 6
SANITY_HALF_WIDTH = 45.0


def _cached_grids(
    root: Path, cache_dir: Path, drive: int, rebuild: bool
) -> np.ndarray:
    files = sorted((root / "kradar" / str(drive) / "os2-64").glob("*.bin"))
    path = cache_dir / f"grids_{drive:02d}.npy"
    if path.is_file() and not rebuild:
        array = np.load(path, mmap_mode="r")
        if array.shape == (len(files), PACKED_BYTES):
            return array
    tmp = path.with_suffix(".tmp.npy")
    array = np.lib.format.open_memmap(
        tmp, mode="w+", dtype=np.uint8, shape=(len(files), PACKED_BYTES)
    )
    for index, lidar_file in enumerate(files):
        points = np.fromfile(lidar_file, dtype=np.float32).reshape(-1, 4)
        array[index] = np.packbits(beam_grid(points), axis=None)
    array.flush()
    del array
    tmp.replace(path)
    return np.load(path, mmap_mode="r")


def _block_class(
    missing: np.ndarray, valid: np.ndarray, sector: str
) -> tuple[int, float, str]:
    blocked = valid & SECTOR_BINS[sector][None, :] & (missing >= 0.5)
    count = int(blocked.sum())
    if count == 0:
        return 0, float("nan"), "none"
    largest = 0
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)
    for indices in SECTOR_GROUPS[sector]:
        labels, groups = ndimage.label(blocked[:, indices], structure=structure)
        if groups:
            sizes = np.bincount(labels.ravel())[1:]
            largest = max(largest, int(sizes.max()))
    fraction = largest / count
    if fraction >= 0.70:
        label = "solid"
    elif fraction < 0.40:
        label = "scattered"
    else:
        label = "mixed"
    return count, float(fraction), label


def _sector_summary(frame_metrics: pd.DataFrame, drives: tuple[int, ...]) -> pd.DataFrame:
    rows = []
    for drive in drives:
        part = frame_metrics[frame_metrics["drive"] == drive]
        for sector in SECTORS:
            row = {
                "drive": drive,
                "sector": sector,
                "n_frames": len(part),
                "covered_frames": int(part["covered"].sum()),
            }
            for prefix, subset in (("all", part), ("covered", part[part["covered"]])):
                classes = subset[f"class_{sector}"]
                blocked = classes[classes != "none"]
                row[f"{prefix}_blocked_frames"] = len(blocked)
                row[f"{prefix}_none_frames"] = int((classes == "none").sum())
                for label in ("solid", "mixed", "scattered"):
                    row[f"{prefix}_{label}"] = int((blocked == label).sum())
                    row[f"{prefix}_{label}_frac"] = (
                        float((blocked == label).mean()) if len(blocked) else float("nan")
                    )
            rows.append(row)
    return pd.DataFrame(rows)


def _plot_typical_maps(typical: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(22, 8), sharex=True, sharey=True)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgray")
    image = None
    for ax, drive in zip(axes.ravel(), ALL_DRIVES):
        part = typical[typical["drive"] == drive]
        grid = part["missing_median"].to_numpy().reshape(N_ROWS, N_AZ)
        image = ax.imshow(
            np.ma.masked_invalid(grid),
            origin="lower",
            aspect="auto",
            extent=[-180.0, 180.0, -10.7, 10.7],
            vmin=0.0,
            vmax=1.0,
            cmap=cmap,
        )
        ax.set_title(f"Drive {drive} ({kradar.weather(drive)})")
        ax.set_xlabel("Azimuth (deg)")
        ax.set_ylabel("OS2 row elevation (deg)")
        for x in (-45.0, 45.0, 135.0, -135.0):
            ax.axvline(x, color="white", linewidth=0.5, alpha=0.5)
    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.75, label="Median missing share")
    fig.suptitle("Test 2 typical missing-share maps (median per 5 deg x beam row)")
    fig.savefig(out_dir / "typical_maps.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def _plot_time_series(frame_metrics: pd.DataFrame, out_dir: Path, clear_p99: float) -> None:
    for drive in ALL_DRIVES:
        part = frame_metrics[frame_metrics["drive"] == drive].sort_values("label_index")
        fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
        x = part["label_index"].to_numpy()
        for sector, color in (("front", "tab:blue"), ("sides", "tab:orange"), ("rear", "tab:green")):
            axes[0].plot(x, part[f"raw_empty_{sector}"], color=color, linewidth=0.8, label=f"{sector} raw empty")
            axes[1].plot(x, part[f"missing_{sector}"], color=color, linewidth=0.8, label=f"{sector} mean missing")
        axes[0].axhline(COVERED_AHEAD_SHARE, color="tab:blue", linestyle="--", linewidth=0.8, label="covered 0.40")
        axes[0].axhline(clear_p99, color="tab:green", linestyle=":", linewidth=0.8, label="clear rear p99")
        axes[0].set_ylabel("Raw empty share")
        axes[1].set_ylabel("Mean missing share (valid cells)")
        axes[1].set_xlabel("10 Hz frame index")
        axes[0].set_title(f"Drive {drive} ({kradar.weather(drive)}) beam loss over time")
        axes[0].legend(loc="upper right", fontsize=7)
        axes[1].legend(loc="upper right", fontsize=7)
        axes[0].set_ylim(0, 1.02)
        axes[1].set_ylim(0, 1.02)
        fig.tight_layout()
        fig.savefig(out_dir / f"time_drive{drive:02d}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)


def _plot_block_patch(sector_summary: pd.DataFrame, out_dir: Path) -> None:
    part = sector_summary[sector_summary["drive"].isin(SNOW_DRIVES)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    x = np.arange(len(SNOW_DRIVES))
    for ax, sector in zip(axes, SECTORS):
        sec = part[part["sector"] == sector].set_index("drive").reindex(SNOW_DRIVES)
        bottom = np.zeros(len(SNOW_DRIVES))
        for label, color in (("solid", "tab:red"), ("mixed", "tab:orange"), ("scattered", "tab:blue")):
            values = sec[f"all_{label}_frac"].fillna(0.0).to_numpy()
            ax.bar(x, values, bottom=bottom, color=color, label=label)
            bottom += values
        ax.set_title(f"{sector} (blocked frames)")
        ax.set_xticks(x)
        ax.set_xticklabels([str(d) for d in SNOW_DRIVES])
        ax.set_xlabel("Snow drive")
    axes[0].set_ylabel("Share of frames with blocked cells")
    axes[-1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Blocked-cell connectivity per sector, all snow frames with >=1 blocked cell")
    fig.tight_layout()
    fig.savefig(out_dir / "block_patch.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def _plot_rear_check(frame_metrics: pd.DataFrame, clear_p99: float, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    data = [
        frame_metrics.loc[frame_metrics["drive"] == drive, "raw_empty_rear"].to_numpy()
        for drive in ALL_DRIVES
    ]
    ax.boxplot(data, tick_labels=[str(d) for d in ALL_DRIVES], showfliers=False)
    ax.axhline(clear_p99, color="tab:red", linestyle="--", label=f"clear p99 = {clear_p99:.3f}")
    ax.set_xlabel("Drive (5,9,18 clear; 51,52,53,57,58 snow)")
    ax.set_ylabel("Raw rear empty share (lowest 24 rows, 180 +- 45 deg)")
    ax.set_title("Rear empty share against clear-frame p99")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "rear_check.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def _plot_patterns(pattern_results: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(pattern_results))
    labels = [str(int(d)) for d in pattern_results["drive"]]
    axes[0].bar(x, pattern_results["mae"], color="tab:blue")
    axes[0].axhline(0.10, color="tab:red", linestyle="--", label="0.10 limit")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Mean absolute error per cell")
    axes[0].set_title("Nearest of 6 patterns (leave-one-drive-out)")
    axes[0].legend()
    axes[1].bar(x, pattern_results["sse_reduction"], color="tab:green")
    axes[1].axhline(0.50, color="tab:red", linestyle="--", label="50% limit")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Squared-error reduction vs flat map")
    axes[1].set_title("Squared-error reduction")
    axes[1].legend()
    for ax in axes:
        ax.set_xlabel("Held-out snow drive")
    fig.tight_layout()
    fig.savefig(out_dir / "patterns_loo.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def _timing(root: Path, out_dir: Path, count: int) -> None:
    old_affinity = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {min(old_affinity)})
    try:
        rows = []
        per_drive = max(1, count // len(ALL_DRIVES))
        for drive in ALL_DRIVES:
            files = sorted((root / "kradar" / str(drive) / "os2-64").glob("*.bin"))
            n = len(files)
            indices = np.linspace(0, n - 1, min(per_drive, n)).astype(int)
            for index in indices:
                points = np.fromfile(files[index], dtype=np.float32).reshape(-1, 4)
                start = time.perf_counter()
                grid = beam_grid(points)
                middle = time.perf_counter()
                share = empty_share(grid, 0.0, 45.0)
                end = time.perf_counter()
                rows.append({
                    "drive": drive,
                    "label_index": int(index),
                    "bin_ms": (middle - start) * 1000.0,
                    "empty_share_ms": (end - middle) * 1000.0,
                    "total_ms": (end - start) * 1000.0,
                    "empty_share": share,
                })
    finally:
        os.sched_setaffinity(0, old_affinity)
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "timing_frames.csv", index=False)
    summary = {
        "n_frames": len(table),
        "median_total_ms": float(np.median(table["total_ms"])),
        "p95_total_ms": float(np.percentile(table["total_ms"], 95)),
        "median_bin_ms": float(np.median(table["bin_ms"])),
        "p95_bin_ms": float(np.percentile(table["bin_ms"], 95)),
        "median_empty_share_ms": float(np.median(table["empty_share_ms"])),
        "p95_empty_share_ms": float(np.percentile(table["empty_share_ms"], 95)),
    }
    pd.DataFrame([summary]).to_csv(out_dir / "timing_summary.csv", index=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--timing-frames", type=int, default=240)
    args = parser.parse_args()

    out_dir = args.out
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    grids = {
        drive: _cached_grids(args.root, cache_dir, drive, args.rebuild_cache)
        for drive in ALL_DRIVES
    }

    # Clear-drive expected returns per (beam row, 5-degree azimuth cell).
    clear_sum = np.zeros((N_ROWS, N_AZ), dtype=np.int64)
    n_clear = 0
    for drive in CLEAR_DRIVES:
        for packed in grids[drive]:
            # Unpack bits to (rows, cols) and count returns per 5-degree azimuth bin.
            bits = np.unpackbits(packed, count=N_ROWS * N_COLS)
            grid = bits.view(np.bool_).reshape(N_ROWS, N_COLS)
            clear_sum += np.add.reduceat(grid.astype(np.int16), BIN_STARTS, axis=1)
            n_clear += 1
    expected = clear_sum / float(n_clear)
    valid = expected >= 0.5 * BIN_BEAMS[None, :]

    maps_by_drive: dict[int, np.ndarray] = {}
    frame_rows: list[dict] = []
    sanity_rows: list[dict] = []
    start_table = pd.read_csv(START_TABLE)
    start_lookup = {
        (int(row.drive), int(row.label_index)): (float(row.no_return_ahead), float(row.no_return_behind))
        for row in start_table.itertuples()
    }
    for drive in ALL_DRIVES:
        array = grids[drive]
        n_frames = array.shape[0]
        maps = np.full((n_frames, N_ROWS, N_AZ), np.nan, dtype=np.float32)
        maps_by_drive[drive] = maps
        for index in range(n_frames):
            bits = np.unpackbits(array[index], count=N_ROWS * N_COLS)
            grid = bits.view(np.bool_).reshape(N_ROWS, N_COLS)
            counts = np.add.reduceat(grid.astype(np.int16), BIN_STARTS, axis=1)
            missing = np.where(
                valid, np.clip(1.0 - counts / expected, 0.0, 1.0), np.nan
            ).astype(np.float32)
            maps[index] = missing

            # Raw empty shares use the lowest 24 beam rows, which see the road.
            ground = grid[:LOW_ROWS]
            raw = {
                "front": empty_share(grid, 0.0, SANITY_HALF_WIDTH),
                "sides": 0.5 * (
                    empty_share(grid, 90.0, SANITY_HALF_WIDTH)
                    + empty_share(grid, -90.0, SANITY_HALF_WIDTH)
                ),
                "rear": empty_share(grid, 180.0, SANITY_HALF_WIDTH),
            }
            row = {
                "drive": drive,
                "label_index": index,
                "covered": bool(raw["front"] > COVERED_AHEAD_SHARE),
                "raw_empty_front": raw["front"],
                "raw_empty_sides": raw["sides"],
                "raw_empty_rear": raw["rear"],
                "raw_empty_all": float(1.0 - ground.mean()),
                "raw_empty_allrows_front": float(
                    1.0 - grid[:, SECTOR_COLS["front"]].mean()
                ),
                "raw_empty_allrows_rear": float(
                    1.0 - grid[:, SECTOR_COLS["rear"]].mean()
                ),
                "missing_overall": float(np.nanmean(missing)),
            }
            for sector in SECTORS:
                # Mean missing share over the valid cells in this sector.
                mask = valid & SECTOR_BINS[sector][None, :]
                row[f"missing_{sector}"] = (
                    float(missing[mask].mean()) if mask.any() else float("nan")
                )
                count, fraction, label = _block_class(missing, valid, sector)
                row[f"blocked_{sector}"] = count
                row[f"blocked_frac_{sector}"] = fraction
                row[f"class_{sector}"] = label
            frame_rows.append(row)

            ours_ahead = raw["front"]
            ours_behind = raw["rear"]
            table_ahead, table_behind = start_lookup.get((drive, index), (np.nan, np.nan))
            sanity_rows.append({
                "drive": drive,
                "label_index": index,
                "ours_ahead": ours_ahead,
                "table_ahead": table_ahead,
                "error_ahead": ours_ahead - table_ahead,
                "ours_behind": ours_behind,
                "table_behind": table_behind,
                "error_behind": ours_behind - table_behind,
            })

    frame_metrics = pd.DataFrame(frame_rows)
    frame_metrics.to_csv(out_dir / "frame_metrics.csv.gz", index=False)

    # Compare raw shares against the saved start table.
    sanity = pd.DataFrame(sanity_rows)
    sanity.to_csv(out_dir / "sanity_check.csv.gz", index=False)
    sanity_summary = []
    for drive in ALL_DRIVES:
        part = sanity[sanity["drive"] == drive]
        sanity_summary.append({
            "drive": drive,
            "n_frames": len(part),
            "rows": LOW_ROWS,
            "sector_width_deg": 2.0 * SANITY_HALF_WIDTH,
            "mae_ahead": float(part["error_ahead"].abs().mean()),
            "mae_behind": float(part["error_behind"].abs().mean()),
            "bias_ahead": float(part["error_ahead"].mean()),
            "bias_behind": float(part["error_behind"].mean()),
            "corr_ahead": float(np.corrcoef(part["ours_ahead"], part["table_ahead"])[0, 1]),
            "corr_behind": float(np.corrcoef(part["ours_behind"], part["table_behind"])[0, 1]),
        })
    sanity_summary = pd.DataFrame(sanity_summary)
    sanity_summary.to_csv(out_dir / "sanity_summary.csv", index=False)

    typical_rows = []
    for drive in ALL_DRIVES:
        maps = maps_by_drive[drive]
        covered_mask = frame_metrics.loc[
            frame_metrics["drive"] == drive, "covered"
        ].to_numpy()
        median_all = np.full((N_ROWS, N_AZ), np.nan, dtype=np.float32)
        median_all[valid] = np.nanmedian(maps[:, valid], axis=0)
        median_covered = np.full((N_ROWS, N_AZ), np.nan, dtype=np.float32)
        if covered_mask.any():
            median_covered[valid] = np.nanmedian(
                maps[covered_mask][:, valid], axis=0
            )
        for row in range(N_ROWS):
            for az_index in range(N_AZ):
                typical_rows.append({
                    "drive": drive,
                    "row": row,
                    "az_bin": az_index,
                    "az_center_deg": float(AZ_CENTRES_DEG[az_index]),
                    "valid": bool(valid[row, az_index]),
                    "expected_returns": float(expected[row, az_index]),
                    "missing_median": float(median_all[row, az_index]),
                    "missing_median_covered": float(median_covered[row, az_index]),
                })
    typical = pd.DataFrame(typical_rows)
    typical.to_csv(out_dir / "typical_maps.csv.gz", index=False)
    _plot_typical_maps(typical, out_dir)

    # Rear check against the 99th percentile of clear frames.
    clear_rear = frame_metrics.loc[
        frame_metrics["drive"].isin(CLEAR_DRIVES), "raw_empty_rear"
    ].to_numpy()
    clear_p99 = float(np.percentile(clear_rear, 99))
    rear_rows = []
    for drive in ALL_DRIVES:
        part = frame_metrics[frame_metrics["drive"] == drive]
        rear_rows.append({
            "drive": drive,
            "weather": kradar.weather(drive),
            "is_march": kradar.storm(drive) == "2022-03-18",
            "n_frames": len(part),
            "median_rear_empty": float(part["raw_empty_rear"].median()),
            "mean_rear_empty": float(part["raw_empty_rear"].mean()),
            "clear_p99": clear_p99,
            "raised": bool(
                kradar.storm(drive) == "2022-03-18"
                and float(part["raw_empty_rear"].median()) > clear_p99
            ),
        })
    rear_table = pd.DataFrame(rear_rows)
    rear_table.to_csv(out_dir / "rear_check.csv", index=False)
    _plot_rear_check(frame_metrics, clear_p99, out_dir)

    # Sector block/patch summaries.
    sector_summary = _sector_summary(frame_metrics, ALL_DRIVES)
    sector_summary.to_csv(out_dir / "sector_summary.csv", index=False)
    _plot_block_patch(sector_summary, out_dir)

    # Leave-one-snow-drive-out clustering into beam-loss patterns.
    valid_flat = valid.reshape(-1)
    pattern_rows = []
    for held_out in SNOW_DRIVES:
        train_parts = []
        for drive in SNOW_DRIVES:
            if drive == held_out:
                continue
            covered_mask = frame_metrics.loc[
                frame_metrics["drive"] == drive, "covered"
            ].to_numpy()
            train_parts.append(
                maps_by_drive[drive].reshape(len(maps_by_drive[drive]), -1)[
                    covered_mask
                ][:, valid_flat]
            )
        train = np.concatenate(train_parts, axis=0).astype(np.float64)
        covered_test = frame_metrics.loc[
            frame_metrics["drive"] == held_out, "covered"
        ].to_numpy()
        test = maps_by_drive[held_out].reshape(
            len(maps_by_drive[held_out]), -1
        )[covered_test][:, valid_flat].astype(np.float64)
        model = KMeans(n_clusters=N_PATTERNS, random_state=0, n_init=10)
        model.fit(train)
        distance = ((test[:, None, :] - model.cluster_centers_[None, :, :]) ** 2).sum(-1)
        assignment = distance.argmin(axis=1)
        prediction = model.cluster_centers_[assignment]
        mae = float(np.mean(np.abs(prediction - test)))
        sse_pattern = float(np.sum((prediction - test) ** 2))
        flat = test.mean(axis=1, keepdims=True)
        sse_flat = float(np.sum((test - flat) ** 2))
        reduction = float(1.0 - sse_pattern / sse_flat) if sse_flat > 0 else float("nan")
        pattern_rows.append({
            "drive": held_out,
            "n_train_frames": len(train),
            "n_covered_test_frames": len(test),
            "n_patterns": N_PATTERNS,
            "mae": mae,
            "sse_pattern": sse_pattern,
            "sse_flat": sse_flat,
            "sse_reduction": reduction,
            "pass_mae": bool(mae <= 0.10),
            "pass_sse": bool(reduction >= 0.50),
            "pass": bool(mae <= 0.10 and reduction >= 0.50),
        })
    pattern_results = pd.DataFrame(pattern_rows)
    pattern_results.to_csv(out_dir / "pattern_results.csv", index=False)
    _plot_patterns(pattern_results, out_dir)

    _plot_time_series(frame_metrics, out_dir, clear_p99)

    # Timing on one pinned CPU core, including binning and one empty-share call.
    _timing(args.root, out_dir, args.timing_frames)

    # Console summary.
    summary = {
        "valid_cells": int(valid.sum()),
        "valid_cells_total": int(valid.size),
        "covered_frames_by_snow_drive": {
            int(d): int(frame_metrics.loc[frame_metrics["drive"] == d, "covered"].sum())
            for d in SNOW_DRIVES
        },
        "sanity_mae_ahead_mean": float(sanity_summary["mae_ahead"].mean()),
        "sanity_mae_behind_mean": float(sanity_summary["mae_behind"].mean()),
        "clear_covered_frames": int(
            frame_metrics.loc[frame_metrics["drive"].isin(CLEAR_DRIVES), "covered"].sum()
        ),
        "clear_rear_p99": clear_p99,
        "raised_march_drives": [
            int(row.drive) for row in rear_table.itertuples() if row.raised
        ],
        "pattern_pass_drives": int(pattern_results["pass"].sum()),
        "patterns_verdict": "pass" if int(pattern_results["pass"].sum()) >= 4 else "fail",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(pattern_results.to_string(index=False))
    print(rear_table.to_string(index=False))
    print(sector_summary[sector_summary["drive"].isin(SNOW_DRIVES)].to_string(index=False))
    print(pd.read_csv(out_dir / "timing_summary.csv").to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
