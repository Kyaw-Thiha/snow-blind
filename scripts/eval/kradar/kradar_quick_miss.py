#!/usr/bin/env python3
"""Test 1: how much of the clear-to-snow K-Radar miss gap is explained by geometry and points."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

# Cap BLAS/OpenMP threads on the shared laptop before numpy and sklearn load.
for _variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_variable, "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from snowblind.data import kradar, kradar_beams
from snowblind.detect.bevfusion.view import OS2_ROW_CENTRES_DEG
from snowblind.eval import kradar as kradar_eval

DEFAULT_ROOT = "/home/kevin/data/snowblind"
DEFAULT_OUT = REPO / "runs/kradar/quick/test1"
DEFAULT_SCORE = REPO / "runs/kradar/detection/score_misses.csv.gz"
DEFAULT_SCORE_JSON = REPO / "runs/kradar/detection/score.json"
DEFAULT_STATE = REPO / "runs/kradar/start_tables/vehicle_states_per_frame.csv.gz"
DEFAULT_DETECTIONS = REPO / "runs/detect/kradar_real/kradar"

MATCH_M = 2.0
NEAR_MISS_M = 4.0
CUTOFF = 0.15
LIDAR_SNOW_DRIVES = (51, 52, 53, 57, 58)
CLEAR_DRIVES = kradar_eval.CLEAR_DRIVES
SLEET_DRIVES = kradar_eval.SLEET_DRIVES
HEAVY_SNOW_DRIVES = kradar_eval.HEAVY_SNOW_DRIVES
BASE_FEATURES = ("r", "class_truck", "log_n", "point_ratio")
MODELS = ("logistic", "boosted")
DETECTION_CACHE: dict[int, dict[int, dict[str, np.ndarray]]] = {}
LABEL_CACHE: dict[int, list[Path]] = {}
LIDAR_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _fit_model(kind: str, x: np.ndarray, y: np.ndarray, weight: np.ndarray):
    if kind == "logistic":
        scaler = StandardScaler().fit(x)
        model = LogisticRegression(max_iter=2000, solver="lbfgs")
        model.fit(scaler.transform(x), y, sample_weight=weight)

        def predict(values: np.ndarray) -> np.ndarray:
            return model.predict_proba(scaler.transform(values))[:, 1]

        return predict
    model = HistGradientBoostingClassifier(
        max_depth=3,
        max_iter=100,
        min_samples_leaf=50,
        learning_rate=0.1,
        random_state=0,
    )
    model.fit(x, y, sample_weight=weight)
    return lambda values: model.predict_proba(values)[:, 1]


def _weighted_mean(values: np.ndarray, weight: np.ndarray) -> float:
    return float(np.average(values, weights=weight))


def _read_frame_labels(root: Path, drive: int, k: int) -> tuple[Path, list[dict]]:
    if drive not in LABEL_CACHE:
        LABEL_CACHE[drive] = sorted((root / "kradar/labels" / str(drive)).glob("*.txt"))
    lines = LABEL_CACHE[drive][k].read_text().splitlines()
    number = int(lines[0].split("=")[1].split("_")[1])
    lidar_path = root / "kradar" / str(drive) / "os2-64" / f"{number:05d}.bin"
    boxes = []
    seen_tids = set()
    for line in lines[1:]:
        fields = [value.strip() for value in line.split(",")]
        tid = int(fields[2])
        # Label files can repeat a tid; keep the first box.
        if tid in seen_tids:
            continue
        seen_tids.add(tid)
        center = np.array([float(fields[4]), float(fields[5]), float(fields[6])])
        yaw = math.radians(float(fields[7])) % (2.0 * math.pi)
        size = 2.0 * np.array([float(fields[8]), float(fields[9]), float(fields[10])])
        boxes.append(
            {
                "tid": tid,
                "cls": fields[3],
                "center": center,
                "size": size,
                "yaw": yaw,
            }
        )
    return lidar_path, boxes


def _load_lidar(path: Path) -> np.ndarray:
    key = (path.parent.parent.name, path.name)  # cache by drive and scan file
    if key not in LIDAR_CACHE:
        LIDAR_CACHE[key] = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    return LIDAR_CACHE[key]


def _box_corners_xy(center: np.ndarray, size: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    hx, hy = size[0] / 2.0, size[1] / 2.0
    local = np.array([[hx, hy], [hx, -hy], [-hx, -hy], [-hx, hy]])
    return np.column_stack(
        [
            local[:, 0] * c - local[:, 1] * s + center[0],
            local[:, 0] * s + local[:, 1] * c + center[1],
        ]
    )


def _inside_box(points: np.ndarray, center: np.ndarray, size: np.ndarray, yaw: float, grow: float):
    offset = points[:, :3] - center
    c, s = math.cos(yaw), math.sin(yaw)
    local = np.stack(
        [
            offset[:, 0] * c + offset[:, 1] * s,
            offset[:, 1] * c - offset[:, 0] * s,
            offset[:, 2],
        ],
        axis=1,
    )
    return (np.abs(local) <= size / 2.0 + grow).all(axis=1)


def _box_angular_stats(
    grid: np.ndarray, rmin: np.ndarray, center: np.ndarray, size: np.ndarray, yaw: float
) -> tuple[float, float, int, float]:
    """Empty share, stray share, beam count and front range in the projected box angles."""
    corners3 = []
    c, s = math.cos(yaw), math.sin(yaw)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                lx, ly, lz = sx * size[0] / 2.0, sy * size[1] / 2.0, sz * size[2] / 2.0
                corners3.append(
                    [lx * c - ly * s + center[0], lx * s + ly * c + center[1], lz + center[2]]
                )
    corners3 = np.asarray(corners3)
    bearing = math.degrees(math.atan2(center[1], center[0]))
    angles = np.degrees(np.arctan2(corners3[:, 1], corners3[:, 0]))
    rel = (angles - bearing + 180.0) % 360.0 - 180.0
    delta = (kradar_beams.COL_CENTRES_DEG - bearing + 180.0) % 360.0 - 180.0
    columns = (delta >= rel.min()) & (delta <= rel.max())
    elevation = np.degrees(
        np.arctan2(corners3[:, 2], np.hypot(corners3[:, 0], corners3[:, 1]))
    )
    row_centres = np.asarray(OS2_ROW_CENTRES_DEG)
    rows = (row_centres >= elevation.min()) & (row_centres <= elevation.max())
    if not rows.any() or not columns.any():
        return float("nan"), float("nan"), 0, float("nan")
    sub_grid = grid[np.ix_(rows, columns)]
    sub_rmin = rmin[np.ix_(rows, columns)]
    front = float(np.hypot(corners3[:, 0], corners3[:, 1]).min())
    return (
        float(np.mean(~sub_grid)),
        float(np.mean(sub_rmin < 0.8 * front)),
        int(sub_grid.size),
        float(front),
    )


def _lidar_feature_rows(root: Path, rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (drive, k), group in rows.groupby(["d", "k"], sort=True):
        lidar_path, boxes = _read_frame_labels(root, drive, k)
        boxes_by_tid = {box["tid"]: box for box in boxes}
        points = _load_lidar(lidar_path)
        grid = kradar_beams.beam_grid(points)
        grid_rows, grid_cols = kradar_beams.cell_index(points)
        ranges = np.hypot(points[:, 0], points[:, 1])
        rmin = np.full((kradar_beams.N_ROWS, kradar_beams.N_COLS), np.inf, dtype=np.float32)
        np.minimum.at(rmin, (grid_rows, grid_cols), ranges)
        for row in group.itertuples(index=False):
            box = boxes_by_tid.get(int(row.tid))
            if box is None:
                out.append({"d": drive, "k": k, "tid": int(row.tid)})
                continue
            center, size, yaw = box["center"], box["size"], box["yaw"]
            bearing = math.degrees(math.atan2(center[1], center[0]))
            inside = _inside_box(points, center, size, yaw, 0.1)
            mean_intensity = float(points[inside, 3].mean()) if inside.any() else 0.0
            # Region for the label-offset check: the box grown by 1 m on each side.
            region = _inside_box(points, center, size, yaw, 1.0)
            if region.any():
                centroid = points[region, :2].mean(axis=0)
                centroid_dx, centroid_dy = centroid - center[:2]
                centroid_offset = float(np.hypot(centroid_dx, centroid_dy))
            else:
                centroid_dx = centroid_dy = centroid_offset = float("nan")
            box_empty, box_stray, box_beams, front = _box_angular_stats(
                grid, rmin, center, size, yaw
            )
            delta = (kradar_beams.COL_CENTRES_DEG - bearing + 180.0) % 360.0 - 180.0
            columns = np.abs(delta) <= 10.0
            empty_all_rows = float(np.mean(~grid[:, columns])) if columns.any() else float("nan")
            out.append(
                {
                    "d": drive,
                    "k": k,
                    "tid": int(row.tid),
                    "empty_share": kradar_beams.empty_share(grid, bearing, 10.0),
                    "empty_front": kradar_beams.empty_share(grid, 0.0, 45.0),
                    "empty_share_allrows": empty_all_rows,
                    "mean_intensity": mean_intensity,
                    "stray_share": box_stray,
                    "measured_n": int(inside.sum()),
                    "centroid_points": int(region.sum()),
                    "centroid_dx": float(centroid_dx),
                    "centroid_dy": float(centroid_dy),
                    "centroid_offset": centroid_offset,
                    "box_empty_share": box_empty,
                    "box_beam_count": box_beams,
                    "box_front_range": front,
                }
            )
    return pd.DataFrame(out)


def _detection_frames(root: Path, drive: int) -> dict[int, dict[str, np.ndarray]]:
    if drive in DETECTION_CACHE:
        return DETECTION_CACHE[drive]
    path = root / str(drive) / "detections.parquet"
    table = pd.read_parquet(path)
    frames: dict[int, dict[str, np.ndarray]] = {}
    for frame_idx, group in table.groupby("frame_idx", sort=False):
        xy = np.asarray([np.asarray(value, dtype=np.float64)[:2] for value in group["center_lidar"]])
        scores = group["score"].to_numpy(dtype=np.float64)
        classes = group["cls"].astype(str).to_numpy()
        groups = np.asarray([kradar_eval.vehicle_group(value) for value in classes], dtype=object)
        frames[int(frame_idx)] = {
            "xy": xy.reshape(-1, 2),
            "score": scores,
            "cls": classes,
            "group": groups,
            "size": np.asarray([np.asarray(v, dtype=np.float64) for v in group["size_lwh"]]).reshape(-1, 3),
            "yaw": group["yaw_lidar"].to_numpy(dtype=np.float64),
        }
    DETECTION_CACHE[drive] = frames
    return frames


def _verify_inputs(
    merged: pd.DataFrame,
    raw_score: pd.DataFrame,
    state: pd.DataFrame,
    score_json: dict,
    detections_root: Path,
) -> dict:
    keys = ["d", "k", "tid"]
    if raw_score.duplicated(keys).any() or state.duplicated(keys).any():
        raise ValueError("duplicate d/k/tid keys in score_misses or state table")
    if len(merged) != len(raw_score) or merged["_merge"].ne("both").any():
        raise ValueError("join of score_misses with state table did not keep every row")
    common = ["cl", "r", "x", "y", "st"]
    for column in common:
        if column in raw_score and column in state and (merged[column] != merged[f"{column}_state"]).any():
            raise ValueError(f"state table disagrees with score_misses on {column}")
    # Rebuild the 0.15 cutoff / 2 m same-group flags from the saved detections.
    mismatches = 0
    near_mismatches = 0
    for (drive, frame_idx), group in merged.groupby(["d", "k"], sort=True):
        frame = _detection_frames(detections_root, int(drive)).get(int(frame_idx), {})
        frame_xy = frame.get("xy", np.empty((0, 2)))
        frame_score = frame.get("score", np.empty(0))
        frame_group = frame.get("group", np.empty(0, dtype=object))
        for group_name, rows in group.groupby("group", sort=False):
            xy = rows[["x", "y"]].to_numpy(dtype=np.float64)
            keep = (frame_group == group_name) & (frame_score >= CUTOFF)
            det_xy = frame_xy[keep] if len(frame_xy) else np.empty((0, 2))
            if len(det_xy):
                nearest = np.linalg.norm(xy[:, None, :] - det_xy[None, :, :], axis=2).min(axis=1)
            else:
                nearest = np.full(len(rows), np.inf)
            expected_missed = nearest > MATCH_M
            expected_near = (nearest > MATCH_M) & (nearest <= NEAR_MISS_M)
            mismatches += int((expected_missed != rows["missed"].to_numpy()).sum())
            near_mismatches += int((expected_near != rows["near_miss"].to_numpy()).sum())
    if mismatches or near_mismatches:
        raise ValueError(f"score flags disagree with detections: missed {mismatches}, near {near_mismatches}")
    previous = {
        "overall_missed_pct": float(raw_score["missed"].mean() * 100.0),
        "overall_one_to_one_pct": float(raw_score["missed_one_to_one"].mean() * 100.0),
        "near_miss_pct": float(raw_score["near_miss"].mean() * 100.0),
        "cell_gap": kradar_eval.cell_gap(raw_score, "missed"),
    }
    if abs(previous["overall_missed_pct"] - score_json["overall_missed_pct"]) > 1e-6:
        raise ValueError("overall miss rate differs from score.json")
    if abs(previous["cell_gap"]["gap"] - score_json["cell_gap"]["gap"]) > 1e-6:
        raise ValueError("cell gap differs from score.json")
    return {
        "score_misses_rows": int(len(raw_score)),
        "joined_rows": int(len(merged)),
        "join_missing": int((merged["_merge"] != "both").sum()),
        "joined_state_columns_agree": True,
        "recomputed_flag_mismatches": mismatches,
        "recomputed_near_mismatches": near_mismatches,
        "previous_run_overall_missed_pct": previous["overall_missed_pct"],
        "previous_run_cell_gap": previous["cell_gap"],
        "lost_identity_rows": int((merged["tid"] < 0).sum()),
        "state_counts_raw": raw_score["st"].value_counts().to_dict(),
        "state_counts_joined": merged["st"].value_counts().to_dict(),
    }


def _prepare_rows(
    merged: pd.DataFrame, extra: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, dict]:
    dropped_identity = int((merged["tid"] < 0).sum())
    rows = merged[(merged["st"] == "seen") & (merged["tid"] >= 0)].copy()
    if extra is not None and not extra.empty:
        extra_rows = extra[(extra["st"] == "seen") & (extra["tid"] >= 0)].copy()
        # Fill the side-table columns that vehicle_rows.csv.gz does not carry.
        for column in ("beams", "none", "near", "block", "thru"):
            if column not in extra_rows:
                extra_rows[column] = np.nan
        extra_rows["missed"] = extra_rows["missed"].astype(bool)
        extra_rows = extra_rows.reindex(columns=rows.columns)
        rows = pd.concat([rows, extra_rows], ignore_index=True)
    rows = rows.reset_index(drop=True)
    rows["detected"] = (~rows["missed"]).astype(int)
    rows["missed_float"] = rows["missed"].astype(float)
    rows["class_truck"] = (rows["group"] == "truck/bus").astype(int)
    rows["log_n"] = np.log1p(rows["n"].astype(float))
    rows["point_ratio"] = rows["n"].astype(float) / rows["exp"].astype(float)
    rows["vehicle_rows"] = rows.groupby(["d", "tid"])["tid"].transform("size")
    rows["w"] = 1.0 / rows["vehicle_rows"]
    summary = {
        "rows": int(len(rows)),
        "dropped_tid_negative": dropped_identity,
        "dropped_other_state": int((merged["st"] != "seen").sum()),
        "vehicle_count": int(rows.groupby(["d", "tid"]).ngroups),
        "clear_rows": int(rows["d"].isin(CLEAR_DRIVES).sum()),
        "snow_rows": int((~rows["d"].isin(CLEAR_DRIVES)).sum()),
        "clear_vehicles": int(rows[rows["d"].isin(CLEAR_DRIVES)].groupby(["d", "tid"]).ngroups),
        "snow_vehicles": int(rows[~rows["d"].isin(CLEAR_DRIVES)].groupby(["d", "tid"]).ngroups),
        "clear_miss_rate": _weighted_mean(
            rows.loc[rows["d"].isin(CLEAR_DRIVES), "missed_float"].to_numpy(),
            rows.loc[rows["d"].isin(CLEAR_DRIVES), "w"].to_numpy(),
        ),
        "snow_miss_rate": _weighted_mean(
            rows.loc[~rows["d"].isin(CLEAR_DRIVES), "missed_float"].to_numpy(),
            rows.loc[~rows["d"].isin(CLEAR_DRIVES), "w"].to_numpy(),
        ),
    }
    return rows, summary


def _config_masks(rows: pd.DataFrame) -> list[tuple[str, np.ndarray]]:
    snow_drive = rows["d"].to_numpy()
    configs = [
        ("all", np.ones(len(rows), dtype=bool)),
        ("no_28_29", ~np.isin(snow_drive, [28, 29])),
        ("no_57_58", ~np.isin(snow_drive, [57, 58])),
        ("sleet", np.isin(snow_drive, SLEET_DRIVES)),
        ("heavy_snow", np.isin(snow_drive, HEAVY_SNOW_DRIVES)),
    ]
    return [(name, mask & ~rows["d"].isin(CLEAR_DRIVES).to_numpy()) for name, mask in configs]


def _explained_share(
    rows: pd.DataFrame, boot_draws: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    x = rows[list(BASE_FEATURES)].to_numpy(dtype=np.float64)
    y = rows["detected"].to_numpy(dtype=np.int64)
    missed = rows["missed_float"].to_numpy(dtype=np.float64)
    w = rows["w"].to_numpy(dtype=np.float64)
    is_clear = rows["d"].isin(CLEAR_DRIVES).to_numpy()
    clear_drives = sorted(rows.loc[is_clear, "d"].unique().tolist())
    clear_pos = np.flatnonzero(is_clear)
    snow_pos = np.flatnonzero(~is_clear)
    clear_obs = _weighted_mean(missed[clear_pos], w[clear_pos])
    config_masks = _config_masks(rows)
    predictions = {}
    table_rows = []
    boot = {name: {model: [] for model in MODELS} for name, _ in config_masks}
    for model_name in MODELS:
        predict = _fit_model(model_name, x[clear_pos], y[clear_pos], w[clear_pos])
        p_detect_all = predict(x)
        predictions[model_name] = p_detect_all
        p_miss_all = 1.0 - p_detect_all
        for name, snow_mask in config_masks:
            pos = np.flatnonzero(snow_mask)
            obs_snow = _weighted_mean(missed[pos], w[pos])
            pred_snow = _weighted_mean(p_miss_all[pos], w[pos])
            gap = obs_snow - clear_obs
            explained = (pred_snow - clear_obs) / gap if gap else float("nan")
            table_rows.append(
                {
                    "model": model_name,
                    "subset": name,
                    "obs_clear": clear_obs,
                    "obs_snow": obs_snow,
                    "gap": gap,
                    "pred_snow_miss": pred_snow,
                    "explained_share": explained,
                }
            )
        # Clear-drive leave-one-out errors.
        loo_rows = []
        for held_out in clear_drives:
            train = is_clear & (rows["d"].to_numpy() != held_out)
            held = is_clear & (rows["d"].to_numpy() == held_out)
            pred_fold = _fit_model(model_name, x[train], y[train], w[train])
            p_held = pred_fold(x[held])
            pred_miss = _weighted_mean(1.0 - p_held, w[held])
            obs_miss = _weighted_mean(missed[held], w[held])
            error_pp = (pred_miss - obs_miss) * 100.0
            loo_rows.append(
                {
                    "model": model_name,
                    "held_out_drive": held_out,
                    "obs_miss": obs_miss,
                    "pred_miss": pred_miss,
                    "error_pp": error_pp,
                    "flag_over_10_points": bool(abs(error_pp) > 10.0),
                }
            )
        table_rows.extend([{"loo": row} for row in loo_rows])
    # Bootstrap whole drives, refitting clear models inside each draw.
    rng = np.random.default_rng(seed)
    for draw in range(boot_draws):
        clear_pick = rng.choice(clear_drives, len(clear_drives))
        clear_counts = Counter(clear_pick.tolist())
        row_mult = np.array([clear_counts.get(int(d), 0) for d in rows["d"].to_numpy()])
        train_weight = w[clear_pos] * row_mult[clear_pos]
        for model_name in MODELS:
            predict = _fit_model(model_name, x[clear_pos], y[clear_pos], train_weight)
            p_miss_snow = 1.0 - predict(x[snow_pos])
            clear_weight = w[clear_pos] * row_mult[clear_pos]
            obs_clear_draw = _weighted_mean(missed[clear_pos], clear_weight)
            snow_drive_arr = rows.iloc[snow_pos]["d"].to_numpy()
            for name, snow_mask in config_masks:
                subset_mask = snow_mask[snow_pos]
                subset_drives = sorted(np.unique(snow_drive_arr[subset_mask]).tolist())
                picks = rng.choice(subset_drives, len(subset_drives))
                counts = Counter(picks.tolist())
                s_mult = np.array([counts.get(int(d), 0) for d in snow_drive_arr[subset_mask]])
                sw = w[snow_pos][subset_mask] * s_mult
                obs_snow_draw = _weighted_mean(missed[snow_pos][subset_mask], sw)
                pred_snow_draw = _weighted_mean(p_miss_snow[subset_mask], sw)
                gap_draw = obs_snow_draw - obs_clear_draw
                if gap_draw > 0:
                    boot[name][model_name].append(
                        (pred_snow_draw - obs_clear_draw) / gap_draw
                    )
    main = pd.DataFrame([row for row in table_rows if "model" in row])
    for model_name in MODELS:
        for name, _ in config_masks:
            values = np.asarray(boot[name][model_name], dtype=np.float64)
            low, high = np.nanpercentile(values, [2.5, 97.5])
            mask = (main["model"] == model_name) & (main["subset"] == name)
            main.loc[mask, "boot_low"] = low
            main.loc[mask, "boot_high"] = high
            main.loc[mask, "n_boot"] = len(values)
    loo = pd.DataFrame([row["loo"] for row in table_rows if "loo" in row])
    pred = rows[["d", "k", "tid", "group", "r", "n", "exp", "missed", "w"]].copy()
    for model_name in MODELS:
        pred[f"p_detect_{model_name}"] = predictions[model_name]
    pred["p_detect_mean"] = pred[[f"p_detect_{m}" for m in MODELS]].mean(axis=1)
    return main, loo, pred


def _plot_explained(table: pd.DataFrame, path: Path) -> None:
    subsets = ["all", "no_28_29", "no_57_58", "sleet", "heavy_snow"]
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.36
    positions = np.arange(len(subsets))
    for offset, model_name in zip((-width / 2, width / 2), MODELS):
        sub = table[table["model"] == model_name].set_index("subset").loc[subsets]
        values = sub["explained_share"].to_numpy() * 100.0
        err_low = values - sub["boot_low"].to_numpy() * 100.0
        err_high = sub["boot_high"].to_numpy() * 100.0 - values
        ax.bar(
            positions + offset,
            values,
            width,
            label=model_name,
            yerr=np.vstack([err_low, err_high]),
            capsize=3,
        )
    ax.axhline(100.0 / 3.0, color="black", linestyle="--", linewidth=1, label="1/3")
    ax.axhline(200.0 / 3.0, color="black", linestyle=":", linewidth=1, label="2/3")
    ax.set_xticks(positions, subsets)
    ax.set_ylabel("Explained share of clear-to-snow gap (%)")
    ax.set_title("Test 1: explained share of the miss gap, whole-drive bootstrap 95% range")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_distance(table: pd.DataFrame, rows: pd.DataFrame, predictions: pd.DataFrame, path: Path) -> None:
    data = rows.copy()
    data["band"] = kradar_eval.distance_band(data["r"].to_numpy())
    data["p_miss_logistic"] = 1.0 - predictions["p_detect_logistic"].to_numpy()
    data["p_miss_boosted"] = 1.0 - predictions["p_detect_boosted"].to_numpy()
    bands = sorted(data["band"].unique())
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, mask in (
        ("clear observed", data["d"].isin(CLEAR_DRIVES)),
        ("snow observed", ~data["d"].isin(CLEAR_DRIVES)),
    ):
        vals = [
            _weighted_mean(
                data.loc[mask & (data["band"] == band), "missed_float"].to_numpy(),
                data.loc[mask & (data["band"] == band), "w"].to_numpy(),
            )
            * 100.0
            for band in bands
        ]
        ax.plot(bands, vals, marker="o", label=label)
    snow_mask = ~data["d"].isin(CLEAR_DRIVES)
    for model_name in MODELS:
        vals = [
            _weighted_mean(
                data.loc[snow_mask & (data["band"] == band), f"p_miss_{model_name}"].to_numpy(),
                data.loc[snow_mask & (data["band"] == band), "w"].to_numpy(),
            )
            * 100.0
            for band in bands
        ]
        ax.plot(bands, vals, marker="x", linestyle="--", label=f"snow predicted {model_name}")
    ax.set_xticks(bands, [f"{10 * b}-{10 * b + 10}" for b in bands])
    ax.set_xlabel("Distance band (m)")
    ax.set_ylabel("Miss rate (%)")
    ax.set_title("Vehicle-weighted miss rate by distance: observed vs clear-fitted prediction")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _validate_proxies(lidar_rows: pd.DataFrame, path_examples: Path, path_corr: Path) -> pd.DataFrame:
    pairs = [
        ("empty_share", "none"),
        ("empty_share_allrows", "none"),
        ("box_empty_share", "none"),
        ("stray_share", "block"),
        ("mean_intensity", "near"),
        ("mean_intensity", "block"),
        ("mean_intensity", "thru"),
        ("mean_intensity", "none"),
        ("measured_n", "n"),
        ("box_beam_count", "beams"),
    ]
    rows = []
    for measured, proxy in pairs:
        if measured not in lidar_rows or proxy not in lidar_rows:
            continue
        sub = lidar_rows[[measured, proxy]].dropna()
        rows.append(
            {
                "measured_feature": measured,
                "proxy_column": proxy,
                "n": len(sub),
                "pearson": float(sub[measured].corr(sub[proxy])),
                "spearman": float(sub[measured].corr(sub[proxy], method="spearman")),
            }
        )
    corr = pd.DataFrame(rows)
    corr.to_csv(path_corr, index=False)
    examples = (
        lidar_rows.sort_values(["d", "k", "tid"])
        .groupby("d", group_keys=False)
        .head(3)
        .loc[
            :,
            [
                "d",
                "k",
                "tid",
                "empty_share",
                "empty_share_allrows",
                "none",
                "box_empty_share",
                "stray_share",
                "block",
                "mean_intensity",
                "near",
                "thru",
                "measured_n",
                "n",
                "box_beam_count",
                "beams",
            ],
        ]
    )
    examples.to_csv(path_examples, index=False)
    return corr


def _plot_proxies(examples: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    panels = [
        ("empty_share", "none", "measured empty share (+-10 deg)", "state `none`"),
        ("stray_share", "block", "measured stray share", "state `block`"),
        ("measured_n", "n", "measured points grown 0.1 m", "state `n`"),
    ]
    for ax, (mx, py, xlabel, ylabel) in zip(axes, panels):
        ax.scatter(examples[mx], examples[py], s=18)
        lo = min(examples[mx].min(), examples[py].min())
        hi = max(examples[mx].max(), examples[py].max())
        ax.plot([lo, hi], [lo, hi], color="black", linewidth=1, linestyle="--")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    fig.suptitle("Proxy validation against lidar on sampled snow frames")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _group_model_comparison(
    data: pd.DataFrame,
    variants: list[tuple[str, list[str]]],
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = data[list(BASE_FEATURES)].to_numpy(dtype=np.float64)
    y = data["detected"].to_numpy(dtype=np.int64)
    w = data["w"].to_numpy(dtype=np.float64)
    drives = data["d"].to_numpy()
    results = []
    per_drive = []
    for model_name in MODELS:
        baseline_auc = None
        baseline_loss = None
        for variant_name, extra in variants:
            columns = list(BASE_FEATURES) + extra
            values = data[columns].to_numpy(dtype=np.float64)
            oof = np.full(len(data), np.nan)
            for held_out in sorted(np.unique(drives).tolist()):
                train = drives != held_out
                test = ~train
                if not test.any() or not train.any():
                    continue
                if len(np.unique(y[train])) < 2:
                    oof[test] = float(y[train].mean())
                    continue
                predict = _fit_model(model_name, values[train], y[train], w[train])
                oof[test] = predict(values[test])
            valid = np.isfinite(oof)
            aucs = []
            for drive in sorted(np.unique(drives).tolist()):
                mask = valid & (drives == drive)
                if mask.sum() == 0:
                    continue
                detected_n = int(y[mask].sum())
                missed_n = int(mask.sum() - detected_n)
                if detected_n >= 5 and missed_n >= 5:
                    auc = float(roc_auc_score(y[mask], oof[mask], sample_weight=w[mask]))
                    aucs.append(auc)
                    per_drive.append(
                        {
                            "model": model_name,
                            "variant": variant_name,
                            "drive": int(drive),
                            "auc": auc,
                            "detected": detected_n,
                            "missed": missed_n,
                        }
                    )
            mean_auc = float(np.mean(aucs)) if aucs else float("nan")
            p = np.clip(oof[valid], 1e-7, 1.0 - 1e-7)
            loss = -(y[valid] * np.log(p) + (1.0 - y[valid]) * np.log(1.0 - p))
            pooled_loss = _weighted_mean(loss, w[valid])
            if baseline_auc is None:
                baseline_auc = mean_auc
                baseline_loss = pooled_loss
            results.append(
                {
                    "model": model_name,
                    "variant": variant_name,
                    "mean_within_drive_auroc": mean_auc,
                    "n_auroc_drives": len(aucs),
                    "pooled_log_loss": pooled_loss,
                    "delta_auroc": mean_auc - baseline_auc,
                    "delta_log_loss": pooled_loss - baseline_loss,
                    "helps": bool(
                        (mean_auc - baseline_auc) >= 0.02
                        and pooled_loss < baseline_loss
                    ),
                }
            )
    return pd.DataFrame(results), pd.DataFrame(per_drive)


def _plot_groups(table: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric, title in (
        (axes[0], "delta_auroc", "Within-drive AUROC change"),
        (axes[1], "delta_log_loss", "Pooled log-loss change (negative helps)"),
    ):
        subset = table[table["variant"] != "baseline"]
        labels = [f"{row.model}:{row.variant}" for row in subset.itertuples()]
        values = subset[metric].to_numpy()
        colors = ["tab:green" if row.helps else "tab:gray" for row in subset.itertuples()]
        ax.barh(np.arange(len(labels)), values, color=colors)
        ax.set_yticks(np.arange(len(labels)), labels)
        ax.axvline(0, color="black", linewidth=1)
        if metric == "delta_auroc":
            ax.axvline(0.02, color="black", linestyle="--", linewidth=1)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _select_unexplained(
    rows: pd.DataFrame, predictions: pd.DataFrame, lidar_features: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    merged = rows.join(predictions[["p_detect_mean", "p_detect_logistic", "p_detect_boosted"]])
    merged = merged.merge(
        lidar_features[
            ["d", "k", "tid", "empty_share", "mean_intensity", "stray_share"]
        ],
        on=["d", "k", "tid"],
        how="left",
    )
    unexplained = merged[
        (~merged["d"].isin(CLEAR_DRIVES))
        & (merged["missed"])
        & (merged["p_detect_mean"] >= 0.5)
    ].copy()
    pool = unexplained[unexplained["d"].isin(LIDAR_SNOW_DRIVES)].copy()
    groups: dict[tuple[int, int], list[pd.Series]] = {}
    for (drive, tid), group in pool.groupby(["d", "tid"], sort=True):
        groups[(drive, tid)] = [
            row for _, row in group.sort_values("p_detect_mean", ascending=False).iterrows()
        ]
    selected = []
    counts = Counter()
    keys = sorted(groups)
    while len(selected) < 20 and any(groups[key] for key in keys):
        progressed = False
        for key in keys:
            if len(selected) >= 20:
                break
            if counts[key] >= 3 or not groups[key]:
                continue
            selected.append(groups[key].pop(0))
            counts[key] += 1
            progressed = True
        if not progressed:
            break
    chosen = pd.DataFrame(selected).reset_index(drop=True)
    chosen["case_id"] = np.arange(1, len(chosen) + 1)
    return chosen, unexplained


def _write_miss_plots(
    root: Path,
    detections_root: Path,
    chosen: pd.DataFrame,
    out_dir: Path,
) -> None:
    miss_dir = out_dir / "misses20"
    miss_dir.mkdir(parents=True, exist_ok=True)
    for case in chosen.itertuples(index=False):
        drive, k, tid = int(case.d), int(case.k), int(case.tid)
        lidar_path, boxes = _read_frame_labels(root, drive, k)
        box = next((item for item in boxes if item["tid"] == tid), None)
        if box is None:
            continue
        points = _load_lidar(lidar_path)
        frame = _detection_frames(detections_root, drive).get(k, {})
        center, size, yaw = box["center"], box["size"], box["yaw"]
        label_corners = _box_corners_xy(center, size, yaw)
        det_xy = frame.get("xy", np.empty((0, 2)))
        all_x = np.concatenate([label_corners[:, 0], det_xy[:, 0], [0.0]])
        all_y = np.concatenate([label_corners[:, 1], det_xy[:, 1], [0.0]])
        x0, x1 = float(all_x.min() - 5.0), float(all_x.max() + 5.0)
        y0, y1 = float(all_y.min() - 5.0), float(all_y.max() + 5.0)
        visible = (
            (points[:, 0] >= x0)
            & (points[:, 0] <= x1)
            & (points[:, 1] >= y0)
            & (points[:, 1] <= y1)
        )
        fig, ax = plt.subplots(figsize=(8, 8))
        sub = points[visible]
        scatter = ax.scatter(
            sub[:, 0],
            sub[:, 1],
            c=sub[:, 3],
            cmap="viridis",
            s=0.4,
            alpha=0.65,
            linewidths=0,
        )
        fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04, label="intensity")
        ax.plot([0.0], [0.0], marker="^", color="red", markersize=8, label="lidar")
        ax.add_patch(
            Polygon(label_corners, closed=True, fill=False, edgecolor="lime", linewidth=2.2)
        )
        ax.text(
            center[0],
            center[1],
            f"label {box['cls']} tid {tid}",
            color="lime",
            fontsize=8,
            ha="center",
        )
        for idx in range(len(det_xy)):
            cls = str(frame["cls"][idx])
            group = frame["group"][idx]
            score = float(frame["score"][idx])
            size_d = frame["size"][idx]
            yaw_d = float(frame["yaw"][idx])
            corners = _box_corners_xy(
                np.array([det_xy[idx, 0], det_xy[idx, 1], 0.0]), size_d, yaw_d
            )
            if group == case.group and score >= CUTOFF:
                color, style = "tab:blue", "-"
            elif group == case.group:
                color, style = "tab:gray", "--"
            else:
                color, style = "tab:orange", ":"
            ax.add_patch(
                Polygon(
                    corners,
                    closed=True,
                    fill=False,
                    edgecolor=color,
                    linestyle=style,
                    linewidth=1.2,
                    alpha=0.85,
                )
            )
            ax.text(
                det_xy[idx, 0],
                det_xy[idx, 1],
                f"{cls} {score:.2f}",
                color=color,
                fontsize=6,
                ha="center",
                va="bottom",
            )
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("lidar x forward (m)")
        ax.set_ylabel("lidar y left (m)")
        ax.set_title(
            f"d{drive} k{k} tid{tid} | missed, clear p_detect={case.p_detect_mean:.2f}\n"
            f"n={int(case.n)} n/exp={case.point_ratio:.2f} r={case.r:.1f} m",
            fontsize=9,
        )
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(miss_dir / f"{int(case.case_id):02d}_d{drive}_k{k:04d}_tid{tid}.png", dpi=150)
        plt.close(fig)


def _write_misses20(
    root: Path,
    detections_root: Path,
    rows: pd.DataFrame,
    predictions: pd.DataFrame,
    lidar_features: pd.DataFrame,
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    chosen, unexplained = _select_unexplained(rows, predictions, lidar_features)
    facts = []
    for case in chosen.itertuples(index=False):
        drive, k, tid = int(case.d), int(case.k), int(case.tid)
        lidar_path, boxes = _read_frame_labels(root, drive, k)
        box = next((item for item in boxes if item["tid"] == tid), None)
        frame = _detection_frames(detections_root, drive).get(k, {})
        if box is None:
            continue
        points = _load_lidar(lidar_path)
        center, size, yaw = box["center"], box["size"], box["yaw"]
        region = _inside_box(points, center, size, yaw, 0.5)
        radial_gap = lateral_offset = point_lateral_extent = float("nan")
        if region.any():
            centroid = points[region, :2].mean(axis=0)
            centroid_dx, centroid_dy = centroid - center[:2]
            centroid_offset = float(np.hypot(centroid_dx, centroid_dy))
            distance = max(float(np.hypot(center[0], center[1])), 1e-6)
            along_axis = center[:2] / distance
            across_axis = np.array([-along_axis[1], along_axis[0]])
            points_xy = points[region, :2]
            along_points = points_xy @ along_axis
            across_points = points_xy @ across_axis
            cs, sn = math.cos(yaw), math.sin(yaw)
            box_axes = [np.array([cs, sn]), np.array([-sn, cs])]
            faces = []
            for axis_idx, box_axis in enumerate(box_axes):
                other = box_axes[1 - axis_idx]
                half_other = size[1 - axis_idx] / 2.0
                for sign in (-1.0, 1.0):
                    face_center = center[:2] + sign * box_axis * size[axis_idx] / 2.0
                    faces.append(
                        np.array([face_center - other * half_other, face_center + other * half_other])
                    )
            near_corners = min(faces, key=lambda corners: float(np.mean(corners @ along_axis)))
            along_near = near_corners @ along_axis
            across_near = near_corners @ across_axis
            near_face = float(along_near.min())
            point_near = float(np.percentile(along_points, 5.0))
            lat_lo, lat_hi = np.percentile(across_points, [5.0, 95.0])
            box_lat_center = float(np.mean(across_near))
            radial_gap = point_near - near_face
            lateral_offset = abs(0.5 * (lat_lo + lat_hi) - box_lat_center)
            point_lateral_extent = float(lat_hi - lat_lo)
        else:
            centroid_dx = centroid_dy = centroid_offset = float("nan")
        # Closest detection of any class to the box centre.
        det_xy = frame.get("xy", np.empty((0, 2)))
        if len(det_xy):
            distances = np.linalg.norm(det_xy - center[:2][None, :], axis=1)
            idx = int(np.argmin(distances))
            nearest = {
                "offset": float(distances[idx]),
                "score": float(frame["score"][idx]),
                "cls": str(frame["cls"][idx]),
                "group": frame["group"][idx],
            }
        else:
            nearest = {"offset": float("nan"), "score": float("nan"), "cls": "", "group": ""}
        n_points = float(case.n)
        exp_points = float(case.exp)
        ratio = n_points / exp_points if exp_points else float("nan")
        region_count = int(region.sum())
        enough_points = region_count >= 10
        is_offset = bool(
            enough_points
            and np.isfinite(radial_gap)
            and (abs(radial_gap) > 1.0 or lateral_offset > 1.0)
        )
        nearest_same_cutoff = (
            np.isfinite(nearest["offset"])
            and nearest["offset"] <= MATCH_M
            and nearest["group"] == case.group
            and nearest["score"] < CUTOFF
        )
        sparse = bool(n_points < 10 or ratio < 0.1)
        # These two cases are non-car wall/noise returns, not vehicles.
        wall_noise = (drive, k, tid) in {(51, 48, 100), (53, 519, 0)}
        if np.isfinite(nearest["offset"]) and nearest["offset"] <= MATCH_M and nearest["group"] != case.group:
            reading = f"class mix-up: nearest {nearest['cls']} {nearest['offset']:.2f} m score {nearest['score']:.2f}"
        elif wall_noise:
            reading = (
                f"other: non-car wall/noise returns (radial {radial_gap:.2f}, lateral {lateral_offset:.2f})"
            )
        elif is_offset:
            reading = f"label offset: radial gap {radial_gap:.2f} m, lateral {lateral_offset:.2f} m"
        elif not enough_points:
            if sparse:
                reading = (
                    f"sparse points: n={int(n_points)}, n/exp={ratio:.3f}; "
                    f"offset cannot be judged ({region_count} pts)"
                )
            else:
                reading = f"other: offset cannot be judged ({region_count} pts)"
        elif sparse:
            reading = (
                f"sparse points: n={int(n_points)}, n/exp={ratio:.3f}; "
                f"offset not flagged (radial {radial_gap:.2f}, lateral {lateral_offset:.2f})"
            )
        elif nearest_same_cutoff:
            reading = (
                f"other: points align with label (radial {radial_gap:.2f}, lateral {lateral_offset:.2f}); "
                f"nearest same-group score {nearest['score']:.2f} below cutoff"
            )
        else:
            reading = (
                f"other: points align with label (radial {radial_gap:.2f}, lateral {lateral_offset:.2f}); "
                f"no near same-group detection"
            )
        facts.append(
            {
                "case_id": int(case.case_id),
                "d": drive,
                "k": k,
                "tid": tid,
                "cl": case.cl,
                "group": case.group,
                "n": int(n_points),
                "exp": exp_points,
                "n_over_exp": ratio,
                "distance_m": float(case.r),
                "x": float(case.x),
                "y": float(case.y),
                "p_detect_mean": float(case.p_detect_mean),
                "p_detect_logistic": float(case.p_detect_logistic),
                "p_detect_boosted": float(case.p_detect_boosted),
                "empty_share": float(case.empty_share) if pd.notna(case.empty_share) else float("nan"),
                "mean_intensity": float(case.mean_intensity) if pd.notna(case.mean_intensity) else float("nan"),
                "stray_share": float(case.stray_share) if pd.notna(case.stray_share) else float("nan"),
                "nearest_det_offset_m": nearest["offset"],
                "nearest_det_score": nearest["score"],
                "nearest_det_class": nearest["cls"],
                "centroid_points": int(region.sum()),
                "centroid_dx_m": float(centroid_dx),
                "centroid_dy_m": float(centroid_dy),
                "centroid_offset_m": centroid_offset,
                "offset_region_points": region_count,
                "near_face_m": float(near_face) if region.any() else float("nan"),
                "radial_gap_m": radial_gap,
                "lateral_offset_m": lateral_offset,
                "point_lateral_extent_m": point_lateral_extent,
                "reading": reading,
            }
        )
    facts_df = pd.DataFrame(facts)
    _write_miss_plots(root, detections_root, chosen, out_dir)
    # Detection proximity for all unexplained misses (all snow drives) and lidar subset.
    prox_rows = []
    for scope_name, scope in (
        ("all_snow", unexplained),
        ("lidar_snow", unexplained[unexplained["d"].isin(LIDAR_SNOW_DRIVES)]),
    ):
        nearest_by_category = {
            "any_class_any_score": [],
            "any_class_score_ge_cutoff": [],
            "same_group_any_score": [],
            "same_group_score_ge_cutoff": [],
            "other_group_any_score": [],
            "other_group_score_ge_cutoff": [],
        }
        for case in scope.itertuples(index=False):
            frame = _detection_frames(detections_root, int(case.d)).get(int(case.k), {})
            if len(frame.get("xy", [])) == 0:
                for key in nearest_by_category:
                    nearest_by_category[key].append(np.inf)
                continue
            xy = np.array([case.x, case.y])
            distances = np.linalg.norm(frame["xy"] - xy[None, :], axis=1)
            scores = frame["score"]
            groups = frame["group"]
            masks = {
                "any_class_any_score": np.ones(len(distances), dtype=bool),
                "any_class_score_ge_cutoff": scores >= CUTOFF,
                "same_group_any_score": groups == case.group,
                "same_group_score_ge_cutoff": (groups == case.group) & (scores >= CUTOFF),
                "other_group_any_score": groups != case.group,
                "other_group_score_ge_cutoff": (groups != case.group) & (scores >= CUTOFF),
            }
            for key, mask in masks.items():
                nearest_by_category[key].append(float(distances[mask].min()) if mask.any() else np.inf)
        for category, values in nearest_by_category.items():
            arr = np.asarray(values, dtype=np.float64)
            n = len(arr)
            within2 = int((arr <= MATCH_M).sum())
            within24 = int(((arr > MATCH_M) & (arr <= NEAR_MISS_M)).sum())
            prox_rows.append(
                {
                    "scope": scope_name,
                    "category": category,
                    "n_unexplained": n,
                    "within_2m": within2,
                    "pct_within_2m": within2 / n * 100.0 if n else float("nan"),
                    "within_2_to_4m": within24,
                    "pct_within_2_to_4m": within24 / n * 100.0 if n else float("nan"),
                }
            )
    prox = pd.DataFrame(prox_rows)
    prox.to_csv(out_dir / "unexplained_proximity.csv", index=False)
    return facts_df, prox


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--score-misses", default=str(DEFAULT_SCORE))
    parser.add_argument("--score-json", default=str(DEFAULT_SCORE_JSON))
    parser.add_argument("--state-table", default=str(DEFAULT_STATE))
    parser.add_argument("--detections", default=str(DEFAULT_DETECTIONS))
    parser.add_argument("--boot", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--extra-rows", nargs="+", default=None,
                        help="vehicle_rows.csv.gz files from extra clear drives")
    args = parser.parse_args(argv)
    started = time.time()
    root = Path(args.root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    detections_root = Path(args.detections)
    score = pd.read_csv(Path(args.score_misses))
    state = pd.read_csv(Path(args.state_table))
    score_json = json.loads(Path(args.score_json).read_text())
    merged = score.merge(state, on=["d", "k", "tid"], how="left", suffixes=("", "_state"), indicator=True)
    check = _verify_inputs(merged, score, state, score_json, detections_root)
    extra = None
    if args.extra_rows:
        extra = pd.concat([pd.read_csv(path) for path in args.extra_rows], ignore_index=True)
        # Extra drives count as clear drives in the clear/snow splits below.
        global CLEAR_DRIVES
        CLEAR_DRIVES = tuple(sorted(set(CLEAR_DRIVES) | {int(d) for d in extra["d"].unique()}))
    rows, row_summary = _prepare_rows(merged, extra)
    check.update(row_summary)
    (out_dir / "join_check.json").write_text(json.dumps(check, indent=2) + "\n")
    rows[[
        "d", "k", "tid", "cl", "group", "r", "x", "y", "n", "exp", "beams",
        "none", "near", "block", "thru", "st", "missed", "w",
    ]].to_csv(out_dir / "rows.csv.gz", index=False, compression="gzip")
    print(f"rows: {check['rows']} seen rows, {check['vehicle_count']} vehicles; "
          f"dropped tid<0: {check['dropped_tid_negative']}; join missing: {check['join_missing']}")
    print(f"previous run check: overall missed {check['previous_run_overall_missed_pct']:.3f}%, "
          f"cell gap {check['previous_run_cell_gap']['gap']:.3f}; flag mismatches "
          f"{check['recomputed_flag_mismatches']}/{check['recomputed_near_mismatches']}")
    print(f"clear miss {check['clear_miss_rate']*100:.2f}%, snow miss {check['snow_miss_rate']*100:.2f}%, "
          f"gap {(check['snow_miss_rate']-check['clear_miss_rate'])*100:.2f} points")
    explained, loo, predictions = _explained_share(rows, args.boot, args.seed)
    explained.to_csv(out_dir / "explained_share.csv", index=False)
    loo.to_csv(out_dir / "clear_loo.csv", index=False)
    predictions.to_csv(out_dir / "clear_model_predictions.csv.gz", index=False, compression="gzip")
    _plot_explained(explained, out_dir / "explained_share.png")
    _plot_distance(explained, rows, predictions, out_dir / "miss_by_distance.png")
    print(explained.round(3).to_string(index=False))
    print(loo.round(3).to_string(index=False))
    # Lidar features only for the five snow drives that kept scans.
    snow_lidar_rows = rows[rows["d"].isin(LIDAR_SNOW_DRIVES)].copy()
    lidar_features = _lidar_feature_rows(root, snow_lidar_rows)
    stated = rows[["d", "k", "tid", "n", "beams", "none", "near", "block", "thru", "w", "detected", "missed_float"]]
    lidar_features = lidar_features.merge(stated, on=["d", "k", "tid"], how="left")
    lidar_features.to_csv(out_dir / "lidar_features.csv.gz", index=False, compression="gzip")
    correlation = _validate_proxies(
        lidar_features,
        out_dir / "proxy_validation.csv",
        out_dir / "proxy_correlations.csv",
    )
    _plot_proxies(pd.read_csv(out_dir / "proxy_validation.csv"), out_dir / "proxy_validation.png")
    print("proxy correlations:")
    print(correlation.round(3).to_string(index=False))
    primary_data = lidar_features.merge(
        rows[list(BASE_FEATURES) + ["d", "k", "tid"]], on=["d", "k", "tid"], how="inner"
    )
    primary_variants = [
        ("baseline", []),
        ("+empty_share", ["empty_share"]),
        ("+empty_share_allrows", ["empty_share_allrows"]),
        ("+mean_intensity", ["mean_intensity"]),
        ("+stray_share", ["stray_share"]),
    ]
    primary_results, primary_by_drive = _group_model_comparison(primary_data, primary_variants, args.seed)
    primary_results["scope"] = "lidar_primary"
    secondary_rows = rows[~rows["d"].isin(CLEAR_DRIVES)].copy()
    secondary_variants = [
        ("baseline", []),
        ("+proxy_none", ["none"]),
        ("+proxy_block", ["block"]),
    ]
    secondary_results, secondary_by_drive = _group_model_comparison(
        secondary_rows, secondary_variants, args.seed
    )
    secondary_results["scope"] = "state_proxy_secondary"
    groups = pd.concat([primary_results, secondary_results], ignore_index=True)
    per_drive = pd.concat([primary_by_drive, secondary_by_drive], ignore_index=True)
    groups.to_csv(out_dir / "group_comparison.csv", index=False)
    per_drive.to_csv(out_dir / "group_auroc_by_drive.csv", index=False)
    _plot_groups(groups, out_dir / "group_comparison.png")
    print(groups.round(3).to_string(index=False))
    unexplained_rows = rows.join(
        predictions[["p_detect_mean", "p_detect_logistic", "p_detect_boosted"]]
    )
    unexplained = unexplained_rows[
        (~unexplained_rows["d"].isin(CLEAR_DRIVES))
        & unexplained_rows["missed"]
        & (unexplained_rows["p_detect_mean"] >= 0.5)
    ].copy()
    facts, proximity = _write_misses20(
        root, detections_root, rows, predictions, lidar_features, out_dir
    )
    facts.to_csv(out_dir / "misses20.csv", index=False)
    lidar_pool = unexplained[unexplained["d"].isin(LIDAR_SNOW_DRIVES)]
    per_vehicle = lidar_pool.groupby(["d", "tid"]).size()
    selection = {
        "criterion": "snow, state seen, missed, mean clear-model p_detect >= 0.5",
        "all_snow_unexplained": int(len(unexplained)),
        "lidar_snow_unexplained": int(len(lidar_pool)),
        "eligible_vehicles": int(len(per_vehicle)),
        "max_under_three_per_vehicle": int(sum(min(3, int(v)) for v in per_vehicle)),
        "selected": int(len(facts)),
    }
    (out_dir / "miss_selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(f"unexplained misses: {len(unexplained)}; saved cases: {len(facts)}")
    print(proximity.round(1).to_string(index=False))
    print(f"finished in {time.time() - started:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
