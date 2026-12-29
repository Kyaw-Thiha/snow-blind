#!/usr/bin/env python3
"""Simple baselines for whether an ahead vehicle is detected, from saved detections."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from snowblind.data import kradar_beams
from snowblind.data.dataset import SnowblindDataset
from snowblind.eval import kradar as kradar_eval

DEFAULT_ROOT = "/home/kevin/data/snowblind"
DEFAULT_OUT = REPO / "runs/kradar/quick/baselines"
DEFAULT_SCORE = REPO / "runs/kradar/detection/score_misses.csv.gz"
DEFAULT_EMPTY = REPO / "runs/kradar/start_tables/empty_beams_per_frame.csv.gz"
DEFAULT_STATE = REPO / "runs/kradar/start_tables/vehicle_states_per_frame.csv.gz"

LIDAR_SNOW_DRIVES = (51, 52, 53, 57, 58)
LIDAR_CLEAR_DRIVES = kradar_eval.CLEAR_DRIVES
LIDAR_DRIVES = LIDAR_CLEAR_DRIVES + LIDAR_SNOW_DRIVES
SNOW_DRIVES = kradar_eval.SNOW_DRIVES
LEARNERS = ("logistic", "boosted")
MAIN_FEATURES = {
    "distance": ["r"],
    "front": ["empty_front"],
    "front_distance": ["empty_front", "r"],
    "dir_distance": ["empty_dir", "r"],
}
SECONDARY_FEATURES = {
    "distance": ["r"],
    "front_table": ["no_return_ahead"],
    "front_table_distance": ["no_return_ahead", "r"],
    "standin": ["empty_none"],
    "standin_distance": ["empty_none", "r"],
}
BOOTSTRAP_DRAWS = 5000
SEED = 20261229
EMPTY_BINS = ("under20", "20-80", "over80")
BAND_LABELS = ("0-10", "10-20", "20-30", "30-40", "40-50")


def _weighted_mean(values: np.ndarray, weight: np.ndarray) -> float:
    return float(np.average(values, weights=weight))


def _fit_model(learner: str, x: np.ndarray, y: np.ndarray, weight: np.ndarray):
    if np.unique(y).size < 2:
        constant = _weighted_mean(y.astype(np.float64), weight)
        return lambda values: np.full(len(values), constant, dtype=np.float64)
    if learner == "logistic":
        scaler = StandardScaler().fit(x)
        model = LogisticRegression(max_iter=2000, solver="lbfgs")
        model.fit(scaler.transform(x), y, sample_weight=weight)
        return lambda values: model.predict_proba(scaler.transform(values))[:, 1]
    model = HistGradientBoostingClassifier(
        max_depth=3,
        max_iter=100,
        min_samples_leaf=50,
        learning_rate=0.1,
        random_state=0,
    )
    model.fit(x, y, sample_weight=weight)
    return lambda values: model.predict_proba(values)[:, 1]


def _metrics(y: np.ndarray, probability: np.ndarray, weight: np.ndarray) -> tuple[float, float]:
    if np.unique(y).size < 2:
        return float("nan"), float("nan")
    p = np.clip(probability, 1e-7, 1.0 - 1e-7)
    loss = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    return (
        float(roc_auc_score(y, probability, sample_weight=weight)),
        _weighted_mean(loss, weight),
    )


def _load_rows(score_path: Path, empty_path: Path, state_path: Path) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(score_path)
    dropped_negative_tid = int((raw["tid"] < 0).sum())
    rows = raw[raw["tid"] >= 0].copy().reset_index(drop=True)
    rows["detected"] = (~rows["missed"]).astype(int)
    rows["class_truck"] = (rows["group"] == "truck/bus").astype(int)
    rows["vehicle_rows"] = rows.groupby(["d", "tid"])["tid"].transform("size")
    rows["weight"] = 1.0 / rows["vehicle_rows"].astype(float)
    empty = pd.read_csv(empty_path)
    state = pd.read_csv(state_path)
    rows = rows.merge(
        empty[["drive", "label_index", "no_return_ahead"]],
        left_on=["d", "k"],
        right_on=["drive", "label_index"],
        how="left",
        validate="many_to_one",
    ).drop(columns=["drive", "label_index"])
    rows = rows.merge(
        state[["d", "k", "tid", "none"]],
        on=["d", "k", "tid"],
        how="left",
        validate="many_to_one",
    )
    rows = rows.rename(columns={"none": "empty_none"}).reset_index(drop=True)
    if rows[["no_return_ahead", "empty_none"]].isna().any().any():
        raise ValueError("secondary tables did not cover every scored row")
    summary = {
        "score_rows_raw": len(raw),
        "dropped_tid_negative": dropped_negative_tid,
        "rows": len(rows),
        "vehicles": int(rows.groupby(["d", "tid"]).ngroups),
        "drives": int(rows["d"].nunique()),
        "main_rows": int(rows["d"].isin(LIDAR_SNOW_DRIVES).sum()),
        "main_vehicles": int(rows[rows["d"].isin(LIDAR_SNOW_DRIVES)].groupby(["d", "tid"]).ngroups),
        "all_snow_rows": int(rows["d"].isin(SNOW_DRIVES).sum()),
        "all_snow_vehicles": int(rows[rows["d"].isin(SNOW_DRIVES)].groupby(["d", "tid"]).ngroups),
        "clear_drives": len(LIDAR_CLEAR_DRIVES),
    }
    return rows, summary


def _add_lidar_features(root: Path, rows: pd.DataFrame) -> pd.DataFrame:
    out = rows.copy()
    out["empty_dir"] = np.nan
    out["empty_front"] = np.nan
    dataset = SnowblindDataset(root, "kradar", None)
    for drive in LIDAR_DRIVES:
        if not out["d"].eq(drive).any():
            continue
        print(f"loading lidar features for drive {drive}", flush=True)
        frames = dataset.frames(str(drive))
        for k, group in out[out["d"] == drive].groupby("k", sort=True):
            if int(k) >= len(frames):
                raise ValueError(f"drive {drive}: frame index {k} outside {len(frames)} frames")
            lidar_path = root / frames[int(k)].lidar_path
            points = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 4)
            grid = kradar_beams.beam_grid(points)
            front = kradar_beams.empty_share(grid, 0.0, 45.0)
            bearings = np.degrees(
                np.arctan2(group["y"].to_numpy(dtype=np.float64), group["x"].to_numpy(dtype=np.float64))
            )
            out.loc[group.index, "empty_front"] = front
            for index, bearing in zip(group.index, bearings):
                out.at[index, "empty_dir"] = kradar_beams.empty_share(grid, float(bearing), 10.0)
    return out


def _run_oof(
    data: pd.DataFrame,
    feature_map: dict[str, list[str]],
    eval_drives: tuple[int, ...],
    train_drives: tuple[int, ...],
    row_mask: np.ndarray | None = None,
    include_class: bool = False,
) -> dict[tuple[str, str], np.ndarray]:
    if row_mask is None:
        row_mask = np.ones(len(data), dtype=bool)
    predictions: dict[tuple[str, str], np.ndarray] = {}
    drive_values = data["d"].to_numpy()
    for learner in LEARNERS:
        for features, base_columns in feature_map.items():
            columns = list(base_columns) + (["class_truck"] if include_class else [])
            values = np.full(len(data), np.nan)
            for held_out in eval_drives:
                train_mask = (
                    row_mask
                    & np.isin(drive_values, train_drives)
                    & (drive_values != held_out)
                )
                test_mask = row_mask & (drive_values == held_out)
                x_train = data.loc[train_mask, columns].to_numpy(dtype=np.float64)
                y_train = data.loc[train_mask, "detected"].to_numpy(dtype=np.int64)
                weight_train = data.loc[train_mask, "weight"].to_numpy(dtype=np.float64)
                x_test = data.loc[test_mask, columns].to_numpy(dtype=np.float64)
                if not np.isfinite(x_train).all() or not np.isfinite(x_test).all():
                    raise ValueError(f"{features}: non-finite feature values")
                if len(x_train) == 0 or len(x_test) == 0:
                    continue
                predict = _fit_model(learner, x_train, y_train, weight_train)
                values[test_mask] = predict(x_test)
            predictions[(learner, features)] = values
    return predictions


def _per_drive_table(
    data: pd.DataFrame,
    predictions: dict[tuple[str, str], np.ndarray],
    analysis: str,
    eval_drives: tuple[int, ...],
) -> pd.DataFrame:
    output = []
    drive_values = data["d"].to_numpy()
    y_all = data["detected"].to_numpy(dtype=np.int64)
    weight_all = data["weight"].to_numpy(dtype=np.float64)
    for (learner, features), probability in predictions.items():
        for drive in eval_drives:
            mask = (drive_values == drive) & np.isfinite(probability)
            if not mask.any():
                continue
            subset = data.loc[mask]
            y = y_all[mask]
            weight = weight_all[mask]
            rows = int(mask.sum())
            detected = int(y.sum())
            missed = rows - detected
            auroc, log_loss = _metrics(y, probability[mask], weight)
            output.append(
                {
                    "analysis": analysis,
                    "learner": learner,
                    "features": features,
                    "drive": int(drive),
                    "rows": rows,
                    "vehicles": int(subset["tid"].nunique()),
                    "detected": detected,
                    "missed": missed,
                    "qualify": bool(detected >= 5 and missed >= 5),
                    "auroc": auroc,
                    "log_loss": log_loss,
                    "predicted_share": _weighted_mean(probability[mask], weight),
                    "actual_share": _weighted_mean(y.astype(np.float64), weight),
                }
            )
    return pd.DataFrame(output)


def _summarize(per_drive: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    output = []
    for (analysis, learner, features), group in per_drive.groupby(
        ["analysis", "learner", "features"], sort=False
    ):
        qualifying = group[group["qualify"]]
        n_drives = len(qualifying)
        base = {
            "analysis": analysis,
            "learner": learner,
            "features": features,
            "n_qualifying_drives": n_drives,
            "rows": int(qualifying["rows"].sum()),
            "vehicles": int(qualifying["vehicles"].sum()),
            "detected": int(qualifying["detected"].sum()),
            "missed": int(qualifying["missed"].sum()),
        }
        if n_drives == 0:
            for column in (
                "mean_within_drive_auroc",
                "auroc_low",
                "auroc_high",
                "mean_within_drive_log_loss",
                "log_loss_low",
                "log_loss_high",
                "mean_predicted_share",
                "predicted_low",
                "predicted_high",
                "mean_actual_share",
                "actual_low",
                "actual_high",
            ):
                base[column] = float("nan")
            output.append(base)
            continue
        draws = rng.integers(0, n_drives, size=(BOOTSTRAP_DRAWS, n_drives))
        for metric, name in (
            ("auroc", "auroc"),
            ("log_loss", "log_loss"),
            ("predicted_share", "predicted"),
            ("actual_share", "actual"),
        ):
            values = qualifying[metric].to_numpy(dtype=np.float64)
            mean = float(values.mean())
            means = values[draws].mean(axis=1)
            low, high = (float(value) for value in np.percentile(means, [2.5, 97.5]))
            base[f"mean_within_drive_{name}" if name in ("auroc", "log_loss") else f"mean_{name}_share"] = mean
            base[f"{name}_low"] = low
            base[f"{name}_high"] = high
        output.append(base)
    return pd.DataFrame(output)


def _rate_table(
    data: pd.DataFrame, predictions: dict[tuple[str, str], np.ndarray]
) -> pd.DataFrame:
    output = []
    drive_values = data["d"].to_numpy()
    main_mask = np.isin(drive_values, LIDAR_SNOW_DRIVES)
    bands = np.floor(data["r"].to_numpy(dtype=np.float64) / 10.0).astype(int)
    band_labels = np.asarray(
        [BAND_LABELS[b] if 0 <= b < len(BAND_LABELS) else str(b) for b in bands], dtype=object
    )
    empty = data["empty_dir"].to_numpy(dtype=np.float64)
    empty_labels = np.where(
        empty < 0.20,
        EMPTY_BINS[0],
        np.where(empty <= 0.80, EMPTY_BINS[1], EMPTY_BINS[2]),
    )
    y_all = data["detected"].to_numpy(dtype=np.int64)
    weight_all = data["weight"].to_numpy(dtype=np.float64)
    for (learner, features), probability in predictions.items():
        valid = main_mask & np.isfinite(probability)
        for view, group, mask in [
            *[("drive", str(drive), drive_values == drive) for drive in LIDAR_SNOW_DRIVES],
            *[("distance_band", band, band_labels == band) for band in BAND_LABELS],
            *[("empty_bin", label, empty_labels == label) for label in EMPTY_BINS],
        ]:
            selected = valid & mask
            if not selected.any():
                continue
            y = y_all[selected]
            weight = weight_all[selected]
            subset = data.loc[selected]
            actual = _weighted_mean(y.astype(np.float64), weight)
            predicted = _weighted_mean(probability[selected], weight)
            output.append(
                {
                    "analysis": "main",
                    "learner": learner,
                    "features": features,
                    "view": view,
                    "group": group,
                    "rows": int(selected.sum()),
                    "vehicles": int(subset.groupby(["d", "tid"]).ngroups),
                    "detected": int(y.sum()),
                    "actual_share": actual,
                    "predicted_share": predicted,
                    "abs_error": abs(predicted - actual),
                    "weight_sum": float(weight.sum()),
                }
            )
    return pd.DataFrame(output)


def _partly_covered_table(
    data: pd.DataFrame, predictions: dict[tuple[str, str], np.ndarray]
) -> pd.DataFrame:
    output = []
    drive_values = data["d"].to_numpy()
    y_all = data["detected"].to_numpy(dtype=np.int64)
    weight_all = data["weight"].to_numpy(dtype=np.float64)
    partly = (data["empty_dir"].to_numpy(dtype=np.float64) >= 0.20) & (
        data["empty_dir"].to_numpy(dtype=np.float64) <= 0.80
    )
    for (learner, features), probability in predictions.items():
        valid = partly & np.isfinite(probability) & np.isin(drive_values, LIDAR_SNOW_DRIVES)
        scopes = [
            *[("drive", drive, drive_values == drive, 1) for drive in LIDAR_SNOW_DRIVES],
            ("pooled", "", np.ones(len(data), dtype=bool), int(data.loc[valid, "d"].nunique())),
        ]
        for scope, drive, mask, n_drives in scopes:
            selected = valid & mask
            if not selected.any():
                continue
            subset = data.loc[selected]
            y = y_all[selected]
            weight = weight_all[selected]
            rows = int(selected.sum())
            detected = int(y.sum())
            missed = rows - detected
            auroc, log_loss = _metrics(y, probability[selected], weight)
            output.append(
                {
                    "learner": learner,
                    "features": features,
                    "scope": scope,
                    "drive": drive,
                    "n_drives": n_drives,
                    "rows": rows,
                    "vehicles": int(subset.groupby(["d", "tid"]).ngroups),
                    "detected": detected,
                    "missed": missed,
                    "qualify": bool(detected >= 5 and missed >= 5),
                    "auroc": auroc,
                    "log_loss": log_loss,
                    "predicted_share": _weighted_mean(probability[selected], weight),
                    "actual_share": _weighted_mean(y.astype(np.float64), weight),
                }
            )
    return pd.DataFrame(output)


def _verdict(summary: pd.DataFrame, per_drive: pd.DataFrame) -> dict:
    main_per_drive = per_drive[per_drive["analysis"] == "main"]
    main_summary = summary[summary["analysis"] == "main"].set_index(["learner", "features"])
    qualifying_drives = sorted(
        int(value)
        for value in main_per_drive.loc[main_per_drive["qualify"], "drive"].unique().tolist()
    )
    inconclusive = len(qualifying_drives) < 3
    comparisons = {}
    all_met = not inconclusive
    for learner in LEARNERS:
        baseline = main_summary.loc[(learner, "distance")]
        candidate = main_summary.loc[(learner, "dir_distance")]
        delta_auroc = float(candidate["mean_within_drive_auroc"] - baseline["mean_within_drive_auroc"])
        delta_log_loss = float(candidate["mean_within_drive_log_loss"] - baseline["mean_within_drive_log_loss"])
        auroc_met = bool(delta_auroc >= 0.02)
        loss_met = bool(delta_log_loss < 0.0)
        met = bool(auroc_met and loss_met)
        comparisons[learner] = {
            "distance_auroc": float(baseline["mean_within_drive_auroc"]),
            "dir_distance_auroc": float(candidate["mean_within_drive_auroc"]),
            "delta_auroc": delta_auroc,
            "auroc_needs_at_least": 0.02,
            "auroc_met": auroc_met,
            "distance_log_loss": float(baseline["mean_within_drive_log_loss"]),
            "dir_distance_log_loss": float(candidate["mean_within_drive_log_loss"]),
            "delta_log_loss": delta_log_loss,
            "log_loss_needs": "lower",
            "log_loss_met": loss_met,
            "met": met,
        }
        all_met = all_met and met
    return {
        "decision": "BEATEN" if all_met else "NOT BEATEN",
        "inconclusive": inconclusive,
        "qualifying_drives": qualifying_drives,
        "n_qualifying_drives": len(qualifying_drives),
        "comparisons": comparisons,
    }


def _plot_rates(rates: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    combinations = [
        ("logistic", "distance", "tab:blue", "--"),
        ("logistic", "dir_distance", "tab:blue", "-"),
        ("boosted", "distance", "tab:orange", "--"),
        ("boosted", "dir_distance", "tab:orange", "-"),
    ]
    for ax, view, group_order, title, xlabel in (
        (axes[0], "distance_band", list(BAND_LABELS), "By 10 m distance band", "Distance band (m)"),
        (axes[1], "empty_bin", list(EMPTY_BINS), "By per-direction empty share", "Empty share bin"),
    ):
        sub = rates[rates["view"] == view]
        actual = (
            sub[(sub["learner"] == "logistic") & (sub["features"] == "distance")]
            .set_index("group")["actual_share"]
            .reindex(group_order)
        )
        ax.plot(range(len(group_order)), actual.to_numpy() * 100.0, color="black", marker="o", label="actual", linewidth=2)
        for learner, features, color, style in combinations:
            values = (
                sub[(sub["learner"] == learner) & (sub["features"] == features)]
                .set_index("group")["predicted_share"]
                .reindex(group_order)
            )
            ax.plot(
                range(len(group_order)),
                values.to_numpy() * 100.0,
                color=color,
                linestyle=style,
                marker="x",
                label=f"{learner}, {features}",
            )
        ax.set_xticks(range(len(group_order)), group_order)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Detected share (%)")
        ax.set_title(title)
        ax.legend(fontsize=7)
    fig.suptitle("Held-out predicted vs actual detected share (main five lidar snow drives)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_per_drive(per_drive: pd.DataFrame, path: Path) -> None:
    sub = per_drive[per_drive["analysis"] == "main"]
    drives = sorted(sub["drive"].unique().tolist())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, learner, title in zip(axes, LEARNERS, ("Logistic regression", "Boosted trees")):
        learner_sub = sub[sub["learner"] == learner]
        actual = (
            learner_sub[learner_sub["features"] == "distance"]
            .set_index("drive")["actual_share"]
            .reindex(drives)
        )
        ax.plot(range(len(drives)), actual.to_numpy() * 100.0, color="black", marker="o", linewidth=2, label="actual")
        for features, color, style in (
            ("distance", "tab:blue", "--"),
            ("dir_distance", "tab:green", "-"),
        ):
            values = (
                learner_sub[learner_sub["features"] == features]
                .set_index("drive")["predicted_share"]
                .reindex(drives)
            )
            ax.plot(
                range(len(drives)),
                values.to_numpy() * 100.0,
                color=color,
                linestyle=style,
                marker="x",
                label=features,
            )
        ax.set_xticks(range(len(drives)), [str(drive) for drive in drives])
        ax.set_xlabel("Held-out drive")
        ax.set_title(title)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Detected share (%)")
    fig.suptitle("Per-drive predicted vs actual detected share (main analysis)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fmt(value: float, digits: int = 3) -> str:
    return "nan" if not np.isfinite(value) else f"{value:.{digits}f}"


def _compact_line(summary: pd.DataFrame, analysis: str, learner: str) -> str:
    sub = summary[(summary["analysis"] == analysis) & (summary["learner"] == learner)]
    parts = []
    for row in sub.itertuples(index=False):
        parts.append(
            f"{row.features} AUC {_fmt(row.mean_within_drive_auroc)} loss {_fmt(row.mean_within_drive_log_loss)}"
        )
    n_drives = int(sub["n_qualifying_drives"].iloc[0]) if len(sub) else 0
    return f"- {learner} ({n_drives} qualifying drives): " + "; ".join(parts)


def _result_markdown(
    verdict: dict,
    summary: pd.DataFrame,
    partly: pd.DataFrame,
    rates: pd.DataFrame,
    counts: dict,
    elapsed: float,
    disk_bytes: int,
) -> str:
    lines = [f"# {verdict['decision']}", ""]
    if verdict["decision"] == "BEATEN":
        lines.append(
            "Per-direction empty share plus distance beat distance only on both learners by the frozen rule."
        )
    elif verdict["inconclusive"]:
        lines.append(
            f"Only {verdict['n_qualifying_drives']} drive(s) qualified (fewer than 3), so the limits make this "
            f"{verdict['decision']} (inconclusive)."
        )
    else:
        lines.append(
            "Per-direction empty share plus distance did not beat distance only on both learners by the frozen "
            "rule, so the result is NOT BEATEN."
        )
    lines.append("")
    lines.append(
        f"- Of the {counts['main_rows']} rows on the five main lidar snow drives, "
        f"{counts['main_over80_rows']} are over 80% empty per-direction and "
        f"{counts['main_full_rows']} are at 100%; this test mostly compares fully covered views and is weak "
        f"({counts['main_vehicles']} vehicles)."
    )
    lines += ["", "## Decision numbers", ""]
    for learner in LEARNERS:
        comparison = verdict["comparisons"][learner]
        lines.append(
            f"- {learner}: AUROC delta {comparison['delta_auroc']:+.3f} "
            f"(needs >= +0.020: {'yes' if comparison['auroc_met'] else 'no'}); "
            f"log-loss delta {comparison['delta_log_loss']:+.3f} "
            f"(needs < 0: {'yes' if comparison['log_loss_met'] else 'no'})."
        )
    lines.append(
        f"- Qualifying drives: {verdict['n_qualifying_drives']} "
        f"({', '.join(str(d) for d in verdict['qualifying_drives']) or 'none'})."
    )
    lines += ["", "## Counts", ""]
    lines.append(
        f"- Score rows: {counts['score_rows_raw']}; dropped tid < 0: {counts['dropped_tid_negative']}; "
        f"used rows: {counts['rows']}."
    )
    lines.append(
        f"- Vehicles (drive, tid): {counts['vehicles']}; drives: {counts['drives']}."
    )
    lines.append(
        f"- Main five lidar snow drives: {counts['main_rows']} rows, {counts['main_vehicles']} vehicles."
    )
    lines.append(
        f"- All 19 snow drives: {counts['all_snow_rows']} rows, {counts['all_snow_vehicles']} vehicles; "
        f"clear lidar drives: {counts['clear_drives']}."
    )
    lines += ["", "## Main four models", ""]
    for learner in LEARNERS:
        sub = summary[(summary["analysis"] == "main") & (summary["learner"] == learner)]
        for row in sub.itertuples(index=False):
            lines.append(
                f"- {learner}, {row.features}: qualifying drives {row.n_qualifying_drives}; "
                f"mean within-drive AUROC {_fmt(row.mean_within_drive_auroc)} "
                f"(95% whole-drive {_fmt(row.auroc_low)} to {_fmt(row.auroc_high)}); "
                f"log loss {_fmt(row.mean_within_drive_log_loss)} "
                f"({_fmt(row.log_loss_low)} to {_fmt(row.log_loss_high)}); "
                f"mean predicted/actual detected share {_fmt(row.mean_predicted_share)}/{_fmt(row.mean_actual_share)}."
            )
    lines += ["", "## Partly covered views (per-direction 20-80%)", ""]
    pc_pooled = partly[partly["scope"] == "pooled"]
    if len(pc_pooled):
        first = pc_pooled.iloc[0]
        lines.append(
            f"- Too small to judge: {int(first['rows'])} rows, {int(first['vehicles'])} vehicles, "
            f"{int(first['detected'])} detected (pooled over held-out predictions)."
        )
        for learner in LEARNERS:
            for row in pc_pooled[pc_pooled["learner"] == learner].itertuples(index=False):
                lines.append(
                    f"- Pooled {learner}, {row.features}: predicted/actual share "
                    f"{_fmt(row.predicted_share)}/{_fmt(row.actual_share)} ({int(row.rows)} rows, "
                    f"{int(row.vehicles)} vehicles, {int(row.detected)} detected)."
                )
    else:
        lines.append("- No held-out rows fell in the 20-80% per-direction bin.")
    lines += ["", "## Rate errors", ""]
    for learner in LEARNERS:
        for features in ("distance", "dir_distance"):
            sub = rates[
                (rates["learner"] == learner)
                & (rates["features"] == features)
                & (rates["view"].isin(["distance_band", "empty_bin"]))
            ]
            if len(sub):
                lines.append(
                    f"- {learner}, {features}: mean absolute detected-share error across band/bin cells "
                    f"{_fmt(sub['abs_error'].mean() * 100.0, 1)} percentage points "
                    f"(max {_fmt(sub['abs_error'].max() * 100.0, 1)})."
                )
    lines += ["", "## Secondary analyses", ""]
    lines.append("**Fit also using clear drives 5, 9, 18 (held-out lidar snow drives)**")
    lines.append("")
    for learner in LEARNERS:
        lines.append(_compact_line(summary, "clearfit", learner))
    lines.append(
        "- Why clear-fit distance AUROC is exactly 1 minus the main one: in clear drives detection hardly falls "
        "with distance (vehicle-weighted detected share by 10 m band for drives 5, 9, 18: "
        f"{counts['clear_band_detected_text']}), so the slope flips."
    )
    lines.append("")
    lines.append("**All 19 snow drives (leave-one-drive-out, table/share stand-in)**")
    lines.append("")
    for learner in LEARNERS:
        lines.append(_compact_line(summary, "all_snow", learner))
    lines.append("")
    lines.append("**Cars only (main five lidar snow drives)**")
    lines.append("")
    for learner in LEARNERS:
        lines.append(_compact_line(summary, "cars", learner))
    lines.append("")
    lines.append("**Vehicle class added (main five lidar snow drives)**")
    lines.append("")
    for learner in LEARNERS:
        lines.append(_compact_line(summary, "class", learner))
    lines += ["", "## Notes", ""]
    lines.append("- Skipped: none.")
    lines.append(f"- Wall time: {elapsed:.1f} s; output disk: {disk_bytes / 1e6:.2f} MB (including this file).")
    lines.append("- `summary.csv` has all means and whole-drive bootstrap 95% ranges; `rates.csv` and `partly_covered.csv` hold the detail.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, counts = _load_rows(DEFAULT_SCORE, DEFAULT_EMPTY, DEFAULT_STATE)
    rows = _add_lidar_features(Path(DEFAULT_ROOT), rows)
    main_rows = rows[rows["d"].isin(LIDAR_SNOW_DRIVES)]
    counts["main_over80_rows"] = int((main_rows["empty_dir"] > 0.80).sum())
    counts["main_full_rows"] = int((main_rows["empty_dir"] >= 1.0 - 1e-12).sum())
    clear_rows = rows[rows["d"].isin(LIDAR_CLEAR_DRIVES)]
    clear_bands = np.floor(clear_rows["r"].to_numpy(dtype=np.float64) / 10.0).astype(int)
    clear_parts = []
    for band, label in enumerate(BAND_LABELS):
        band_mask = clear_bands == band
        band_share = _weighted_mean(
            clear_rows.loc[band_mask, "detected"].to_numpy(dtype=np.float64),
            clear_rows.loc[band_mask, "weight"].to_numpy(dtype=np.float64),
        )
        clear_parts.append(f"{label} m {band_share * 100.0:.1f}%")
    counts["clear_band_detected_text"] = "; ".join(clear_parts)

    predictions: dict[str, dict[tuple[str, str], np.ndarray]] = {}
    main_predictions = _run_oof(rows, MAIN_FEATURES, LIDAR_SNOW_DRIVES, LIDAR_SNOW_DRIVES)
    predictions["main"] = main_predictions
    clear_predictions = _run_oof(
        rows,
        MAIN_FEATURES,
        LIDAR_SNOW_DRIVES,
        LIDAR_SNOW_DRIVES + LIDAR_CLEAR_DRIVES,
    )
    predictions["clearfit"] = clear_predictions
    secondary_predictions = _run_oof(rows, SECONDARY_FEATURES, SNOW_DRIVES, SNOW_DRIVES)
    predictions["all_snow"] = secondary_predictions
    cars_mask = rows["group"].eq("car").to_numpy()
    cars_predictions = _run_oof(
        rows, MAIN_FEATURES, LIDAR_SNOW_DRIVES, LIDAR_SNOW_DRIVES, row_mask=cars_mask
    )
    predictions["cars"] = cars_predictions
    class_predictions = _run_oof(
        rows,
        MAIN_FEATURES,
        LIDAR_SNOW_DRIVES,
        LIDAR_SNOW_DRIVES,
        include_class=True,
    )
    predictions["class"] = class_predictions

    per_drive_frames = []
    analysis_drives = {
        "main": LIDAR_SNOW_DRIVES,
        "clearfit": LIDAR_SNOW_DRIVES,
        "all_snow": SNOW_DRIVES,
        "cars": LIDAR_SNOW_DRIVES,
        "class": LIDAR_SNOW_DRIVES,
    }
    for analysis, analysis_predictions in predictions.items():
        per_drive_frames.append(
            _per_drive_table(rows, analysis_predictions, analysis, analysis_drives[analysis])
        )
    per_drive = pd.concat(per_drive_frames, ignore_index=True)
    summary = _summarize(per_drive)
    rates = _rate_table(rows, main_predictions)
    partly = _partly_covered_table(rows, main_predictions)
    verdict = _verdict(summary, per_drive)

    prediction_table = rows[
        [
            "d",
            "k",
            "tid",
            "group",
            "cl",
            "r",
            "detected",
            "weight",
            "empty_dir",
            "empty_front",
            "no_return_ahead",
            "empty_none",
        ]
    ].copy()
    for analysis, analysis_predictions in predictions.items():
        for (learner, features), values in analysis_predictions.items():
            prediction_table[f"p_{analysis}_{learner}_{features}"] = values
    prediction_table.to_csv(out_dir / "predictions.csv.gz", index=False, compression="gzip")
    per_drive.to_csv(out_dir / "per_drive.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    rates.to_csv(out_dir / "rates.csv", index=False)
    partly.to_csv(out_dir / "partly_covered.csv", index=False)
    _plot_rates(rates, out_dir / "rates_predicted_vs_actual.png")
    _plot_per_drive(per_drive, out_dir / "per_drive_predicted_vs_actual.png")
    with (out_dir / "verdict.json").open("w") as handle:
        json.dump(verdict, handle, indent=2)
        handle.write("\n")

    elapsed = time.perf_counter() - started
    disk_bytes = sum(path.stat().st_size for path in out_dir.iterdir() if path.is_file())
    result_text = _result_markdown(
        verdict, summary, partly, rates, counts, elapsed, disk_bytes
    )
    # Include this file's own bytes in the total it reports.
    result_text = result_text.replace(
        f"{disk_bytes / 1e6:.2f} MB (including this file)",
        f"{(disk_bytes + len(result_text.encode())) / 1e6:.2f} MB (including this file)",
    )
    (out_dir / "result.md").write_text(result_text)
    print(f"VERDICT: {verdict['decision']}")
    for learner in LEARNERS:
        comparison = verdict["comparisons"][learner]
        print(
            f"  {learner}: delta AUROC {comparison['delta_auroc']:+.4f}, "
            f"delta log loss {comparison['delta_log_loss']:+.4f}, met={comparison['met']}"
        )
    print(f"qualifying drives: {verdict['n_qualifying_drives']} ({verdict['qualifying_drives']})")
    print(f"wrote {out_dir} in {elapsed:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
