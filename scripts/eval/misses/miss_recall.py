"""Snow vs clear recall for moving agents within 50 m, raw and matched on class, distance and points.

Main population is strict moving (dataset flag plus the 2 m travel rule); the dataset rule is a sensitivity.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "eval" / "failures")]

from frame_failures import OUT

MISSES = OUT / "misses"
RANGE_M = 50.0
DRAWS = 2000
SEED = 0
DISTANCE_BINS = [0, 10, 20, 30, 40, 50.000001]
DISTANCE_LABELS = ["0-10", "10-20", "20-30", "30-40", "40-50"]
POINT_BINS = [1, 6, 21, 101, 1e9]
POINT_LABELS = ["1-5", "6-20", "21-100", "over 100"]
POINT_FINE_BINS = [1, 3, 6, 11, 21, 51, 101, 301, 1e9]
POINT_FINE_LABELS = ["1-2", "3-5", "6-10", "11-20", "21-50", "51-100", "101-300", "over 300"]
CELLS = ["cls", "distance", "points"]


def bins(values: pd.Series, edges: list[float], labels: list[str]) -> pd.Series:
    return pd.cut(values, edges, right=False, labels=labels).astype(str)


def drive_keys(frame: pd.DataFrame) -> pd.Series:
    return frame["dataset"] + "|" + frame["drive"]


def bootstrap_ratio(agents: np.ndarray, detected: np.ndarray, draws: int = DRAWS) -> tuple[float, float]:
    """95% interval of the pooled recall from resampling drives with replacement."""
    count = np.where(agents > 0, detected, 0)
    indices = np.random.default_rng(SEED).integers(len(agents), size=(draws, len(agents)))
    weights = np.zeros((draws, len(agents)))
    np.add.at(weights, (np.repeat(np.arange(draws), len(agents)), indices.ravel()), 1)
    totals = weights @ agents
    hits = weights @ count
    with np.errstate(invalid="ignore", divide="ignore"):
        values = np.where(totals > 0, hits / totals, np.nan)
    return tuple(np.nanpercentile(values, [2.5, 97.5]))


def side_table(frame: pd.DataFrame, column: str, order: list[str] | None = None) -> pd.DataFrame:
    """Snow and clear recall side by side for each value of one grouping column."""
    values = order or sorted(frame[column].dropna().unique())
    rows = []
    for value in values:
        subset = frame[frame[column] == value]
        row = {"group": value}
        for name, group in (("snow", subset[subset.snow]), ("clear", subset[~subset.snow])):
            grouped = group.groupby("drive_key", sort=True)["detected"].agg(["size", "sum"])
            sizes, hits = grouped["size"].to_numpy(float), grouped["sum"].to_numpy(float)
            agents, detected = int(sizes.sum()), int(hits.sum())
            low, high = bootstrap_ratio(sizes, hits) if agents else (np.nan, np.nan)
            row.update({
                f"{name}_drives": len(sizes), f"{name}_agents": agents,
                f"{name}_missed": agents - detected,
                f"{name}_recall": detected / agents if agents else np.nan,
                f"{name}_low": low, f"{name}_high": high,
            })
        if row["snow_recall"] == row["snow_recall"] and row["clear_recall"] == row["clear_recall"]:
            row["diff"] = row["snow_recall"] - row["clear_recall"]
        else:
            row["diff"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def matched(snow: pd.DataFrame, clear: pd.DataFrame, cells: list[str],
            min_clear_agents: int = 0, min_clear_drives: int = 0) -> dict:
    """Difference between snow recall and clear recall re-weighted to the snow cell mix."""
    empty = {"snow_recall": np.nan, "clear_recall": np.nan, "clear_reweighted": np.nan,
             "diff": np.nan, "low": np.nan, "high": np.nan, "share_snow": np.nan,
             "snow_agents": len(snow), "clear_agents": len(clear),
             "snow_drives": 0, "clear_drives": 0, "cells": 0}
    if not len(snow) or not len(clear):
        return empty
    snow = snow.copy()
    clear = clear.copy()
    for frame in (snow, clear):
        frame["drive_key"] = drive_keys(frame)
    snow["cell"] = snow[cells].astype(str).agg("|".join, axis=1)
    clear["cell"] = clear[cells].astype(str).agg("|".join, axis=1)
    snow_counts = snow.groupby("cell", observed=True).agg(
        agents=("detected", "size"), detected=("detected", "sum"), drives=("drive_key", "nunique"))
    clear_counts = clear.groupby("cell", observed=True).agg(
        agents=("detected", "size"), detected=("detected", "sum"), drives=("drive_key", "nunique"))
    common = snow_counts.index.intersection(clear_counts.index)
    eligible = [cell for cell in common
                if clear_counts.at[cell, "agents"] >= min_clear_agents
                and clear_counts.at[cell, "drives"] >= min_clear_drives]
    if not eligible:
        return empty
    eligible = sorted(eligible)
    index = {cell: i for i, cell in enumerate(eligible)}
    sn = snow_counts.loc[eligible, "agents"].to_numpy(float)
    sd = snow_counts.loc[eligible, "detected"].to_numpy(float)
    cn = clear_counts.loc[eligible, "agents"].to_numpy(float)
    cd = clear_counts.loc[eligible, "detected"].to_numpy(float)

    # Per-drive cell counts so whole-drive resampling can rebuild the estimate.
    def matrices(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, int]:
        drives = sorted(frame["drive_key"].unique())
        pos = {drive: i for i, drive in enumerate(drives)}
        counts = np.zeros((len(drives), len(eligible)))
        detected = np.zeros((len(drives), len(eligible)))
        part = frame[frame["cell"].isin(index)]
        for drive, cell, count, hit in part.groupby(["drive_key", "cell"], observed=True)["detected"].agg(
                count="size", hit="sum").reset_index()[["drive_key", "cell", "count", "hit"]].itertuples(index=False):
            counts[pos[drive], index[cell]] = count
            detected[pos[drive], index[cell]] = hit
        return counts, detected, len(drives)

    snow_m, snow_d, snow_n = matrices(snow)
    clear_m, clear_d, clear_n = matrices(clear)
    rng = np.random.default_rng(SEED)
    draws = []

    def resampled(matrix: np.ndarray, hits: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        indices = rng.integers(n, size=(DRAWS, n))
        weights = np.zeros((DRAWS, n))
        np.add.at(weights, (np.repeat(np.arange(DRAWS), n), indices.ravel()), 1)
        return weights @ matrix, weights @ hits

    snow_a, snow_h = resampled(snow_m, snow_d, snow_n)
    clear_a, clear_h = resampled(clear_m, clear_d, clear_n)
    valid = (snow_a > 0) & (clear_a > 0)
    weight = np.where(valid, snow_a, 0.0)
    total = weight.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        snow_values = np.where(total > 0, (snow_h * valid).sum(axis=1) / total, np.nan)
        clear_cells = np.where(valid, clear_h / np.where(clear_a > 0, clear_a, 1.0), 0.0)
        clear_values = np.where(total > 0, (weight * clear_cells).sum(axis=1) / total, np.nan)
        draws = snow_values - clear_values
    low, high = np.nanpercentile(draws, [2.5, 97.5])

    snow_recall = sd.sum() / sn.sum()
    clear_cell = cd / cn
    clear_reweighted = (sn * clear_cell).sum() / sn.sum()
    return {
        "snow_recall": snow_recall, "clear_recall": cd.sum() / cn.sum(),
        "clear_reweighted": clear_reweighted, "diff": snow_recall - clear_reweighted,
        "low": low, "high": high,
        "share_snow": sn.sum() / len(snow),
        "snow_agents": int(sn.sum()), "clear_agents": int(cn.sum()),
        "snow_drives": snow["drive_key"].nunique(), "clear_drives": clear["drive_key"].nunique(),
        "cells": len(eligible),
    }


def matched_cells_table(snow: pd.DataFrame, clear: pd.DataFrame, cells: list[str]) -> pd.DataFrame:
    """Per-cell snow and clear recall with the snow weight of each cell."""
    snow, clear = snow.copy(), clear.copy()
    for frame in (snow, clear):
        frame["cell"] = frame[cells].astype(str).agg("|".join, axis=1)
    counts = []
    for name, frame in (("snow", snow), ("clear", clear)):
        grouped = frame.groupby("cell", observed=True)["detected"].agg(**{
            f"{name}_agents": "size", f"{name}_detected": "sum"}).reset_index()
        counts.append(grouped.set_index("cell"))
    table = pd.concat(counts, axis=1)
    table = table.dropna(subset=["snow_agents", "clear_agents"]).reset_index()
    for name in ("snow", "clear"):
        table[f"{name}_recall"] = table[f"{name}_detected"] / table[f"{name}_agents"]
    table["snow_weight"] = table["snow_agents"] / table["snow_agents"].sum()
    columns = ["cell", "snow_agents", "snow_detected", "snow_recall", "snow_weight",
               "clear_agents", "clear_detected", "clear_recall"]
    return table[columns].sort_values("cell").reset_index(drop=True)


def movement_mask(table: pd.DataFrame, mode: str) -> pd.Series:
    """Moving agents by one rule; strict needs both the dataset flag and the 2 m travel rule."""
    if mode == "strict":
        return table["moving"] & table["moving_travel"]
    return table[mode]


def population(table: pd.DataFrame, moving: str = "moving", include_parked: bool = False) -> pd.DataFrame:
    mask = (table["range_m"] <= RANGE_M) & (table["points"] > 0)
    if not include_parked:
        mask &= movement_mask(table, moving)
    frame = table[mask].copy()
    frame["snow"] = frame["level"] > 0
    frame["distance"] = bins(frame["range_m"], DISTANCE_BINS, DISTANCE_LABELS)
    frame["distance_coarse"] = bins(frame["range_m"], [0, 20, 30, 50.000001], ["0-20", "20-30", "30-50"])
    frame["points_fine"] = bins(frame["points"], POINT_FINE_BINS, POINT_FINE_LABELS)
    frame["points"] = bins(frame["points"], POINT_BINS, POINT_LABELS)
    return frame


def analyse_population(table: pd.DataFrame, prefix: str, moving: str, class_distance: bool = False) -> None:
    misses = MISSES
    misses.mkdir(parents=True, exist_ok=True)
    print(f"\n========== {prefix} ==========")
    points = table[(table["range_m"] <= RANGE_M) & movement_mask(table, moving)]
    zero = points[points["points"] == 0].copy()
    zero["snow"] = zero["level"] > 0
    zero["drive_key"] = drive_keys(zero)
    zero["distance"] = bins(zero["range_m"], DISTANCE_BINS, DISTANCE_LABELS)
    rows = []
    for group_type, column in (("all", None), ("class", "cls"), ("distance", "distance")):
        if column is None:
            subsets = [("all", zero)]
        else:
            subsets = [(value, zero[zero[column] == value]) for value in sorted(zero[column].unique())]
        for value, subset in subsets:
            row = {"group_type": group_type, "group": value}
            for condition, part in (("snow", subset[subset.snow]), ("clear", subset[~subset.snow])):
                row.update({f"{condition}_drives": part["drive_key"].nunique(),
                            f"{condition}_agents": len(part),
                            f"{condition}_missed": int((~part["detected"]).sum())})
                row[f"{condition}_missed_rate"] = (row[f"{condition}_missed"] / len(part)) if len(part) else np.nan
            rows.append(row)
    zero_table = pd.DataFrame(rows)
    zero_table.to_csv(misses / f"{prefix}_zero_points.csv", index=False)
    print(f"\n[zero-point agents, moving within 50 m]\n{zero_table.round(3).to_string(index=False)}")

    agents = population(table, moving=moving)
    agents["drive_key"] = drive_keys(agents)
    print(f"\n[population] agents={len(agents)} snow_drives={agents[agents.snow].drive_key.nunique()} "
          f"clear_drives={agents[~agents.snow].drive_key.nunique()}")
    for column, label in (("cls", "class"), ("distance", "distance"), ("points", "points")):
        table_out = side_table(agents, column)
        table_out.to_csv(misses / f"{prefix}_raw_recall_{label}.csv", index=False)
        print(f"\n[raw recall by {label}]\n{table_out.round(3).to_string(index=False)}")

    snow, clear = agents[agents.snow], agents[~agents.snow]
    main = matched(snow, clear, CELLS)
    cells = matched_cells_table(snow, clear, CELLS)
    cells.to_csv(misses / f"{prefix}_matched_cells.csv", index=False)
    summary = pd.DataFrame([main])
    summary.to_csv(misses / f"{prefix}_matched_summary.csv", index=False)
    print(f"\n[matched class x distance x points]\n{summary.round(3).to_string(index=False)}")
    print(f"[matched cells] {len(cells)} cells shown in {prefix}_matched_cells.csv")

    for column, label in (("cls", "class"), ("distance", "distance"), ("points", "points")):
        rows = []
        for value in sorted(agents[column].unique()):
            part = matched(snow[snow[column] == value], clear[clear[column] == value], CELLS)
            rows.append({"group": value, **part})
        table_out = pd.DataFrame(rows)
        table_out.to_csv(misses / f"{prefix}_matched_by_{label}.csv", index=False)
        print(f"\n[matched difference by {label}]\n{table_out.round(3).to_string(index=False)}")

    variants = [(f"{mode} rule", population(table, moving=mode), CELLS, 0, 0)
                for mode in ("moving", "moving_travel") if mode != moving]
    variants += [
        ("all agents including parked", population(table, include_parked=True), CELLS, 0, 0),
        ("cells >=20 clear agents from >=3 clear drives", agents, CELLS, 20, 3),
        ("finer point bins", agents, ["cls", "distance", "points_fine"], 0, 0),
    ]
    rows = []
    for label, frame, cells_used, min_agents, min_drives in variants:
        frame = frame.copy()
        frame["drive_key"] = drive_keys(frame)
        result = matched(frame[frame.snow], frame[~frame.snow], cells_used, min_agents, min_drives)
        rows.append({"variant": label, **result})
    sensitivity = pd.DataFrame(rows)
    sensitivity.to_csv(misses / f"{prefix}_sensitivity.csv", index=False)
    print(f"\n[sensitivity, difference only]\n{sensitivity.round(3).to_string(index=False)}")

    rows = []
    for level in (1, 2, 3, 4):
        part = matched(agents[agents.level == level], clear, CELLS)
        rows.append({"level": level, **part})
    level_table = pd.DataFrame(rows)
    level_table.to_csv(misses / f"{prefix}_by_level.csv", index=False)
    print(f"\n[snowfall level matched against clear]\n{level_table.round(3).to_string(index=False)}")

    if class_distance:
        rows = []
        for cls in ("Car", "Pedestrian", "Truck"):
            for band in ("0-20", "20-30", "30-50"):
                snow_part = snow[(snow["cls"] == cls) & (snow["distance_coarse"] == band)]
                clear_part = clear[(clear["cls"] == cls) & (clear["distance_coarse"] == band)]
                rows.append({"cls": cls, "distance": band, **matched(snow_part, clear_part, ["points"])})
        table_out = pd.DataFrame(rows)
        table_out.to_csv(misses / f"{prefix}_matched_by_class_distance.csv", index=False)
        print(f"\n[matched difference by class x distance]\n{table_out.round(3).to_string(index=False)}")


def analyse(table: pd.DataFrame, name: str) -> None:
    analyse_population(table, f"{name}_strict", "strict", class_distance=True)
    analyse_population(table, name, "moving")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=["runs/detect/filter_on", "runs/detect/filter_off"])
    args = parser.parse_args()
    for run in args.runs:
        run = Path(run)
        table = pd.read_parquet(MISSES / f"{run.name}.parquet")
        analyse(table, run.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
