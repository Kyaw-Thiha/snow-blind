"""Compare miss causes in snow against matched clear agents at class x distance."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="The 'future.infer_string' option is deprecated")
# Object strings keep miss_recall's row-wise cell join fast under pandas 3.
pd.options.future.infer_string = False

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "eval" / "misses")]

from miss_recall import DISTANCE_BINS, DISTANCE_LABELS, bins, matched

OUT = REPO / "runs" / "eval" / "miss_causes"
CELLS = ["cls", "distance"]
CAUSES = [
    "blocked",
    "too few points",
    "box centre off",
    "wrong class or low score",
    "points but no box",
]
SLUGS = {cause: cause.replace(" ", "_") for cause in CAUSES}
TOTAL = "any miss"
SNOW_SIDES = ["worst segments", "all 54 drives"]
OUTCOMES = ["per agent", "per miss"]
BASE = "base"
POINTS = "points > 0"
DETECTOR = "cause_detector_first"
P10 = "cause_p10"
HIDDEN30 = "cause_hidden30"
HIDDEN70 = "cause_hidden70"
CAUSE_VARIANTS = [DETECTOR, P10, HIDDEN30, HIDDEN70]
LOO_MIN = "leave one clear drive out (min)"
LOO_MAX = "leave one clear drive out (max)"
VARIANTS = [BASE, POINTS, *CAUSE_VARIANTS, LOO_MIN, LOO_MAX]


def score(snow: pd.DataFrame, clear: pd.DataFrame, cause: str,
          cause_column: str, total: bool) -> dict:
    """Matched difference for one event, using a cause or any miss."""
    parts = []
    for frame in (snow, clear):
        event = ~frame["detected"] if total else frame[cause_column].eq(cause).fillna(False)
        part = frame[["dataset", "drive", "cls", "distance"]].copy()
        part["detected"] = event.to_numpy(bool)
        parts.append(part)
    return matched(parts[0], parts[1], CELLS)


def panel(snow: pd.DataFrame, clear: pd.DataFrame, outcome: str,
          cause_column: str) -> dict:
    """All cause rows for one population; per-agent causes must partition misses."""
    results = {cause: score(snow, clear, cause, cause_column, False) for cause in CAUSES}
    if outcome == "per agent":
        results[TOTAL] = score(snow, clear, TOTAL, cause_column, True)
        cause_diffs = sum(results[cause]["diff"] for cause in CAUSES)
        assert np.isclose(cause_diffs, results[TOTAL]["diff"], rtol=1e-9, atol=1e-9), (
            f"per-agent cause diffs {cause_diffs} do not sum to any miss {results[TOTAL]['diff']}"
        )
    return results


def compare_row(side: str, outcome: str, cause: str, variant: str, result: dict) -> dict:
    snow_share = result["snow_recall"]
    clear_share = result["clear_reweighted"]
    if pd.isna(clear_share) or clear_share == 0:
        ratio = np.nan if pd.isna(snow_share) or snow_share == 0 else np.inf
    else:
        ratio = snow_share / clear_share
    snow_misses = (round(result["snow_recall"] * result["snow_agents"])
                   if pd.notna(result["snow_recall"]) else np.nan)
    clear_misses = (round(result["clear_recall"] * result["clear_agents"])
                    if pd.notna(result["clear_recall"]) else np.nan)
    return {
        "snow_side": side, "outcome": outcome, "cause": cause, "variant": variant,
        "snow_share": snow_share, "clear_share": clear_share,
        "clear_share_raw": result["clear_recall"],
        "diff": result["diff"], "low": result["low"], "high": result["high"], "ratio": ratio,
        "snow_agents": result["snow_agents"], "snow_misses": snow_misses,
        "snow_drives": result["snow_drives"],
        "clear_agents": result["clear_agents"], "clear_misses": clear_misses,
        "clear_drives": result["clear_drives"],
        "share_snow": result["share_snow"], "cells": result["cells"],
    }


def count_cells(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    part = frame.copy()
    part["miss"] = ~part["detected"]
    for cause, slug in SLUGS.items():
        part[slug] = part["cause"].eq(cause).fillna(False)
    grouped = part.groupby(CELLS, observed=True).agg(
        agents=("detected", "size"), misses=("miss", "sum"),
        **{slug: (slug, "sum") for slug in SLUGS.values()},
    ).reset_index()
    return grouped.rename(columns={col: f"{label}_{col}" for col in grouped.columns if col not in CELLS})


def main() -> int:
    data = pd.read_parquet(OUT / "agents.parquet", columns=[
        "dataset", "drive", "cls", "range_m", "points", "detected", "cause",
        *CAUSE_VARIANTS, "in_worst_snow",
    ])
    data["detected"] = data["detected"].fillna(False).astype(bool)
    data["in_worst_snow"] = data["in_worst_snow"].fillna(False).astype(bool)
    data["distance"] = bins(data["range_m"], DISTANCE_BINS, DISTANCE_LABELS)
    snow_all = data[data["dataset"] == "cadc"].copy()
    clear_all = data[data["dataset"] == "cadc_clear"].copy()
    snow_sides = {
        "worst segments": snow_all[snow_all["in_worst_snow"]],
        "all 54 drives": snow_all,
    }
    clear_drives = sorted(clear_all["drive"].unique())
    print(f"rows={len(data)} snow_drives={snow_all['drive'].nunique()} "
          f"clear_drives={len(clear_drives)}")

    rows = []
    for side in SNOW_SIDES:
        snow_side = snow_sides[side]
        for outcome in OUTCOMES:
            if outcome == "per agent":
                snow_pop, clear_pop = snow_side, clear_all
            else:
                snow_pop = snow_side[~snow_side["detected"]]
                clear_pop = clear_all[~clear_all["detected"]]

            runs = {
                BASE: panel(snow_pop, clear_pop, outcome, "cause"),
                POINTS: panel(snow_pop[snow_pop["points"] > 0],
                              clear_pop[clear_pop["points"] > 0], outcome, "cause"),
                **{variant: panel(snow_pop, clear_pop, outcome, variant)
                   for variant in CAUSE_VARIANTS},
            }
            for variant, results in runs.items():
                rows.extend(compare_row(side, outcome, cause, variant, result)
                            for cause, result in results.items())

            loo = {}
            for drive in clear_drives:
                clear_without = clear_pop[clear_pop["drive"] != drive]
                for cause, result in panel(snow_pop, clear_without, outcome, "cause").items():
                    loo.setdefault(cause, []).append(result)
            for cause, results in loo.items():
                valid = [result for result in results if pd.notna(result["diff"])]
                low_result = min(valid, key=lambda result: result["diff"]) if valid else results[0]
                high_result = max(valid, key=lambda result: result["diff"]) if valid else results[0]
                rows.append(compare_row(side, outcome, cause, LOO_MIN, low_result))
                rows.append(compare_row(side, outcome, cause, LOO_MAX, high_result))

    compare = pd.DataFrame(rows)
    compare.to_csv(OUT / "compare.csv", index=False)

    # Worst segments were picked for having many misses, so they alone can never give a verdict.
    indexed = compare.set_index(["snow_side", "outcome", "cause", "variant"])
    verdict_rows = []
    for cause in CAUSES:
        key = ("all 54 drives", "per agent", cause)
        by_variant = {variant: indexed.loc[(*key, variant)] for variant in VARIANTS}
        base = by_variant[BASE]
        points = by_variant[POINTS]
        loo_min = by_variant[LOO_MIN]
        loo_max = by_variant[LOO_MAX]
        if base["low"] > 0 and points["low"] > 0 and loo_min["diff"] > 0:
            verdict = "clearly more common in snow"
        elif base["high"] < 0 and points["high"] < 0 and loo_max["diff"] < 0:
            verdict = "clearly less common"
        else:
            verdict = "not clear"
        diffs = [by_variant[variant]["diff"] for variant in VARIANTS]
        if diffs[0] > 0:
            robust = all(diff > 0 for diff in diffs)
        elif diffs[0] < 0:
            robust = all(diff < 0 for diff in diffs)
        else:
            robust = False
        verdict_rows.append({
            "cause": cause, "verdict": verdict, "robust": robust,
            "base_diff": base["diff"], "base_low": base["low"], "base_high": base["high"],
            "points_diff": points["diff"], "points_low": points["low"], "points_high": points["high"],
            "loo_min_diff": loo_min["diff"], "loo_max_diff": loo_max["diff"],
        })
    verdicts = pd.DataFrame(verdict_rows)
    verdicts.to_csv(OUT / "verdicts.csv", index=False)

    cell_tables = []
    for side in SNOW_SIDES:
        snow_table = count_cells(snow_sides[side], "snow")
        clear_table = count_cells(clear_all, "clear")
        merged = snow_table.merge(clear_table, on=CELLS, how="outer").fillna(0)
        for column in merged.columns:
            if column not in CELLS:
                merged[column] = merged[column].astype(int)
        merged.insert(0, "snow_side", side)
        cell_tables.append(merged)
    cells = pd.concat(cell_tables, ignore_index=True)
    cells["distance"] = pd.Categorical(cells["distance"], DISTANCE_LABELS, ordered=True)
    cells = cells.sort_values(["snow_side", "cls", "distance"]).reset_index(drop=True)
    cells.to_csv(OUT / "compare_cells.csv", index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    base_columns = ["cause", "snow_share", "clear_share", "diff", "low", "high", "ratio",
                    "snow_agents", "snow_misses", "snow_drives", "clear_agents", "clear_misses",
                    "clear_drives", "share_snow", "cells"]
    for side in SNOW_SIDES:
        for outcome in OUTCOMES:
            part = compare[(compare["snow_side"] == side) & (compare["outcome"] == outcome)
                           & (compare["variant"] == BASE)]
            print(f"\n[{side} | {outcome} | {BASE}]")
            print(part[base_columns].round(4).to_string(index=False))
        for outcome in OUTCOMES:
            part = compare[(compare["snow_side"] == side) & (compare["outcome"] == outcome)]
            pivot = part.pivot(index="cause", columns="variant", values="diff")
            pivot = pivot.reindex([*CAUSES, TOTAL] if outcome == "per agent" else CAUSES)
            pivot = pivot[[variant for variant in VARIANTS if variant in pivot.columns]]
            print(f"\n[{side} | {outcome} | diff by variant]")
            print(pivot.round(4).to_string())

    detail = compare[(compare["snow_side"] == "all 54 drives")
                     & (compare["outcome"] == "per agent")]
    detail = detail[detail["variant"].isin(VARIANTS)].copy()
    detail["cause"] = pd.Categorical(detail["cause"], [*CAUSES, TOTAL], ordered=True)
    detail["variant"] = pd.Categorical(detail["variant"], VARIANTS, ordered=True)
    detail = detail.sort_values(["cause", "variant"])
    print("\n[all 54 drives | per agent | diff and 95% interval by variant]")
    print(detail[["cause", "variant", "diff", "low", "high"]].round(4).to_string(index=False))

    print("\n[verdicts, all 54 drives, per agent]")
    print(verdicts.round(4).to_string(index=False))
    print("\n[compare cells]")
    print(cells.to_string(index=False))
    print(f"\nwrote {OUT / 'compare.csv'}, {OUT / 'verdicts.csv'}, {OUT / 'compare_cells.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
