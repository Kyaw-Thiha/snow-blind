"""Safety-relevant misses with the near-car filter on and off: size, duration, spread and causes."""

from __future__ import annotations

import argparse
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "eval" / "failures")]

from frame_failures import OUT, RECORDS

from snowblind.data.dataset import SnowblindDataset, select_processed_frames
from snowblind.data.splits import load_split_entries

MISSES = OUT / "misses"
ARMS = ("filter_on", "filter_off")
POP_ORDER = ("strict", "moving")
HORIZON_S = 3.0
GRID_S = 0.1
GRID_NS = 100_000_000
NEAR_M = 20.0
PATH_M = 5.0
RANGE_M = 50.0
DRAWS = 2000
CAUSES = ("no points", "under score cutoff", "taken by neighbour", "off-centre box", "misplaced", "sparse",
          "enough points")
FIRST_THREE = CAUSES[:3]
SCOPE_ORDER = ("clear", "snow")
VARIANT_NAMES = ["base", "without zero-point", "same-time distance", "full 3 s future", "moving", "moving_travel",
                 "parked included"]


def input_drives() -> list[tuple[str, str]]:
    """The passing train/val drives from the label-quality table."""
    quality = pd.read_csv(OUT / "label_quality.csv")
    drives = [(row.dataset, row.drive) for row in quality.itertuples() if row.passes]
    for name in ("cadc", "cadc_clear"):
        entries = load_split_entries(name)
        for ds, drive in drives:
            if ds == name and entries[drive]["split"] not in ("train", "val"):
                raise SystemExit(f"{ds} {drive} is a {entries[drive]['split']} drive")
    return drives


def load_frames(drives: list[tuple[str, str]]) -> tuple[dict, dict]:
    """Processed labelled frames and per-dataset median frame step for each drive."""
    frames: dict[tuple[str, str], dict] = {}
    steps: dict[str, list[float]] = {"cadc": [], "cadc_clear": []}
    for name in ("cadc", "cadc_clear"):
        dataset = SnowblindDataset(RECORDS, name, None)
        entries = load_split_entries(name)
        for ds, drive in drives:
            if ds != name:
                continue
            selected = [f for f in select_processed_frames(dataset.frames(drive), name) if f.is_labeled]
            ts = np.array([f.timestamp_ns for f in selected], dtype=np.int64)
            xy = np.array([f.T_enu_lidar[:2, 3] for f in selected], dtype=float).reshape(-1, 2)
            frames[(ds, drive)] = {"ts": ts, "xy": xy, "level": entries[drive]["snowfall_level"] or 0}
            steps[name].append(np.diff(ts) / 1e9)
    median_step = {name: float(np.median(np.concatenate(v))) for name, v in steps.items() if v}
    return frames, median_step


def add_path_metrics(table: pd.DataFrame, frames: dict) -> pd.DataFrame:
    """Closest distance between the agent's and ego's paths over the next 3 s, plus same-time distance."""
    table = table.reset_index(drop=True)
    path_m = np.full(len(table), np.nan)
    same_m = np.full(len(table), np.nan)
    full3 = np.zeros(len(table), dtype=bool)
    offsets = np.arange(round(HORIZON_S / GRID_S) + 1) * GRID_NS
    for (ds, drive), block in table.groupby(["dataset", "drive"]):
        f = frames[(ds, drive)]
        ego_t, ego_xy = f["ts"], f["xy"]
        for track, group in block.groupby("track_id", sort=False):
            if not isinstance(track, str):
                continue
            group = group.sort_values("timestamp_ns")
            trk_t = group.timestamp_ns.to_numpy()
            trk_xy = group[["x", "y"]].to_numpy(dtype=float)
            for row, t0 in zip(group.index, trk_t):
                grid = t0 + offsets
                # Keep only future samples the labels support; the current position always exists.
                te = grid[grid <= ego_t[-1]]
                if not len(te):
                    te = grid[:1]
                ta = grid[grid <= trk_t[-1]]
                if not len(ta):
                    ta = grid[:1]
                ego_path = np.column_stack([np.interp(te, ego_t, ego_xy[:, 0]), np.interp(te, ego_t, ego_xy[:, 1])])
                agt_path = np.column_stack([np.interp(ta, trk_t, trk_xy[:, 0]), np.interp(ta, trk_t, trk_xy[:, 1])])
                path_m[row] = np.linalg.norm(ego_path[:, None, :] - agt_path[None, :, :], axis=2).min()
                n = min(len(ego_path), len(agt_path))
                same_m[row] = np.linalg.norm(ego_path[:n] - agt_path[:n], axis=1).min()
                full3[row] = (ego_t[-1] - t0 >= 3e9) and (trk_t[-1] - t0 >= 3e9)
    table["path_m"] = path_m
    table["same_m"] = same_m
    table["full3"] = full3
    return table


def add_flags(table: pd.DataFrame) -> pd.DataFrame:
    """Basic near and path flags; population variants are derived per population."""
    t = table
    t["detected"] = t["detected"].astype(bool)
    t["moving"] = t["moving"].astype(bool)
    t["moving_travel"] = t["moving_travel"].astype(bool)
    t["near"] = t["range_m"] <= NEAR_M
    t["path"] = t["path_m"] <= PATH_M
    return t


def population_mask(table: pd.DataFrame, pop: str) -> np.ndarray:
    """Moving population of a drive: strict requires both the flag and the travel rule."""
    if pop == "strict":
        return (table.moving & table.moving_travel).to_numpy()
    return table[pop].to_numpy()


def population_variants(table: pd.DataFrame, pop: str) -> dict[str, tuple[np.ndarray, np.ndarray, bool]]:
    """Relative and missed masks for the base population and each sensitivity."""
    in_range = (table.range_m <= RANGE_M).to_numpy()
    popmask = population_mask(table, pop) & in_range
    near = table["near"].to_numpy()
    path = table["path"].to_numpy()
    rel = {
        "base": popmask & (near | path),
        "without zero-point": popmask & (near | path) & (table.points.to_numpy() > 0),
        "same-time distance": popmask & (near | (table.same_m.to_numpy() <= PATH_M)),
        "full 3 s future": popmask & (near | (path & table.full3.to_numpy())),
        "moving": table.moving.to_numpy() & in_range & (near | path),
        "moving_travel": table.moving_travel.to_numpy() & in_range & (near | path),
        "parked included": in_range & (near | path),
    }
    detected = table.detected.to_numpy()
    return {name: (mask, mask & ~detected, name == "full 3 s future") for name, mask in rel.items()}


def cause_codes(missed: pd.DataFrame, order: tuple[str, ...] = FIRST_THREE, sparse_limit: int = 10) -> np.ndarray:
    """One cause per safety miss, first matching rule wins."""
    points = missed["points"].to_numpy()
    low = missed["low_score"].notna().to_numpy()
    near_m = pd.to_numeric(missed["near_m"], errors="coerce").to_numpy(dtype=float)
    found = np.isfinite(near_m)
    near4 = found & (near_m <= 4)
    rules = {
        "no points": points == 0,
        "under score cutoff": low,
        "taken by neighbour": found & (near_m <= 2),
        "off-centre box": missed["box_inside"].fillna(False).to_numpy(dtype=bool),
        "misplaced": found & (near_m > 2) & (near_m <= 4),
        "sparse": (points > 0) & (points <= sparse_limit) & ~near4,
        "enough points": (points > sparse_limit) & ~near4,
    }
    out = np.full(len(missed), "", dtype=object)
    for cause in list(order) + ["off-centre box", "misplaced", "sparse", "enough points"]:
        take = (out == "") & rules[cause]
        out[take] = cause
    if (out == "").any():
        raise SystemExit("unassigned cause on some safety miss")
    return out


def ratio_ci(num: np.ndarray, den: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """95% interval for a ratio, resampling drives with replacement."""
    if len(num) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    pick = rng.integers(len(num), size=(DRAWS, len(num)))
    n = num[pick].sum(axis=1)
    d = den[pick].sum(axis=1)
    val = np.divide(n, d, out=np.full(DRAWS, np.nan), where=d > 0)
    return tuple(np.nanpercentile(val, [2.5, 97.5]))


def frame_counts(ts: np.ndarray, block: pd.DataFrame, mask: np.ndarray) -> int:
    """Number of processed labelled frames touched by the masked rows."""
    if not mask.any():
        return 0
    pos = np.searchsorted(ts, block["timestamp_ns"].to_numpy()[mask])
    return int(np.unique(pos).size)


def drive_stats(arm: str, pop: str, table: pd.DataFrame, frames: dict) -> pd.DataFrame:
    """Per-drive frame and agent counts for every variant of one population."""
    variants = population_variants(table, pop)
    safety_mask, missed_mask = variants["base"][0], variants["base"][1]
    ever = table.loc[safety_mask].groupby(["dataset", "drive", "track_id"], sort=False)["detected"].any().rename("ever")
    miss = table.loc[missed_mask, ["dataset", "drive", "track_id"]].merge(
        ever.reset_index(), on=["dataset", "drive", "track_id"], how="left"
    )
    miss["never"] = ~miss["ever"].fillna(False)
    never_by_drive = miss.groupby(["dataset", "drive"])["never"].sum()
    popmask_full = population_mask(table, pop)
    rows = []
    for (ds, drive), block in table.groupby(["dataset", "drive"]):
        f = frames[(ds, drive)]
        ts = f["ts"]
        n_frames = len(ts)
        n_elig = int((ts <= ts[-1] - 3e9).sum())
        pos = block.index.to_numpy()
        row = {"run": arm, "population": pop, "dataset": ds, "drive": drive, "level": f["level"],
               "n_frames": n_frames, "n_elig": n_elig}
        for variant in VARIANT_NAMES:
            rel_full, miss_full, eligible = variants[variant]
            sub = block[block.timestamp_ns <= ts[-1] - 3e9] if eligible else block
            sub_pos = sub.index.to_numpy()
            row[f"rel_frames_{variant}"] = frame_counts(ts, sub, rel_full[sub_pos])
            row[f"miss_frames_{variant}"] = frame_counts(ts, sub, miss_full[sub_pos])
        safety = safety_mask[pos]
        missed = missed_mask[pos]
        near = block["near"].to_numpy()
        path = block["path"].to_numpy()
        row.update(
            rel_agents=int(safety.sum()),
            miss_agents=int(missed.sum()),
            missed_near_only=int((missed & near & ~path).sum()),
            missed_path_only=int((missed & ~near & path).sum()),
            missed_both=int((missed & near & path).sum()),
            rel_agents_nz=int((safety & (block.points.to_numpy() > 0)).sum()),
            miss_agents_nz=int((missed & (block.points.to_numpy() > 0)).sum()),
            beyond50_path_rows=int((popmask_full[pos] & (block.range_m.to_numpy() > RANGE_M) & path).sum()),
            beyond50_path_tracks=int(
                block.loc[popmask_full[pos] & (block.range_m.to_numpy() > RANGE_M) & path, "track_id"].nunique()
            ),
            miss_frames_never=int(never_by_drive.get((ds, drive), 0)),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def scope_mask(stats: pd.DataFrame, scope: str) -> pd.Series:
    if scope == "snow":
        return stats.level > 0
    if scope == "clear":
        return stats.level == 0
    level = int(scope.split()[-1])
    return stats.level == level


def scopes_for(stats: pd.DataFrame) -> list[str]:
    levels = sorted(stats.level.unique())
    return list(SCOPE_ORDER) + [f"level {lvl}" for lvl in levels]


def item1_with_ci(stats: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm in ARMS:
        for pop in POP_ORDER:
            pop_stats = stats[(stats.run == arm) & (stats.population == pop)]
            if len(pop_stats) == 0:
                continue
            for scope in scopes_for(pop_stats):
                sub = pop_stats[scope_mask(pop_stats, scope)]
                if len(sub) == 0:
                    continue
                row = {
                    "run": arm, "population": pop, "scope": scope, "drives": len(sub),
                    "frames": int(sub.n_frames.sum()), "frames_rel": int(sub["rel_frames_base"].sum()),
                    "miss_frames": int(sub["miss_frames_base"].sum()),
                    "miss_frame_share": sub["miss_frames_base"].sum() / sub.n_frames.sum(),
                    "miss_frame_rel_share": sub["miss_frames_base"].sum() / max(sub["rel_frames_base"].sum(), 1),
                    "rel_agents": int(sub.rel_agents.sum()), "missed_agents": int(sub.miss_agents.sum()),
                    "missed_share": sub.miss_agents.sum() / max(sub.rel_agents.sum(), 1),
                    "missed_near_only": int(sub.missed_near_only.sum()),
                    "missed_path_only": int(sub.missed_path_only.sum()),
                    "missed_both": int(sub.missed_both.sum()),
                    "rel_agents_nz": int(sub.rel_agents_nz.sum()), "missed_agents_nz": int(sub.miss_agents_nz.sum()),
                    "missed_share_nz": sub.miss_agents_nz.sum() / max(sub.rel_agents_nz.sum(), 1),
                    "miss_frames_nz": int(sub["miss_frames_without zero-point"].sum()),
                    "miss_frame_share_nz": sub["miss_frames_without zero-point"].sum() / sub.n_frames.sum(),
                    "miss_frame_rel_share_nz": sub["miss_frames_without zero-point"].sum()
                    / max(sub["rel_frames_without zero-point"].sum(), 1),
                    "beyond50_path_rows": int(sub.beyond50_path_rows.sum()),
                    "beyond50_path_tracks": int(sub.beyond50_path_tracks.sum()),
                }
                for name, num, den in (
                    ("miss_frame_share", "miss_frames_base", "n_frames"),
                    ("miss_frame_rel_share", "miss_frames_base", "rel_frames_base"),
                    ("missed_share", "miss_agents", "rel_agents"),
                    ("missed_share_nz", "miss_agents_nz", "rel_agents_nz"),
                    ("miss_frame_share_nz", "miss_frames_without zero-point", "n_frames"),
                    ("miss_frame_rel_share_nz", "miss_frames_without zero-point", "rel_frames_without zero-point"),
                ):
                    lo, hi = ratio_ci(sub[num].to_numpy(float), sub[den].to_numpy(float))
                    row[f"{name}_lo"], row[f"{name}_hi"] = lo, hi
                rows.append(row)
    return pd.DataFrame(rows)


def item2(stats: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm in ARMS:
        for pop in POP_ORDER:
            pop_stats = stats[(stats.run == arm) & (stats.population == pop)]
            if len(pop_stats) == 0:
                continue
            for variant in VARIANT_NAMES:
                eligible = variant == "full 3 s future"
                for scope in scopes_for(pop_stats):
                    sub = pop_stats[scope_mask(pop_stats, scope)]
                    if len(sub) == 0:
                        continue
                    den_all = sub.n_elig if eligible else sub.n_frames
                    rel_col = f"rel_frames_{variant}"
                    miss_col = f"miss_frames_{variant}"
                    lo, hi = ratio_ci(sub[miss_col].to_numpy(float), den_all.to_numpy(float))
                    lo2, hi2 = ratio_ci(sub[miss_col].to_numpy(float), sub[rel_col].to_numpy(float))
                    rows.append({
                        "run": arm, "population": pop, "variant": variant, "scope": scope, "drives": len(sub),
                        "frames": int(den_all.sum()), "rel_frames": int(sub[rel_col].sum()),
                        "miss_frames": int(sub[miss_col].sum()),
                        "frame_share": sub[miss_col].sum() / max(den_all.sum(), 1),
                        "frame_share_lo": lo, "frame_share_hi": hi,
                        "rel_share": sub[miss_col].sum() / max(sub[rel_col].sum(), 1),
                        "rel_share_lo": lo2, "rel_share_hi": hi2,
                    })
    return pd.DataFrame(rows)


def build_episodes(
    arm: str, pop: str, table: pd.DataFrame, missed: pd.DataFrame, safety_mask: np.ndarray,
    frames: dict, median_step: dict,
) -> pd.DataFrame:
    """Unbroken runs of processed labelled frames in which one track is safety relevant and missed."""
    rows = []
    for (ds, drive), block in missed.groupby(["dataset", "drive"]):
        ts = frames[(ds, drive)]["ts"]
        drive_block = table[(table.dataset == ds) & (table.drive == drive)]
        lookup = drive_block.assign(_safety=safety_mask[drive_block.index.to_numpy()]).set_index(
            ["timestamp_ns", "track_id"]
        )[["_safety", "detected"]]
        step = median_step[ds]
        for track, group in block.groupby("track_id"):
            group = group.sort_values("timestamp_ns")
            stamps = group.timestamp_ns.to_numpy()
            pos = np.searchsorted(ts, stamps)
            breaks = np.flatnonzero(np.diff(pos) != 1) + 1
            for chunk in np.split(np.arange(len(group)), breaks):
                part = group.iloc[chunk]
                start_ns, end_ns = int(part.timestamp_ns.iloc[0]), int(part.timestamp_ns.iloc[-1])
                last_pos = int(pos[chunk[-1]])
                if last_pos == len(ts) - 1:
                    end_reason = "drive ended"
                else:
                    nxt = (int(ts[last_pos + 1]), track)
                    if nxt not in lookup.index:
                        end_reason = "label ended"
                    else:
                        nxt_row = lookup.loc[nxt]
                        safety = bool(nxt_row["_safety"]) if np.ndim(nxt_row["_safety"]) == 0 else bool(nxt_row["_safety"].iloc[0])
                        detected = bool(nxt_row["detected"]) if np.ndim(nxt_row["detected"]) == 0 else bool(nxt_row["detected"].iloc[0])
                        end_reason = "found" if (safety and detected) else "left the safety zone"
                causes = part.cause.to_numpy()
                values, counts = np.unique(causes, return_counts=True)
                order_key = [CAUSES.index(v) for v in values]
                cause = values[np.lexsort((order_key, -counts))[0]]
                first = part.iloc[0]
                rows.append({
                    "run": arm, "population": pop, "dataset": ds, "drive": drive,
                    "level": frames[(ds, drive)]["level"], "track_id": track, "cls": first.cls,
                    "start_ns": start_ns, "end_ns": end_ns, "n_frames": len(part),
                    "start_s": (start_ns - int(ts[0])) / 1e9,
                    "duration_s": (end_ns - start_ns) / 1e9 + step,
                    "start_range_m": first.range_m, "start_points": int(first.points),
                    "cause": cause, "end_reason": end_reason,
                })
    episodes = pd.DataFrame(rows)
    if len(episodes):
        episodes["cut_short"] = episodes.end_reason == "drive ended"
    return episodes


def episode_ci(by_drive: list[np.ndarray], stat) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    pick = rng.integers(len(by_drive), size=(DRAWS, len(by_drive)))
    values = []
    for draw in pick:
        joined = np.concatenate([by_drive[i] for i in draw]) if len(draw) else np.array([])
        values.append(stat(joined) if len(joined) else np.nan)
    return tuple(np.nanpercentile(values, [2.5, 97.5]))


def episode_summary(episodes: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm in ARMS:
        for pop in POP_ORDER:
            arm_ep = episodes[(episodes.run == arm) & (episodes.population == pop)] if len(episodes) else episodes
            arm_stats = stats[(stats.run == arm) & (stats.population == pop)]
            if len(arm_stats) == 0:
                continue
            for scope in scopes_for(arm_stats):
                sub_stats = arm_stats[scope_mask(arm_stats, scope)]
                if len(sub_stats) == 0:
                    continue
                ep = arm_ep[scope_mask(arm_ep, scope)] if len(arm_ep) else arm_ep
                ep = ep.merge(sub_stats[["dataset", "drive"]], on=["dataset", "drive"])
                durations = ep.duration_s.to_numpy(float)
                by_drive = [g.duration_s.to_numpy(float) for _, g in ep.groupby(["dataset", "drive"])]
                med = float(np.median(durations)) if len(durations) else np.nan
                p90 = float(np.percentile(durations, 90)) if len(durations) else np.nan
                longest = float(np.max(durations)) if len(durations) else np.nan
                med_lo, med_hi = episode_ci(by_drive, np.median) if len(by_drive) > 1 else (np.nan, np.nan)
                p90_lo, p90_hi = episode_ci(by_drive, lambda a: np.percentile(a, 90)) if len(by_drive) > 1 else (np.nan, np.nan)
                max_lo, max_hi = episode_ci(by_drive, np.max) if len(by_drive) > 1 else (np.nan, np.nan)
                row = {
                    "run": arm, "population": pop, "scope": scope, "drives": len(sub_stats), "episodes": len(ep),
                    "episode_frames": int(ep.n_frames.sum()) if len(ep) else 0,
                    "single_frame_share": (ep.n_frames == 1).mean() if len(ep) else np.nan,
                    "median_d": med, "median_d_lo": med_lo, "median_d_hi": med_hi,
                    "p90_d": p90, "p90_d_lo": p90_lo, "p90_d_hi": p90_hi,
                    "max_d": longest, "max_d_lo": max_lo, "max_d_hi": max_hi,
                    "over1s_share": (durations > 1.0).mean() if len(durations) else np.nan,
                }
                for reason in ("found", "left the safety zone", "label ended", "drive ended"):
                    row[f"end_{reason.replace(' ', '_')}"] = int((ep.end_reason == reason).sum()) if len(ep) else 0
                row["cut_short_share"] = float(ep.cut_short.mean()) if len(ep) else np.nan
                row["cut_short_frame_share"] = (
                    float(ep.loc[ep.cut_short, "n_frames"].sum() / ep.n_frames.sum()) if len(ep) else np.nan
                )
                never_num = sub_stats.miss_frames_never.sum()
                never_den = sub_stats.miss_agents.sum()
                row["never_detected_frame_share"] = never_num / never_den if never_den else np.nan
                # Per-drive episode groups for the ratio intervals; drives with no episodes contribute zero.
                durs_by_key = {k: g for k, g in ep.groupby(["dataset", "drive"])}
                groups = [durs_by_key.get((ds, dr)) for ds, dr in zip(sub_stats.dataset, sub_stats.drive)]
                single_num = np.array([int((g.n_frames == 1).sum()) if g is not None else 0 for g in groups], float)
                ep_den = np.array([len(g) if g is not None else 0 for g in groups], float)
                over_num = np.array([int((g.duration_s > 1.0).sum()) if g is not None else 0 for g in groups], float)
                cut_num = np.array([int(g.cut_short.sum()) if g is not None else 0 for g in groups], float)
                cut_frames_num = np.array(
                    [int(g.loc[g.cut_short, "n_frames"].sum()) if g is not None else 0 for g in groups], float
                )
                frames_den = np.array([int(g.n_frames.sum()) if g is not None else 0 for g in groups], float)
                row["single_frame_share_lo"], row["single_frame_share_hi"] = ratio_ci(single_num, ep_den)
                row["over1s_share_lo"], row["over1s_share_hi"] = ratio_ci(over_num, ep_den)
                row["cut_short_share_lo"], row["cut_short_share_hi"] = ratio_ci(cut_num, ep_den)
                row["cut_short_frame_share_lo"], row["cut_short_frame_share_hi"] = ratio_ci(cut_frames_num, frames_den)
                row["never_detected_frame_share_lo"], row["never_detected_frame_share_hi"] = ratio_ci(
                    sub_stats.miss_frames_never.to_numpy(float), sub_stats.miss_agents.to_numpy(float)
                )
                rows.append(row)
    return pd.DataFrame(rows)


def icc_from_counts(n: np.ndarray, m: np.ndarray) -> float:
    """One-way random-effects ICC for unequal group sizes, binary frame indicator."""
    k = len(n)
    total = float(n.sum())
    if k < 2 or total <= k:
        return np.nan
    mean = m / n
    grand = m.sum() / total
    ssb = float((n * (mean - grand) ** 2).sum())
    ssw = float((m - n * mean**2).sum())
    msb = ssb / (k - 1)
    msw = ssw / (total - k)
    n0 = (total - float((n**2).sum()) / total) / (k - 1)
    denom = msb + (n0 - 1) * msw
    return float((msb - msw) / denom) if denom > 0 else np.nan


def icc_ci(n: np.ndarray, m: np.ndarray, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    pick = rng.integers(len(n), size=(DRAWS, len(n)))
    nd = n[pick].astype(float)
    md = m[pick].astype(float)
    k = nd.shape[1]
    total = nd.sum(axis=1)
    mean = md / nd
    grand = md.sum(axis=1) / total
    ssb = (nd * (mean - grand[:, None]) ** 2).sum(axis=1)
    ssw = (md - nd * mean**2).sum(axis=1)
    msb = ssb / (k - 1)
    msw = ssw / (total - k)
    n0 = (total - (nd**2).sum(axis=1) / total) / (k - 1)
    denom = msb + (n0 - 1) * msw
    with np.errstate(divide="ignore", invalid="ignore"):
        vals = np.where(denom > 0, (msb - msw) / denom, np.nan)
    return tuple(np.nanpercentile(vals, [2.5, 97.5]))


def item4(stats: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm in ARMS:
        for pop in POP_ORDER:
            pop_stats = stats[(stats.run == arm) & (stats.population == pop)]
            if len(pop_stats) == 0:
                continue
            for scope in scopes_for(pop_stats):
                sub = pop_stats[scope_mask(pop_stats, scope)]
                if len(sub) == 0:
                    continue
                n = sub.n_frames.to_numpy(float)
                m = sub["miss_frames_base"].to_numpy(float)
                icc = icc_from_counts(n, m)
                lo, hi = icc_ci(n, m) if len(sub) > 1 else (np.nan, np.nan)
                misses = sub.miss_agents.to_numpy()
                order = np.argsort(-misses)
                total = int(misses.sum())
                top5 = int(misses[order[:5]].sum()) / total if total else np.nan
                top10 = int(misses[order[:10]].sum()) / total if total else np.nan
                rows.append({
                    "run": arm, "population": pop, "scope": scope, "drives": len(sub),
                    "icc": icc, "icc_lo": lo, "icc_hi": hi,
                    "worst5": min(5, len(sub)), "worst5_share": top5,
                    "worst10": min(10, len(sub)), "worst10_share": top10,
                    "drives_none": int((misses == 0).sum()),
                })
    return pd.DataFrame(rows)


def cause_tables(
    arm: str, pop: str, missed: pd.DataFrame, safety: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scope_tot = {"snow": int((missed.level > 0).sum()), "clear": int((missed.level == 0).sum())}
    scope_rel = {"snow": int((safety.level > 0).sum()), "clear": int((safety.level == 0).sum())}
    class_rel = safety.assign(scope=np.where(safety.level > 0, "snow", "clear")).groupby(["scope", "cls"]).size()
    main_rows, class_rows, dist_rows = [], [], []
    for scope in SCOPE_ORDER:
        sub = missed[missed.level > 0] if scope == "snow" else missed[missed.level == 0]
        total = scope_tot[scope]
        rel_total = scope_rel[scope]
        for cause in CAUSES:
            part = sub[sub.cause == cause]
            near2 = int(part.near_m.le(2).sum())
            main_rows.append({
                "run": arm, "population": pop, "scope": scope, "cause": cause, "count": len(part),
                "share": len(part) / total if total else np.nan,
                "drives": part.groupby(["dataset", "drive"]).ngroups,
                "near2": near2, "near2_share": near2 / len(part) if len(part) else np.nan,
                "rel_agents": rel_total, "per_100_rel": 100 * len(part) / rel_total if rel_total else np.nan,
            })
            for cls, cpart in part.groupby("cls"):
                cnear2 = int(cpart.near_m.le(2).sum())
                rel = int(class_rel.get((scope, cls), 0))
                class_rows.append({
                    "run": arm, "population": pop, "scope": scope, "cls": cls, "cause": cause,
                    "count": len(cpart), "share": len(cpart) / total if total else np.nan,
                    "drives": cpart.groupby(["dataset", "drive"]).ngroups,
                    "near2": cnear2, "near2_share": cnear2 / len(cpart) if len(cpart) else np.nan,
                    "rel_agents": rel, "per_100_rel": 100 * len(cpart) / rel if rel else np.nan,
                })
            for band, bpart in part.groupby("band"):
                bnear2 = int(bpart.near_m.le(2).sum())
                dist_rows.append({
                    "run": arm, "population": pop, "scope": scope, "distance_band": band, "cause": cause,
                    "count": len(bpart), "share": len(bpart) / total if total else np.nan,
                    "drives": bpart.groupby(["dataset", "drive"]).ngroups,
                    "near2": bnear2, "near2_share": bnear2 / len(bpart) if len(bpart) else np.nan,
                    "rel_agents": rel_total, "per_100_rel": 100 * len(bpart) / rel_total if rel_total else np.nan,
                })
    return pd.DataFrame(main_rows), pd.DataFrame(class_rows), pd.DataFrame(dist_rows)


def ranking_rows(arm: str, pop: str, missed: pd.DataFrame) -> pd.DataFrame:
    """Cause ranking under sparse-limit, order and worst-drive variations."""
    rows = []
    perms = list(permutations(FIRST_THREE))
    for scope in SCOPE_ORDER:
        sub = missed[missed.level > 0] if scope == "snow" else missed[missed.level == 0]
        total = len(sub)
        if not total:
            continue
        # The worst drive by safety-miss count; ties go to the first drive id.
        by_drive = sub.groupby(["dataset", "drive"]).size().sort_values(ascending=False)
        worst = by_drive.index[0]
        variants = [("base", sub, {})]
        variants.append(("sparse limit 5", sub, {"sparse_limit": 5}))
        variants.append(("sparse limit 20", sub, {"sparse_limit": 20}))
        for perm in perms:
            variants.append(("order " + " | ".join(perm), sub, {"order": perm}))
        kept = sub[~((sub.dataset == worst[0]) & (sub.drive == worst[1]))]
        variants.append((f"without worst drive {worst[0]}/{worst[1]}", kept, {}))
        for name, part, kwargs in variants:
            codes = cause_codes(part, **kwargs)
            counts = {cause: int((codes == cause).sum()) for cause in CAUSES}
            ordered = sorted(CAUSES, key=lambda c: (-counts[c], CAUSES.index(c)))
            for rank, cause in enumerate(ordered, start=1):
                rows.append({
                    "run": arm, "population": pop, "scope": scope, "variant": name, "rank": rank,
                    "cause": cause, "count": counts[cause], "share": counts[cause] / max(len(part), 1),
                })
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    args = parser.parse_args()

    drives = input_drives()
    print(f"[drives] {len(drives)} passing train/val drives")
    frames, median_step = load_frames(drives)
    print(f"[frame step] {median_step}")

    tables = {}
    for arm in args.arms:
        path = MISSES / f"{arm}.parquet"
        if not path.is_file():
            raise SystemExit(f"missing shared table {path}")
        raw = pd.read_parquet(path)
        raw = raw[raw.track_id.notna()].copy()
        keep = set(drives)
        raw = raw[[(d, r) in keep for d, r in zip(raw.dataset, raw.drive)]]
        tables[arm] = raw
    order = args.arms[0]
    base = add_flags(add_path_metrics(tables[order], frames))
    keys = ["dataset", "drive", "timestamp_ns", "track_id"]
    for arm in args.arms[1:]:
        other = tables[arm]
        merged = base[keys + ["path_m", "same_m", "full3"]].merge(other, on=keys, how="outer", indicator=True)
        if (merged["_merge"] != "both").any():
            raise SystemExit(f"{arm}: rows differ from {order}")
        tables[arm] = add_flags(pd.concat([merged.drop(columns=["path_m", "same_m", "full3", "_merge"]),
                                           merged[["path_m", "same_m", "full3"]]], axis=1))
    tables[order] = base

    results: dict[str, dict[str, list]] = {
        pop: {"stats": [], "episodes": [], "main": [], "class": [], "dist": [], "rank": [], "drive": []}
        for pop in POP_ORDER
    }
    for arm in args.arms:
        table = tables[arm]
        for pop in POP_ORDER:
            variants = population_variants(table, pop)
            safety_mask, missed_mask = variants["base"][0], variants["base"][1]
            missed = table.loc[missed_mask].copy()
            missed["cause"] = cause_codes(missed)
            missed["band"] = np.select(
                [missed.range_m < 10, missed.range_m < 20, missed.range_m < 30],
                ["0-10", "10-20", "20-30"], "30-50",
            )
            stats = drive_stats(arm, pop, table, frames)
            episodes = build_episodes(arm, pop, table, missed, safety_mask, frames, median_step)
            # Sanity sums required for each population.
            if int(missed.cause.notna().sum()) != len(missed) or len(missed) != int(missed_mask.sum()):
                raise SystemExit(f"{arm}/{pop}: causes do not sum to safety misses")
            if int(episodes.n_frames.sum()) != len(missed):
                raise SystemExit(
                    f"{arm}/{pop}: episode frames {int(episodes.n_frames.sum())} != safety misses {len(missed)}"
                )
            print(f"[{arm}/{pop}] safety misses {len(missed)}, causes sum {int(missed.cause.notna().sum())}, "
                  f"episode frames {int(episodes.n_frames.sum())}")
            results[pop]["stats"].append(stats)
            results[pop]["episodes"].append(episodes)
            main_causes, by_class, by_dist = cause_tables(arm, pop, missed, table.loc[safety_mask])
            results[pop]["main"].append(main_causes)
            results[pop]["class"].append(by_class)
            results[pop]["dist"].append(by_dist)
            results[pop]["rank"].append(ranking_rows(arm, pop, missed))
            per_drive = stats[["run", "population", "dataset", "drive", "level", "n_frames", "miss_frames_base",
                               "rel_agents", "miss_agents", "miss_frames_never"]].copy()
            per_drive["stratum"] = np.where(per_drive.level > 0, "snow", "clear")
            per_drive["frame_rate"] = per_drive.miss_frames_base / per_drive.n_frames
            per_drive["agent_rate"] = per_drive.miss_agents / per_drive.rel_agents.replace(0, np.nan)
            per_drive = per_drive.sort_values(
                ["run", "miss_agents", "dataset", "drive"], ascending=[True, False, True, True]
            )
            results[pop]["drive"].append(per_drive)

    for pop in POP_ORDER:
        res = results[pop]
        prefix = "safety_strict_" if pop == "strict" else "safety_"
        stats = pd.concat(res["stats"], ignore_index=True)
        episodes = pd.concat(res["episodes"], ignore_index=True)
        main_causes = pd.concat(res["main"], ignore_index=True)
        by_class = pd.concat(res["class"], ignore_index=True)
        by_dist = pd.concat(res["dist"], ignore_index=True)
        ranking = pd.concat(res["rank"], ignore_index=True)
        per_drive = pd.concat(res["drive"], ignore_index=True)
        t1 = item1_with_ci(stats)
        t2 = item2(stats)
        t3 = episode_summary(episodes, stats)
        t4 = item4(stats)
        top15_rows = []
        for arm in args.arms:
            ep = episodes[episodes.run == arm].sort_values("duration_s", ascending=False).head(15)
            top15_rows.append(ep)
        top15 = pd.concat(top15_rows, ignore_index=True)
        top15 = top15[["run", "population", "dataset", "drive", "level", "track_id", "cls", "start_s",
                       "duration_s", "n_frames", "start_range_m", "start_points", "cause", "end_reason"]]
        saves = {
            f"{prefix}item1.csv": t1,
            f"{prefix}item2.csv": t2,
            f"{prefix}episodes_summary.csv": t3,
            f"{prefix}episodes.csv": episodes,
            f"{prefix}episodes_top15.csv": top15,
            f"{prefix}within_between.csv": t4,
            f"{prefix}per_drive.csv": per_drive,
            f"{prefix}causes.csv": main_causes,
            f"{prefix}causes_by_class.csv": by_class,
            f"{prefix}causes_by_distance.csv": by_dist,
            f"{prefix}cause_ranking.csv": ranking,
        }
        for name, table in saves.items():
            table.to_csv(MISSES / name, index=False)
        print(f"[saved] {len(saves)} CSVs with prefix {prefix}")

        # Under-cutoff causes that also have a detection of another agent within 2 m.
        cutoff = main_causes[main_causes.cause == "under score cutoff"]
        for row in cutoff.itertuples():
            print(f"[{row.run}/{pop}/{row.scope}] under score cutoff with near_m <= 2: "
                  f"{row.near2} of {row.count}")

        for arm in args.arms:
            print(f"\n===== {pop} | {arm} =====")
            print("\n[1 safety-relevant agents and frames]")
            a = t1[t1.run == arm]
            print(a[["scope", "drives", "frames", "frames_rel", "miss_frames", "miss_frame_share", "miss_frame_share_lo",
                     "miss_frame_share_hi", "miss_frame_rel_share", "miss_frame_rel_share_lo", "miss_frame_rel_share_hi",
                     "rel_agents", "missed_agents", "missed_share", "missed_share_lo", "missed_share_hi",
                     "missed_near_only", "missed_path_only", "missed_both", "rel_agents_nz", "missed_agents_nz",
                     "missed_share_nz", "miss_frame_share_nz", "miss_frame_rel_share_nz"]].round(3).to_string(index=False))
            print(a[["scope", "beyond50_path_rows", "beyond50_path_tracks"]].to_string(index=False))
            print("\n[2 frame-share sensitivities]")
            b = t2[t2.run == arm]
            print(b[["variant", "scope", "drives", "frames", "rel_frames", "miss_frames", "frame_share", "frame_share_lo",
                     "frame_share_hi", "rel_share", "rel_share_lo", "rel_share_hi"]].round(3).to_string(index=False))
            print("\n[3 episodes]")
            c = t3[t3.run == arm]
            print(c.round(3).to_string(index=False))
            print("\n[4 within-between drives]")
            d = t4[t4.run == arm]
            print(d.round(3).to_string(index=False))
            print("\n[5 causes, snow and clear]")
            e = main_causes[main_causes.run == arm]
            print(e.pivot(index="cause", columns="scope", values=["count", "share", "drives", "near2"]).round(3).to_string())
            print(e.round(3).to_string(index=False))
            print(f"[5 causes by class, {pop} | {arm}]")
            print(by_class[by_class.run == arm].round(3).to_string(index=False))
            print(f"[5 misses per 100 safety-relevant agents by class and cause, snow next to clear, {pop} | {arm}]")
            pc = by_class[by_class.run == arm].pivot_table(
                index=["cls", "cause"], columns="scope", values="per_100_rel", aggfunc="sum"
            )
            print(pc.round(2).to_string())
            print(f"[5 causes by distance, {pop} | {arm}]")
            print(by_dist[by_dist.run == arm].round(3).to_string(index=False))
            print(f"[5 cause ranking changes, {pop} | {arm}]")
            r = ranking[ranking.run == arm]
            for (scope, variant), group in r.groupby(["scope", "variant"], sort=False):
                order_txt = ", ".join(f"{row.cause} ({row['count']})" for _, row in group.sort_values("rank").iterrows())
                print(f"  {scope} | {variant}: {order_txt}")
            print(f"\n[6 15 longest episodes, {pop} | {arm}]")
            print(top15[top15.run == arm].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
