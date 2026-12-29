"""Read the CADC / CADC-clear pair split and the K-Radar drive list."""

from __future__ import annotations

from pathlib import Path

import yaml

SPLITS_DIR = Path(__file__).resolve().parents[2] / "configs" / "data" / "splits"
PAIRS_FILE = SPLITS_DIR / "pairs_v1.yaml"
KRADAR_FILE = SPLITS_DIR / "kradar.yaml"


def load_split_entries(dataset: str) -> dict[str, dict]:
    """Split entries keyed by drive id for "cadc", "cadc_clear" or "kradar"."""
    if dataset == "kradar":
        drives = (yaml.safe_load(KRADAR_FILE.read_text()) or {}).get("drives") or {}
        return {
            str(drive_id): {
                "split": entry["split"],
                "snowfall_level": None,
                "road_snow_cover": None,
                "paired_drive_ids": [],
                "weather": entry["weather"],
                "start": entry["start"],
            }
            for drive_id, entry in drives.items()
        }
    if dataset not in ("cadc", "cadc_clear"):
        raise ValueError(f"unknown dataset {dataset!r}")
    pairs = (yaml.safe_load(PAIRS_FILE.read_text()) or {}).get("pairs") or []
    entries: dict[str, dict] = {}
    for pair in pairs:
        cadc_id = pair["cadc_drive"]
        if dataset == "cadc":
            entries[cadc_id] = {
                "split": pair["split"],
                "snowfall_level": pair["snowfall_level"],
                "road_snow_cover": pair["road_snow_cover"],
                "paired_drive_ids": list(pair["clear_sequences"]),
                "block": pair["block"],
            }
            continue
        for clear_id in pair["clear_sequences"]:
            if clear_id in entries:
                raise ValueError(f"{clear_id}: clear sequence appears in more than one pair")
            entries[clear_id] = {
                "split": pair["split"],
                "snowfall_level": None,
                "road_snow_cover": None,
                "paired_drive_ids": [cadc_id],
                "paired_snowfall_level": pair["snowfall_level"],
                "paired_road_snow_cover": pair["road_snow_cover"],
                "block": pair["block"],
            }
    return entries
