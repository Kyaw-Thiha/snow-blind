"""Loader and label mapper for configs/data/classes.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

IGNORE = "ignore"
DEFAULT_CLASSES_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "data" / "classes.yaml"
)


def load_classes(path: str | Path | None = None) -> dict[str, Any]:
    """Load the class mapping YAML; defaults to configs/data/classes.yaml."""
    with open(path or DEFAULT_CLASSES_PATH) as handle:
        config = yaml.safe_load(handle)
    # Every mapped target must be an internal class or the ignore sentinel.
    valid = set(config["internal"]) | {IGNORE}
    unknown = sorted(set(config["label_map"].values()) - valid)
    if unknown:
        raise ValueError(f"label_map targets not in internal/ignore: {unknown}")
    return config


def internal_class(raw_label: str, config: dict[str, Any]) -> str:
    """Map a raw CADC label string to an internal class or 'ignore'."""
    return config["label_map"][raw_label]
