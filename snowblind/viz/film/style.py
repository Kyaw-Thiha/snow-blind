"""Film style: YAML parameters, colours, fonts and easing shared by the cards and overlays."""

from __future__ import annotations

from pathlib import Path

import yaml
from PIL import ImageFont


class Style:
    """Typed access to film_style.yaml, with the fonts loaded once."""

    def __init__(self, path: Path | str):
        path = Path(path)
        self.data = yaml.safe_load(path.read_text(encoding="utf-8"))
        self._fonts: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}

    def __getitem__(self, key: str):
        return self.data[key]

    def colour(self, name: str, alpha: int | None = None) -> tuple[int, ...]:
        rgb = tuple(int(v) for v in self.data["colours"][name][:3])
        return rgb if alpha is None else (*rgb, int(alpha))

    def font(self, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
        key = (int(size), bool(bold))
        if key not in self._fonts:
            name = "bold" if bold else "regular"
            self._fonts[key] = ImageFont.truetype(self.data["fonts"][name], int(size))
        return self._fonts[key]


def ease_out(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 1.0 - (1.0 - t) ** 3


def window_alpha(t: float, start: float, hold: float, fade_in: float, fade_out: float) -> float:
    """1 during the hold, ramping in and out (used by the chapter card and the strip)."""
    if t < start or t > start + fade_in + hold + fade_out:
        return 0.0
    if t < start + fade_in:
        return ease_out((t - start) / max(fade_in, 1e-6))
    if t <= start + fade_in + hold:
        return 1.0
    return 1.0 - ease_out((t - start - fade_in - hold) / max(fade_out, 1e-6))
