"""Colours, text and legend helpers shared by every debug video."""

from __future__ import annotations

import zlib

import cv2
import numpy as np

# BGR. Match-status colours are fixed everywhere; trails use separate per-id hues.
TRUE = (165, 165, 165)
IGNORED = (75, 75, 75)
MATCHED = (255, 130, 0)
FALSE = (255, 0, 255)
MISSED = (0, 165, 255)
FUTURE = (255, 255, 255)
FORECAST = (0, 210, 40)
EGO = (255, 255, 0)
LIDAR_ICON = (150, 150, 150)
BACKGROUND = (16, 16, 16)
PANEL = (26, 26, 26)
TEXT = (230, 230, 230)


def new_canvas(width: int, height: int) -> np.ndarray:
    """Empty BGR canvas in the video background colour."""
    return np.full((height, width, 3), BACKGROUND, dtype=np.uint8)


def blend(colour: tuple[int, int, int], alpha: float) -> tuple[int, int, int]:
    """Mix colour with the dark background by alpha for forecast probabilities."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return tuple(int(round(alpha * c + (1.0 - alpha) * b)) for c, b in zip(colour, BACKGROUND))


def track_colour(track_id) -> tuple[int, int, int]:
    """Deterministic per-id trail hue, independent of match status."""
    hue = zlib.crc32(str(track_id).encode()) % 180
    hsv = np.uint8([[[hue, 170, 220]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(bgr.tolist())


def put_text(
    image: np.ndarray,
    text: str,
    org: tuple[int, int],
    colour: tuple[int, int, int] = TEXT,
    scale: float = 0.55,
    thickness: int = 1,
) -> None:
    """Readable label: dark backing box under coloured text."""
    x, y = int(org[0]), int(org[1])
    (text_w, text_h), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
    )
    x0, y0 = max(0, x - 3), max(0, y - text_h - 3)
    x1 = min(image.shape[1], x + text_w + 3)
    y1 = min(image.shape[0], y + baseline + 3)
    if x1 > x0 and y1 > y0:
        roi = image[y0:y1, x0:x1]
        dark = np.zeros_like(roi)
        cv2.addWeighted(dark, 0.6, roi, 0.4, 0, dst=roi)
    cv2.putText(
        image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour,
        thickness, cv2.LINE_AA,
    )


def _wrap(text: str, max_width: int, scale: float, thickness: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        width = cv2.getTextSize(candidate, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0]
        if current and width > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def draw_legend(
    image: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    entries: list[tuple[str, tuple[int, int, int], str]],
    title: str | None = None,
    scale: float = 0.5,
) -> None:
    """Boxed legend; entries are (kind, colour, label) with kind in box/thin/line/dot."""
    cv2.rectangle(image, (x, y), (x + w, y + h), PANEL, -1)
    cv2.rectangle(image, (x, y), (x + w, y + h), (70, 70, 70), 1)
    cursor = y + 10
    if title:
        put_text(image, title, (x + 10, cursor + 12), TEXT, scale + 0.08, 1)
        cursor += 30
    row = int(scale * 42)
    for kind, colour, label in entries:
        lines = _wrap(label, w - 66, scale, 1)
        text_y = cursor + int(scale * 28)
        text_x = x + 48
        if kind == "box":
            cv2.rectangle(
                image, (x + 12, cursor + 6), (x + 34, cursor + 6 + int(row * 0.55)), colour, 2
            )
        elif kind == "thin":
            cv2.rectangle(
                image, (x + 12, cursor + 6), (x + 34, cursor + 6 + int(row * 0.55)), colour, 1
            )
        elif kind == "line":
            cv2.line(image, (x + 10, text_y - 5), (x + 38, text_y - 5), colour, 3, cv2.LINE_AA)
        elif kind == "dot":
            cv2.circle(image, (x + 24, text_y - 5), 6, colour, -1)
        else:
            text_x = x + 12
        for line in lines:
            if cursor + row > y + h - 4:
                return
            put_text(image, line, (text_x, cursor + int(scale * 28)), TEXT, scale, 1)
            cursor += row
        cursor += 2


def draw_strip(
    image: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    entries: list[tuple[str, tuple[int, int, int], str]],
    scale: float = 0.48,
) -> None:
    """Compact flowing legend strip: entries left to right, wrapping within the box."""
    cv2.rectangle(image, (x, y), (x + w, y + h), PANEL, -1)
    cv2.rectangle(image, (x, y), (x + w, y + h), (70, 70, 70), 1)
    row_h = int(scale * 42)
    cursor_x, cursor_y = x + 10, y + 7
    for kind, colour, label in entries:
        (text_w, text_h), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1
        )
        swatch_w = 0 if kind == "text" else 32
        entry_w = swatch_w + text_w + 18
        if cursor_x + entry_w > x + w - 8:
            cursor_x = x + 10
            cursor_y += row_h
        if cursor_y + row_h > y + h:
            return
        baseline = cursor_y + int(scale * 28)
        if kind == "box":
            cv2.rectangle(
                image, (cursor_x, baseline - 12), (cursor_x + 20, baseline - 2), colour, 2
            )
        elif kind == "thin":
            cv2.rectangle(
                image, (cursor_x, baseline - 12), (cursor_x + 20, baseline - 2), colour, 1
            )
        elif kind == "line":
            cv2.line(
                image, (cursor_x, baseline - 6), (cursor_x + 22, baseline - 6), colour, 3,
                cv2.LINE_AA,
            )
        elif kind == "dot":
            cv2.circle(image, (cursor_x + 10, baseline - 6), 5, colour, -1)
        put_text(image, label, (cursor_x + swatch_w, baseline), TEXT, scale, 1)
        cursor_x += entry_w


def draw_header(image: np.ndarray, left: str, right: str = "") -> None:
    """Top bar with clip name, frame number and clip time always visible."""
    cv2.rectangle(image, (0, 0), (image.shape[1], 46), (30, 30, 30), -1)
    put_text(image, left, (14, 31), TEXT, 0.72, 1)
    if right:
        scale = 0.72
        width = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
        while width > image.shape[1] * 0.55 and scale > 0.45:
            scale -= 0.04
            width = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
        put_text(image, right, (image.shape[1] - width - 14, 31), TEXT, scale, 1)
