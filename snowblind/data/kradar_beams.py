"""Per-direction OS2-64 lidar beam grid used by K-Radar visibility tests."""

from __future__ import annotations

import numpy as np

from snowblind.detect.bevfusion.view import OS2_ROWS, os2_row_from_elevation

N_ROWS = 64
N_COLS = 2048
# The lowest rows see the road; higher ones are often empty just because they see sky.
LOW_ROWS = 24
assert N_ROWS == OS2_ROWS

# Measured OS2-64 scan grid: even and odd rows use different azimuth offsets.
_EVEN_AZ_OFFSET_DEG = 0.130
_ODD_AZ_OFFSET_DEG = 0.019
_COL_STEP_DEG = 360.0 / N_COLS
# Column centres are shared across rows, so use the mean row offset.
COL_CENTRES_DEG = (
    -180.0
    + 0.5 * (_EVEN_AZ_OFFSET_DEG + _ODD_AZ_OFFSET_DEG)
    + np.arange(N_COLS) * _COL_STEP_DEG
)


def cell_index(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map (N, 4) lidar points to OS2-64 beam row and azimuth column indices."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 4)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    elevation = np.degrees(np.arctan2(z, np.hypot(x, y)))
    rows = os2_row_from_elevation(elevation)
    azimuth = np.degrees(np.arctan2(y, x))
    offsets = np.where(
        rows % 2 == 0, _EVEN_AZ_OFFSET_DEG, _ODD_AZ_OFFSET_DEG
    ).astype(np.float32)
    # Centre each row's azimuth cells on its measured column grid.
    cols = np.floor(
        (azimuth + 180.0 - offsets + 0.5 * _COL_STEP_DEG) / _COL_STEP_DEG
    ).astype(np.int64) % N_COLS
    return rows, cols


def beam_grid(points: np.ndarray) -> np.ndarray:
    """Boolean (N_ROWS, N_COLS) grid, True where a beam returned a point."""
    rows, cols = cell_index(points)
    grid = np.zeros((N_ROWS, N_COLS), dtype=bool)
    grid[rows, cols] = True
    return grid


def empty_share(
    grid: np.ndarray,
    bearing_deg: float,
    half_width_deg: float = 10.0,
    rows: int = LOW_ROWS,
) -> float:
    """Share of beams with no return within bearing +- half_width_deg in the first rows."""
    grid = np.asarray(grid, dtype=bool)
    if grid.shape != (N_ROWS, N_COLS):
        raise ValueError(f"expected grid shape {(N_ROWS, N_COLS)}, got {grid.shape}")
    if not 1 <= rows <= N_ROWS:
        raise ValueError(f"rows must be in 1..{N_ROWS}, got {rows}")
    delta = (COL_CENTRES_DEG - float(bearing_deg) + 180.0) % 360.0 - 180.0
    columns = np.abs(delta) <= half_width_deg
    if not columns.any():
        return float("nan")
    return float(np.mean(~grid[:rows, columns]))
