import math

import numpy as np

from snowblind.data.kradar_beams import (
    COL_CENTRES_DEG,
    LOW_ROWS,
    N_COLS,
    N_ROWS,
    beam_grid,
    cell_index,
    empty_share,
)
from snowblind.detect.bevfusion.view import OS2_ROW_CENTRES_DEG


def _row_point(row: int, bearing_deg: float, elevation_deg: float = 0.0) -> np.ndarray:
    az = math.radians(bearing_deg)
    el = math.radians(elevation_deg)
    radius = 20.0
    return np.array([
        radius * math.cos(el) * math.cos(az),
        radius * math.cos(el) * math.sin(az),
        radius * math.sin(el),
        10.0,
    ])


def test_beam_grid_marks_one_return_per_cell():
    # Pick columns whose centres are near the requested bearing.
    bearing = 25.0
    col = int(np.argmin(np.abs(COL_CENTRES_DEG - bearing)))
    points = np.array([
        _row_point(row, float(COL_CENTRES_DEG[col]), float(OS2_ROW_CENTRES_DEG[row]))
        for row in (0, 17, 63)
    ])
    rows, cols = cell_index(points)
    assert rows.tolist() == [0, 17, 63]
    assert cols.tolist() == [col, col, col]

    grid = beam_grid(points)
    assert grid.shape == (N_ROWS, N_COLS)
    assert grid[rows, cols].all()
    assert grid.sum() == 3


def test_empty_share_uses_bearing_sector_and_wraps():
    empty = np.zeros((N_ROWS, N_COLS), dtype=bool)
    assert empty_share(empty, 0.0) == 1.0
    assert empty_share(np.ones((N_ROWS, N_COLS), dtype=bool), 0.0) == 0.0

    # A return on the rear direction does not cover the front sector.
    rear_col = int(np.argmin(np.abs(
        (COL_CENTRES_DEG - 180.0 + 180.0) % 360.0 - 180.0
    )))
    featured = np.zeros((N_ROWS, N_COLS), dtype=bool)
    featured[:, rear_col] = True
    assert empty_share(featured, 0.0) == 1.0
    assert empty_share(featured, 180.0) < 1.0

    # Near +-180 the sector wraps around to the other side of the array.
    boundary_col = int(np.argmin(np.abs(COL_CENTRES_DEG - 179.0)))
    featured = np.zeros((N_ROWS, N_COLS), dtype=bool)
    featured[:, boundary_col] = True
    assert empty_share(featured, 179.0) < 1.0
    assert empty_share(featured, -179.0) < 1.0


def test_empty_share_defaults_to_low_rows():
    column = int(np.argmin(np.abs(COL_CENTRES_DEG)))
    grid = np.zeros((N_ROWS, N_COLS), dtype=bool)
    grid[N_ROWS - 1, column] = True
    assert empty_share(grid, 0.0) == 1.0
    assert empty_share(grid, 0.0, rows=N_ROWS) < 1.0

    grid = np.zeros((N_ROWS, N_COLS), dtype=bool)
    grid[LOW_ROWS - 1, column] = True
    assert empty_share(grid, 0.0) < 1.0
    assert empty_share(grid, 0.0, rows=LOW_ROWS - 1) == 1.0
