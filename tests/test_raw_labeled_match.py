"""Gate 3: every labeled fixture frame maps to one raw frame within 50 ms."""

from pathlib import Path

import numpy as np

from snowblind.data.cadc import MAX_MATCH_OFFSET_NS, load_drive

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _check_mapping(dataset: str, drive_id: str) -> tuple[list, list]:
    _, labeled = load_drive(FIXTURES, dataset, drive_id, part="labeled")
    _, raw = load_drive(FIXTURES, dataset, drive_id, part="raw")
    raw_ns = np.asarray([frame.timestamp_ns for frame in raw], dtype=np.int64)
    raw_indices = []
    for frame in labeled:
        within = np.where(np.abs(raw_ns - frame.timestamp_ns) <= MAX_MATCH_OFFSET_NS)[0]
        assert len(within) == 1, (dataset, frame.frame_idx, within)
        raw_indices.append(int(within[0]))
    assert (np.diff(raw_indices) > 0).all() if len(raw_indices) > 1 else True
    return labeled, raw_indices


def test_cadc_fixture_labeled_frames_match_raw():
    labeled, raw_indices = _check_mapping("cadc", "2019_02_27/0027")
    assert len(labeled) == 3
    assert raw_indices == [1, 4, 7]


def test_cadc_clear_fixture_labeled_frames_match_raw():
    _, raw = load_drive(FIXTURES, "cadc_clear", "2018_04_02/0070", part="raw")
    labeled, raw_indices = _check_mapping("cadc_clear", "2018_04_02/0070")
    assert len(labeled) == 11
    assert raw_indices == list(range(2, 13))
    # Only 3d_ann.json entries with cuboids are labeled for scoring.
    annotated = [frame.frame_idx for frame in labeled if frame.is_labeled]
    assert annotated == [0, 10]
    assert all(frame.boxes for frame in labeled if frame.is_labeled)
    assert all(not frame.boxes for frame in labeled if not frame.is_labeled)
    assert len(raw[2].boxes) == len(labeled[0].boxes)
    assert raw[2].labeled_idx == 0 and raw[12].labeled_idx == 10
    assert raw[3].is_labeled is False and raw[3].labeled_idx is None
