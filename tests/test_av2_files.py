"""Gate 10: fixture AV2 scenario and map files load through av2."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from snowblind.data.cadc import load_drive
from snowblind.data.classes import load_classes
from snowblind.predict.av2.scenario import scenario_id_for, write_scenarios

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CADC_DRIVE = "2019_02_27/0027"


def _lane(lane_id, points, predecessors, successors):
    points = np.asarray(points, dtype=np.float64)
    return {
        "id": lane_id,
        "center": points,
        "left": points + np.array([0.0, 1.75]),
        "right": points + np.array([0.0, -1.75]),
        "predecessors": predecessors,
        "successors": successors,
        "is_intersection": False,
    }


def test_av2_scenario_and_map_load(tmp_path):
    pytest.importorskip("av2")
    from av2.datasets.motion_forecasting.data_schema import TrackCategory
    from av2.datasets.motion_forecasting.scenario_serialization import (
        load_argoverse_scenario_parquet,
    )
    from av2.map.lane_segment import LaneMarkType, LaneType
    from av2.map.map_api import ArgoverseStaticMap

    drive, labeled = load_drive(FIXTURES, "cadc", CADC_DRIVE, part="labeled")
    anchor = labeled[1]
    scenario_id = scenario_id_for(drive.drive_id, anchor)
    ego = anchor.T_enu_lidar[:2, 3]
    lanes = [
        _lane(
            "1",
            ego + np.array([[-20.0, 0.0], [-10.0, 0.0], [0.0, 0.0]]),
            [],
            ["2"],
        ),
        _lane(
            "2",
            ego + np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]]),
            ["1"],
            [],
        ),
    ]
    paths = write_scenarios(
        tmp_path,
        drive,
        labeled,
        [anchor],
        load_classes(),
        map_lanes=lanes,
        map_radius_m=80.0,
    )
    assert paths == [
        tmp_path / scenario_id / f"scenario_{scenario_id}.parquet"
    ]
    scenario_dir = paths[0].parent

    scenario = load_argoverse_scenario_parquet(paths[0])
    assert scenario.scenario_id == scenario_id
    assert len(scenario.timestamps_ns) == 110
    assert abs(int(scenario.timestamps_ns[49]) - anchor.timestamp_ns) < 1000

    tracks = {track.track_id: track for track in scenario.tracks}
    assert "AV" in tracks
    av_state = {state.timestep: state for state in tracks["AV"].object_states}[49]
    assert np.allclose(av_state.position, ego, atol=1e-6)
    assert av_state.observed is True
    assert any(not state.observed for state in tracks["AV"].object_states)

    focal = tracks[scenario.focal_track_id]
    assert focal.category == TrackCategory.FOCAL_TRACK
    focal_state = {state.timestep: state for state in focal.object_states}[49]
    assert focal_state.observed is True
    assert any(
        track.category == TrackCategory.SCORED_TRACK for track in scenario.tracks
    )
    assert any(
        track.category == TrackCategory.UNSCORED_TRACK
        for track in scenario.tracks
        if track.track_id != "AV"
    )

    static_map = ArgoverseStaticMap.from_json(
        scenario_dir / f"log_map_archive_{scenario_id}.json"
    )
    assert len(static_map.vector_lane_segments) == 2
    assert len(static_map.vector_drivable_areas) == 1
    assert static_map.vector_pedestrian_crossings == {}
    segment_ids = sorted(static_map.vector_lane_segments)
    first = static_map.vector_lane_segments[segment_ids[0]]
    second = static_map.vector_lane_segments[segment_ids[1]]
    assert first.lane_type == LaneType.VEHICLE
    assert first.is_intersection is False
    assert first.left_mark_type == LaneMarkType.UNKNOWN
    assert first.right_mark_type == LaneMarkType.UNKNOWN
    assert len(first.left_lane_boundary.xyz) == 3
    assert len(first.right_lane_boundary.xyz) == 3
    assert first.successors == [second.id]
    assert second.predecessors == [first.id]

    free_paths = write_scenarios(
        tmp_path / "map_free",
        drive,
        labeled,
        [anchor],
        load_classes(),
        map_free=True,
        map_radius_m=80.0,
    )
    free_map = ArgoverseStaticMap.from_json(
        free_paths[0].parent / f"log_map_archive_{scenario_id}.json"
    )
    assert len(free_map.vector_lane_segments) == 2
    assert len(free_map.vector_drivable_areas) == 1
    assert free_map.vector_pedestrian_crossings == {}
