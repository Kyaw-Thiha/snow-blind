"""Detect-track-predict entrypoint: combination planning, upstream wiring and early config checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from snowblind import run_detect_track_predict as entry

COMPARE = entry.REPO_ROOT / "configs" / "pipeline" / "compare.yaml"


def _commands(capsys, *argv: str) -> list[list[str]]:
    assert entry.main([str(COMPARE), "--dry-run", *argv]) == 0
    return [line.split() for line in capsys.readouterr().out.splitlines() if line.startswith("pixi ")]


def _value(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def test_shared_steps_run_once_and_read_their_own_upstream(capsys, tmp_path: Path) -> None:
    cmds = _commands(capsys, "--runs-dir", str(tmp_path))
    names = [_value(cmd, "--run-name") for cmd in cmds]
    assert names == [
        "lidar",
        "lidar+mctrack",
        "lidar+mctrack+donut",
        "lidar+mctrack+simpl",
        "fusion",
        "fusion+mctrack",
        "fusion+mctrack+donut",
        "fusion+mctrack+simpl",
    ]
    assert "--upstream" not in cmds[0]
    assert _value(cmds[5], "--upstream") == str(tmp_path / "detect" / "fusion")
    assert _value(cmds[3], "--upstream") == str(tmp_path / "track" / "lidar+mctrack")


def test_selection_and_passthrough_flags(capsys) -> None:
    cmds = _commands(capsys, "--detect", "fusion", "--predict", "simpl", "--drives", "a/1", "b/2", "--force")
    assert [_value(cmd, "--run-name") for cmd in cmds] == ["fusion", "fusion+mctrack", "fusion+mctrack+simpl"]
    for cmd in cmds:
        assert cmd[cmd.index("--drives") + 1 :][:2] == ["a/1", "b/2"]
        assert "--force" in cmd


@pytest.mark.parametrize(
    ("predict", "message"),
    [
        ({"x": "configs/forecaster/nope.yaml"}, "config not found"),
        ({"x": "configs/tracker/mctrack.yaml"}, "no predict adapter"),
        ({"a+b": "configs/forecaster/donut.yaml"}, "must not contain"),
        ({}, "lists no predict options"),
    ],
)
def test_bad_later_stage_is_rejected_before_anything_runs(predict: dict, message: str) -> None:
    pipeline = {
        "detect": {"lidar": "configs/detector/bevfusion_l.yaml"},
        "track": {"mctrack": "configs/tracker/mctrack.yaml"},
        "predict": predict,
    }
    with pytest.raises(ValueError, match=message):
        entry.load_chosen_options(pipeline, {})


def test_unknown_selected_name_is_rejected(capsys) -> None:
    with pytest.raises(SystemExit):
        entry.main([str(COMPARE), "--dry-run", "--track", "sort"])
    assert "no track option 'sort'" in capsys.readouterr().err
