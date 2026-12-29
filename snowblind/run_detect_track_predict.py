"""Run every detect -> track -> predict chain listed in a pipeline config.

    pixi run pipeline configs/pipeline/compare.yaml

REGISTRY below lists every model. Each option in a pipeline config is a strategy: the name of
its config file picks the model from REGISTRY. Each stage runs through run_one_stage.py in its
own pixi environment, and run folders are named after the chain that made them, e.g.
runs/predict/lidar+mctrack+donut.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from typing import NamedTuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

# Every model, per stage, as "module:function". Modules are imported only when used, because
# the three stages need different pixi environments.
REGISTRY: dict[str, dict[str, str]] = {
    "detect": {
        "bevfusion_l": "snowblind.detect.bevfusion.adapter:run",
        "bevfusion_lc": "snowblind.detect.bevfusion.adapter:run",
    },
    "track": {
        "mctrack": "snowblind.track.mctrack.adapter:run",
    },
    "predict": {
        "donut": "snowblind.predict.donut.adapter:run",
        "simpl": "snowblind.predict.simpl.adapter:run",
    },
}


def load_adapter(stage: str, name: str):
    """Import and return the run function of one model."""
    module_name, _, attribute = REGISTRY[stage][name].partition(":")
    return getattr(import_module(module_name), attribute)


class StageRun(NamedTuple):
    stage: str
    run_name: str
    config: str
    upstream: tuple[str, str] | None  # (stage, run_name) whose output this run reads


def load_chosen_options(pipeline: dict, chosen: dict[str, list[str] | None]) -> dict[str, dict[str, str]]:
    """Each stage's {name: config}, narrowed to the chosen names and checked before anything runs."""
    options = {}
    for stage, models in REGISTRY.items():
        listed = pipeline.get(stage) or {}
        if not listed:
            raise ValueError(f"pipeline config lists no {stage} options")
        names = chosen.get(stage) or list(listed)
        for name in names:
            if name not in listed:
                raise ValueError(f"no {stage} option {name!r} (listed: {', '.join(listed)})")
            if "+" in name or "/" in name:
                raise ValueError(f"{stage} option {name!r} must not contain '+' or '/'")
            config = REPO_ROOT / listed[name]
            if not config.is_file():
                raise ValueError(f"{stage} config not found: {listed[name]}")
            if config.stem not in models:
                raise ValueError(
                    f"no {stage} adapter named {config.stem!r} (known: {', '.join(sorted(models))})"
                )
        options[stage] = {name: listed[name] for name in names}
    return options


def list_stage_runs(
    detectors: dict[str, str], trackers: dict[str, str], forecasters: dict[str, str]
) -> list[StageRun]:
    """Every stage run needed for all chains, upstream first, shared runs listed once."""
    runs = []
    for detector, detector_config in detectors.items():
        runs.append(StageRun("detect", detector, detector_config, upstream=None))
        for tracker, tracker_config in trackers.items():
            tracked = f"{detector}+{tracker}"
            runs.append(StageRun("track", tracked, tracker_config, upstream=("detect", detector)))
            for forecaster, forecaster_config in forecasters.items():
                forecast = f"{tracked}+{forecaster}"
                runs.append(StageRun("predict", forecast, forecaster_config, upstream=("track", tracked)))
    return runs


def build_stage_command(stage_run: StageRun, args: argparse.Namespace, pipeline: dict) -> list[str]:
    """The pixi command that performs one stage run."""
    command = [
        "pixi", "run", "-e", stage_run.stage, "python", "-m", "snowblind.run_one_stage",
        "--stage", stage_run.stage, "--config", stage_run.config, "--run-name", stage_run.run_name,
        "--dataset", pipeline["dataset"], "--split", pipeline["split"],
        "--runs-dir", str(args.runs_dir),
    ]
    if stage_run.upstream:
        command += ["--upstream", str(args.runs_dir.joinpath(*stage_run.upstream))]
    drives = args.drives or pipeline.get("drives")
    if drives:
        command += ["--drives", *drives]
    if args.root:
        command += ["--root", str(args.root.resolve())]
    if args.force:
        command.append("--force")
    return command


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pipeline", type=Path, help="e.g. configs/pipeline/compare.yaml")
    for stage in REGISTRY:
        parser.add_argument(f"--{stage}", nargs="+", metavar="NAME", help=f"only these {stage} options")
    parser.add_argument("--drives", nargs="+")
    parser.add_argument("--root", type=Path, help="data root (default: run_one_stage.py's)")
    parser.add_argument("--runs-dir", type=Path, default=os.environ.get("SNOWBLIND_RUNS_DIR", REPO_ROOT / "runs"))
    parser.add_argument("--force", action="store_true", help="redo finished drives")
    parser.add_argument("--dry-run", action="store_true", help="print the commands only")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    args.runs_dir = args.runs_dir.resolve()

    try:
        pipeline = yaml.safe_load(args.pipeline.read_text())
        missing = [key for key in ("dataset", "split") if key not in pipeline]
        if missing:
            raise ValueError(f"pipeline config is missing: {', '.join(missing)}")
        options = load_chosen_options(pipeline, {stage: getattr(args, stage) for stage in REGISTRY})
    except (OSError, ValueError) as error:
        parser.error(str(error))

    stage_runs = list_stage_runs(options["detect"], options["track"], options["predict"])
    for number, stage_run in enumerate(stage_runs, 1):
        command = build_stage_command(stage_run, args, pipeline)
        label = f"{stage_run.stage} {stage_run.run_name}"
        print(f"[pipeline] {number}/{len(stage_runs)} {label}", flush=True)
        if args.dry_run:
            print(shlex.join(command))
            continue
        code = subprocess.run(command, cwd=REPO_ROOT, check=False).returncode
        if code:
            print(f"[pipeline] {label} failed (exit {code}); stopping", file=sys.stderr)
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
