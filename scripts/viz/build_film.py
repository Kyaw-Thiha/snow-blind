"""Build the Snow Blind film from the four clips: one ffmpeg pipe per segment, then dissolves."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from snowblind.viz.film import compose
from snowblind.viz.film.style import Style

STYLE = REPO / "configs" / "viz" / "film_style.yaml"
COPY = REPO / "configs" / "viz" / "film_copy.yaml"
OUT = REPO / "runs" / "viz" / "film"
DEFAULT_JOBS = 3  # measured on 2 s of clear_a: 1/3/6 jobs = 11.2/8.2/8.2 s, peak 0.8/2.0/3.2 GB
PAIR_KEYS = ("compare_a", "compare_b")


class Sources:
    """Creates the peer scene objects a segment needs, one at a time."""

    def hero(self):
        from snowblind.viz.smooth_drive import SmoothDrive

        return SmoothDrive("snow_b")

    def chapter(self, name: str):
        from snowblind.viz.scenes import AllScene
        from snowblind.viz.smooth_drive import SmoothDrive

        return AllScene(SmoothDrive(name))

    def comparison(self, name: str):
        from snowblind.viz.scenes import CompareScene
        from snowblind.viz.smooth_drive import PairClock

        return CompareScene(PairClock(name[-1]))


def make_segment(name: str, sources: Sources, style: Style, copy: dict):
    """Renderer, duration and motion flag for one segment name."""
    if name == "title":
        return compose.title_renderer(sources.hero(), style, copy), float(style["title_card"]["duration_s"]), True
    if name == "overview":
        return compose.overview_renderer(style, copy), float(style["overview"]["duration_s"]), False
    if name == "end":
        return compose.end_renderer(style, copy), float(style["end_card"]["duration_s"]), False
    if name in PAIR_KEYS:
        scene = sources.comparison(name)
        duration = float(scene.duration_s)
        return compose.comparison_renderer(scene, style, copy, duration), duration, True
    scene = sources.chapter(name)
    duration = float(scene.duration_s)
    return compose.chapter_renderer(scene, style, copy, name), duration, True


def load_manifest(path: Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"segments": {}, "film": {}}


def build(args) -> int:
    style = Style(STYLE)
    copy = yaml.safe_load(COPY.read_text(encoding="utf-8"))
    out = Path(args.out)
    folder = out / "preview" if args.preview else out
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "segments.json"
    manifest = load_manifest(manifest_path)
    manifest.setdefault("segments", {})
    manifest.setdefault("film", {})
    fps = int(style["canvas"]["fps"])
    dissolve = float(style["transitions"]["dissolve_s"])
    only = {item.strip() for item in args.only.split(",") if item.strip()} or set(compose.SEGMENT_ORDER)
    unknown = only - set(compose.SEGMENT_ORDER)
    if unknown:
        raise SystemExit(f"unknown segment(s): {', '.join(sorted(unknown))}")
    jobs = args.jobs if args.jobs is not None else DEFAULT_JOBS
    film_name = compose.PREVIEW_FILE if args.preview else compose.FILM_FILE
    sources = Sources()

    for name in compose.SEGMENT_ORDER:
        if name not in only:
            continue
        target = folder / compose.SEGMENT_FILES[name]
        if target.is_file() and not args.force:
            duration = manifest["segments"].get(name, {}).get("duration_s")
            if duration is None:
                duration = compose.probe(target)["duration_s"]
            manifest["segments"][name] = {"duration_s": float(duration)}
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
            print(f"[film] skip {name} ({target.name}, {float(duration):.2f} s)", flush=True)
            continue
        renderer, duration, motion = make_segment(name, sources, style, copy)
        started = time.time()
        frames = compose.encode_segment(target, duration, renderer, fps=fps, preview=args.preview,
                                        jobs=jobs, crf=18, threads=6)
        elapsed = time.time() - started
        manifest["segments"][name] = {"duration_s": duration, "frames": frames, "motion": motion}
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"[film] {name}: {frames} frames, {duration:.2f} s in {elapsed:.1f} s "
              f"({elapsed / max(frames, 1) * 1000:.1f} ms/frame, jobs={jobs})", flush=True)
        del renderer
        gc.collect()

    paths = [folder / compose.SEGMENT_FILES[name] for name in compose.SEGMENT_ORDER]
    if all(path.is_file() for path in paths):
        target = folder / film_name
        info = compose.join_segments(paths, target, dissolve, threads=6)
        # Every join cross-dissolves by one dissolve length.
        total = sum(float(manifest["segments"][name]["duration_s"]) for name in compose.SEGMENT_ORDER)
        total -= dissolve * (len(compose.SEGMENT_ORDER) - 1)
        manifest["film"] = {"file": film_name, "duration_s": round(total, 4), **info}
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"[film] {film_name}: {info['frames']} frames, {info['duration_s']:.2f} s", flush=True)
    else:
        print("[film] not all segments exist yet; skipping join", flush=True)

    film = folder / film_name
    if args.stills:
        if not film.is_file():
            raise SystemExit("no film to take stills from")
        stills = compose.write_stills(film, args.stills, folder / "stills")
        print(f"[film] wrote {len(stills)} stills to {folder / 'stills'}", flush=True)
    if args.sheet:
        if not film.is_file():
            raise SystemExit("no film for the contact sheet")
        path, count = compose.contact_sheet(film, Path(args.sheet), style, copy["title"]["title"])
        print(f"[film] contact sheet with {count} frames -> {path}", flush=True)
    return 0


def check(args) -> int:
    style = Style(STYLE)
    out = Path(args.out)
    problems, rows = compose.check_outputs(out, style, COPY)
    for row in rows:
        print(f"[check] {row['file']}: {row['width']}x{row['height']} {row['fps']:.0f} fps, "
              f"{row['frames']} frames, {row['duration_s']:.2f} s, repeated {row['repeated_share']:.3f}")
    for problem in problems:
        print(f"[check] FAIL {problem}")
    print(f"[check] {'clean' if not problems else str(len(problems)) + ' problems'} ({len(rows)} outputs)")
    return 0 if not problems else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default="", help="comma list of segments (title,overview,clear_a,...)")
    parser.add_argument("--preview", action="store_true", help="every 6th frame at 10 fps into <out>/preview")
    parser.add_argument("--stills", type=int, default=0, metavar="N", help="write N evenly spaced PNG stills")
    parser.add_argument("--sheet", default="", metavar="PNG", help="write a contact sheet PNG")
    parser.add_argument("--check", action="store_true", help="check copy, text boxes and built outputs")
    parser.add_argument("--force", action="store_true", help="rebuild segments that already exist")
    parser.add_argument("--jobs", type=int, default=None, help="render processes per segment")
    parser.add_argument("--out", default=str(OUT), help="output folder (default runs/viz/film)")
    args = parser.parse_args(argv)
    if args.check:
        return check(args)
    return build(args)


if __name__ == "__main__":
    sys.exit(main())
