"""Cut the short film from the finished clips; needs no dataset, only runs/viz/film."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from snowblind.viz.film import compose
from snowblind.viz.film.style import Style

VIZ = REPO / "configs" / "viz"
FILM = REPO / "runs" / "viz" / "film"


def main() -> int:
    style = Style(VIZ / "film_style.yaml")
    copy = yaml.safe_load((VIZ / "film_copy.yaml").read_text(encoding="utf-8"))
    short = yaml.safe_load((VIZ / "film_short.yaml").read_text(encoding="utf-8"))
    copy["overview"]["subtitle"] = short["overview_subtitle"]
    copy["end_card"]["lines"].insert(2, short["end_card_extra"])
    problems = compose.overlap_problems(style, copy)
    if problems:
        raise SystemExit("\n".join(problems))

    fps = int(style["canvas"]["fps"])
    dissolve = float(style["transitions"]["dissolve_s"])
    cards = {"overview": compose.overview_renderer, "end": compose.end_renderer}
    inputs, filters = [], []
    total = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for index, segment in enumerate(short["segments"]):
            name, start, length = segment["name"], float(segment["start"]), float(segment["length"])
            path = FILM / compose.SEGMENT_FILES[name]
            if name in cards:
                path = Path(tmp) / f"{name}.mp4"
                compose.encode_segment(path, length, cards[name](style, copy), fps=fps)
            if start + length > compose.probe(path)["duration_s"] + 0.01:
                raise SystemExit(f"{name}: {start} + {length} s runs past the end of {path.name}")
            inputs += ["-i", path]
            first = round(start * fps)
            filters.append(f"[{index}:v]trim=start_frame={first}:end_frame={first + round(length * fps)},"
                           f"setpts=PTS-STARTPTS[c{index}]")
            if index:
                previous = "[c0]" if index == 1 else f"[x{index - 1}]"
                filters.append(f"{previous}[c{index}]xfade=transition=fade:duration={dissolve}:"
                               f"offset={total - dissolve:.3f}[x{index}]")
            total += length - (dissolve if index else 0.0)
        out = FILM / short["file"]
        compose.sh(["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", ";".join(filters),
                    "-map", f"[x{len(short['segments']) - 1}]", "-an", "-c:v", "libx264", "-crf", "20",
                    "-preset", "medium", "-threads", "6", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out])
    info = compose.probe(out)
    if info["frames"] != round(total * fps):
        raise SystemExit(f"{out.name}: {info['frames']} frames, expected {round(total * fps)}")
    print(f"{out}: {info['frames']} frames, {info['duration_s']:.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
