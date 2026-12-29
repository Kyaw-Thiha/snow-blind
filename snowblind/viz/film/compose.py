"""Film assembly: one ffmpeg pipe per segment, dissolves, checks, stills and contact sheets."""

from __future__ import annotations

import json
import multiprocessing
from collections import deque
import subprocess
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw

from snowblind.viz.video import VideoWriter

from .cards import (
    chapter_card,
    chapter_strip,
    comparison_layer,
    end_card,
    overview_frame,
    text_boxes,
    title_layer,
)
from .style import Style

WIDTH, HEIGHT = 1920, 1080

SEGMENT_FILES = {
    "title": "00_title.mp4",
    "overview": "00_overview.mp4",
    "clear_a": "01_clear_a.mp4",
    "clear_b": "02_clear_b.mp4",
    "snow_a": "03_snow_a.mp4",
    "snow_b": "04_snow_b.mp4",
    "compare_a": "05_compare_a.mp4",
    "compare_b": "06_compare_b.mp4",
    "end": "07_end.mp4",
}
SEGMENT_ORDER = list(SEGMENT_FILES)
FILM_FILE = "00_snow_blind.mp4"
PREVIEW_FILE = "00_preview.mp4"
MOTION_SEGMENTS = {"title", "clear_a", "clear_b", "snow_a", "snow_b", "compare_a", "compare_b"}
DASHES = ("\u2014", "\u2013")
CHUNK_FRAMES = 2


def sh(cmd: list) -> None:
    result = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise SystemExit(f"command failed: {' '.join(str(c) for c in cmd[:8])}\n{result.stderr[-2500:]}")


def probe(path: Path | str) -> dict:
    """ffprobe summary; fps as a float and the frame count (0 if missing)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,nb_frames,r_frame_rate:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=False,
    ).stdout
    data = json.loads(out or "{}")
    stream = (data.get("streams") or [{}])[0]
    rate = str(stream.get("r_frame_rate", "0/1"))
    num, _, den = rate.partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    frames = int(stream.get("nb_frames") or 0)
    duration = frames / fps if frames and fps else float((data.get("format") or {}).get("duration", 0.0) or 0.0)
    return {
        "width": int(stream.get("width", 0)),
        "height": int(stream.get("height", 0)),
        "fps": fps,
        "fps_str": rate,
        "frames": frames,
        "duration_s": round(duration, 4),
    }


def composite_bgr(frame: np.ndarray, layer: Image.Image, opacity: float = 1.0, at: tuple[int, int] = (0, 0)) -> np.ndarray:
    """Alpha-blend an RGBA PIL layer onto a BGR uint8 frame, only inside the layer's non-empty box."""
    if opacity <= 0.0:
        return frame
    bbox = layer.getbbox()
    if bbox is None:
        return frame
    x0, y0, x1, y1 = bbox
    arr = np.asarray(layer.crop(bbox), dtype=np.float32)
    alpha = arr[..., 3:4] * (opacity / 255.0)
    if alpha.max() <= 0.0:
        return frame
    rgb_bgr = arr[..., 2::-1]
    ax, ay = at
    region = frame[y0 + ay:y1 + ay, x0 + ax:x1 + ax].astype(np.float32)
    region = region * (1.0 - alpha) + rgb_bgr * alpha
    # Round to nearest before truncating to uint8.
    frame[y0 + ay:y1 + ay, x0 + ax:x1 + ax] = np.clip(region + 0.5, 0, 255).astype(np.uint8)
    return frame


def chapter_renderer(scene, style: Style, copy: dict, key: str):
    """Scene frame plus the chapter card and bottom strip overlay for the first seconds."""
    def render(t: float) -> np.ndarray:
        frame = np.array(scene.frame(t), dtype=np.uint8, copy=True)
        card = chapter_card(style, copy, key, t)
        if card is not None:
            composite_bgr(frame, card[0], card[1])
        strip = chapter_strip(style, copy, t)
        if strip is not None:
            layer, x, y, opacity = strip
            composite_bgr(frame, layer, opacity, (x, y))
        return frame

    return render


def comparison_renderer(scene, style: Style, copy: dict, duration: float):
    """CompareScene frame plus the Clear/Snow labels, divider and caption."""
    def render(t: float) -> np.ndarray:
        frame = np.array(scene.frame(t), dtype=np.uint8, copy=True)
        composite_bgr(frame, comparison_layer(style, copy, t, duration))
        return frame

    return render


def overview_renderer(style: Style, copy: dict):
    def render(t: float) -> np.ndarray:
        return np.asarray(overview_frame(style, copy, t).convert("RGB"), dtype=np.uint8)[..., ::-1].copy()

    return render


def end_renderer(style: Style, copy: dict):
    frame = np.asarray(end_card(style, copy).convert("RGB"), dtype=np.uint8)[..., ::-1].copy()

    def render(t: float) -> np.ndarray:
        return frame

    return render


def title_renderer(hero, style: Style, copy: dict):
    """Hero drive camera footage (5 s from its first frame) under the static gradient title layer."""
    layer = title_layer(style, copy)
    first_ns = hero.first_ns

    def render(t: float) -> np.ndarray:
        image = np.asarray(hero.camera.at(first_ns + round(t * 1e9)))
        # Fill 1920x1080 and centre-crop without stretching.
        height, width = image.shape[:2]
        scale = max(WIDTH / width, HEIGHT / height)
        new_w, new_h = int(round(width * scale)), int(round(height * scale))
        resized = image if (new_w, new_h) == (width, height) else cv2.resize(image, (new_w, new_h))
        x0, y0 = (new_w - WIDTH) // 2, (new_h - HEIGHT) // 2
        frame = np.ascontiguousarray(resized[y0:y0 + HEIGHT, x0:x0 + WIDTH])
        return composite_bgr(frame, layer)

    return render


# Fork inherits the renderer closure and scene; workers only return frames in order.
_RENDER = None
_OUT_FPS = 60


def _render_chunk(start: int, stop: int) -> np.ndarray:
    renderer, fps = _RENDER, _OUT_FPS
    return np.stack([renderer(index / fps) for index in range(start, stop)])


def encode_segment(path: Path, duration: float, render, *, fps: int = 60, preview: bool = False,
                   jobs: int = 1, crf: int = 18, threads: int = 6) -> int:
    """Render frames into one VideoWriter pipe; preview keeps every 6th frame at 10 fps."""
    global _RENDER, _OUT_FPS
    out_fps = max(1, fps // 6) if preview else fps
    total = round(duration * out_fps)
    _RENDER, _OUT_FPS = render, out_fps
    with VideoWriter(path, WIDTH, HEIGHT, out_fps, crf=crf, threads=threads) as writer:
        if jobs > 1 and total > 1:
            context = multiprocessing.get_context("fork")
            with context.Pool(processes=jobs) as pool:
                pending: deque = deque()
                next_start = 0

                # Keep only a couple of chunks per worker in flight so frames do not pile up in memory.
                def submit() -> None:
                    nonlocal next_start
                    while next_start < total and len(pending) < jobs * 2:
                        stop = min(next_start + CHUNK_FRAMES, total)
                        pending.append(pool.apply_async(_render_chunk, (next_start, stop)))
                        next_start = stop

                submit()
                while pending:
                    chunk = pending.popleft().get()
                    submit()
                    for frame in chunk:
                        writer.write(frame)
        else:
            for index in range(total):
                writer.write(render(index / out_fps))
    return total


def join_segments(paths: list[Path], out: Path, dissolve: float, *, threads: int = 6) -> dict:
    """Join segments in order with cross-dissolves of dissolve seconds."""
    rows = [probe(path) for path in paths]
    inputs: list[str] = []
    for path in paths:
        inputs += ["-i", str(path)]
    filters: list[str] = []
    previous = "[0:v]"
    # Each dissolve overlaps the previous segment tail by dissolve seconds.
    offset = rows[0]["duration_s"] - dissolve
    for index in range(1, len(paths)):
        label = f"[v{index}]"
        filters.append(f"{previous}[{index}:v]xfade=transition=fade:duration={dissolve:.3f}:offset={offset:.3f}{label}")
        previous = label
        offset += rows[index]["duration_s"] - dissolve
    sh(["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", ";".join(filters), "-map", previous, "-an",
        "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-threads", str(threads),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)])
    return probe(out)


def overlap_problems(style: Style, copy: dict, pad: int = 6) -> list[str]:
    width, height = style["canvas"]["width"], style["canvas"]["height"]
    items = text_boxes(style, copy)
    problems = []
    for item in items:
        x0, y0, x1, y1 = item["box"]
        if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
            problems.append(f"{item['group']}.{item['name']} outside canvas: {tuple(round(v) for v in item['box'])}")
    for index, first in enumerate(items):
        for second in items[index + 1:]:
            if first["group"] != second["group"]:
                continue
            a, b = first["box"], second["box"]
            if not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1]):
                problems.append(f"{first['group']}: {first['name']} overlaps {second['name']}")
    return problems


def repeated_share(path: Path, width: int = 120, height: int = 68) -> tuple[float, int]:
    """Share of consecutive decoded frames that are bit-identical at thumbnail size."""
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={width}:{height}",
         "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True, check=False,
    )
    data = np.frombuffer(result.stdout, dtype=np.uint8)
    frame_size = width * height
    if data.size < 2 * frame_size:
        return 0.0, 0
    frames = data[: data.size - data.size % frame_size].reshape(-1, height, width)
    same = np.all(frames[1:] == frames[:-1], axis=(1, 2))
    return float(same.mean()), len(frames)


def check_outputs(folder: Path, style: Style, copy_path: Path, manifest: dict | None = None) -> tuple[list[str], list[dict]]:
    """Dash scan, text-box overlaps and every built output's size, fps, duration and repeated-frame share."""
    folder = Path(folder)
    copy = yaml.safe_load(Path(copy_path).read_text(encoding="utf-8"))
    problems = []
    # Reject em/en dashes in on-screen copy.
    for number, line in enumerate(Path(copy_path).read_text(encoding="utf-8").splitlines(), start=1):
        if any(dash in line for dash in DASHES):
            problems.append(f"copy line {number} has an em/en dash: {line.strip()}")
    problems += overlap_problems(style, copy)
    if manifest is None:
        manifest_path = folder / "segments.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    expected = manifest.get("segments", {})
    dissolve = style["transitions"]["dissolve_s"]
    rows: list[dict] = []
    for name, filename in SEGMENT_FILES.items():
        path = folder / filename
        if not path.is_file():
            if name in expected:
                problems.append(f"missing {filename}")
            continue
        info = probe(path)
        if (info["width"], info["height"]) != (WIDTH, HEIGHT):
            problems.append(f"{filename}: size {info['width']}x{info['height']} != 1920x1080")
        if abs(info["fps"] - style["canvas"]["fps"]) > 0.01:
            problems.append(f"{filename}: fps {info['fps_str']} != {style['canvas']['fps']}")
        want_duration = expected.get(name, {}).get("duration_s")
        if want_duration is not None:
            want_frames = round(float(want_duration) * style["canvas"]["fps"])
            if abs(info["frames"] - want_frames) > 1:
                problems.append(f"{filename}: {info['frames']} frames != {want_frames} ({want_duration:.3f} s)")
        share, frames = repeated_share(path)
        if name in MOTION_SEGMENTS and share > 0.10:
            problems.append(f"{filename}: repeated-frame share {share:.3f} > 0.10")
        rows.append({"file": filename, **info, "repeated_share": round(share, 4), "decoded": frames})
    film = folder / (PREVIEW_FILE if (folder / PREVIEW_FILE).is_file() and not (folder / FILM_FILE).is_file() else FILM_FILE)
    if film.is_file():
        info = probe(film)
        if (info["width"], info["height"]) != (WIDTH, HEIGHT):
            problems.append(f"{film.name}: size {info['width']}x{info['height']} != 1920x1080")
        if abs(info["fps"] - style["canvas"]["fps"]) > 0.01 and folder.name != "preview":
            problems.append(f"{film.name}: fps {info['fps_str']} != {style['canvas']['fps']}")
        if all(name in expected for name in SEGMENT_ORDER):
            want = sum(float(expected[name]["duration_s"]) for name in SEGMENT_ORDER) - dissolve * (len(SEGMENT_ORDER) - 1)
            if abs(info["duration_s"] - want) > 0.12:
                problems.append(f"{film.name}: duration {info['duration_s']:.3f} s != expected {want:.3f} s")
        share, frames = repeated_share(film)
        rows.append({"file": film.name, **info, "repeated_share": round(share, 4), "decoded": frames})
    return problems, rows


def write_stills(film: Path, count: int, out_dir: Path) -> list[Path]:
    """count evenly spaced full-size PNG stills from the film."""
    duration = probe(film)["duration_s"]
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for index in range(count):
        t = (index + 0.5) * duration / count
        out = out_dir / f"still_{index:02d}.png"
        sh(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(film), "-frames:v", "1", str(out)])
        paths.append(out)
    return paths


def contact_sheet(film: Path, out_path: Path, style: Style, title: str, *, cols: int = 6, rows: int = 4,
                  tile: tuple[int, int] = (420, 236)) -> tuple[Path, int]:
    """Tile evenly sampled film frames with timestamps into one PNG."""
    duration = probe(film)["duration_s"]
    count = cols * rows
    rate = count / max(duration, 0.1)
    tw, th = tile
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(film), "-vf", f"fps={rate:.6f},scale={tw}:{th}",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=False,
    )
    size = tw * th * 3
    data = np.frombuffer(result.stdout, dtype=np.uint8)
    frames = data[: data.size - data.size % size].reshape(-1, th, tw, 3)[:count]
    if not len(frames):
        raise SystemExit(f"no frames decoded from {film}")
    pad, head = 6, 46
    used_rows = (len(frames) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * (tw + pad) + pad, head + used_rows * (th + pad + 24) + pad), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad + 2, 12), title, font=style.font(24, True), fill=style.colour("text"))
    for index, array in enumerate(frames):
        row, col = divmod(index, cols)
        x = pad + col * (tw + pad)
        y = head + pad + row * (th + pad + 24)
        canvas.paste(Image.fromarray(array).resize((tw, th)), (x, y))
        stamp = min(index / max(rate, 1e-6), duration)
        draw.text((x + 4, y + th + 3), f"t={stamp:.2f}", font=style.font(20), fill=(226, 230, 236))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path, len(frames)
