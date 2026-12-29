"""Constant-rate video encoding through ffmpeg and frame schedules for true-speed clips."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import cv2
import numpy as np


class VideoWriter:
    """Pipe BGR frames to ffmpeg; the output appears only after a successful encode."""

    def __init__(self, path: str | Path, width: int, height: int, fps: int = 30,
                 *, crf: int = 20, preset: str = "medium", threads: int = 4):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp_path = self.path.with_name(f".{self.path.stem}.partial{self.path.suffix}")
        self.width = width
        self.height = height
        self.fps = fps
        command = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-threads", str(threads), "-movflags", "+faststart",
            str(self.tmp_path),
        ]
        self._process = subprocess.Popen(command, stdin=subprocess.PIPE)
        self._frames = 0

    def write(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr.shape != (self.height, self.width, 3):
            raise ValueError(f"frame shape {frame_bgr.shape} != {(self.height, self.width, 3)}")
        if frame_bgr.dtype != np.uint8:
            frame_bgr = np.clip(frame_bgr, 0, 255).astype(np.uint8)
        self._process.stdin.write(np.ascontiguousarray(frame_bgr).tobytes())
        self._frames += 1

    def close(self) -> None:
        self._process.stdin.close()
        code = self._process.wait()
        if code != 0:
            self.tmp_path.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg exited {code} while writing {self.path}")
        os.replace(self.tmp_path, self.path)

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self._process.kill()
            self._process.wait()
            self.tmp_path.unlink(missing_ok=True)
            return
        self.close()


def frame_schedule(
    timestamps_ns: np.ndarray, first_ns: int, last_ns: int, fps: int = 30
) -> np.ndarray:
    """Index of the data frame to show at each output frame of a constant-rate video."""
    stamps = np.asarray(timestamps_ns, dtype=np.int64)
    if not len(stamps):
        raise ValueError("cannot schedule an empty frame list")
    duration = max(0.0, (int(last_ns) - int(first_ns)) * 1e-9)
    count = max(1, int(round(duration * fps)))
    times = int(first_ns) + np.arange(count, dtype=np.float64) * (1e9 / fps)
    # Nearest data timestamp keeps every frame held for its real duration.
    right = np.searchsorted(stamps, times, side="left")
    right = np.clip(right, 0, len(stamps) - 1)
    left = np.clip(right - 1, 0, len(stamps) - 1)
    choose_left = np.abs(times - stamps[left]) <= np.abs(stamps[right] - times)
    return np.where(choose_left, left, right).astype(int)


def still_indices(count: int, stills: int) -> list[int]:
    """Evenly spaced data frame indices for PNG stills."""
    if count <= 0:
        return []
    if stills >= count:
        return list(range(count))
    picks = np.linspace(0, count - 1, stills)
    return sorted({int(round(value)) for value in picks})


def write_png(path: str | Path, frame_bgr: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), frame_bgr)
