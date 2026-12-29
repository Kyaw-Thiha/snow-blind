"""Smooth front-camera frames from 10 Hz raw images, rectified to the labelled geometry."""

from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from snowblind.data.dataset import SnowblindDataset
from snowblind.data.shards import _timestamp_ns

DEFAULT = Path("/home/kevin/data/snowblind-film")
DATA_ROOT = "/home/kevin/data/snowblind"
WIDTH = 1024
HEIGHT = 819
_CACHE_FRAMES = 4
_CACHE_FLOWS = 3
_FB_THRESHOLD_PX = 1.5


class SmoothCamera:
    """Front camera at arbitrary time t, rectified like the labelled images."""

    def __init__(self, dataset_name, drive_id, camera_calib, source=DEFAULT):
        self.dataset_name = dataset_name
        self.drive_id = drive_id
        # Output intrinsics match the 1024x819 labelled JPEGs.
        self.K = np.asarray(camera_calib.camera_matrix, dtype=np.float64).copy()
        self.K[0] *= WIDTH / camera_calib.image_width
        self.K[1] *= HEIGHT / camera_calib.image_height
        K = np.asarray(camera_calib.camera_matrix, dtype=np.float64)
        dist = np.asarray(camera_calib.distortion_coefficients, dtype=np.float64)
        self._map_x, self._map_y = cv2.initUndistortRectifyMap(
            K,
            dist,
            None,
            K,
            (int(camera_calib.image_width), int(camera_calib.image_height)),
            cv2.CV_32FC1,
        )
        self._times = np.empty(0, dtype=np.int64)
        self._paths: list[Path] = []
        self._raw = False
        self._frames: OrderedDict[int, np.ndarray] = OrderedDict()
        self._grays: OrderedDict[int, np.ndarray] = OrderedDict()
        self._flows: OrderedDict[int, tuple[np.ndarray, ...]] = OrderedDict()
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self._grid_x, self._grid_y = np.meshgrid(
            np.arange(WIDTH, dtype=np.float32),
            np.arange(HEIGHT, dtype=np.float32),
        )
        self._half_x, self._half_y = np.meshgrid(
            np.arange(WIDTH // 2, dtype=np.float32),
            np.arange(HEIGHT // 2, dtype=np.float32),
        )

        image_dir = Path(source) / dataset_name / drive_id / "image_00"
        # Prefer the 60 Hz cache, then raw 10 Hz frames, then labelled images.
        self._load_smooth(image_dir.parent / "image_00_60hz")
        if not len(self._times):
            self._load_raw(image_dir)
        if not len(self._times):
            self._load_labeled()

    def _load_smooth(self, smooth_dir: Path) -> None:
        stamp_file = smooth_dir / "timestamps.txt"
        data_dir = smooth_dir / "data"
        if not stamp_file.is_file() or not data_dir.is_dir():
            return
        stamps = np.asarray(
            [_timestamp_ns(line) for line in stamp_file.read_text().splitlines() if line.strip()],
            dtype=np.int64,
        )
        samples = []
        for path in sorted(data_dir.glob("*.jpg")):
            if path.stem.isdigit() and int(path.stem) < len(stamps):
                samples.append((int(stamps[int(path.stem)]), path))
        samples.sort()
        if samples:
            self._times = np.asarray([time for time, _ in samples], dtype=np.int64)
            self._paths = [path for _, path in samples]

    def _load_raw(self, image_dir: Path) -> None:
        stamp_file = image_dir / "timestamps.txt"
        data_dir = image_dir / "data"
        if not stamp_file.is_file() or not data_dir.is_dir():
            return
        stamps = np.asarray(
            [_timestamp_ns(line) for line in stamp_file.read_text().splitlines() if line.strip()],
            dtype=np.int64,
        )
        samples = []
        for path in sorted(data_dir.glob("*.png")):
            if path.stem.isdigit() and int(path.stem) < len(stamps):
                samples.append((int(stamps[int(path.stem)]), path))
        samples.sort()
        if not samples:
            return
        self._raw = True
        self._times = np.asarray([time for time, _ in samples], dtype=np.int64)
        self._paths = [path for _, path in samples]

    def _load_labeled(self) -> None:
        root = Path(os.environ.get("SNOWBLIND_DATA_ROOT", DATA_ROOT))
        dataset = SnowblindDataset(root, self.dataset_name, None, part="labeled")
        samples = []
        for frame in dataset.frames(self.drive_id):
            path = root / frame.camera_paths[0]
            if path.is_file():
                samples.append((int(frame.timestamp_ns), path))
        samples.sort()
        self._times = np.asarray([time for time, _ in samples], dtype=np.int64)
        self._paths = [path for _, path in samples]

    def _frame(self, index: int) -> np.ndarray:
        if index in self._frames:
            self._frames.move_to_end(index)
            return self._frames[index]
        image = cv2.imread(str(self._paths[index]), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"camera image not readable: {self._paths[index]}")
        if self._raw:
            image = cv2.remap(image, self._map_x, self._map_y, cv2.INTER_LINEAR)
            image = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        elif image.shape[:2] != (HEIGHT, WIDTH):
            image = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        self._frames[index] = image
        while len(self._frames) > _CACHE_FRAMES:
            self._frames.popitem(last=False)
        return image

    def _gray(self, index: int) -> np.ndarray:
        if index in self._grays:
            self._grays.move_to_end(index)
            return self._grays[index]
        gray = cv2.cvtColor(self._frame(index), cv2.COLOR_BGR2GRAY)
        self._grays[index] = gray
        while len(self._grays) > _CACHE_FRAMES:
            self._grays.popitem(last=False)
        return gray

    def _flow_pair(self, left: int) -> tuple[np.ndarray, ...]:
        if left in self._flows:
            self._flows.move_to_end(left)
            return self._flows[left]
        half = (WIDTH // 2, HEIGHT // 2)
        gray0 = cv2.resize(self._gray(left), half, interpolation=cv2.INTER_AREA)
        gray1 = cv2.resize(self._gray(left + 1), half, interpolation=cv2.INTER_AREA)
        forward_small = self._dis.calc(gray0, gray1, None)
        backward_small = self._dis.calc(gray1, gray0, None)
        # Forward-backward check at half resolution; unreliable pixels use a plain cross-blend.
        left_x = self._half_x + forward_small[..., 0]
        left_y = self._half_y + forward_small[..., 1]
        backward_at_left = cv2.remap(
            backward_small, left_x, left_y, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        error0 = np.hypot(
            forward_small[..., 0] + backward_at_left[..., 0],
            forward_small[..., 1] + backward_at_left[..., 1],
        )
        right_x = self._half_x + backward_small[..., 0]
        right_y = self._half_y + backward_small[..., 1]
        forward_at_right = cv2.remap(
            forward_small, right_x, right_y, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        error1 = np.hypot(
            backward_small[..., 0] + forward_at_right[..., 0],
            backward_small[..., 1] + forward_at_right[..., 1],
        )
        threshold = _FB_THRESHOLD_PX / 2.0
        valid0 = cv2.resize(
            ((error0 < threshold) * 255).astype(np.uint8),
            (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR,
        )
        valid1 = cv2.resize(
            ((error1 < threshold) * 255).astype(np.uint8),
            (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR,
        )
        forward = cv2.resize(
            forward_small * np.float32(2.0), (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR
        )
        backward = cv2.resize(
            backward_small * np.float32(2.0), (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR
        )
        self._flows[left] = (forward, backward, valid0, valid1)
        while len(self._flows) > _CACHE_FLOWS:
            self._flows.popitem(last=False)
        return self._flows[left]

    def _interpolate(self, left: int, alpha: float) -> np.ndarray:
        image0 = self._frame(left)
        image1 = self._frame(left + 1)
        forward, backward, valid0, valid1 = self._flow_pair(left)
        gx, gy = self._grid_x, self._grid_y
        map0_x = gx - alpha * forward[..., 0]
        map0_y = gy - alpha * forward[..., 1]
        map1_x = gx - (1.0 - alpha) * backward[..., 0]
        map1_y = gy - (1.0 - alpha) * backward[..., 1]
        warp0 = cv2.remap(
            image0, map0_x, map0_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        warp1 = cv2.remap(
            image1, map1_x, map1_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        ok0 = cv2.remap(
            valid0, map0_x, map0_y, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        ok1 = cv2.remap(
            valid1, map1_x, map1_y, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )

        weight0 = ok0.astype(np.float32)
        weight0 *= np.float32(1.0 - alpha)
        weight1 = ok1.astype(np.float32)
        weight1 *= np.float32(alpha)
        out = cv2.blendLinear(warp0, warp1, weight0, weight1)
        bad = cv2.bitwise_and(
            cv2.compare(ok0, 127, cv2.CMP_LE), cv2.compare(ok1, 127, cv2.CMP_LE)
        )
        cross = cv2.addWeighted(image0, 1.0 - alpha, image1, alpha, 0)
        cv2.copyTo(cross, bad, out)
        return out

    def at(self, t_ns: int) -> np.ndarray:
        """BGR uint8 (819, 1024, 3) front image at time t_ns."""
        t = int(t_ns)
        if not len(self._times):
            raise FileNotFoundError(f"no camera frames for {self.dataset_name}/{self.drive_id}")
        if t <= int(self._times[0]):
            return self._frame(0).copy()
        if t >= int(self._times[-1]):
            return self._frame(len(self._times) - 1).copy()
        right = int(np.searchsorted(self._times, t, side="right"))
        left = right - 1
        if int(self._times[left]) == t:
            return self._frame(left).copy()
        if int(self._times[right]) == t:
            return self._frame(right).copy()
        alpha = (t - int(self._times[left])) / (int(self._times[right]) - int(self._times[left]))
        return self._interpolate(left, alpha)
