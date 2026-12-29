# CADC and CADC-clear data layout

Ground truth from real downloads (CADC drive `2019_02_27/0027`, paired CADC-clear sequence
`2018_04_02/0070`, both calibration archives). This is the reference for the records, loader,
ingest and exporter units. All paths below are relative to the dataset root
(`/home/kevin/data/snowblind/{cadc,cadc_clear}` locally).

## URLs and archives

CADC is served at both `https://wiselab.uwaterloo.ca/cadcd_data/` and
`https://wiselab.uwaterloo.ca/cadc/` (same content, same sizes):

- `/<date>/calib.zip` -> extracts `calib/` (6,764 bytes for 2019_02_27)
- `/<date>/<drive>/3d_ann.json`
- `/<date>/<drive>/labeled.zip` (1,462,450,871 bytes for 0027)
- `/<date>/<drive>/raw.zip` (8,525,856,336 bytes for 0027)

CADC-clear is served at `https://wiselab.uwaterloo.ca/cadc-clear/`:

- `/README.md`, `/sequence_pairs.yaml` (CADC drive as key, list of paired CADC-clear sequences as value)
- `/<date>/calib.tar.zst` -> extracts `calib/` (3,738 bytes for 2018_04_02)
- `/<date>/<seq>/3d_ann.json`
- `/<date>/<seq>/labeled.tar.zst` (1,458,092,168 bytes for 0070)
- `/<date>/<seq>/raw.tar.zst` (8,966,968,491 bytes for 0070)

Pair for this spike: `2019_02_27/0027` <-> `2018_04_02/0070`. Zip archives extract a single
top-level `labeled/` or `raw/` directory; `tar.zst` archives also extract `labeled/` or `raw/`
directly. Extract in the drive directory so `<drive>/labeled` and `<drive>/raw` sit beside
`3d_ann.json`, with `calib/` in `<date>/`.

Gotcha: stock `unzip` refuses `raw.zip` with "invalid zip file with overlapped components
(possible zip bomb)". Use `UNZIP_DISABLE_ZIPBOMB_DETECTION=TRUE unzip -q -o raw.zip` (or Python
`zipfile`, which reads the same directory without complaint). `tar.zst` files can be streamed with
`curl -sS URL | zstd -dc | tar -xf - -C <drive_dir>` and never stored on disk; `zstd -d` alone
needs the whole compressed file to decompress a single-frame stream.

## HTTP Range and remote zip support

Both servers send `Accept-Ranges: bytes`. `curl -r 0-1023 -o /dev/null` returns HTTP 206 with
1,024 bytes for every tested URL:

- CADC `raw.zip`: Range YES (206, 1024 bytes).
- CADC-clear `raw.tar.zst`: Range YES (206, 1024 bytes).
- CADC `labeled.zip` and CADC-clear `labeled.tar.zst`: Range YES (206, 1024 bytes).

Remote zip listing works: a Python `zipfile.ZipFile` over a 3-4 range-request file object read the
central directory of CADC `raw.zip` (80,771 entries, ~10.3 MB of tail reads) and `labeled.zip`
(1,032 entries, ~118 KB) without downloading the archive. Parsing `tar.zst` remotely is not useful
without decompression because zstd decompresses sequentially, so stream-extract those archives.

Measured throughput (100 MB ranged GETs): 34.7 MB/s from CADC (`raw.zip`, 3.02 s) and 70.8 MB/s
from CADC-clear (`raw.tar.zst`, 1.48 s). Full downloads during this spike averaged ~29-42 MB/s
(raw.zip 8.5 GB in ~292 s; raw.tar.zst 9.0 GB in ~303 s).

## Folder tree: CADC `labeled/`

```
labeled/
  image_00/ .. image_07/   data/0000000000.png .. N   timestamps.txt
  lidar_points/            data/0000000000.bin .. N   timestamps.txt
  novatel/                 data/0000000000.txt .. N   timestamps.txt  dataformat.txt
```

Drive 0027 has 100 synchronized frames in every folder. File names are 10-digit zero-padded
indices starting at 0; line `i` of `timestamps.txt` is the timestamp of `data/<i:010d>.<ext>`.

## Folder tree: CADC `raw/`

```
raw/
  image_00/ .. image_07/       data/*.png    timestamps.txt
  lidar_points/                data/*.bin    timestamps.txt          # NOT motion-corrected
  lidar_points_corrected/      data/*.bin    timestamps.txt          # motion-corrected
  novatel/                     data/*.txt    timestamps.txt  dataformat.txt
  novatel_bestpos/             data/*.txt    timestamps.txt  dataformat.txt
  novatel_imu/                 data/*.txt    timestamps.txt  dataformat.txt
  novatel_inscov/              data/*.txt    timestamps.txt  dataformat.txt
  novatel_rtk/                 data/*.txt    timestamps.txt  dataformat.txt
  xsens_30_imu/  xsens_30_velocity/  xsens_300_imu/  xsens_300_velocity/
  brake_report/  brake_info_report/  gear_report/  misc_1_report/
  steering_report/  surround_report/  throttle_report/  wheel_speed_report/
  fuel_level_report/  throttle_info_report/  turn_signal_cmd/   # exist, 0 data files in 0027
```

Every folder has `data/` and `timestamps.txt`; most have `dataformat.txt`. Cadences differ by
sensor and files are missing from some sensors independently, so indices are local to each folder
and frames must be matched by timestamp, not by filename number. For drive 0027:

- images: 541-543 frames (image_00 543), ~10 Hz
- `lidar_points`: 542 frames; `lidar_points_corrected`: 540 frames (both ~10 Hz)
- `novatel` / `novatel_bestpos`: 1,085 rows (~20 Hz); `novatel_rtk`, `novatel_imu`,
  `wheel_speed_report`: 5,429 rows (~100 Hz); `xsens_*`: 10,860 rows (~200 Hz);
  `novatel_inscov`: 54 rows (~1 Hz); `surround_report`: 275 rows (~5 Hz)

## Folder tree: CADC-clear

`labeled.tar.zst` extracts the same tree as CADC `labeled/` (`image_00..07`, `lidar_points`,
`novatel`, each with `data/` and `timestamps.txt`, `novatel/dataformat.txt`). Sequence 0070 has
100 frames in every labeled folder.

`raw.tar.zst` extracts the same 30-folder tree as CADC `raw/` including `lidar_points`,
`lidar_points_corrected` and all 8 `image_00..07` folders. Sequence 0070: images 542-543 per
camera, `lidar_points` 541 frames, `lidar_points_corrected` 539 frames, `novatel` 1,085 rows
(~21.8 Hz, median dt 45.8 ms), same high-rate IMU/wheel/xsens folders as CADC (details in their
`dataformat.txt`).

## Timestamps, clocks and measured rates

Format in every `timestamps.txt`: `YYYY-MM-DD HH:MM:SS.nnnnnnnnn` — fractional seconds with 9
digits (nanoseconds), one line per data file in filename order. It is a wall-clock date/time
(UTC-like; the files do not name a timezone). All sensors share that clock to sub-millisecond
(<1.2 ms between image and lidar timestamps of the same frame).

- Raw novatel stamps on 2018 drives are arrival times, up to 180 ms late; `SnowblindDataset` recomputes poses on a regular 20 Hz clock when `raw_poses` is present; tables in the R2 shards still hold the old poses.

Measured rates (drive 0027 / sequence 0070):

- CADC labeled: image and novatel exactly 0.300000 s (3.333 Hz), lidar median 0.299926 s;
  100 frames over 29.7 s.
- CADC raw: images 0.1000 s (10 Hz), lidar median 0.100196 s, 543 image / 542 lidar frames over
  54.2 s; `novatel` ~20 Hz.
- CADC-clear labeled 0070: 0.100000 s (10 Hz), 100 frames over 9.9 s; lidar median 0.100196 s.
- CADC-clear raw 0070: images 0.1000 s (10 Hz), lidar 0.100196 s, 542 image / 541 lidar frames
  over 54.2 s; `novatel` ~21.8 Hz.

`3d_ann.json` has no timestamps and no frame indices: entry `i` corresponds to labeled frame `i`
(`labeled/*/data/<i:010d>.*`).

### Raw-to-labeled alignment (measured)

- CADC labeled frame `i` has **exactly** the timestamp (max abs offset 0.000000 ms) of raw
  `image_00` frame `2 + 3*i`, raw `lidar_points` frame `2 + 3*i`, and raw
  `lidar_points_corrected` frame `3*i`. Thus labeled frames are every third raw frame starting at
  raw image index 2 (raw frames 0-1 and 300+ are raw-only; raw lasts 54 s, labeled 30 s).
- CADC labeled/lidar timestamps equal the matching raw/corrected lidar timestamp exactly; image
  vs lidar within a frame differs by at most 1.193 ms (mean 0.751 ms).
- CADC labeled novatel timestamps are resampled to exact 0.3 s spacing; nearest raw novatel row
  differs by at most 17.6 ms (raw is ~20 Hz). Values are not identical (see Novatel below).
- CADC-clear 0070: labeled frame `j` equals raw `image_00` frame `116 + j` exactly (0.000 ms);
  labeled lidar equals raw `lidar_points_corrected` frame `113 + j` exactly (0.000 ms, and point
  arrays are byte-for-byte equivalent) and raw `lidar_points` frame `115 + j`. Labeled novatel
  timestamps are exact 0.1 s; nearest raw novatel row is within 45.5 ms.

## Lidar

- Files are raw little-endian `float32` arrays, 4 values per point: `x, y, z, intensity`.
- Coordinates in metres in the **lidar frame**: `x` forward, `y` left, `z` up, origin at the
  sensor (ground is around `z = -2.2 m`). `intensity` is in `[0, 1]` (values are k/255).
- Typical frame has ~49k points (0027 labeled median 49,444, range 48,804-52,951; 0027 raw
  median 49,855; 0070 labeled median 48,740; 0070 raw median 49,228).
- `raw/lidar_points` is the uncorrected scan; `raw/lidar_points_corrected` is motion-corrected.
  `labeled/lidar_points` equals `raw/lidar_points_corrected` at the matching timestamp
  (verified identical for both datasets), not `raw/lidar_points`. Use corrected for both.

```python
import numpy as np
pts = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 4)  # [x, y, z, intensity]
```

## Cameras

- 8 cameras, folders `image_00` .. `image_07`, RGB PNG, 1280x1024, file type `.png`.
- Labeled images are undistorted/rectified (no black border); project with the camera matrix
  alone. Raw images are **distorted** fisheye images with a black circular vignette; project with
  the plumb_bob distortion coefficients (verified against box projections on both labeled and raw
  CADC and CADC-clear frames).
- Calibration `camera_name` labels: `00 camera_F`, `01 camera_FR`, `02 camera_RF`,
  `03 camera_RB`, `04 camera_B`, `05 camera_LB`, `06 camera_LF`, `07 camera_FL`.
- Per-camera intrinsics (identical in CADC and CADC-clear), `fx, skew, cx / fy, cy` and
  distortion coefficient count:

```
00 camera_F : fx 653.956, skew -0.236, cx 653.221 / fy 655.540, cy 508.733, 5 coeffs
01 camera_FR: fx 659.539, skew -0.391, cx 640.585 / fy 660.928, cy 490.646, 5 coeffs
02 camera_RF: fx 655.506, skew  0.565, cx 647.867 / fy 657.637, cy 511.786, 5 coeffs
03 camera_RB: fx 653.014, skew -0.530, cx 642.588 / fy 654.156, cy 519.566, 5 coeffs
04 camera_B : fx 659.901, skew  0.000, cx 639.839 / fy 660.843, cy 505.714, 4 coeffs
05 camera_LB: fx 657.473, skew -0.413, cx 660.315 / fy 659.829, cy 513.577, 5 coeffs
06 camera_LF: fx 662.426, skew  0.000, cx 645.692 / fy 663.459, cy 519.758, 4 coeffs
07 camera_FL: fx 655.401, skew -0.433, cx 630.296 / fy 657.186, cy 513.826, 5 coeffs
```

Each `<cam>.yaml` has `image_width`, `image_height`, `camera_name`, `camera_matrix`
(`rows: 3, cols: 3, data: [fx, skew, cx, 0, fy, cy, 0, 0, 1]`, row-major), `distortion_model:
plumb_bob`, `distortion_coefficients` (`data: [k1, k2, p1, p2, k3]`). Note `04.yaml` and `06.yaml`
list only 4 coefficients `[k1, k2, p1, p2]` (treat `k3 = 0`).

## Calibration and extrinsics

Layout: `calib/{00..07}.yaml`, `calib/extrinsics.yaml`, `calib/README.txt` inside the date folder
for both datasets (CADC: `<date>/calib`, CADC-clear: `<date>/calib`).

`extrinsics.yaml` is a map of 4x4 row-major matrices in metres. Convention (cadc_devkit README):
`T_A_B` maps points from frame B to frame A, i.e. `p_A = T_A_B @ p_B`; to project lidar points
into camera `i`, in the devkit's naming:

```python
T_CAM_LIDAR = np.linalg.inv(extrinsics[f'T_LIDAR_CAM0{i}'])
T_IMG_LIDAR = K @ T_CAM_LIDAR          # K is the 3x3 camera_matrix
```

Keys and graphs:

- `T_BASELINK_LIDAR`: lidar -> vehicle baselink (lidar mounted above/forward: translation
  ~(1.037, 0, 1.927) m).
- `T_LIDAR_GPSIMU`: GPS/IMU -> lidar.
- Anchors: `T_LIDAR_00CAMERA`, `T_LIDAR_02CAMERA`, `T_LIDAR_06CAMERA` (camera -> lidar), plus
  `T_00CAMERA_00IMU`, `T_03CAMERA_03IMU` (IMU -> camera).
- Camera chain: `T_00CAMERA_01CAMERA`, `T_01CAMERA_02CAMERA`, `T_02CAMERA_03CAMERA`,
  `T_03CAMERA_04CAMERA`, `T_04CAMERA_05CAMERA`, `T_05CAMERA_06CAMERA`,
  `T_06CAMERA_07CAMERA`, `T_07CAMERA_00CAMERA`.
- Direct per-camera transforms used by the devkit: `T_LIDAR_CAM00` .. `T_LIDAR_CAM07`
  (camera -> lidar). Projection tests confirm these align boxes with images.

Two calibration caveats: (1) composing the chain from the anchor contains a second, slightly
different estimate of each `T_LIDAR_CAMxx` — rotations differ by 0.49-2.79 deg and translations by
0.04-0.31 m; use the direct `T_LIDAR_CAMxx` (devkit behaviour). (2) CADC and CADC-clear
`extrinsics.yaml` are identical except `T_LIDAR_CAM00` (they differ by 1.58 deg and ~0.31 m), so
load each dataset's own calib file.

## Novatel GPS/INS

Two forms exist in each dataset:

- `labeled/novatel` (and CADC `raw/novatel_rtk`): 15 whitespace-separated values per
  `data/*.txt`, described by `dataformat.txt`: latitude deg, longitude deg, altitude m (MSL),
  undulation m, latitude_std m, longitude_std m, altitude_std m, roll deg, pitch deg, azimuth deg,
  roll_std deg, pitch_std deg, azimuth_std deg, ins_status, position_type. Ellipsoidal height =
  altitude + undulation. Convert to ENU with the devkit recipe: UTM east/north from lat/lon, origin
  = first row, yaw = -azimuth (rad), `T_locallevel_body` RPY matrix as in
  `convert_novatel_to_pose.py`. `labeled/novatel` rows exist for every labeled frame (3.33 Hz in
  CADC, 10 Hz in CADC-clear) and look post-processed (Inertial Explorer).
- `raw/novatel`: 23 fields = the same 15 plus `extended_status`, `seconds_since_update` (s),
  `north_velocity` (m/s), `east_velocity` (m/s), `up_velocity` (m/s), and the three velocity
  standard deviations (m/s). Raw rows are ~20 Hz and do not have identical values to the nearest
  labeled row (e.g. CADC 0027 altitude 325.25 m raw vs 329.26 m labeled, lat/lon ~1e-5 deg apart;
  clear 0070 altitude 325.98 vs 326.41 m). Pick one source consistently for poses/origin.

Other raw Novatel folders: `novatel_bestpos` (22 fields: lat/lon/alt/undulation, stds,
solution_status, position_type, datum/stn ids, ages, satellite counts), `novatel_imu` (6 values
per row: pitch/roll/yaw rate in rad/sample and x/y/z accel in m/s/sample, CORRIMUDATA),
`novatel_inscov` (33 covariance entries).

## 3d_ann.json schema

Top-level JSON array, one element per labeled frame index. Each element:

```json
{
  "cuboids": [
    {
      "uuid": "b5e2adb9-b533-406a-948c-71f162fe8bf0",
      "label": "Car",
      "position": {"x": -9.81239836043143, "y": -0.016913415534196286, "z": -1.511798952876817},
      "dimensions": {"x": 1.808, "y": 4.786, "z": 1.606},
      "yaw": -0.04648713892357376,
      "stationary": false,
      "camera_used": null,
      "attributes": {"state": "Stopped"},
      "points_count": 326
    }
  ]
}
```

- `cuboids`: list of objects; the only top-level key.
- `uuid`: string track id, persistent across frames in a sequence. CADC uses UUID strings; CADC-clear
  uses `"<date>/<seq>-<n>"` (e.g. `"2018_04_02/0070-2"`).
- `label`: string. `position`: object `{x, y, z}` floats, box centre in the lidar frame (metres).
- `dimensions`: object `{x, y, z}` floats: `x` = width (lateral), `y` = length (along yaw/heading),
  `z` = height, metres. (Devkit maps width = dimensions.x, length = dimensions.y.)
- `yaw`: float radians, rotation about lidar z; devkit builds `R.from_euler('z', yaw)` and places
  the box local x axis along the length.
- `stationary`: bool; `camera_used`: int or null (CADC: null or 0-7; CADC-clear: -1 or 0).
- `attributes`: object. CADC: Car `{"state": "Parked"|"Stopped"|"Moving"}`, Truck same `state` plus
  `truck_type` (`Pickup_Truck`, `Semi_Truck`, `Snowplow_Truck`), Pedestrian `{"age": "Adult"}`.
  CADC-clear: always `{}`.
- `points_count`: int, lidar points in the box (0..~1700 observed).

CADC-clear train sequences store **all** labeled frame entries; unannotated frames are
`{"cuboids": []}`. In 0070 only indices 0, 10, 20, ..., 90 have cuboids (10 of 100; "labeled
every 10th frame"); val sequences are documented as fully labeled. Sensor data folders still hold
all 100 labeled frames at 10 Hz.

Label strings actually seen in the two downloaded `3d_ann.json` files: `Car`, `Pedestrian`,
`Truck` (also written to `tests/fixtures/label_strings.txt`). The devkit route-stats CSV lists the
full dataset vocabulary across 75 drives: `Car`, `Truck`, `Bus`, `Bicycle`, `Horse_and_Buggy`,
`Pedestrian`, `Pedestrian_With_Object`, `Animals`, `Garbage_Containers_on_Wheels`,
`Traffic_Guidance_Objects`.

## Contradictions with the plan

No handoff fact was contradicted: CADC labeled is 3.33 Hz with 100 frames in 0027 (route stats:
50-100 across drives), 8 cameras 1280x1024 PNG, labeled images undistorted and raw distorted,
VLP-32C-style 32-beam point counts (~49k points/frame), Novatel GPS/INS, UUID tracks; CADC raw is
10 Hz and labeled frames are an exact every-third-frame subset of raw; CADC-clear 0070 train
annotates every 10th labeled frame (10 of 100), and the sequence is at 10 Hz.

Clarifications and traps that later units must not miss:

- "CADC-clear resampled to 10/5/3.3/2.5/2 Hz": observed sequence 0070 is 10 Hz in both raw and
  labeled. Its paired CADC drive 0027 is 3.33 Hz. Other CADC-clear sequences were not downloaded,
  so the full rate list is unverified here.
- CADC-clear "labeled every 10th frame" refers to `3d_ann.json` annotations; the labeled sensor
  folders contain all 100 frames at 10 Hz, and unannotated entries are `{"cuboids": []}`.
- CADC-clear `raw` and `labeled` both have `lidar_points`; `labeled/lidar_points` is identical to
  `raw/lidar_points_corrected` (not to `raw/lidar_points`). CADC behaves the same way.
- Labeled and raw Novatel files are different products (15 vs 23 fields; post-processed vs live)
  and disagree by metres in altitude; raw novatel is ~20 Hz, not one row per frame.
- Extrinsics contain two inconsistent sets (direct `T_LIDAR_CAMxx` vs chained anchor transforms)
  and CADC/CADC-clear differ in `T_LIDAR_CAM00`; cameras 04 and 06 have 4 distortion coefficients.
- Info-ZIP `unzip` rejects CADC `raw.zip` as a possible zip bomb unless the detection env var is
  set.
- Raw sensor folders have unequal frame counts and independent filename indices; always align raw
  frames by timestamp.

## Fixture notes (tests/fixtures, 15 MB total)

- Layout mirrors the real datasets: `cadc/2019_02_27/{calib,0027/{3d_ann.json,labeled,raw}}` and
  `cadc_clear/2018_04_02/{calib,0070/{3d_ann.json,labeled,raw}}`, plus `label_strings.txt`.
- CADC fixture: labeled frames 74-76 (originally) renumbered 0-2; raw window 223-231 renumbered
  0-8 (labeled frames map to raw 1, 4, 7 by exact timestamp). CADC-clear fixture: labeled frames
  0-10 (frames 0 and 10 annotated, 1-9 empty cuboids); raw window 114-128 renumbered 0-14 (labeled
  frames map to raw 2-12). Novatel rows cover the fixture windows (3+ labeled fixes each).
- Images are PNG, resized 1280x1024 -> 480x384 (scale 0.375 exactly; scale intrinsics by 0.375
  for fixture pixel checks). Calibration YAMLs are untouched full-resolution originals.
- Lidar `.bin` files keep float32 x4 format and are truncated to the first 3,000 points (48,000
  bytes); labeled/lidar_points, raw/lidar_points and raw/lidar_points_corrected are present.
- Only `image_00`, `lidar_points[_corrected]`, `novatel` and `dataformat.txt` are included in
  fixtures; other camera/report/sensor folders are omitted.

## Splits

`configs/data/splits/pairs_v1.yaml` is generated by `scripts/data/make_splits.py`
(`pixi run -e data python scripts/data/make_splits.py --poses-root <root>`), which fetches the
devkit route stats and `sequence_pairs.yaml` and reads per-drive GPS from the `raw_poses` shard
tables. It has a top-level `pairs:` list with `{cadc_drive, clear_sequences, block, date,
snowfall_level, snowfall, road_snow_cover, split}`; `snowblind/data/splits.py`
(`load_split_entries`) reads it for both datasets.

A snowy CADC drive and its CADC-clear partner(s) share one split. Drives whose consecutive GPS
gap (same date, previous released drive's last fix to this drive's first fix) is <= 100 m share
a block, and whole blocks are assigned by a seeded search to 45 train / 10 val / 20 test entries,
balanced per (split, snowfall level) and per (split, date). Snowfall bins follow the CADC paper
text describing Fig. 14: Light 25-249 (1), Medium 250-499 (2), Heavy 500-749 (3), Extreme
750-1500 (4); `road_snow_cover` is the devkit string. `2019_02_27/0004` has no CADC-clear
partner (`clear_sequences: []`) and its block is forced to train; `2019_02_27/0076` is paired
with two half-length sequences, `2018_03_21/0053` and `2018_03_21/0066`. CADC-clear's own
`snowfall_level` and `road_snow_cover` are `None`; `load_split_entries("cadc_clear")` fills
`paired_snowfall_level` and `paired_road_snow_cover` from the snowy drive. Shard
`drives.parquet` tables may hold an older split, so `SnowblindDataset` overwrites drive metadata
from the split file on load.

## Working set shards

One uncompressed tar per drive and part on the private R2 bucket; `drive_id` keeps its slash, so
keys nest by date. Parts are `labeled` (lidar, 8 cameras as JPEG, all three tables), `raw_lidar`
(raw-frame motion-corrected lidar, tables, no images) and `raw_poses` (raw Novatel poses as
Parquet, no images). Raw images are never stored.

R2 keys:

- Shard: `snowblind/v1/{dataset}/{part}/{drive_id}.tar`
  (e.g. `snowblind/v1/cadc/labeled/2019_02_27/0027.tar`).
- Per-shard manifest (completion marker for resumable ingest):
  `snowblind/v1/manifest/{dataset}/{part}/{drive_id}.json`.
- Merged manifest: `snowblind/v1/manifest.jsonl`, one compact JSON line per shard (written by
  `scripts/data/ingest.py --merge-manifest`; object stores have no atomic append).

Tar members use dataset-root-relative paths, so unpacking into a dataset root drops the shard
beside the other drives and tables under `_records/`. Concretely, for drive
`cadc/2019_02_27/0027`:

- `cadc/2019_02_27/0027/labeled/lidar_points/data/<i:010d>.bin` — float32 x4 lidar, byte-identical
  to the source (labeled shard).
- `cadc/2019_02_27/0027/labeled/image_XX/data/<i:010d>.jpg` — 8 cameras, JPEG quality 90, long
  side 1024 px (the 1280x1024 source becomes 1024x819); listed as `.jpg` paths in
  `frames.parquet`. Only files that exist in the source tree are packed; missing camera folders
  are left as paths without files.
- `cadc/2019_02_27/0027/raw/lidar_points_corrected/data/<i:010d>.bin` — raw_lidar shard; its
  `frames.parquet` has empty `camera_paths`.
- `_records/{dataset}/{drive_id}/{part}/drives.parquet`, `frames.parquet`, `boxes.parquet` —
  the record tables (`records.py` schema). `raw_poses` has `drives.parquet` and `poses.parquet`
  instead of frames/boxes.
- `_records/{dataset}/{drive_id}/{part}/manifest.json` — last member of the tar.

`poses.parquet` schema (one row per raw `raw/novatel` row, timestamp from its `timestamps.txt`):
`timestamp_ns int64`, `lat`, `lon`, `altitude` (MSL), `undulation`, `roll`, `pitch`, `azimuth`
(float64 degrees), `ins_status int32`, `position_type int32`, `T_enu_imu` and `T_enu_lidar`
(float64[16], row-major 4x4). Poses use the drive's `enu_origin` from `drives.parquet` and its
`calib.T_imu_lidar`.

Manifest JSON:

```json
{
  "version": 1,
  "dataset": "cadc",
  "drive_id": "2019_02_27/0027",
  "part": "labeled",
  "tar_key": "snowblind/v1/cadc/labeled/2019_02_27/0027.tar",
  "records_dir": "_records/cadc/2019_02_27/0027/labeled",
  "tables": ["drives.parquet", "frames.parquet", "boxes.parquet"],
  "members": [{"path": "cadc/.../0000000000.bin", "size": 48000, "sha256": "..."}]
}
```

`members` lists every tar member except the manifest itself, with byte size and sha256. The R2
per-shard manifest object is this JSON plus `tar_size` and `tar_sha256` of the whole tar; the
merged `manifest.jsonl` lines drop `members` and add `manifest_key` and `member_count`.

Cheap dataset reads: an unpacked shard is read from `records_dir` tables alone (`records.py`
`read_tables`); frame `lidar_path`/`camera_paths` resolve under the same dataset root. Tar
members are table-first and the tar is uncompressed, so a consumer can also seek straight to the
tables. `unpack_shard(..., verify=True)` checks member set, sizes and sha256 against the manifest.

Ingest always extracts `raw/novatel/` into the temp tree (range fetch for CADC, streaming
`raw.tar.zst` for CADC-clear) even for a labeled-only run, and raises if it is missing, so the
labeled, raw_lidar and raw_poses shards of a drive share the same raw-Novatel origin and poses.
