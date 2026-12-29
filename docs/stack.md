# Stack and third-party pins

All third-party code lives in `third_party/` as git submodules, pinned in the
repo index. Run `pixi run patch-third-party` after checkout or submodule update
to apply local compatibility patches.

| Submodule | Upstream | Pin | Notes |
| --- | --- | --- | --- |
| `third_party/mmdetection3d` | open-mmlab/mmdetection3d | `fe25f7a51d36e3702f961e198894580d83c4387b` (tag `v1.4.0`) | BEVFusion lives under `projects/BEVFusion`. |
| `third_party/MCTrack` | megvii-research/MCTrack | `a648ee2763ea351a77ddb5232ca00d848d0e46c9` | Imports cleanly on Python 3.11 / numpy 1.26; three local patches (below). |
| `third_party/DONUT` | MKnoche/DONUT | `962c05a15a82bff5ea47541e9fb3842c782b2a1c` | Used by the prediction stage. |
| `third_party/SIMPL` | HKUST-Aerial-Robotics/SIMPL | `2a33314c92f42feee2b1b1b863f394672cd23eca` | Patched for Python 3.12+ (see below). |

## Patches

- `third_party/patches/simpl-gcd.patch`: replaces `from fractions import gcd`
  with `from math import gcd` in `third_party/SIMPL/simpl/simpl.py`.
- `third_party/patches/mctrack-dt.patch`: passes the real time since the previous frame (`dt`) through `BBox`/`Trajectory`/`Base3DTracker` instead of MCTrack's hardcoded 0.5 s step for backward prediction and Kalman predict/update.
- `third_party/patches/mctrack-matching-category.patch`: fixes per-category matching in `cost_calculate_general` to compare against `trk` instead of `trajs[0]`.
- `third_party/patches/mctrack-yaw.patch`: fixes `norm_radian` (it subtracted pi instead of 2 pi, reversing headings for half the compass), wraps the yaw Kalman innovation, and makes yaw a heading-only observation.
- `pixi run patch-third-party` applies every patch idempotently: `git apply
  --check` then apply, or skip when `git apply --reverse --check` succeeds.

## Pixi features and environments

The workspace has a `base` feature (shared Python/data/cloud dependencies plus
an editable install of `snowblind` through the root `pyproject.toml`) and four
stage features:

| Environment | Features | Python | Purpose |
| --- | --- | --- | --- |
| `data` | `base`, `data` | 3.11 | Data ingestion, shards, tests. |
| `track` | `base`, `track` | 3.11 | MCTrack on CPU; no torch. `PYTHONPATH` includes `third_party/MCTrack`. |
| `detect` | `base`, `detect` | 3.10 | BEVFusion detection; `PYTHONPATH` built by mmdet3d. `linux-64` only. |
| `predict` | `base`, `predict` | 3.11 | DONUT/SIMPL prediction. `PYTHONPATH` includes `third_party/DONUT` and `third_party/SIMPL`. |

Notable pins and setup:

- `pyproj` lives in `base` so both `data` and `detect` can import the shared geometry/data modules.
- `track` pins `numpy 1.26.*` for numba/nuscenes-devkit/MCTrack compatibility and
  installs `nuscenes-devkit` from PyPI.
- `detect` takes `pytorch 2.1.2`, `torchvision 0.16.2` and `pytorch-cuda 12.1`
  from the `pytorch` channel (with `nvidia` + flexible priority) so torch is
  present when building the editable `mmdet3d` package with
  `no-build-isolation`. It pins `numpy 1.26.*` and `setuptools <81` (torch 2.1
  still imports `pkg_resources`). `mmcv 2.1.0` is the prebuilt wheel from
  `https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html` via
  `find-links`; `mmdet 3.2.0` comes from PyPI. The conda toolchain is pinned to
  gcc/g++ 12 via `gcc_linux-64`/`gxx_linux-64`, with `CUDA_HOME=$CONDA_PREFIX`,
  `CC`/`CXX`, `CPATH` and `LIBRARY_PATH` activated for CUDA builds. `cuda-nvcc`,
  `cuda-cudart-dev`, `cuda-nvrtc-dev` plus matching `libcublas-dev`,
  `libcusparse-dev`, `libcusolver-dev`, `libcufft-dev` and `libcurand-dev`
  provide the 12.1 headers/compiler; `pip` is included for local tooling.
- `detect` task `build-bevfusion-ops` runs `python projects/BEVFusion/setup.py
  build_ext --inplace` in `third_party/mmdetection3d` (setuptools' `develop`
  delegates to `pip install -e .`, which would install the root mmdet3d package
  instead of compiling the ops).
- `predict` pins torch `2.5.0+cu124` from `https://download.pytorch.org/whl/cu124`
  and gets `torch-scatter 2.1.2` / `torch-cluster 1.6.3` wheels from
  `https://data.pyg.org/whl/torch-2.5.0+cu124.html` (`find-links`), plus
  `torch-geometric 2.6.1`, `lightning 2.5.*` and `av2 0.3.5`. It uses
  `index-strategy = "unsafe-best-match"` because the PyTorch index shadows some
  PyPI packages (for example `requests`) with older versions.

The `detect` and `predict` environments are locked and solve locally; their GPU
builds and runtime imports are verified on the VM.

## MCTrack oracle check

GT oracle detections (`detect --oracle` -> `track` with `configs/tracker/mctrack.yaml`,
run `oracle_gt`) on the four dev drives that have local raw data. MOTA is from
motmetrics with a 2 m BEV centre-distance threshold; frames without GT boxes are
skipped (CADC-clear train 0070 annotates every 10th labeled frame).

| Drive | Frames | GT objects | MOTA | ID switches | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cadc 2018_03_06/0001 | 100 | 20823 | 100.0% | 0 | 7 | 0 |
| cadc 2019_02_27/0027 | 100 | 7337 | 99.9% | 0 | 8 | 0 |
| cadc_clear 2018_03_05/0025 | 60 | 4930 | 98.0% | 2 | 32 | 67 |
| cadc_clear 2018_04_02/0070 | 10 | 497 | 99.2% | 3 | 0 | 1 |
| All | 270 | 33587 | 99.6% | 5 | 47 | 68 |

The adapter passes the real time since the previous frame to MCTrack for backward
prediction and Kalman predict/update, replacing its hardcoded 0.5 s step.
Measured with a one-off `track_mota.py` check, since removed.
(the VM run of oracle detections -> MCTrack is named `mctrack_oracle`; `track/oracle_gt` holds GT tracks).

## GPU VM bring-up (2026-12-17, RTX 3090)

Rented one Vast.ai instance for the dev-subset GPU run: offer 29430947 ->
instance 66382626, 1x RTX 3090 24 GB, $0.2567/hr including 150 GB disk
(host 25746, driver 615.71.09 / `cuda_max_good` 13.4, reliability 0.992,
`inet_down` 902 Mbps, label `snowblind-gpu-20261217`, image
`vastai/base-image:cuda-13.0.3-auto`). Created 08:17:44Z, `running`
08:21:30Z (3m46s boot: image pull + container build), destroyed 09:30:58Z
(1h13m lifetime, ~$0.31).

Bring-up steps and measured timings (UTC):

1. 08:22: SSH with a temporary Vast key; checked `nvidia-smi` (RTX 3090,
   24576 MiB) and torch CUDA in the `detect` and `predict` envs.
2. R2 speed check: single curl stream 21.5 MB/s in the first 8 s; four
   concurrent streams 27.9-32.5 MB/s each (~122 MB/s aggregate). `pull.py`
   later measured 93.5 MB/s (0025) and 90.7 MB/s (cadc 0001+0027) overall
   with 4 workers, so the host was kept.
3. 08:23: rsynced the working tree (165 MB, 27 s) to `/root/snow-blind`
   (excluding `.env`, `runs/`, `.pixi/`, `__pycache__/`,
   `third_party/*/build/`) and scp'd `.env` to `/root/snowblind.env`
   (mode 600).
4. Ran `bash scripts/vm/bootstrap.sh --from-local /root/snow-blind
   --repo-dir /root/snow-blind --env-file /root/snowblind.env
   --envs detect,predict,track --ckpts --dataset cadc --split test
   --drives 2018_03_06/0001,2019_02_27/0027 --pull
   cadc_clear:val:2018_03_05/0025 --pull cadc_clear:train:2018_04_02/0070`.
   Phases: repo 0 s; envs 230 s (data 7 s, detect 189 s, predict 31 s,
   track 3 s); BEVFusion ops build 66 s; checkpoints 8 s (4 files, 279 MB
   from R2 `snowblind/ckpt/`); pull 0025 6.6 s (536 MB, 93.5 MB/s).
5. R2 had no `cadc_clear/2018_04_02/0070` shards yet (full ingest was
   still running). Packed the three shards locally from the existing
   unpacked drive with `shards.pack_shard` (620 MB), scp'd them to the VM
   (58 s, ~10.6 MB/s) and unpacked them with `shards.unpack_shard`; `pull.py`
   then reports them as already unpacked. Pulled `cadc` 0001+0027 from R2
   in 14.9 s (1170 MB, 90.7 MB/s).
6. OSM: `overpass-api.de` returned 502 during the run. Fetched the four
   drive queries through the `maps.mail.ru` Overpass mirror (with retries)
   into `~/.cache/snowblind/osm/` and copied them to the VM; all OSM
   predict runs read that cache.
7. Re-ran `bootstrap.sh ... --skip-install` after the runs: exit 0 in 6 s
   (envs cached, ops 3 s, checkpoints present, all 12 shards skipped).

Bring-up to ready-to-run: ~15 min from create (3m46s boot, ~5m20s bootstrap
to 3 drives, ~3m20s for the 0070 shard transfer).

### Dev-subset runs

Four drives: cadc test `2018_03_06/0001` and `2019_02_27/0027`, cadc_clear
val `2018_03_05/0025`, cadc_clear train `2018_04_02/0070` (270 processed
frames; 0070 has 30 processed / 10 GT-annotated frames). All runs used
`snowblind/run_one_stage.py --root /root/snowblind-data` with
`VAST_INSTANCE_ID=66382626`, so every `meta.json` has `host: vast:66382626`.

Stage commands (one per stage):

- detect oracle: `pixi run -e data python -m snowblind.run_one_stage --stage detect --config configs/data/classes.yaml --oracle --force ...`
- detect models: `pixi run -e detect python -m snowblind.run_one_stage --stage detect --config configs/detector/{bevfusion_lc,bevfusion_l}.yaml ...`
- track: `pixi run -e track python -m snowblind.run_one_stage --stage track --config configs/tracker/mctrack.yaml --upstream runs/detect/<run> --run-name <run> ...`; GT tracks: same with `--oracle`.
- predict: `pixi run -e predict python -m snowblind.run_one_stage --stage predict --config configs/forecaster/{donut,simpl}.yaml --upstream runs/track/<run> --run-name <run> ...`; map-free uses copies of the config with `map.mode: map_free`.

Run matrix (all 4 drives each):

| Stage | Run names | Upstream |
| --- | --- | --- |
| detect | `oracle_gt`, `bevfusion_lc`, `bevfusion_l` | - |
| track | `oracle_gt` (GT tracks), `mctrack_lc`, `mctrack_l`, `mctrack_oracle` | detect `oracle_gt` / `bevfusion_lc` / `bevfusion_l` / `oracle_gt` |
| predict | `{donut,simpl}_{osm,nomap}` | track `mctrack_lc` |
| predict | `{donut,simpl}_{osm,nomap}_l` | track `mctrack_l` |
| predict | `{donut,simpl}_{osm,nomap}_oracledet` | track `mctrack_oracle` |
| predict | `{donut,simpl}_{osm,nomap}_gt` | track `oracle_gt` (GT tracks) |

The near-car snow filter (`drop_near_snow: true`) is on by default for lidar-only
(`configs/detector/bevfusion_l.yaml`). The baseline without it is
`configs/detector/filter_off/bevfusion_l.yaml` (saved runs in `runs/detect/filter_off`);
camera+lidar still keeps it off, and older `runs/detect/bevfusion_l` outputs predate it.

Timings (seconds per drive, order 0001 / 0027 / 0025 / 0070):

- detect oracle 1.10 / 0.33 / 0.43 / 0.29; `bevfusion_lc` 46.99 / 37.48 /
  28.73 / 16.98; `bevfusion_l` 22.92 / 18.16 / 15.71 / 9.81.
- track GT 0.96 / 0.28 / 0.40 / 0.20; `mctrack_lc` 51.97 / 17.69 / 36.65 /
  10.86; `mctrack_l` 70.19 / 21.56 / 44.37 / 12.97; `mctrack_oracle`
  1075.36 / 141.12 / ~145 / 8.57 (oracle detections are ~20k boxes on 0001).
- predict: donut 35-71 s per 100-frame drive (GT/oracle-det upstreams
  66-71 s, mctrack 35-46 s); simpl 16-116 s (GT/oracle-det 90-116 s on
  0001, mctrack 16-36 s); map-free 15-30% faster than OSM.

Checks:

- Detections exist for all 4 drives (rows lc 3425/2250/2044/1140, l
  4182/2424/2224/1242, oracle 20823/7337/4930/497).
- Box-convention gate 9: `tests/test_box_convention.py` 3 passed + 1
  skipped in `data` env locally; 4 passed in `detect` env on the VM (the
  real `LiDARInstance3DBoxes` comparison runs there).
- A one-off `detections_on_images.py` check (since removed) on `runs/detect/bevfusion_lc`
  wrote 6 PNGs (one per drive, 3 snowfall levels) under
  `runs/detect/bevfusion_lc/checks/`; visually checked: boxes project onto
  cars on the clear drive 0025 and the snowy 0027, and BEV boxes agree with GT.
- Detection AP (class-agnostic, BEV centre <= 2 m, vs `oracle_gt`
  detections; `snowblind/eval/metrics.py:detection_ap`):

| Drive | bevfusion_lc | bevfusion_l |
| --- | ---: | ---: |
| cadc_clear val 2018_03_05/0025 | 0.334 | 0.347 |
| cadc test 2019_02_27/0027 (snowy L2) | 0.258 | 0.267 |
| cadc test 2018_03_06/0001 (snowy L1) | 0.140 | 0.161 |
| cadc_clear train 2018_04_02/0070 | 0.197 | 0.202 |

- minADE@3s on cadc_clear val 0025 GT tracks (`metrics.min_ade`, linear
  interpolation of GT track centres, min over 6 modes per anchor/track):
  `donut_osm_gt` 0.117 m (2807 pairs), `donut_nomap_gt` 0.116 m (2807),
  `simpl_osm_gt` 0.132 m (2759), `simpl_nomap_gt` 0.230 m (1056). The
  map-free SIMPL runs forecast fewer tracks on 0025 (54 vs 172) because
  SIMPL's preprocess filters agents by distance to map points and the
  map-free dummy lane is far from the drive.
- `track_mota.py` (since removed) on `mctrack_oracle` reproduced the oracle table above
  (cadc 0001 100.0%, 0027 99.9% MOTA, 0 ID switches).

Outputs: `runs/` (2.3 GB, 92 `meta.json`) uploaded to R2 `snowblind/runs/`
(390 objects) and rsynced back to the laptop; instance destroyed.
