# Snowblind
Snowblind is a learned technique to flag when the autonomous driving perception stack is no longer reliable due to heavy snow conditions. 

## Can a self driving stack tell when snow is breaking it?

Self driving stacks get worse in snow, and they rarely know it. Snowblind runs a standard detect, track and predict stack on real snowy drives from CADC, labels every frame as failing or not failing using the stack's own outputs, and then tests whether we can predict those failures ahead of time. 

We compare two kinds of safety predictors: a VLM that looks at the cameras, and a small network that reads embeddings from inside the stack.

Our main questions:

1. Which module loses reliability first as snow gets heavier: detection, tracking or forecasting?
2. Can a VLM looking at the cameras tell when the stack is failing?
3. Does a predictor that reads the stack's own embeddings do better, and does a VLM help it?
4. Do the answers still hold for a stack that was also trained on snow?

## How it works

### The driving stack and the failure label

The stack runs unchanged. For each moving agent we check two things: did the detector miss it, and is its forecast error (ADE or FDE) too high? A frame counts as failing when too many of its moving agents fail. No hand labelling is needed.

![The driving stack and how each frame gets a failure label](docs/figures/stack_and_failure_label.png)

### Safety predictors

**VLM judge.** A VLM sees the camera images for one frame and says whether the stack is failing, with a confidence.

![The VLM judge](docs/figures/vlm_judge.png)

**Embedding predictor.** A small network reads the embeddings from detect, track and predict, and outputs the chance that the frame is failing. A VLM can optionally help, either as a teacher during training or as a live input.

![The embedding based safety predictor](docs/figures/embedding_predictor.png)

## Data

| Source | What it has | How we use it |
|---|---|---|
| CADC | 75 Waterloo winter drives, 8 cameras, 32 beam lidar, 3D boxes with track IDs, GPS poses, snowfall level per drive | Main test set (snowy drives) |
| CADC+ | Clear winter drives paired with each snowy CADC drive | Fine tuning the stack, and the clear weather reference |
| OpenStreetMap | Road level vector map | Road map for the forecaster, placed into each drive with CADC's GPS poses |
| K-Radar | Another adverse weather dataset | Checking that results generalize |

We split train and test by drive, never by frame, and report results per snowfall level.

## Default stack

* **Detect:** BEVFusion (lidar and camera)
* **Track:** MCTrack
* **Predict:** DONUT

We start from pretrained checkpoints and fine tune on CADC+. Every stage is swappable, so trying another detector, tracker, forecaster or VLM should only mean writing one adapter and one config file.

## Repo layout

```
snow-blind/
├── pixi.toml                          # environments and tasks
├── configs/
│   ├── data/
│   ├── detector/
│   ├── tracker/
│   ├── forecaster/
│   ├── vlm/
│   └── safety_predictor/
├── snowblind/
│   ├── run_detect_track_predict.py    # start here: runs the chains, lists every model
│   ├── run_one_stage.py               # runs a single detect, track or predict stage
│   ├── data/                          # CADC and CADC+ loaders, OpenStreetMap to lane adapter
│   ├── detect/                        # Detector interface and adapters (BEVFusion, ...)
│   ├── track/                         # Tracker interface and adapters (MCTrack, ...)
│   ├── predict/                       # Forecaster interface and adapters (DONUT, SIMPL, ...)
│   ├── vlm/                           # shared VLM loading
│   ├── failure_labels/                # ground truth: is this frame failing?
│   ├── safety_core/                   # SafetyPredictor interface, registry, eval metrics
│   ├── safety_predictors/             # our methods
│   │   ├── embedding/                 # default: small network on stack embeddings
│   │   ├── embedding_vlm_teacher/     # VLM as a teacher during training only
│   │   ├── embedding_vlm_input/       # VLM as a live input
│   │   └── vlm_judge_finetuned/       # LoRA fine tuned VLM judge
│   └── baseline_safety_predictors/    # methods from other work
│       ├── snow_amount/               # B1: snowfall level
│       ├── weather_classifier/        # B2: snow or no snow classifier
│       ├── module_confidence/         # B3: detection scores, points per box, forecast spread
│       ├── classic_uncertainty/       # B4: ensembles and MC dropout
│       ├── box_stability/             # B5: label free performance estimates
│       └── prompted_vlm/              # B6: VLM with no training
├── third_party/                       # upstream code as git submodules
├── docs/figures/                      # diagrams for this README
└── scripts/                           # data download, checks, evaluation, videos
```

### How the pieces fit together

Each stage (detect, track, predict) has a small interface, and each model is an adapter behind it (strategy pattern). The config picks which adapter to use by name.

Stages talk to each other through files on disk. The detector writes boxes, scores and embeddings for every frame, the tracker reads those and writes tracks, and so on. This means swapping the tracker never reruns the detector, and each stage can run in its own pixi environment.

All safety predictors, ours and the baselines, share the same `SafetyPredictor` interface, so one evaluation script scores them all side by side.

## Setup

We use [pixi](https://pixi.sh) to manage environments. The detector, the forecaster and the VLMs need different dependencies, so each has its own environment.

```bash
pixi install
pixi run pipeline configs/pipeline/compare.yaml
```

The pipeline config lists the detectors, trackers and forecasters to combine, and `snowblind/run_detect_track_predict.py` runs every combination. Results go to `runs/<stage>/<chain>/`, for example `runs/predict/lidar+mctrack+donut/`.

```bash
# only one chain
pixi run pipeline configs/pipeline/compare.yaml --detect lidar --predict donut
# show the commands without running them
pixi run pipeline configs/pipeline/compare.yaml --dry-run
```

Finished drives are skipped. After changing a stage config or adapter, pass `--force` or give the option a new name in the pipeline config.

To add a model, write its adapter, add it to `REGISTRY` in `snowblind/run_detect_track_predict.py`, add a config file with the same name, and list it in the pipeline config.

## Evaluation

* AUROC and AUPRC for predicting failing frames
* False alarm rate when 90% of failures are caught
* Calibration (ECE)
* All of the above per snowfall level

## Status

We are setting up the detect, track and predict pipeline first. The VLM, safety predictor and baseline folders are stubs for now.

| Part | Status |
|---|---|
| CADC and CADC+ loaders | Planned |
| OpenStreetMap road map | Planned |
| Detect (BEVFusion) | Planned |
| Track (MCTrack) | Planned |
| Predict (DONUT) | Planned |
| Failure labels | Planned |
| Safety predictors and baselines | Stub |
