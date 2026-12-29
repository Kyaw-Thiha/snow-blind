# Zero-shot evaluation (full run)

> **Outdated (pre-2026-12-23):** numbers below were made before the 2026-12-23 fixes and need a rerun.
> - Tracking MOTA had no range limit while mAP is cut at 50 m (85% of snowy val boxes are farther than 50 m).
> - Tracked headings were reversed for about half the boxes, so every forecast from MCTrack tracks (not the `*_gt` runs) is too pessimistic.
> - Poses of 2018 drives were off by up to 1.8 m.
> - Clear "moving" agents included parked cars.
> - No number in the tables below has been changed.

Zero-shot evaluation of the pretrained detection, tracking and forecasting runs
against CADC ground truth on the ingested full data: all 75 CADC drives
(18 L1, 28 L2, 14 L3, 15 L4) and all 15 CADC-clear val sequences. All models use
their pretrained checkpoints as-is: no retraining and no thresholds or
hyperparameters tuned on the evaluation data.

Run command (on the GPU VM, `track` env for `motmetrics`):

```bash
pixi run -e track python scripts/eval/zero_shot.py --root /root/snowblind-data
```

Outputs: `runs/eval/zero_shot/summary.csv` (machine-readable) and
`runs/eval/zero_shot/report.md` (tables below).

## Coverage and missing runs

Completed on all 75 + 15 drives (both segments):
- detect: `bevfusion_lc`, `bevfusion_l`, `oracle_gt` (GT detections).
- track: `mctrack_lc`, `mctrack_l`, `oracle_gt` (GT tracks).
- predict: `donut_osm`, `donut_nomap`, `simpl_osm`, `simpl_nomap` (stack
  `bevfusion_lc` -> `mctrack_lc` -> forecaster, OSM map and map-free) and
  `simpl_osm_gt` (GT tracks -> SIMPL, OSM map).

Incomplete / not run (6 h Vast instance window; heavy oracle forecasting and
SIMPL OOM retries consumed the remaining time):
- track `mctrack_oracle` (GT detections -> MCTrack): 88/90 drives. Missing
  cadc `2019_02_27/0018` and `2019_02_27/0020` (47k and 54k oracle boxes;
  MCTrack did not finish them within the window). Its table has n=27 on L2
  and n=14 on L4 instead of 28 and 15.
- predict `_l` variants (`donut_osm_l`, `donut_nomap_l`, `simpl_osm_l`,
  `simpl_nomap_l`; upstream `mctrack_l`): not run.
- predict GT-detection oracle runs (upstream `mctrack_oracle`):
  `donut_osm_oracledet`, `donut_nomap_oracledet`, `simpl_osm_oracledet`,
  `simpl_nomap_oracledet`: not run (missing upstream tracks for two drives and
  no time).
- predict GT-track oracle runs (upstream `oracle_gt`): only `simpl_osm_gt` was
  completed; `donut_osm_gt`, `donut_nomap_gt`, `simpl_nomap_gt` were aborted
  and their partial folders removed.

The tables below contain only complete runs (full 90 drives, except
`mctrack_oracle` as noted), so no partial-drive rows are mixed in.

## Metric definitions

- Detection: BEV centre-distance AP for Car, Pedestrian, Truck, Bus and Bicycle
  at 0.5/1/2/4 m thresholds (nuScenes-style 101-point interpolation, averaged
  over the four thresholds), same-class one-to-one matching, objects within
  50 m of the ego. mAP averages classes that have GT in the group. Moving-agent
  recall is the class-agnostic fraction of moving GT boxes within 50 m with an
  unmatched detection within 2 m.
- Moving agent: same rule as the AV2 scenario export: a track is moving if any
  box is annotated `stationary=false`, otherwise if its observed speed exceeds
  0.5 m/s. CADC-clear `3d_ann.json` annotates every cuboid `stationary=false`,
  so on the clear reference every annotated agent counts as moving.
- Tracking: MOTA, IDF1, MOTP and ID switches from `motmetrics` with a 2 m BEV
  centre-distance threshold, accumulated per level across drives; frames with
  no GT boxes are skipped and there is no range filter.
- Forecasting: minADE6 and minFDE6 (best of six modes) at 3 s and 6 s, evaluated
  on the 10 Hz prediction grid against linearly interpolated GT tracks, for
  moving GT agents matched to a predicted track within 2 m at the anchor.
  The 6 s horizon is scored only where the GT track covers the full 6 s.
  Agents are anchor-track pairs.

## Sanity checks

- `oracle_gt` detection: AP 1.000 and moving recall 1.000 on every group.
- `oracle_gt` tracks: MOTA and IDF1 100%, 0 ID switches on every group.
- `mctrack_oracle` (GT detections through MCTrack): MOTA 99.6-99.9%, IDF1
  99.6-99.9% on snowy levels (97.8% / 97.9% on CADC-clear val); 0-107 ID
  switches per level. The tracker does not degrade intrinsically in snow.
- Forecasting on the complete stack is in the 0.65-1.02 m minADE6@3s range
  (single-digit metres as expected); GT-track oracle `simpl_osm_gt` is
  0.25-0.32 m minADE6@3s, consistent with sharp oracle histories.

## Detection

| Run | Group | Drives | Frames | Car | Pedestrian | Truck | Bus | Bicycle | mAP | Moving recall | Moving GT |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bevfusion_lc | L1 | 18 | 1717 | 0.533 | 0.818 | 0.262 | 0.648 | 0.002 | 0.453 | 0.848 | 19830 |
| bevfusion_lc | L2 | 28 | 2672 | 0.714 | 0.880 | 0.370 | 0.741 | 0.220 | 0.585 | 0.880 | 30316 |
| bevfusion_lc | L3 | 14 | 1265 | 0.664 | 0.843 | 0.303 | 0.712 | - | 0.630 | 0.843 | 14016 |
| bevfusion_lc | L4 | 15 | 1346 | 0.648 | 0.810 | 0.453 | 0.516 | - | 0.607 | 0.822 | 13013 |
| bevfusion_lc | clear | 15 | 867 | 0.814 | 0.867 | 0.621 | 0.407 | 0.053 | 0.553 | 0.857 | 16570 |
| bevfusion_l | L1 | 18 | 1717 | 0.565 | 0.840 | 0.282 | 0.606 | 0.001 | 0.459 | 0.857 | 19830 |
| bevfusion_l | L2 | 28 | 2672 | 0.696 | 0.891 | 0.371 | 0.766 | 0.196 | 0.584 | 0.856 | 30316 |
| bevfusion_l | L3 | 14 | 1265 | 0.672 | 0.868 | 0.320 | 0.704 | - | 0.641 | 0.809 | 14016 |
| bevfusion_l | L4 | 15 | 1346 | 0.633 | 0.815 | 0.493 | 0.569 | - | 0.628 | 0.755 | 13013 |
| bevfusion_l | clear | 15 | 867 | 0.837 | 0.873 | 0.599 | 0.423 | 0.038 | 0.554 | 0.883 | 16570 |
| oracle_gt | L1 | 18 | 1717 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 19830 |
| oracle_gt | L2 | 28 | 2672 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 30316 |
| oracle_gt | L3 | 14 | 1265 | 1.000 | 1.000 | 1.000 | 1.000 | - | 1.000 | 1.000 | 14016 |
| oracle_gt | L4 | 15 | 1346 | 1.000 | 1.000 | 1.000 | 1.000 | - | 1.000 | 1.000 | 13013 |
| oracle_gt | clear | 15 | 867 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 16570 |

## Tracking

| Run | Group | Drives | Objects | MOTA | IDF1 | MOTP | IDSW | FP | FN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mctrack_lc | L1 | 18 | 224426 | 11.2% | 24.5% | 0.296 | 793 | 8804 | 189800 |
| mctrack_lc | L2 | 28 | 277682 | 13.0% | 23.8% | 0.285 | 970 | 3677 | 236995 |
| mctrack_lc | L3 | 14 | 168493 | 11.0% | 20.4% | 0.291 | 533 | 1843 | 147644 |
| mctrack_lc | L4 | 15 | 159422 | 9.0% | 16.9% | 0.333 | 545 | 1540 | 143011 |
| mctrack_lc | clear | 15 | 45122 | 28.0% | 45.7% | 0.281 | 481 | 2116 | 29900 |
| mctrack_l | L1 | 18 | 224426 | 12.1% | 26.8% | 0.309 | 831 | 10701 | 185844 |
| mctrack_l | L2 | 28 | 277682 | 13.0% | 24.3% | 0.284 | 994 | 4492 | 235965 |
| mctrack_l | L3 | 14 | 168493 | 11.7% | 21.8% | 0.303 | 640 | 2363 | 145847 |
| mctrack_l | L4 | 15 | 159422 | 9.6% | 18.2% | 0.366 | 545 | 1684 | 141850 |
| mctrack_l | clear | 15 | 45122 | 28.9% | 47.2% | 0.291 | 492 | 2553 | 29050 |
| mctrack_oracle | L1 | 18 | 224426 | 99.8% | 99.8% | 0.025 | 5 | 209 | 319 |
| mctrack_oracle | L2 | 27 | 230385 | 99.6% | 99.6% | 0.017 | 79 | 272 | 659 |
| mctrack_oracle | L3 | 14 | 168493 | 99.9% | 99.9% | 0.011 | 2 | 93 | 83 |
| mctrack_oracle | L4 | 14 | 105130 | 99.8% | 99.9% | 0.010 | 0 | 46 | 117 |
| mctrack_oracle | clear | 15 | 45122 | 97.8% | 97.9% | 0.090 | 107 | 672 | 231 |
| oracle_gt | L1 | 18 | 224426 | 100.0% | 100.0% | 0.000 | 0 | 0 | 0 |
| oracle_gt | L2 | 28 | 277682 | 100.0% | 100.0% | 0.000 | 0 | 0 | 0 |
| oracle_gt | L3 | 14 | 168493 | 100.0% | 100.0% | 0.000 | 0 | 0 | 0 |
| oracle_gt | L4 | 15 | 159422 | 100.0% | 100.0% | 0.000 | 0 | 0 | 0 |
| oracle_gt | clear | 15 | 45122 | 100.0% | 100.0% | 0.000 | 0 | 0 | 0 |

## Forecasting

| Run | Group | Drives | I10 anchors | Forecast anchors | minADE6 3s | minFDE6 3s | Anchors 3s | Agents 3s | minADE6 6s | minFDE6 6s | Anchors 6s | Agents 6s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| donut_osm | L1 | 18 | 1591 | 1590 | 0.714 | 1.274 | 1334 | 14064 | 1.416 | 3.074 | 1150 | 11321 |
| donut_osm | L2 | 28 | 2476 | 2471 | 0.692 | 1.257 | 2177 | 22920 | 1.547 | 3.479 | 1882 | 18850 |
| donut_osm | L3 | 14 | 1167 | 1148 | 0.650 | 1.147 | 1017 | 10227 | 1.450 | 3.201 | 877 | 8324 |
| donut_osm | L4 | 15 | 1241 | 1220 | 0.825 | 1.487 | 1064 | 9210 | 1.784 | 3.927 | 914 | 7578 |
| donut_osm | clear | 15 | 767 | 765 | 0.884 | 1.546 | 630 | 10584 | 1.611 | 3.548 | 500 | 7518 |
| donut_nomap | L1 | 18 | 1591 | 1590 | 0.780 | 1.450 | 1334 | 14064 | 1.631 | 3.759 | 1150 | 11321 |
| donut_nomap | L2 | 28 | 2476 | 2471 | 0.788 | 1.524 | 2177 | 22920 | 1.869 | 4.370 | 1882 | 18850 |
| donut_nomap | L3 | 14 | 1167 | 1148 | 0.723 | 1.343 | 1017 | 10227 | 1.706 | 3.930 | 877 | 8324 |
| donut_nomap | L4 | 15 | 1241 | 1220 | 0.932 | 1.788 | 1064 | 9210 | 2.136 | 4.918 | 914 | 7578 |
| donut_nomap | clear | 15 | 767 | 765 | 0.967 | 1.745 | 630 | 10584 | 1.799 | 4.060 | 500 | 7518 |
| simpl_osm | L1 | 18 | 1591 | 1590 | 0.690 | 1.212 | 1334 | 14064 | 1.368 | 3.204 | 1150 | 11321 |
| simpl_osm | L2 | 28 | 2476 | 2471 | 0.687 | 1.201 | 2177 | 22919 | 1.464 | 3.393 | 1882 | 18849 |
| simpl_osm | L3 | 14 | 1167 | 1148 | 0.653 | 1.082 | 1017 | 10227 | 1.329 | 2.957 | 877 | 8324 |
| simpl_osm | L4 | 15 | 1241 | 1220 | 0.737 | 1.240 | 1059 | 9186 | 1.509 | 3.369 | 905 | 7565 |
| simpl_osm | clear | 15 | 767 | 765 | 0.700 | 1.171 | 630 | 10577 | 1.367 | 3.044 | 500 | 7516 |
| simpl_nomap | L1 | 18 | 1591 | 1590 | 0.821 | 1.592 | 1314 | 13633 | 1.721 | 4.198 | 1131 | 10993 |
| simpl_nomap | L2 | 28 | 2476 | 2471 | 0.857 | 1.651 | 2174 | 22084 | 1.954 | 4.739 | 1877 | 18240 |
| simpl_nomap | L3 | 14 | 1167 | 1148 | 0.862 | 1.612 | 1016 | 9557 | 1.909 | 4.591 | 877 | 7815 |
| simpl_nomap | L4 | 15 | 1241 | 1220 | 1.022 | 1.944 | 1051 | 8293 | 2.327 | 5.518 | 898 | 6779 |
| simpl_nomap | clear | 15 | 767 | 765 | 1.016 | 1.919 | 630 | 8606 | 2.159 | 5.011 | 500 | 6091 |
| simpl_osm_gt | L1 | 18 | 1591 | 1591 | 0.322 | 0.589 | 1411 | 32971 | 0.700 | 1.499 | 1231 | 25996 |
| simpl_osm_gt | L2 | 28 | 2476 | 2476 | 0.271 | 0.501 | 2195 | 51446 | 0.617 | 1.310 | 1916 | 40159 |
| simpl_osm_gt | L3 | 14 | 1167 | 1167 | 0.249 | 0.453 | 1026 | 24773 | 0.563 | 1.180 | 887 | 19569 |
| simpl_osm_gt | L4 | 15 | 1241 | 1241 | 0.264 | 0.475 | 1091 | 22368 | 0.580 | 1.182 | 941 | 17298 |
| simpl_osm_gt | clear | 15 | 767 | 767 | 0.272 | 0.408 | 635 | 27029 | 0.494 | 0.984 | 500 | 17662 |

## Research question 1: which module drops first as snow gets heavier

Preface: the CADC snowfall levels L1-L4 are different drive sets (18/28/14/15
drives), not paired routes, and CADC-clear val is a different set of 15 routes;
so "clear -> snow" mixes weather with route and scene composition (and L1-L4
comparisons are between cohorts).

Detection (`bevfusion_lc`, similar for `bevfusion_l`) drops on the first snowy
level relative to clear: Car AP 0.814 -> 0.533 at L1, mAP 0.553 -> 0.453
(-18%), moving recall 0.857 -> 0.848; from L1 to L4 mAP is 0.453, 0.585,
0.630, 0.607, i.e. it recovers on L2-L3 and only loses a little at L4, while
moving recall declines L2 0.880 -> L3 0.843 -> L4 0.822. `bevfusion_l` adds a
little at L1/L4 (mAP 0.459/0.628; Car 0.565/0.633) and has lower moving recall
at L4 (0.755).

Tracking on the stack falls immediately and stays low: `mctrack_lc` MOTA/IDF1
28.0%/45.7% on clear -> 11.2%/24.5% at L1, then IDF1 declines with snow
heaviness: L1 24.5%, L2 23.8%, L3 20.4%, L4 16.9% (MOTA 11.2, 13.0, 11.0,
9.0%). But with GT detections (`mctrack_oracle`) MOTA/IDF1 are 99.6-99.9%
across L1-L4, so the tracker itself does not degrade in snow: the stack loss
is detector misses/false negatives propagating into association (FN 29,900 on
clear vs 189,800 on L1 and 143,011 on L4 per level; FP stay small).

Forecasting on the complete stack (mctrack_lc tracks) does not get worse from
clear to L1-L3: `donut_osm` minADE6@3s is 0.884 clear, 0.714 L1, 0.692 L2,
0.650 L3, then rises to 0.825 at L4 (minFDE6@3s 1.546, 1.274, 1.257, 1.147,
1.487; 6 s minFDE6 3.548 clear, 3.074 L1, 3.479 L2, 3.201 L3, 3.927 L4, worst
at L4). `simpl_osm` behaves similarly (minADE6@3s 0.700 clear, 0.690 L1,
0.687 L2, 0.653 L3, 0.737 L4). Map-free models are consistently worse than OSM
(`donut_nomap` clear 0.967, L4 0.932; `simpl_nomap` L4 1.022). On GT tracks
(`simpl_osm_gt`), the first snow level is visibly the worst relative jump:
minADE6@3s 0.272 clear -> 0.322 L1 (+18%), then 0.271 L2, 0.249 L3, 0.264 L4;
minFDE6@3s 0.408 clear -> 0.589 L1 (+44%), then 0.501, 0.453, 0.475; and the
6 s error is elevated at all snow levels relative to clear (minFDE6@6s 0.984
clear, 1.499 L1, 1.310 L2, 1.180 L3, 1.182 L4).

Summary: with the full (unpaired) cohorts, the first degradation as snow
appears is at the detector on L1 (Car AP -35%, mAP -18%) and, on perfect GT
tracks, in the forecaster's long-horizon error on L1 (+44-52% minFDE); tracking
falls hardest in relative terms on the stack (IDF1 45.7% clear -> 16.9% L4)
but that is inherited from detector FN, not an intrinsic tracker failure.
Moving from L1 to L4, detection is roughly flat while stack tracking IDF1
continues down and forecast error is worst at L4. The primary bottleneck is
detection; forecasting has an intrinsic L1 sensitivity that is masked on the
stack by larger errors on clear/other cohorts. A paired clear-vs-snow analysis
on the CADC/CADC-clear `paired_drive_ids` would be needed to separate weather
from route effects.

## Pairs_v1 split: test-only next to all-drives

`runs/eval/pairs_v1/summary.csv` evaluates `cadc:all` (all 75 drives) next to
`cadc:test` (the pairs_v1 test split: 20 drives, 5/7/4/4 on L1-L4). Values are
from that `summary.csv` (detection mAP, tracking MOTA/IDF1, forecasting
minADE6@3s).

| Run | Metric | L1 all | L1 test | L2 all | L2 test | L3 all | L3 test | L4 all | L4 test |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bevfusion_l | map | 0.459 | 0.668 | 0.584 | 0.521 | 0.641 | 0.563 | 0.628 | 0.733 |
| bevfusion_lc | map | 0.453 | 0.671 | 0.585 | 0.525 | 0.630 | 0.585 | 0.607 | 0.735 |
| oracle_gt | map | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| mctrack_l | mota | 0.121 | 0.138 | 0.130 | 0.087 | 0.117 | 0.125 | 0.096 | 0.134 |
| mctrack_l | idf1 | 0.268 | 0.262 | 0.243 | 0.173 | 0.218 | 0.236 | 0.182 | 0.244 |
| mctrack_lc | mota | 0.112 | 0.125 | 0.130 | 0.087 | 0.110 | 0.116 | 0.090 | 0.145 |
| mctrack_lc | idf1 | 0.245 | 0.236 | 0.238 | 0.171 | 0.204 | 0.216 | 0.169 | 0.259 |
| oracle_gt | mota | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| oracle_gt | idf1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| donut_nomap | minade3 | 0.780 | 1.149 | 0.788 | 0.934 | 0.723 | 0.790 | 0.932 | 1.090 |
| donut_osm | minade3 | 0.714 | 1.038 | 0.692 | 0.809 | 0.650 | 0.677 | 0.825 | 0.997 |
| simpl_nomap | minade3 | 0.821 | 1.196 | 0.857 | 0.983 | 0.862 | 0.932 | 1.022 | 1.109 |
| simpl_osm | minade3 | 0.690 | 0.966 | 0.687 | 0.792 | 0.653 | 0.726 | 0.737 | 0.805 |
| simpl_osm_gt | minade3 | 0.322 | 0.381 | 0.271 | 0.312 | 0.249 | 0.309 | 0.264 | 0.340 |
