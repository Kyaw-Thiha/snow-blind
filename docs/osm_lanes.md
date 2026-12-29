# OpenStreetMap to lane polylines (step 9 spike)

Research spike for the DONUT map input: convert OSM road centrelines and lane tags into
per-lane polylines with successors in the drive ENU frame and score alignment with the ego
path and GT tracks. The spike script (since removed; the lane code the stack uses is in
`snowblind/predict/av2/map.py`) read the labeled parts of `cadc 2019_02_27/0027` and
`cadc 2018_03_06/0001`, cached Overpass JSON under the run scratch dir, printed stats and
wrote `/home/kevin/data/snowblind/checks/osm_lanes_<dataset>_<drive>.png`.

## Approach
Overpass query per drive: `way["highway"~"^(motorway|trunk|primary|secondary|tertiary|
unclassified|residential|living_street|service|..._link|road)$"]` around the bbox of ego
poses plus GT box centres with a 90 m margin, `out geom` (~75 KB per drive). Lat/lon is
projected with the drive's `enu_origin` using the same UTM-offset transform as
`geometry.py`. Ways are split at any node shared with another way, so each piece starts and
ends at a junction or dead end. Lane counts come from `lanes:forward`/`lanes:backward` if
present, else `lanes` split into forward=ceil, backward=floor on two-way roads and all
forward (or backward for `oneway=-1`) on one-way roads; `oneway=yes`,
`highway=motorway[_link]` and `roundabout` imply one way; missing tags default to one lane
each way. Backward lanes lie left of the centreline and forward lanes right of it, each
slot shifted laterally by `((n_total-1)/2 - slot) * 3.5 m` along vertex normals. Each lane
gets a centreline, left/right boundaries at +/- half a lane width and travel-direction
headings. Successors/predecessors link lanes whose end and start nodes match, headings
differ by at most 60 deg, and lateral offset is smallest (<= 1.5 lane widths) —
straight-through continuations only.

Assumptions: lane width 3.5 m; OSM way geometry is the road centreline (middle of a
one-way carriageway, divider between opposing lanes on two-way roads); missing lanes mean
one per direction; right-hand traffic; current OSM data (2026) is valid for 2018/2019
drives; intersections are junction points, so `is_intersection` is always `False` and turn
connections are not created; lane z = 0.

## Alignment numbers
`within` is the share of points at or below half a lane width (1.75 m). Heading error is to
the nearest lane's travel direction; a nearest lane on a crossing street or opposite lane
inflates it, so it is a diagnostic, not an error rate. Distances are metres.

- `cadc 2019_02_27/0027`: 104 ways, 385 lanes, 257 straight successor links (all 257 linked
  lanes), 113 junction nodes; 43 ways have no `lanes` tag and 67 are `highway=service`.
  - ego (100 poses): median 1.04, p90 2.82, p99 2.85; 65% within; heading median 3.6 deg,
    p90 14.5 deg, 95% within 30 deg.
  - moving Car/Truck/Bus (1666 boxes): median 0.98, p90 2.39, p99 7.68; 80.4% within;
    heading median 2.0 deg, p90 88.3 deg, 88.1% within 30 deg.
  - moving agents incl. pedestrians (2037): median 1.32, p90 5.58, p99 8.89; 68.6% within.
  - all GT boxes incl. parked (7337): median 2.64, p90 4.69, p99 9.73; 39.5% within.
- `cadc 2018_03_06/0001`: 95 ways, 345 lanes, 229 successor links (all linked), 109 junction
  nodes; 58 ways lack a `lanes` tag and 56 are service.
  - ego: median 1.59, p90 4.49, p99 5.37; 56% within; heading median 3.7 deg, p90 14.3 deg,
    96% within 30 deg.
  - moving Car/Truck/Bus (1535): median 0.91, p90 2.02, p99 7.58; 88.1% within; heading
    median 1.3 deg, p90 90.4 deg, 88.1% within 30 deg.
  - moving agents (1823): median 1.10, p90 5.49, p99 8.62; 78.1% within.
  - all GT boxes (22823): median 5.96, p90 13.43, p99 20.15; 8.9% within.

What the PNGs show: in 0027 the ego follows the vertical two-lane street and turns right
onto the horizontal street where moving vehicle tracks sit on the blue forward lanes and
their boxes point along the road. The vertical legs sit ~1.0 m off a lane centre; after the
turn the ego keeps a constant ~2.8 m offset (green line rides alongside the mapped two-lane
carriageway) — a missing lane/bike or parking lane, or the OSM centreline is not mid-road.
In 0001 the diagonal multi-lane road is well covered by blue forward and orange backward
lanes and moving vehicle boxes track them closely; the ego is ~0.1-1.7 m from a lane centre
for the last 60% of the drive but ~4-4.8 m off for the first 12 s, coming down a
ramp/connector whose OSM lane geometry does not sit under the ego path. Parked cars (dense
grey zigzags in surface lots) are far from any road lane, which is why "all GT boxes" looks
much worse than moving vehicles. Pedestrians and turning vehicles drive most heading tails.

## Failure modes
- Missing/wrong lane tags: 40-60% of ways have no `lanes`, many parking aisles are tagged
  `lanes=2`, and `lanes` is sometimes total vs per-direction; width is guessed, so median
  ~1 m / p90 2-5 m offsets are expected even on the driven road. `highway=service` parking
  aisles are half the ways here and create spurious two-lane roads unless filtered.
- Intersections: shared nodes, not lane-level turn geometry: no left/right turn
  successors, no intersection polygons (`is_intersection=False`), lanes shift through the
  node. Ramps, merges, splits and forks pick only the nearest straight continuation.
- Parking lots, driveways, private roads and off-street tracks have no lane coverage; parked
  or stationary boxes are almost all off-lane.
- Position error: our ENU is UTM offsets from a Novatel origin, while OSM lat/lon has ~1-5 m
  positional and digitization error; a constant few-metre bias cannot be distinguished from
  a wrong lane count without a reference lane map.
- OSM staleness: queries return current data, so post-2018-2019 roads appear as false lanes
  and removed/rebuilt roads are missing; Overpass `[date:...]` snapshots were not used.
- Geometry: normal offsets can self-intersect on sharp corners, and boundaries are synthetic
  (no painted markings or per-road widths).

## What an AV2/DONUT map JSON needs
DONUT (`MKnoche/DONUT`, `datasets/argoverse_v2_dataset.py`) reads `log_map_archive_*.json`
in `raw_dir/<scenario_id>/` beside `scenario_<scenario_id>.parquet` via
`ArgoverseStaticMap.from_json` (av2 0.3.5), in the same ENU frame as the parquet rows:
- `lane_segments`: dict keyed by string id, each entry with `id` (int, unique), `lane_type`
  (`VEHICLE`/`BIKE`/`BUS`), `is_intersection` (bool), `predecessors`/`successors` (int id
  lists), `left_neighbor_id`/`right_neighbor_id` (int or null),
  `left_lane_mark_type`/`right_lane_mark_type` (`DASHED_WHITE`, `SOLID_WHITE`, `NONE`,
  `UNKNOWN`, ...), `left_lane_boundary`/`right_lane_boundary` and `centerline` (DONUT reads
  the centerline itself; av2 reads the boundaries). Polylines are lists of `{"x","y","z"}`
  dicts, need >=2 points, and are in travel order (left/right relative to lane direction).
  DONUT's `_point_types` list shows accepted mark strings.
- `pedestrian_crossings`: dict, can be `{}` (av2 logs an error if the key is absent).
- `drivable_areas`: dict, av2 iterates it; DONUT does not otherwise use it (`{}` is fine).
- Coordinates must use the per-drive ENU frame with consistent z (our spike uses z=0, so
  ground elevation still needs choosing/fitting). Maps are per scenario; the spike emits
  raw lane dictionaries needing a small AV2 writer (int ids, boundaries, marks, neighbors).

## Recommendation and open decisions
Recommendation: use OSM as a coarse, cheap map prior for DONUT, not precise lane ground
truth. At ~1 m median error on moving vehicle boxes and ~90% within half a lane width it
gives useful relative lane/road context, but the first-12 s ramp offset, the 2.8 m surface
street offset, missing turns and parking-lot noise are real limitations. Scope an adapter to
named road lanes (drop or downgrade `highway=service` without `name`/`oneway`),
straight-through successors, `lane_type=VEHICLE`, `NONE` marks and a per-scenario crop.

Open decisions for Kevin:
1. Acceptance: is ~1 m median / 88-90% within half-lane for moving vehicles on mapped
   roads good enough for DONUT's map encoder, or should the map come from lidar/HD maps or
   be auxiliary only?
2. Shape: how should `is_intersection`, turn successors and intersection polygons be
   synthesized (none from OSM nodes; heuristics at junction nodes vs leaving empty), and
   should boundaries be synthetic +/-1.75 m offsets or centerline-only?
3. Filtering and z: exclude parking aisles (`highway=service`), unnamed ways, and ways
   beyond a scenario radius? Use z=0 or fit ground height from lidar/ego poses?
4. Freshness and reproducibility: cache current Overpass JSON per drive/scenario in the
   dataset root, or pin an Overpass date snapshot? Fetch at export time or ship a prebuilt
   OSM extract?
5. Segment length: should long OSM ways be resampled/split (e.g. max ~30-50 m), and do lane
   counts/widths need per-city overrides?
