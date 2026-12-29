"""OpenStreetMap ways -> Argoverse 2 static map JSON in a drive's ENU frame."""

from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from snowblind.data.geometry import _utm_transformer, _utm_xy, wrap_yaw

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
LANE_WIDTH = 3.5


def _tag_int(value: str | None) -> int | None:
    if value is None:
        return None
    digits = "".join(ch for ch in str(value).split(";")[0].strip() if ch.isdigit())
    return int(digits) if digits else None


def _lane_counts(tags: dict) -> tuple[int, int]:
    """Return (forward, backward) lane counts from OSM tags, applying fallbacks."""
    highway = tags.get("highway", "")
    oneway = str(tags.get("oneway", "")).lower()
    if oneway in ("yes", "true", "1"):
        direction = 1
    elif oneway in ("-1", "reverse"):
        direction = -1
    elif oneway in ("no", "false", "0"):
        direction = 0
    elif highway in ("motorway", "motorway_link") or tags.get("junction") in (
        "roundabout",
        "circular",
    ):
        direction = 1
    else:
        direction = 0

    forward = _tag_int(tags.get("lanes:forward"))
    backward = _tag_int(tags.get("lanes:backward"))
    total = _tag_int(tags.get("lanes"))
    if forward is None and backward is None:
        if direction == 1:
            return total or 1, 0
        if direction == -1:
            return 0, total or 1
        # Missing lanes tag on a two-way road: assume one lane each way.
        if total is None:
            return 1, 1
        forward = (total + 1) // 2
        backward = total // 2
    forward = forward or 0
    backward = backward or 0
    if direction == 1:
        backward = 0
        forward = max(forward, 1)
    elif direction == -1:
        forward = 0
        backward = max(backward, 1)
    elif forward + backward == 0:
        forward, backward = 1, 1
    return forward, backward


def _offset_polyline(points: np.ndarray, lateral: float | np.ndarray) -> np.ndarray:
    """Shift a polyline left (positive lateral) in metres."""
    delta = np.gradient(points, axis=0)
    tangents = delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-9)
    normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
    offsets = np.broadcast_to(np.asarray(lateral, dtype=np.float64), (len(points),))
    return points + offsets[:, None] * normals


def _latlon_to_enu(info, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    origin_east, origin_north = _utm_xy(info.enu_origin[0], info.enu_origin[1])
    east = np.array([_utm_xy(la, lo)[0] for la, lo in zip(lat, lon)])
    north = np.array([_utm_xy(la, lo)[1] for la, lo in zip(lat, lon)])
    return np.column_stack([east - origin_east, north - origin_north])


def _enu_to_latlon(info, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lat0, lon0 = info.enu_origin[0], info.enu_origin[1]
    transformer = _utm_transformer(lat0, lon0)
    origin_east, origin_north = transformer.transform(lon0, lat0)
    lon, lat = transformer.transform(
        origin_east + xy[:, 0], origin_north + xy[:, 1], direction="INVERSE"
    )
    return np.asarray(lat), np.asarray(lon)


def overpass_cache_path(info, cache_dir: str | Path) -> Path:
    name = f"osm_{info.dataset}_{info.drive_id.replace('/', '_')}.json"
    return Path(cache_dir).expanduser() / name


def fetch_overpass(
    info,
    frames,
    cache_path: Path,
    refresh: bool = False,
    margin_m: float = 90.0,
) -> list[dict]:
    """Fetch (or reuse cached) OSM ways around the drive ego and box centres."""
    cache_path = Path(cache_path)
    if cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text())["elements"]
    ego = np.array([frame.T_enu_lidar[:3, 3][:2] for frame in frames])
    boxes = np.array([box.center_enu[:2] for frame in frames for box in frame.boxes])
    all_xy = np.vstack([ego, boxes]) if len(boxes) else ego
    lat, lon = _enu_to_latlon(info, all_xy)
    dlat = margin_m / 111_320.0
    dlon = margin_m / (111_320.0 * math.cos(math.radians(float(lat.mean()))))
    south, north = float(lat.min() - dlat), float(lat.max() + dlat)
    west, east = float(lon.min() - dlon), float(lon.max() + dlon)
    query = (
        '[out:json][timeout:30];'
        'way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|'
        'residential|living_street|service|motorway_link|trunk_link|primary_link|'
        'secondary_link|tertiary_link|road)$"]'
        f"({south:.6f},{west:.6f},{north:.6f},{east:.6f});out geom;"
    )
    data = urllib.parse.urlencode({"data": query}).encode()
    request = urllib.request.Request(
        OVERPASS_URL,
        data=data,
        headers={"User-Agent": "snowblind-osm/1.0 (research)"},
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        raw = response.read()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(raw)
    time.sleep(2)
    return json.loads(raw)["elements"]


def build_lane_graph(
    elements: list[dict], info, lane_width: float = LANE_WIDTH
) -> tuple[list[dict], dict]:
    """Split OSM ways at junctions into shifted lane polylines with predecessors/successors."""
    ways = []
    for element in elements:
        if element.get("type") != "way":
            continue
        geometry = element.get("geometry") or []
        nodes = element.get("nodes") or []
        tags = element.get("tags") or {}
        if len(geometry) < 2 or len(nodes) != len(geometry):
            continue
        if any(point is None for point in geometry):
            continue
        ways.append(
            {
                "id": element["id"],
                "nodes": nodes,
                "lat": np.array([point["lat"] for point in geometry], dtype=np.float64),
                "lon": np.array([point["lon"] for point in geometry], dtype=np.float64),
                "tags": tags,
            }
        )

    node_users: dict[int, set[int]] = defaultdict(set)
    for index, way in enumerate(ways):
        for node in way["nodes"]:
            node_users[node].add(index)

    lane_width = float(lane_width)
    lanes: list[dict] = []
    stats = {"ways": len(ways), "missing_lanes_tag": 0, "service_ways": 0, "junction_nodes": 0}
    node_added: set[int] = set()
    for way in ways:
        tags = way["tags"]
        if "lanes" not in tags and "lanes:forward" not in tags and "lanes:backward" not in tags:
            stats["missing_lanes_tag"] += 1
        if tags.get("highway") == "service":
            stats["service_ways"] += 1
        forward_count, backward_count = _lane_counts(tags)
        nodes = way["nodes"]
        xy = _latlon_to_enu(info, way["lat"], way["lon"])
        split_indices = [0]
        for index in range(1, len(nodes) - 1):
            if len(node_users[nodes[index]]) >= 2:
                split_indices.append(index)
        split_indices.append(len(nodes) - 1)
        split_indices = sorted(set(split_indices))
        total_slots = forward_count + backward_count
        for seg_index, (start, end) in enumerate(zip(split_indices[:-1], split_indices[1:])):
            if end <= start:
                continue
            pts = xy[start : end + 1]
            deltas = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            keep = np.concatenate([[True], deltas > 1e-6])
            pts = pts[keep]
            seg_nodes = [nodes[i] for i in range(start, end + 1) if keep[i - start]]
            if len(pts) < 2:
                continue
            for node in (seg_nodes[0], seg_nodes[-1]):
                if len(node_users[node]) >= 2 and node not in node_added:
                    node_added.add(node)
                    stats["junction_nodes"] += 1
            for slot in range(total_slots):
                # Slots run left to right in the way direction (negative = right-hand side).
                lateral = ((total_slots - 1) / 2.0 - slot) * lane_width
                center = _offset_polyline(pts, lateral)
                if slot < backward_count:
                    center = center[::-1]
                    start_node, end_node = seg_nodes[-1], seg_nodes[0]
                    direction = -1
                else:
                    start_node, end_node = seg_nodes[0], seg_nodes[-1]
                    direction = 1
                left = _offset_polyline(center, 0.5 * lane_width)
                right = _offset_polyline(center, -0.5 * lane_width)
                start_h = math.atan2(
                    center[1, 1] - center[0, 1], center[1, 0] - center[0, 0]
                )
                end_h = math.atan2(
                    center[-1, 1] - center[-2, 1], center[-1, 0] - center[-2, 0]
                )
                lanes.append(
                    {
                        "id": f"{way['id']}:{seg_index}:{slot}",
                        "way_id": way["id"],
                        "name": tags.get("name"),
                        "highway": tags.get("highway"),
                        "direction": direction,
                        "center": center,
                        "left": left,
                        "right": right,
                        "start_node": start_node,
                        "end_node": end_node,
                        "start_h": start_h,
                        "end_h": end_h,
                        "is_intersection": False,
                        "predecessors": [],
                        "successors": [],
                    }
                )

    # Straight-through successors: <=60 deg difference, nearest lateral alignment wins.
    starts_at: dict[int, list[dict]] = defaultdict(list)
    for lane in lanes:
        starts_at[lane["start_node"]].append(lane)
    max_angle = math.radians(60.0)
    max_lateral = 1.5 * lane_width
    for lane in lanes:
        tangent = lane["center"][-1] - lane["center"][-2]
        tangent = tangent / max(float(np.linalg.norm(tangent)), 1e-9)
        normal = np.array([-tangent[1], tangent[0]])
        best = None
        for candidate in starts_at.get(lane["end_node"], []):
            if candidate is lane:
                continue
            angle = abs(wrap_yaw(candidate["start_h"] - lane["end_h"]))
            if angle > max_angle:
                continue
            lateral = abs(float(np.dot(candidate["center"][0] - lane["center"][-1], normal)))
            if lateral > max_lateral:
                continue
            if best is None or lateral < best[0]:
                best = (lateral, candidate)
        if best is not None:
            lane["successors"].append(best[1]["id"])
            best[1]["predecessors"].append(lane["id"])

    stats["lanes"] = len(lanes)
    stats["successor_links"] = sum(len(lane["successors"]) for lane in lanes)
    stats["linked_lanes"] = sum(bool(lane["successors"]) for lane in lanes)
    return lanes, stats


def cached_lanes(
    info,
    frames,
    cache_dir: str | Path,
    refresh: bool = False,
    lane_width: float = LANE_WIDTH,
) -> list[dict]:
    """Fetch/cache one drive's OSM ways and build its lane graph."""
    cache_path = overpass_cache_path(info, cache_dir)
    elements = fetch_overpass(info, frames, cache_path, refresh=refresh)
    lanes, _ = build_lane_graph(elements, info, lane_width=lane_width)
    return lanes


def _polyline(points: np.ndarray) -> list[dict[str, float]]:
    return [{"x": float(x), "y": float(y), "z": 0.0} for x, y in np.asarray(points)[:, :2]]


def _dummy_lanes(center_xy: np.ndarray, lane_width: float) -> list[dict[str, Any]]:
    # Two far lanes: a single lane collapses the batched lane embedding in SIMPL.
    lanes = []
    for index in range(2):
        center = np.asarray(center_xy, dtype=np.float64) + np.array(
            [[0.0, -500.0 - 10.0 * index], [20.0, -500.0 - 10.0 * index]]
        )
        lanes.append(
            {
                "id": f"dummy:{index}",
                "center": center,
                "left": _offset_polyline(center, 0.5 * lane_width),
                "right": _offset_polyline(center, -0.5 * lane_width),
                "predecessors": [],
                "successors": [],
                "is_intersection": False,
            }
        )
    return lanes


def build_map_json(
    lanes: Sequence[dict[str, Any]],
    *,
    center_xy: Sequence[float] = (0.0, 0.0),
    radius_m: float = 120.0,
    map_free: bool = False,
    dummy_far_lane: bool = True,
    lane_width: float = LANE_WIDTH,
) -> dict[str, Any]:
    """Convert lane polylines into an Argoverse 2 log_map_archive JSON dict."""
    center_xy = np.asarray(center_xy, dtype=np.float64)
    kept: list[dict[str, Any]] = []
    if not map_free:
        for lane in lanes:
            points = np.asarray(lane["center"])[:, :2]
            if len(points) >= 2 and np.min(
                np.linalg.norm(points - center_xy, axis=1)
            ) <= radius_m:
                kept.append(lane)
        kept.sort(key=lambda lane: str(lane["id"]))
    if not kept and dummy_far_lane:
        kept = _dummy_lanes(center_xy, lane_width)

    id_map = {str(lane["id"]): index for index, lane in enumerate(kept)}
    lane_segments: dict[str, Any] = {}
    for index, lane in enumerate(kept):
        center = np.asarray(lane["center"])[:, :2]
        left = np.asarray(lane["left"])[:, :2]
        right = np.asarray(lane["right"])[:, :2]
        if min(len(center), len(left), len(right)) < 2:
            continue
        lane_id = id_map[str(lane["id"])]
        lane_segments[str(lane_id)] = {
            "id": lane_id,
            "lane_type": "VEHICLE",
            "is_intersection": bool(lane.get("is_intersection", False)),
            "predecessors": [
                id_map[str(pred)] for pred in lane.get("predecessors", []) if str(pred) in id_map
            ],
            "successors": [
                id_map[str(succ)] for succ in lane.get("successors", []) if str(succ) in id_map
            ],
            "left_neighbor_id": None,
            "right_neighbor_id": None,
            "left_lane_mark_type": "UNKNOWN",
            "right_lane_mark_type": "UNKNOWN",
            "left_lane_boundary": _polyline(left),
            "right_lane_boundary": _polyline(right),
            "centerline": _polyline(center),
        }

    radius = float(radius_m)
    cx, cy = float(center_xy[0]), float(center_xy[1])
    area_boundary = _polyline(
        np.array(
            [
                [cx - radius, cy - radius],
                [cx + radius, cy - radius],
                [cx + radius, cy + radius],
                [cx - radius, cy + radius],
            ]
        )
    )
    return {
        "drivable_areas": {
            "0": {"id": 0, "area_boundary": area_boundary, "area_type": "DRIVABLE_AREA"}
        },
        "lane_segments": lane_segments,
        "pedestrian_crossings": {},
    }


def write_map_json(path: str | Path, map_data: dict[str, Any]) -> Path:
    """Write an Argoverse 2 static map JSON file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(map_data))
    return out
