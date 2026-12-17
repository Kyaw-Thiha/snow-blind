"""OpenStreetMap ways -> lane graph in a drive's ENU frame, with alignment checks.

Caches Overpass geometry, builds lane polylines and successors, then writes alignment overlays.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from snowblind.data.cadc import load_drive  # noqa: E402
from snowblind.data.geometry import (  # noqa: E402
    _utm_transformer,
    _utm_xy,
    wrap_yaw,
    yaw_of,
)

DEFAULT_DRIVES = ["cadc:2019_02_27/0027", "cadc:2018_03_06/0001"]
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
HALF_WIDTH_TOL = 0.5  # fraction of lane width scored as "on the lane"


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
        # Missing lanes tag on a two-way road: assume one lane each way, which
        # also keeps parking aisles tagged lanes=2 from becoming four lanes.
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
    # Unit tangents along the polyline.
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


def _fetch_overpass(
    info,
    frames,
    cache_path: Path,
    refresh: bool,
    margin_m: float = 90.0,
) -> list[dict]:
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
        headers={"User-Agent": "snowblind-osm-spike/1.0 (research)"},
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        raw = response.read()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(raw)
    time.sleep(2)
    return json.loads(raw)["elements"]


def build_lane_graph(
    elements: list[dict], info, lane_width: float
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
                # Slots run left to right in the way direction; negative offsets
                # are on the right of the centreline for right-hand traffic.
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

    # Straight-through successors: lanes starting at the same junction node whose
    # travel direction differs by at most 60 deg, nearest lateral alignment wins.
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


def _lane_arrays(lanes: list[dict]):
    starts, vectors, lengths, headings = [], [], [], []
    for lane in lanes:
        pts = lane["center"]
        delta = pts[1:] - pts[:-1]
        seg_len = np.linalg.norm(delta, axis=1)
        keep = seg_len > 1e-9
        delta = delta[keep]
        seg_len = seg_len[keep]
        starts.append(pts[:-1][keep])
        vectors.append(delta)
        lengths.append(seg_len**2)
        headings.append(np.arctan2(delta[:, 1], delta[:, 0]))
    return (
        np.vstack(starts),
        np.vstack(vectors),
        np.concatenate(lengths),
        np.concatenate(headings),
    )


def alignment(points: np.ndarray, headings: np.ndarray, arrays):
    """Nearest-centreline distance and heading error for each query point."""
    seg_starts, seg_vectors, seg_len2, seg_headings = arrays
    distances = np.empty(len(points), dtype=np.float64)
    heading_errors = np.empty(len(points), dtype=np.float64)
    for index, (point, heading) in enumerate(zip(points, headings)):
        t = np.clip(
            ((point - seg_starts) * seg_vectors).sum(axis=1) / seg_len2, 0.0, 1.0
        )
        closest = seg_starts + t[:, None] * seg_vectors
        sq_dist = ((point - closest) ** 2).sum(axis=1)
        best = int(np.argmin(sq_dist))
        distances[index] = math.sqrt(sq_dist[best])
        heading_errors[index] = abs(wrap_yaw(heading - seg_headings[best]))
    return distances, heading_errors


def _print_alignment(label, distances, heading_errors, lane_width):
    # within = fraction <= half a lane width; within30deg = heading error <= 30 deg.
    if len(distances) == 0:
        print(f"  {label:<24} n=0")
        return
    q50, q90, q99 = np.percentile(distances, [50, 90, 99])
    h_deg = np.degrees(heading_errors)
    h50, h90 = np.percentile(h_deg, [50, 90])
    within = 100.0 * np.mean(distances <= HALF_WIDTH_TOL * lane_width)
    aligned = 100.0 * np.mean(h_deg <= 30.0)
    print(
        f"  {label:<24} n={len(distances):5d} lateral m med={q50:.2f} p90={q90:.2f} "
        f"p99={q99:.2f} within={within:5.1f}% heading deg med={h50:5.1f} "
        f"p90={h90:5.1f} within30deg={aligned:5.1f}%"
    )


def _box_corners(center: np.ndarray, length: float, width: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s], [s, c]])
    local = np.array(
        [
            [-length / 2, -width / 2],
            [length / 2, -width / 2],
            [length / 2, width / 2],
            [-length / 2, width / 2],
        ]
    )
    return local @ rotation.T + center


def _render(
    path: Path,
    info,
    frames,
    lanes: list[dict],
    stats: dict,
    ego_points: np.ndarray,
    lane_width: float,
    width: int = 1600,
    height: int = 1200,
    pad: int = 48,
) -> None:
    # Frame the view on the ego path; far-away tracks are clipped by cv2.
    xmin, ymin = ego_points.min(axis=0) - 40.0
    xmax, ymax = ego_points.max(axis=0) + 40.0
    scale = min((width - 2 * pad) / (xmax - xmin), (height - 2 * pad) / (ymax - ymin))
    offset_x = (width - scale * (xmax - xmin)) / 2.0
    offset_y = (height - scale * (ymax - ymin)) / 2.0

    def to_px(xy: np.ndarray) -> np.ndarray:
        px = offset_x + (xy[:, 0] - xmin) * scale
        py = offset_y + (ymax - xy[:, 1]) * scale
        return np.round(np.column_stack([px, py])).astype(np.int32)

    canvas = np.full((height, width, 3), 248, dtype=np.uint8)

    # Road lanes: faint boundaries, coloured centreline by travel direction.
    for lane in lanes:
        cv2.polylines(
            canvas, [to_px(lane["right"])], False, (205, 205, 205), 1, cv2.LINE_AA
        )
        cv2.polylines(
            canvas, [to_px(lane["left"])], False, (205, 205, 205), 1, cv2.LINE_AA
        )
    for lane in lanes:
        color = (200, 80, 0) if lane["direction"] == 1 else (0, 140, 255)
        cv2.polylines(
            canvas, [to_px(lane["center"])], False, color, 2, cv2.LINE_AA
        )

    # GT track trajectories and moving box footprints every 10th frame.
    tracks: dict[str, dict] = {}
    for frame in frames:
        for box in frame.boxes:
            tracks.setdefault(box.track_id, {"moving": False, "pts": []})
            tracks[box.track_id]["pts"].append(box.center_enu[:2])
            if not box.stationary:
                tracks[box.track_id]["moving"] = True
    for track in tracks.values():
        if len(track["pts"]) < 2:
            continue
        color = (0, 0, 215) if track["moving"] else (160, 160, 160)
        cv2.polylines(
            canvas,
            [to_px(np.array(track["pts"]))],
            False,
            color,
            2 if track["moving"] else 1,
            cv2.LINE_AA,
        )
    for frame_index, frame in enumerate(frames):
        if frame_index % 10:
            continue
        for box in frame.boxes:
            if box.stationary:
                continue
            corners = _box_corners(
                box.center_enu[:2], float(box.size[0]), float(box.size[1]), box.yaw_enu
            )
            cv2.polylines(
                canvas, [to_px(corners)], True, (0, 0, 140), 1, cv2.LINE_AA
            )

    # Ego path and positions.
    cv2.polylines(
        canvas, [to_px(ego_points)], False, (0, 160, 0), 3, cv2.LINE_AA
    )
    for point in to_px(ego_points)[::5]:
        cv2.circle(canvas, tuple(int(v) for v in point), 3, (0, 110, 0), -1)
    cv2.drawMarker(
        canvas,
        tuple(int(v) for v in to_px(ego_points[:1])[0]),
        (0, 0, 0),
        cv2.MARKER_TRIANGLE_UP,
        14,
        2,
    )

    lines = [
        f"{info.dataset} {info.drive_id}  OSM ways={stats['ways']} lanes={stats['lanes']}",
        f"successor links={stats['successor_links']} (lanes with succ={stats['linked_lanes']}) "
        f"junctions={stats['junction_nodes']}  lane width={lane_width:.1f} m",
        "blue=forward lane  orange=backward lane  grey=boundary  green=ego path",
        "red=moving track  grey=stationary track  box=footprint every 10th frame",
    ]
    for index, text in enumerate(lines):
        org = (pad, pad + 18 * (index + 1))
        cv2.putText(
            canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas)


def run_drive(
    args,
    drive_spec: str,
) -> None:
    dataset, _, drive_id = drive_spec.partition(":")
    if not drive_id:
        dataset, drive_id = "cadc", drive_spec
    info, frames = load_drive(args.root, dataset, drive_id, part="labeled")
    cache_name = f"{dataset}_{drive_id.replace('/', '_')}.json"
    elements = _fetch_overpass(
        info, frames, Path(args.cache_dir) / cache_name, args.refresh
    )
    lanes, stats = build_lane_graph(elements, info, args.lane_width)
    print(
        f"\n[{info.dataset} {info.drive_id}] ways={stats['ways']} lanes={stats['lanes']} "
        f"successor_links={stats['successor_links']} linked_lanes={stats['linked_lanes']} "
        f"junction_nodes={stats['junction_nodes']} "
        f"missing_lanes_tag={stats['missing_lanes_tag']} service_ways={stats['service_ways']}"
    )

    arrays = _lane_arrays(lanes)
    ego_points = np.array([frame.T_enu_lidar[:3, 3][:2] for frame in frames])
    ego_heading = np.array([yaw_of(frame.T_enu_lidar) for frame in frames])
    ego_dist, ego_hang = alignment(ego_points, ego_heading, arrays)

    moving_pts, moving_head, vehicle_pts, vehicle_head = [], [], [], []
    all_pts, all_head = [], []
    for frame in frames:
        for box in frame.boxes:
            point = box.center_enu[:2]
            all_pts.append(point)
            all_head.append(box.yaw_enu)
            if not box.stationary:
                moving_pts.append(point)
                moving_head.append(box.yaw_enu)
                if box.cls in ("Car", "Truck", "Bus"):
                    vehicle_pts.append(point)
                    vehicle_head.append(box.yaw_enu)
    moving_pts = np.array(moving_pts).reshape(-1, 2)
    moving_head = np.array(moving_head)
    vehicle_pts = np.array(vehicle_pts).reshape(-1, 2)
    vehicle_head = np.array(vehicle_head)
    all_pts = np.array(all_pts).reshape(-1, 2)
    all_head = np.array(all_head)

    _print_alignment("ego", ego_dist, ego_hang, args.lane_width)
    moving_dist, moving_hang = alignment(moving_pts, moving_head, arrays)
    _print_alignment("moving agents", moving_dist, moving_hang, args.lane_width)
    vehicle_dist, vehicle_hang = alignment(vehicle_pts, vehicle_head, arrays)
    _print_alignment("moving Car/Truck/Bus", vehicle_dist, vehicle_hang, args.lane_width)
    all_dist, all_hang = alignment(all_pts, all_head, arrays)
    _print_alignment("all GT boxes", all_dist, all_hang, args.lane_width)

    out_name = f"osm_lanes_{dataset}_{drive_id.replace('/', '_')}.png"
    _render(
        Path(args.out) / out_name,
        info,
        frames,
        lanes,
        stats,
        ego_points,
        args.lane_width,
    )
    print(f"wrote {Path(args.out) / out_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default="/home/kevin/data/snowblind",
        help="dataset root containing cadc/ and cadc_clear/",
    )
    parser.add_argument(
        "--drive",
        action="append",
        default=None,
        help="dataset:drive_id (repeatable); defaults to two dev CADC drives",
    )
    parser.add_argument(
        "--cache-dir",
        default="/home/kevin/.local/state/coordinate/snow-blind-20261216-192435/scratch/osm",
        help="scratch directory for cached Overpass JSON",
    )
    parser.add_argument(
        "--out", default="/home/kevin/data/snowblind/checks", help="PNG output directory"
    )
    parser.add_argument("--lane-width", type=float, default=3.5)
    parser.add_argument("--refresh", action="store_true", help="refetch Overpass JSON")
    args = parser.parse_args()
    for drive_spec in args.drive or DEFAULT_DRIVES:
        run_drive(args, drive_spec)


if __name__ == "__main__":
    main()
