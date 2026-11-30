from __future__ import annotations

import heapq
import math
from typing import Any, Iterable

import cv2
import numpy as np

DIRECTIONS = (
    (1, 0),
    (0, 1),
    (1, 1),
    (1, -1),
    (-1, 0),
    (0, -1),
    (-1, -1),
    (-1, 1),
)
EDGE_NAMES = ("horizontal", "vertical", "diag_pos", "diag_neg")


def _empty_counts() -> dict[str, int]:
    return {f"{prefix}_{name}_edges": 0 for prefix in ("skeleton", "pruned_network", "main_path") for name in EDGE_NAMES}


def _direction(first: tuple[int, int], second: tuple[int, int]) -> str:
    dy = second[0] - first[0]
    dx = second[1] - first[1]
    if dy == 0:
        return "horizontal"
    if dx == 0:
        return "vertical"
    return "diag_pos" if dy * dx > 0 else "diag_neg"


def _counts_from_pairs(pairs: Iterable[tuple[tuple[int, int], tuple[int, int]]]) -> dict[str, int]:
    counts = {name: 0 for name in EDGE_NAMES}
    for first, second in pairs:
        counts[_direction(first, second)] += 1
    return counts


def _edge_pairs(skeleton: np.ndarray) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for dy, dx in ((1, 0), (0, 1), (1, 1), (1, -1)):
        y0 = max(0, -dy)
        y1 = min(skeleton.shape[0], skeleton.shape[0] - dy)
        x0 = max(0, -dx)
        x1 = min(skeleton.shape[1], skeleton.shape[1] - dx)
        source = skeleton[y0:y1, x0:x1]
        target = skeleton[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        ys, xs = np.nonzero(source & target)
        pairs.extend(
            (
                (int(y + y0), int(x + x0)),
                (int(y + y0 + dy), int(x + x0 + dx)),
            )
            for y, x in zip(ys, xs)
        )
    return pairs


def _build_adjacency(points: set[tuple[int, int]]) -> dict[tuple[int, int], list[tuple[tuple[int, int], float]]]:
    adjacency: dict[tuple[int, int], list[tuple[tuple[int, int], float]]] = {
        point: [] for point in points
    }
    for y, x in points:
        for dy, dx in DIRECTIONS[:4]:
            neighbor = (y + dy, x + dx)
            if neighbor in points:
                weight = math.sqrt(2.0) if dy and dx else 1.0
                adjacency[(y, x)].append((neighbor, weight))
                adjacency[neighbor].append(((y, x), weight))
    return adjacency


def _dijkstra(
    adjacency: dict[tuple[int, int], list[tuple[tuple[int, int], float]]],
    sources: Iterable[tuple[int, int]],
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], tuple[int, int]]]:
    distances: dict[tuple[int, int], float] = {}
    previous: dict[tuple[int, int], tuple[int, int]] = {}
    heap: list[tuple[float, tuple[int, int]]] = []
    for source in sources:
        if source not in adjacency:
            continue
        distances[source] = 0.0
        heap.append((0.0, source))
    heapq.heapify(heap)
    while heap:
        distance, node = heapq.heappop(heap)
        if distance > distances.get(node, math.inf) + 1e-12:
            continue
        for neighbor, weight in adjacency.get(node, []):
            candidate = distance + weight
            if candidate + 1e-12 < distances.get(neighbor, math.inf):
                distances[neighbor] = candidate
                previous[neighbor] = node
                heapq.heappush(heap, (candidate, neighbor))
    return distances, previous


def _reconstruct(
    previous: dict[tuple[int, int], tuple[int, int]],
    source: tuple[int, int],
    target: tuple[int, int],
) -> list[tuple[int, int]]:
    path = [target]
    guard = 0
    while path[-1] != source and guard <= len(previous) + 1:
        parent = previous.get(path[-1])
        if parent is None:
            break
        path.append(parent)
        guard += 1
    path.reverse()
    return path


def _longest_path(
    adjacency: dict[tuple[int, int], list[tuple[tuple[int, int], float]]],
    points: list[tuple[int, int]],
    endpoints: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    if not points:
        return []
    if len(endpoints) >= 2:
        sources = endpoints[:64]
        targets = endpoints
    else:
        sources = points[:32]
        targets = points
    best_path: list[tuple[int, int]] = []
    best_distance = -1.0
    for source in sources:
        distances, previous = _dijkstra(adjacency, [source])
        for target in targets:
            distance = distances.get(target)
            if distance is not None and distance > best_distance:
                best_distance = distance
                best_path = _reconstruct(previous, source, target)
    return best_path


def _mask_from_points(shape: tuple[int, int], points: Iterable[tuple[int, int]]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    for y, x in points:
        if 0 <= y < shape[0] and 0 <= x < shape[1]:
            mask[y, x] = True
    return mask


def _count_dict(prefix: str, counts: dict[str, int]) -> dict[str, int]:
    return {f"{prefix}_{name}_edges": int(counts.get(name, 0)) for name in EDGE_NAMES}


def analyze_skeleton(skeleton: np.ndarray, config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or {}
    sk = np.asarray(skeleton).astype(bool)
    shape = sk.shape
    empty = {
        "skeleton_pixels": 0,
        "endpoint_count": 0,
        "junction_pixels": 0,
        "branch_count": 0,
        "connected_components": 0,
        "network_length_px": 0.0,
        "pruned_network_length_px": 0.0,
        "pruned_skeleton_pixels": 0,
        "main_path_length_px": 0.0,
        "main_path_pixels": 0,
        "branch_prune_threshold_px": 0.0,
        "width_skeleton_pixels": 0,
        "main_path_mask": np.zeros(shape, dtype=bool),
        "pruned_skeleton": np.zeros(shape, dtype=bool),
        "width_skeleton": np.zeros(shape, dtype=bool),
    }
    empty.update(_empty_counts())
    if not np.any(sk):
        return empty

    points = {(int(y), int(x)) for y, x in zip(*np.nonzero(sk))}
    adjacency = _build_adjacency(points)
    degrees = {point: len(adjacency[point]) for point in points}
    endpoints = sorted(point for point, degree in degrees.items() if degree == 1)
    junctions = {point for point, degree in degrees.items() if degree >= 3}

    component_count, component_labels, _, _ = cv2.connectedComponentsWithStats(
        sk.astype(np.uint8), connectivity=8
    )
    component_points: dict[int, list[tuple[int, int]]] = {}
    for point in points:
        label = int(component_labels[point[0], point[1]])
        component_points.setdefault(label, []).append(point)

    main_path: list[tuple[int, int]] = []
    for component in component_points.values():
        component_set = set(component)
        component_endpoints = sorted(
            point for point in component if degrees[point] == 1
        )
        path = _longest_path(adjacency, sorted(component), component_endpoints)
        if path and len(path) > len(main_path):
            del component_set
            main_path = path

    main_counts = _counts_from_pairs(zip(main_path, main_path[1:]))
    main_length = float(
        main_counts["horizontal"]
        + main_counts["vertical"]
        + (main_counts["diag_pos"] + main_counts["diag_neg"]) * math.sqrt(2.0)
    )
    main_set = set(main_path)
    prune_ratio = float(config.get("branch_prune_max_ratio", 0.10))
    prune_cap = float(config.get("branch_prune_max_px", 60.0))
    threshold = min(prune_cap, prune_ratio * main_length) if main_length > 0 else 0.0
    distances_to_main, _ = _dijkstra(adjacency, main_set) if main_set else ({}, {})
    keep = set(main_set) | {
        point for point, distance in distances_to_main.items() if distance > threshold
    }
    if not keep:
        keep = points
    pruned_skeleton = _mask_from_points(shape, keep)
    pruned_pairs = _edge_pairs(pruned_skeleton)
    pruned_counts = _counts_from_pairs(pruned_pairs)
    pruned_length = float(
        pruned_counts["horizontal"]
        + pruned_counts["vertical"]
        + (pruned_counts["diag_pos"] + pruned_counts["diag_neg"]) * math.sqrt(2.0)
    )

    junction_mask = _mask_from_points(shape, junctions)
    exclusion_radius = int(config.get("junction_exclusion_radius_px", 1))
    if exclusion_radius > 0 and np.any(junction_mask):
        kernel_size = 2 * exclusion_radius + 1
        excluded = cv2.dilate(
            junction_mask.astype(np.uint8),
            np.ones((kernel_size, kernel_size), dtype=np.uint8),
        ).astype(bool)
    else:
        excluded = junction_mask
    width_skeleton = pruned_skeleton & ~excluded
    if not np.any(width_skeleton) and np.any(pruned_skeleton):
        width_skeleton = pruned_skeleton

    raw_pairs = _edge_pairs(sk)
    raw_counts = _counts_from_pairs(raw_pairs)
    raw_length = float(
        raw_counts["horizontal"]
        + raw_counts["vertical"]
        + (raw_counts["diag_pos"] + raw_counts["diag_neg"]) * math.sqrt(2.0)
    )
    result: dict[str, Any] = {
        "skeleton_pixels": int(len(points)),
        "endpoint_count": int(len(endpoints)),
        "junction_pixels": int(len(junctions)),
        "branch_count": int(max(0, len(endpoints) - 2 * max(1, component_count - 1))),
        "connected_components": int(component_count - 1),
        "network_length_px": raw_length,
        "pruned_network_length_px": pruned_length,
        "pruned_skeleton_pixels": int(np.count_nonzero(pruned_skeleton)),
        "main_path_length_px": main_length,
        "main_path_pixels": int(len(main_path)),
        "branch_prune_threshold_px": float(threshold),
        "width_skeleton_pixels": int(np.count_nonzero(width_skeleton)),
        "main_path_mask": _mask_from_points(shape, main_path),
        "pruned_skeleton": pruned_skeleton,
        "width_skeleton": width_skeleton,
    }
    result.update(_count_dict("skeleton", raw_counts))
    result.update(_count_dict("pruned_network", pruned_counts))
    result.update(_count_dict("main_path", main_counts))
    return result
