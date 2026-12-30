"""E00 (Reference Detectors + MicroSlicer Tiling) & E01 (Classical Vision Candidate Generator)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np
import torch


@dataclass
class TileSpec:
    tile_h: int = 256
    tile_w: int = 256
    overlap: float = 0.25


def generate_overlapping_tiles(height: int, width: int, spec: TileSpec) -> List[Tuple[int, int, int, int]]:
    """MicroSlicer-style overlapping tile grid covering [0, height) x [0, width)."""
    step_y = max(1, int(spec.tile_h * (1.0 - spec.overlap)))
    step_x = max(1, int(spec.tile_w * (1.0 - spec.overlap)))
    ys = list(range(0, max(1, height - spec.tile_h + 1), step_y))
    xs = list(range(0, max(1, width - spec.tile_w + 1), step_x))
    if not ys or ys[-1] + spec.tile_h < height:
        ys.append(max(0, height - spec.tile_h))
    if not xs or xs[-1] + spec.tile_w < width:
        xs.append(max(0, width - spec.tile_w))
    return [(x, y, min(width, x + spec.tile_w), min(height, y + spec.tile_h)) for y in ys for x in xs]


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> List[int]:
    """Pure NumPy greedy NMS for tiled reference & classical detections."""
    if len(boxes) == 0:
        return []
    order = np.argsort(-scores)
    keep = []
    while len(order) > 0:
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        ix1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        iy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        ix2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        iy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        a_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        a_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(1e-9, a_i + a_r - inter)
        order = rest[iou <= iou_thresh]
    return keep


def run_tiled_detector(
    image_hwc: np.ndarray,
    detect_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
    spec: TileSpec = TileSpec(),
    iou_thresh: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run any full-frame detector (YOLO/RT-DETR/E04) with MicroSlicer-style overlapping tiles + NMS."""
    h, w = image_hwc.shape[:2]
    all_b, all_s = [], []
    for x1, y1, x2, y2 in generate_overlapping_tiles(h, w, spec):
        tile = image_hwc[y1:y2, x1:x2]
        b, s = detect_fn(tile)
        if len(b) > 0:
            b = b.copy()
            b[:, [0, 2]] += x1
            b[:, [1, 3]] += y1
            all_b.append(b)
            all_s.append(s)
    if not all_b:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    boxes = np.concatenate(all_b, axis=0)
    scores = np.concatenate(all_s, axis=0)
    keep = nms_xyxy(boxes, scores, iou_thresh=iou_thresh)
    return boxes[keep], scores[keep]


# ---------------------------------------------------------------------------
# E01 — Classical Vision: Local Thermal Contrast + Connected Components + HOG-like Score
# ---------------------------------------------------------------------------
def classical_thermal_candidates(
    thermal_hw: np.ndarray,
    z_thresh: float = 2.5,
    min_area: int = 8,
    max_area: int = 4096,
    pad_px: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-parameter local thermal contrast + 4-connected component candidate proposer."""
    arr = thermal_hw.astype(np.float32)
    mu = float(arr.mean())
    sd = float(arr.std()) + 1e-5
    zmap = (arr - mu) / sd
    mask = zmap >= z_thresh
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    boxes, scores = [], []

    ys, xs = np.where(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        stack = [(y0, x0)]
        visited[y0, x0] = True
        min_x = max_x = x0
        min_y = max_y = y0
        area = 0
        peak_z = float(zmap[y0, x0])
        while stack:
            cy, cx = stack.pop()
            area += 1
            if cx < min_x: min_x = cx
            if cx > max_x: max_x = cx
            if cy < min_y: min_y = cy
            if cy > max_y: max_y = cy
            if zmap[cy, cx] > peak_z:
                peak_z = float(zmap[cy, cx])
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        if min_area <= area <= max_area:
            x1 = max(0, min_x - pad_px)
            y1 = max(0, min_y - pad_px)
            x2 = min(w, max_x + 1 + pad_px)
            y2 = min(h, max_y + 1 + pad_px)
            # Sigmoid-normalized contrast score in (0, 1)
            score = float(1.0 / (1.0 + np.exp(-(peak_z - z_thresh))))
            boxes.append([float(x1), float(y1), float(x2), float(y2)])
            scores.append(score)

    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    b_arr = np.asarray(boxes, dtype=np.float32)
    s_arr = np.asarray(scores, dtype=np.float32)
    keep = nms_xyxy(b_arr, s_arr, iou_thresh=0.40)
    return b_arr[keep], s_arr[keep]
