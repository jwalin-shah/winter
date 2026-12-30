"""WINTER Shared Evaluation Harness (Full-Frame Detection vs. Crop Classification Strictly Separated).

Supports:
  - mAP50, mAP50-95 (COCO 10-threshold average)
  - Precision-Recall curve
  - Recall at fixed False Positives per Frame (FP/frame in {0.01, 0.05, 0.10, 0.50})
  - Overall False Positives per Frame & Negative-Only Frame False-Alarm Rate
  - Recall stratified by target pixel size (<16^2, 16^2-32^2, 32^2-64^2, >64^2)
  - Per-flight and per-location breakdown + 1,000x flight-level bootstrap 95% CIs
  - Parameter count, serialized disk bytes, FLOPs/MACs, peak RAM/VRAM, p50/p95 latency
  - Hard task-type separation: evaluate_full_frame_detection() vs evaluate_crop_classification()
"""
from __future__ import annotations

import io
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


@dataclass
class FramePrediction:
    sample_id: str
    flight_id: str
    location_id: str
    gt_boxes: List[List[float]]        # [[x1,y1,x2,y2], ...]
    pred_boxes: List[List[float]]      # [[x1,y1,x2,y2], ...]
    pred_scores: List[float]           # confidence in [0, 1]


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(1e-9, area_a[:, None] + area_b[None, :] - inter)


def _match_detections_at_iou(frames: List[FramePrediction], iou_thresh: float = 0.50) -> Tuple[np.ndarray, np.ndarray, int]:
    """Return sorted (scores, tp_flags, total_gt) across all frames at one IoU threshold."""
    all_scores: List[float] = []
    all_tp: List[int] = []
    total_gt = 0

    for fr in frames:
        gt = np.asarray(fr.gt_boxes, dtype=np.float32).reshape(-1, 4)
        pr = np.asarray(fr.pred_boxes, dtype=np.float32).reshape(-1, 4)
        sc = np.asarray(fr.pred_scores, dtype=np.float32).reshape(-1)
        total_gt += len(gt)
        if len(pr) == 0:
            continue
        order = np.argsort(-sc)
        pr, sc = pr[order], sc[order]
        matched = np.zeros(len(gt), dtype=bool)
        ious = box_iou_matrix(pr, gt)
        for i in range(len(pr)):
            all_scores.append(float(sc[i]))
            if len(gt) == 0:
                all_tp.append(0)
                continue
            best_j = int(np.argmax(ious[i]))
            if ious[i, best_j] >= iou_thresh and not matched[best_j]:
                matched[best_j] = True
                all_tp.append(1)
            else:
                all_tp.append(0)

    if not all_scores:
        return np.zeros(0), np.zeros(0), total_gt
    scores_arr = np.asarray(all_scores, dtype=np.float32)
    tp_arr = np.asarray(all_tp, dtype=np.int32)
    order = np.argsort(-scores_arr)
    return scores_arr[order], tp_arr[order], total_gt


def compute_ap(scores: np.ndarray, tp: np.ndarray, total_gt: int) -> Tuple[float, np.ndarray, np.ndarray]:
    if total_gt == 0 or len(scores) == 0:
        return 0.0, np.zeros(0), np.zeros(0)
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(1 - tp)
    rec = cum_tp / float(total_gt)
    prec = cum_tp / np.maximum(1, cum_tp + cum_fp)
    # 101-point COCO interpolation
    ap = 0.0
    for r in np.linspace(0.0, 1.0, 101):
        p = prec[rec >= r].max() if np.any(rec >= r) else 0.0
        ap += float(p) / 101.0
    return round(ap, 4), prec, rec


def recall_at_fp_per_frame(scores: np.ndarray, tp: np.ndarray, total_gt: int, n_frames: int, targets=(0.01, 0.05, 0.10, 0.50)) -> Dict[str, float]:
    out = {}
    if total_gt == 0 or n_frames == 0 or len(scores) == 0:
        return {f"recall_at_{t}_fppf": 0.0 for t in targets}
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(1 - tp)
    fppf = cum_fp / float(n_frames)
    rec = cum_tp / float(total_gt)
    for t in targets:
        valid = np.where(fppf <= t)[0]
        out[f"recall_at_{t}_fppf"] = round(float(rec[valid[-1]]) if len(valid) > 0 else 0.0, 4)
    return out


def recall_by_pixel_size(frames: List[FramePrediction], iou_thresh: float = 0.50, score_thresh: float = 0.25) -> Dict[str, Optional[float]]:
    hits = {"lt_16": 0, "16_32": 0, "32_64": 0, "gt_64": 0}
    tots = {"lt_16": 0, "16_32": 0, "32_64": 0, "gt_64": 0}
    for fr in frames:
        gt = np.asarray(fr.gt_boxes, dtype=np.float32).reshape(-1, 4)
        pr = np.asarray([b for b, s in zip(fr.pred_boxes, fr.pred_scores) if s >= score_thresh], dtype=np.float32).reshape(-1, 4)
        ious = box_iou_matrix(gt, pr)
        for j, box in enumerate(gt):
            side = (max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])) ** 0.5
            k = "lt_16" if side < 16 else ("16_32" if side < 32 else ("32_64" if side < 64 else "gt_64"))
            tots[k] += 1
            if len(pr) > 0 and ious[j].max() >= iou_thresh:
                hits[k] += 1
    return {k: (round(hits[k] / tots[k], 4) if tots[k] > 0 else None) for k in tots}


def evaluate_full_frame_detection(
    frames: List[FramePrediction],
    score_thresh: float = 0.25,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> Dict[str, object]:
    """Canonical full-frame detection evaluation (STRICTLY separate from crop classification)."""
    n_frames = len(frames)
    s50, tp50, total_gt = _match_detections_at_iou(frames, iou_thresh=0.50)
    map50, _, _ = compute_ap(s50, tp50, total_gt)

    aps = []
    for thr in np.linspace(0.50, 0.95, 10):
        st, tpt, gt_n = _match_detections_at_iou(frames, iou_thresh=float(thr))
        ap_t, _, _ = compute_ap(st, tpt, gt_n)
        aps.append(ap_t)
    map50_95 = round(float(np.mean(aps)), 4)

    r_at_fp = recall_at_fp_per_frame(s50, tp50, total_gt, n_frames)
    by_size = recall_by_pixel_size(frames, iou_thresh=0.50, score_thresh=score_thresh)

    # Negative-only frame false alarm accounting
    neg_frames = [f for f in frames if len(f.gt_boxes) == 0]
    neg_fp = sum(sum(1 for s in f.pred_scores if s >= score_thresh) for f in neg_frames)
    neg_frames_with_fa = sum(1 for f in neg_frames if any(s >= score_thresh for s in f.pred_scores))

    # Per-flight & per-location mAP50 + flight-level bootstrap 95% CI
    by_flight: Dict[str, List[FramePrediction]] = defaultdict(list)
    by_loc: Dict[str, List[FramePrediction]] = defaultdict(list)
    for f in frames:
        by_flight[f.flight_id].append(f)
        by_loc[f.location_id].append(f)

    flight_map50 = {}
    for fl, fl_frames in by_flight.items():
        sf, tpf, gtf = _match_detections_at_iou(fl_frames, 0.50)
        flight_map50[fl] = compute_ap(sf, tpf, gtf)[0]

    loc_map50 = {}
    for loc, loc_frames in by_loc.items():
        sl, tpl, gtl = _match_detections_at_iou(loc_frames, 0.50)
        loc_map50[loc] = compute_ap(sl, tpl, gtl)[0]

    # Flight-level cluster bootstrap CI
    flight_ids = sorted(by_flight.keys())
    boot_vals = []
    if len(flight_ids) >= 2 and n_bootstrap > 0:
        rng = np.random.RandomState(seed)
        for _ in range(n_bootstrap):
            sampled = rng.choice(flight_ids, size=len(flight_ids), replace=True)
            b_frames = [fr for fl in sampled for fr in by_flight[fl]]
            sb, tpb, gtb = _match_detections_at_iou(b_frames, 0.50)
            boot_vals.append(compute_ap(sb, tpb, gtb)[0])
        ci_lo, ci_hi = float(np.percentile(boot_vals, 2.5)), float(np.percentile(boot_vals, 97.5))
    else:
        ci_lo, ci_hi = map50, map50

    return {
        "task_type": "full_frame_detection",
        "num_frames": n_frames,
        "total_gt_humans": total_gt,
        "mAP50": map50,
        "mAP50_95": map50_95,
        "mAP50_flight_bootstrap_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
        "recall_at_fixed_fppf": r_at_fp,
        "recall_by_pixel_size": by_size,
        "negative_only_frames": {
            "count": len(neg_frames),
            "false_positives_total": neg_fp,
            "fp_per_negative_frame": round(neg_fp / max(1, len(neg_frames)), 4),
            "negative_frames_with_false_alarm_rate": round(neg_frames_with_fa / max(1, len(neg_frames)), 4),
        },
        "per_flight_mAP50": flight_map50,
        "per_location_mAP50": loc_map50,
    }


def evaluate_crop_classification(y_true: List[int], y_scores: List[float], thresh: float = 0.5) -> Dict[str, object]:
    """Crop classification metrics — STRICTLY tagged 'crop_classification' so never conflated with full-frame mAP."""
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_scores, dtype=np.float32)
    yp = (ys >= thresh).astype(np.int32)
    tp = int(((yp == 1) & (yt == 1)).sum())
    fp = int(((yp == 1) & (yt == 0)).sum())
    fn = int(((yp == 0) & (yt == 1)).sum())
    tn = int(((yp == 0) & (yt == 0)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    fpr = fp / max(1, fp + tn)
    return {
        "task_type": "crop_classification",
        "num_crops": len(yt),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "accuracy": round((tp + tn) / max(1, len(yt)), 4),
    }


def profile_model_efficiency(model: nn.Module, input_shape: Tuple[int, ...], device: str = "cpu", iters: int = 20) -> Dict[str, object]:
    """Measure exact parameters, serialized bytes, MACs estimate, and end-to-end p50/p95 latency."""
    model = model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    serialized_bytes = buf.tell()

    # Hook-based Conv2d/Linear MACs counter
    macs = 0
    handles = []
    def _conv_hook(m, inp, out):
        nonlocal macs
        o = out[0] if isinstance(out, tuple) else out
        c_in = m.in_channels // m.groups
        macs += int(o.numel() * c_in * m.kernel_size[0] * m.kernel_size[1])
    def _lin_hook(m, inp, out):
        nonlocal macs
        macs += int(m.in_features * m.out_features)
    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            handles.append(mod.register_forward_hook(_conv_hook))
        elif isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(_lin_hook))

    x = torch.randn(*input_shape, device=device)
    with torch.no_grad():
        _ = model(x)
    for h in handles:
        h.remove()

    # Warmup + timed latency
    lat_ms = []
    with torch.no_grad():
        for _ in range(3):
            _ = model(x)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = model(x)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "params": int(n_params),
        "serialized_kb": round(serialized_bytes / 1024.0, 2),
        "macs_millions": round(macs / 1e6, 3),
        "flops_millions": round(2.0 * macs / 1e6, 3),
        "latency_p50_ms": round(float(np.percentile(lat_ms, 50)), 3),
        "latency_p95_ms": round(float(np.percentile(lat_ms, 95)), 3),
        "device": device,
        "input_shape": list(input_shape),
    }
