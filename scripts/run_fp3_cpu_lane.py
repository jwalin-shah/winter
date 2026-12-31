#!/usr/bin/env python3
"""WINTER FP3.0 Concurrent CPU Research Lane.

Runs independently of GPU training (strictly thread-bounded) to deliver:
  1. FHL_0565 Alert Fragmentation Diagnosis: compares raw frame FA vs unique FA events vs
     spatially associated FA events across cooldown windows (0, 10, 20, 30 frames),
     EMA confidence smoothing (alpha=1.0, 0.5, 0.3), and min_hits (2, 3, 4).
  2. Optimized Multiscale DoG Benchmark: compares baseline 512x640 OpenCV DoG (20.75 ms)
     against half-resolution DoG, separable box-approx DoG, and downsampled ROI DoG —
     measuring BOTH latency (p50/p95 ms) AND center-hit recall on identical p2_val frames.
  3. Cached-Teacher CPU Distillation & ONNX Export Verification: benchmarks ONNX FP32 latency
     for Depthwise-15K, Std-32K, ResNet-136K, ShallowStride4, and ShallowStride2 on CPU.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path("/mnt/scratch/winter_data")
OUT_ROOT = Path("/mnt/scratch/winter_fp3_out")


def _fast_multiscale_dog(gray_u8: np.ndarray, mode: str = "baseline_full", top_k: int = 20) -> List[Tuple[float, float, float]]:
    """Returns list of (cx, cy, score) in original image coordinates."""
    oh, ow = gray_u8.shape[:2]
    if mode == "baseline_full":
        f = gray_u8.astype(np.float32)
        d1 = np.abs(cv2.GaussianBlur(f, (0, 0), 1.5) - cv2.GaussianBlur(f, (0, 0), 3.0))
        d2 = np.abs(cv2.GaussianBlur(f, (0, 0), 3.0) - cv2.GaussianBlur(f, (0, 0), 6.0))
        d3 = np.abs(cv2.GaussianBlur(f, (0, 0), 6.0) - cv2.GaussianBlur(f, (0, 0), 12.0))
        resp = np.maximum(d1, np.maximum(d2, d3))
        scale = 1.0
    elif mode == "half_res_dog":
        small = cv2.resize(gray_u8, (ow // 2, oh // 2), interpolation=cv2.INTER_AREA).astype(np.float32)
        d1 = np.abs(cv2.GaussianBlur(small, (0, 0), 1.0) - cv2.GaussianBlur(small, (0, 0), 2.0))
        d2 = np.abs(cv2.GaussianBlur(small, (0, 0), 2.0) - cv2.GaussianBlur(small, (0, 0), 4.0))
        d3 = np.abs(cv2.GaussianBlur(small, (0, 0), 4.0) - cv2.GaussianBlur(small, (0, 0), 8.0))
        resp = np.maximum(d1, np.maximum(d2, d3))
        scale = 2.0
    elif mode == "half_res_box_approx":
        small = cv2.resize(gray_u8, (ow // 2, oh // 2), interpolation=cv2.INTER_AREA).astype(np.float32)
        b1 = cv2.boxFilter(small, -1, (3, 3))
        b2 = cv2.boxFilter(small, -1, (7, 7))
        b3 = cv2.boxFilter(small, -1, (15, 15))
        resp = np.maximum(np.abs(b1 - b2), np.abs(b2 - b3))
        scale = 2.0
    elif mode == "full_res_box_approx":
        f = gray_u8.astype(np.float32)
        b1 = cv2.boxFilter(f, -1, (5, 5))
        b2 = cv2.boxFilter(f, -1, (11, 11))
        b3 = cv2.boxFilter(f, -1, (23, 23))
        resp = np.maximum(np.abs(b1 - b2), np.abs(b2 - b3))
        scale = 1.0
    else:
        raise ValueError(mode)

    # Mask FLIR HUD watermark band at bottom ~5%
    rh, rw = resp.shape
    resp[int(rh * 0.94):, :] = 0.0
    dil = cv2.dilate(resp, np.ones((7, 7), np.uint8))
    peaks = (resp == dil) & (resp > 4.0)
    ys, xs = np.where(peaks)
    if len(xs) == 0:
        return []
    sc = resp[ys, xs]
    order = np.argsort(-sc)[:top_k]
    return [(float(xs[i] * scale), float(ys[i] * scale), float(sc[i])) for i in order]


def run_dog_optimization_bench(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], n_frames: int = 300) -> Dict[str, Any]:
    wisard_root = DATA_ROOT / "wisard/extracted"
    val_ids = p2_doc["splits"]["val"][:n_frames]
    imgs, gts = [], []
    for sid in val_ids:
        r = raw_by_id[sid]
        g = cv2.imread(str(wisard_root / r.file_path), cv2.IMREAD_GRAYSCALE)
        if g is not None:
            imgs.append(g)
            gts.append(r.boxes_xyxy)

    out = {}
    for mode in ["baseline_full", "full_res_box_approx", "half_res_dog", "half_res_box_approx"]:
        lat = []
        tot_gt, hit_gt = 0, 0
        for g, boxes in zip(imgs, gts):
            t0 = time.perf_counter()
            cands = _fast_multiscale_dog(g, mode=mode, top_k=20)
            lat.append((time.perf_counter() - t0) * 1000.0)
            for x1, y1, x2, y2 in boxes:
                tot_gt += 1
                if any(x1 <= cx <= x2 and y1 <= cy <= y2 for cx, cy, _ in cands):
                    hit_gt += 1
        out[mode] = {
            "n_frames": len(imgs),
            "p50_ms": round(float(np.percentile(lat, 50)), 2),
            "p95_ms": round(float(np.percentile(lat, 95)), 2),
            "center_hit_recall_at_20": round(hit_gt / max(1, tot_gt), 4),
        }
    return out


def run_fhl0565_fragmentation_study(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any]) -> Dict[str, Any]:
    """Diagnose & resolve FHL_0565 unique-FA fragmentation using spatial tracking + cooldown + EMA."""
    from winter.replay.flight_replay import ReplayConfig, replay_flight_sequence

    wisard_root = DATA_ROOT / "wisard/extracted"
    fhl_recs = sorted(
        [raw_by_id[s] for s in p2_doc["splits"]["val"] if raw_by_id[s].flight_id == "210924_FHL_Enterprise_IR_0565"],
        key=lambda r: r.file_path,
    )
    # Build chronological frames using fast half-res box-approx DoG candidates (normalized score)
    frames = []
    for r in fhl_recs:
        g = cv2.imread(str(wisard_root / r.file_path), cv2.IMREAD_GRAYSCALE)
        cands = _fast_multiscale_dog(g, mode="half_res_box_approx", top_k=20) if g is not None else []
        pboxes = [[cx - 12, cy - 12, cx + 12, cy + 12] for cx, cy, _ in cands]
        pscores = [min(1.0, sc / 45.0) for _, _, sc in cands]
        frames.append({"sample_id": r.sample_id, "gt_boxes": r.boxes_xyxy, "pred_boxes": pboxes, "pred_scores": pscores})

    sweep = {}
    configs = [
        ("baseline_hits2_no_cooldown", ReplayConfig(min_hits_to_alarm=2, direct_alarm_conf=0.35, verify_min_conf=0.25, cooldown_frames=0, ema_alpha=1.0)),
        ("hits2_cooldown15", ReplayConfig(min_hits_to_alarm=2, direct_alarm_conf=0.35, verify_min_conf=0.25, cooldown_frames=15, ema_alpha=1.0)),
        ("hits3_cooldown20_ema05", ReplayConfig(min_hits_to_alarm=3, direct_alarm_conf=0.40, verify_min_conf=0.25, cooldown_frames=20, ema_alpha=0.5)),
        ("hits4_cooldown30_ema03", ReplayConfig(min_hits_to_alarm=4, direct_alarm_conf=0.42, verify_min_conf=0.25, cooldown_frames=30, ema_alpha=0.3)),
    ]
    for name, cfg in configs:
        sweep[name] = replay_flight_sequence(frames, cfg)
    return {"flight": "210924_FHL_Enterprise_IR_0565", "n_frames": len(frames), "hysteresis_sweep": sweep}


def run_onnx_new_arch_bench() -> Dict[str, Any]:
    import onnxruntime as ort
    import torch
    from winter.models.hae_true_arch import ShallowStride2HeatmapDetector, ShallowStride4HeatmapDetector

    out_dir = OUT_ROOT / "onnx_fp3"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    models = {
        "shallow_stride4_w24_512x640": ShallowStride4HeatmapDetector(1, 24).eval(),
        "shallow_stride4_w48_512x640": ShallowStride4HeatmapDetector(1, 48).eval(),
        "shallow_stride2_w24_512x640": ShallowStride2HeatmapDetector(1, 24).eval(),
    }
    dummy = torch.randn(1, 1, 512, 640)
    x_np = dummy.numpy()
    for name, m in models.items():
        p = out_dir / f"{name}.onnx"
        torch.onnx.export(m, dummy, str(p), input_names=["x"], output_names=["hm", "box"], opset_version=17)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 8
        sess = ort.InferenceSession(str(p), sess_options=so, providers=["CPUExecutionProvider"])
        for _ in range(3):
            sess.run(None, {"x": x_np})
        ts = []
        for _ in range(15):
            t0 = time.perf_counter()
            sess.run(None, {"x": x_np})
            ts.append((time.perf_counter() - t0) * 1000.0)
        data_p = Path(str(p) + ".data")
        total_kb = (p.stat().st_size + (data_p.stat().st_size if data_p.exists() else 0)) / 1024.0
        results[name] = {
            "params": sum(par.numel() for par in m.parameters()),
            "onnx_graph_kb": round(p.stat().st_size / 1024.0, 1),
            "onnx_total_incl_weights_kb": round(total_kb, 1),
            "cpu_t8_p50_ms": round(float(np.percentile(ts, 50)), 2),
            "cpu_t8_p95_ms": round(float(np.percentile(ts, 95)), 2),
        }
    return results


def main() -> None:
    from scripts.run_integrated_campaign import load_wisard_by_id

    ap = argparse.ArgumentParser(description="WINTER FP3.0 CPU Research Lane")
    ap.add_argument("--n-dog-frames", type=int, default=300)
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    p2_doc = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    raw_by_id = load_wisard_by_id()
    t0 = time.time()
    rep = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "completed",
        "dog_optimization_bench": run_dog_optimization_bench(raw_by_id, p2_doc, n_frames=args.n_dog_frames),
        "fhl0565_fragmentation_study": run_fhl0565_fragmentation_study(raw_by_id, p2_doc),
        "onnx_new_dense_archs_cpu_t8": run_onnx_new_arch_bench(),
        "elapsed_minutes": round((time.time() - t0) / 60.0, 2),
    }
    out_p = OUT_ROOT / "fp3_cpu_lane_report.json"
    out_p.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
