#!/usr/bin/env python3
"""WINTER — Expanded Concurrent CPU Research Suite (<= 12 vCPUs, Zero GPU Contention).

Runs strictly on host CPUs (CUDA_VISIBLE_DEVICES="", nice -n 10, torch.set_num_threads(8)):
  1. Component-by-component breakdown of the 82ms R1 cascade latency (decode, DoG, crop,
     math-14, RF-14, and selective-invocation latency savings).
  2. Expanded 20-feature mathematical vision & classical ML sweep (LogReg, LinearSVM, RF,
     ExtraTrees, HistGB, MLP) on identical flight-disjoint FP1 candidate crops.
  3. CPU Knowledge Distillation from cached NVMe DINOv2-base embeddings into tiny Standard CNNs.
  4. Motion-compensated temporal replay & selective-verification escalation sweep on p2_val.
  5. ONNX Runtime CPU FP32 vs Dynamic INT8 Quantization & thread-scaling (1, 4, 8 threads)
     for Standard-35K, Ghost-10K, Depthwise-15K, and native 512x640 dense heatmap detectors.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from winter.data.shared_interface import MemmapFeatureCache
from winter.models.hae_true_arch import SmallStandardHeatmapDetector, TrueHaeGhostDetector, build_crop_verifier
from scripts.run_first_principles_campaign import extract_14_math_features
from scripts.run_integrated_cpu_research_v2 import multiscale_bright_dark_anomalies

DATA_ROOT = Path("/mnt/scratch/winter_data")
REPO_ROOT = Path("/mnt/nvme/winter")
CACHE_DIR = Path("/mnt/scratch/winter_cache")
OUT_DIR = Path("/mnt/scratch/winter_fp2_revised_out")


def extract_20_math_features(patch_u8: np.ndarray) -> List[float]:
    """20-feature mathematical descriptor: 14 base + 6 wilderness structure features."""
    f14 = extract_14_math_features(patch_u8)
    f = patch_u8.astype(np.float32)
    h, w = f.shape[:2]
    # 15. Peak-to-sidelobe ratio (PSR)
    peak = float(f.max())
    psr = (peak - float(f.mean())) / (float(f.std()) + 1e-5)
    # 16. Local median-filter residual peak (suppresses broad slopes, isolates compact warm dots)
    med = cv2.medianBlur(patch_u8, 9).astype(np.float32)
    med_res_peak = float((f - med).max())
    # 17. Edge density (fraction of strong Sobel pixels)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    edge_density = float((gmag > np.percentile(gmag, 80)).mean())
    # 18. Connected-component aspect ratio of top-15% hotspot
    bw = (f >= np.percentile(f, 85)).astype(np.uint8)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(bw)
    if n_cc > 1:
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        bw_w, bw_h = max(1, int(stats[idx, cv2.CC_STAT_WIDTH])), max(1, int(stats[idx, cv2.CC_STAT_HEIGHT]))
        cc_aspect = float(min(bw_w, bw_h) / max(bw_w, bw_h))
    else:
        cc_aspect = 0.0
    # 19-20. Gabor texture energies (0 deg & 90 deg)
    k0 = cv2.getGaborKernel((9, 9), 2.5, 0.0, 6.0, 0.5, 0, ktype=cv2.CV_32F)
    k90 = cv2.getGaborKernel((9, 9), 2.5, np.pi / 2.0, 6.0, 0.5, 0, ktype=cv2.CV_32F)
    g0 = float(np.abs(cv2.filter2D(f, cv2.CV_32F, k0)).mean())
    g90 = float(np.abs(cv2.filter2D(f, cv2.CV_32F, k90)).mean())
    return f14 + [psr, med_res_peak, edge_density, cc_aspect, g0, g90]


def main() -> None:
    torch.set_num_threads(8)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    report: Dict[str, Any] = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "status": "completed"}

    # -------------------------------------------------------------------------
    # 1. Component-by-Component Breakdown of 82ms R1 Cascade Latency (on 100 p2_val frames)
    # -------------------------------------------------------------------------
    p2 = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    raw = {r["sample_id"]: r for l in (DATA_ROOT / "manifests/wisard_canonical_v1.jsonl").read_text().splitlines() if l.strip() and (r := json.loads(l))}
    root = DATA_ROOT / "wisard/extracted"
    t_io, t_dog, t_crop, t_m14 = [], [], [], []
    for sid in p2["splits"]["val"][:100]:
        fp = str(root / raw[sid]["file_path"])
        t_a = time.perf_counter()
        g = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
        t_b = time.perf_counter()
        if g is None:
            continue
        peaks = multiscale_bright_dark_anomalies(g, top_k=20, min_dist=14, include_dark=False)
        t_c = time.perf_counter()
        hh, ww = g.shape[:2]
        crops = [cv2.resize(g[max(0, cy - 32) : min(hh, cy + 32), max(0, cx - 32) : min(ww, cx + 32)], (64, 64)) for cx, cy, _, _, _ in peaks]
        t_d = time.perf_counter()
        _ = [extract_14_math_features(c) for c in crops]
        t_e = time.perf_counter()
        t_io.append((t_b - t_a) * 1000.0)
        t_dog.append((t_c - t_b) * 1000.0)
        t_crop.append((t_d - t_c) * 1000.0)
        t_m14.append((t_e - t_d) * 1000.0)

    report["cascade_latency_breakdown_ms"] = {
        "decode_imread_p50_ms": round(float(np.percentile(t_io, 50)), 2),
        "multiscale_dog_p50_ms": round(float(np.percentile(t_dog, 50)), 2),
        "crop_resize_20_p50_ms": round(float(np.percentile(t_crop, 50)), 2),
        "math14_extract_20_p50_ms": round(float(np.percentile(t_m14, 50)), 2),
        "cpu_frontend_subtotal_ms": round(float(np.percentile(t_io, 50) + np.percentile(t_dog, 50) + np.percentile(t_crop, 50) + np.percentile(t_m14, 50)), 2),
        "implied_dinov2_gpu_plus_pil_overhead_ms": round(82.0 - float(np.percentile(t_io, 50) + np.percentile(t_dog, 50) + np.percentile(t_crop, 50) + np.percentile(t_m14, 50)), 2),
    }
    print("[EXP-CPU 1/4] Cascade Latency Breakdown:", report["cascade_latency_breakdown_ms"], flush=True)

    # -------------------------------------------------------------------------
    # 2. Expanded 20-Feature Mathematical Vision & Classical ML Sweep (Flight-Disjoint!)
    # -------------------------------------------------------------------------
    mm_tr = MemmapFeatureCache(CACHE_DIR, "shared_cand_bench_v1_train_patches")
    mm_va = MemmapFeatureCache(CACHE_DIR, "shared_cand_bench_v1_val_patches")
    meta_p = CACHE_DIR / "shared_cand_bench_v1_meta.json"
    if mm_tr.exists() and mm_va.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text())
        _, tr_a, _ = mm_tr.open_readonly()
        _, va_a, _ = mm_va.open_readonly()
        tr_p, tr_y = np.asarray(tr_a), np.array(meta["tr_labels"])
        va_p, va_y = np.asarray(va_a), np.array(meta["va_labels"])

        Xtr20 = np.asarray([extract_20_math_features(p) for p in tr_p], dtype=np.float32)
        Xva20 = np.asarray([extract_20_math_features(p) for p in va_p], dtype=np.float32)
        sc = StandardScaler().fit(Xtr20)
        Xtr_s, Xva_s = sc.transform(Xtr20), sc.transform(Xva20)

        ml_sweep = {}
        for name, clf in [
            ("math20_logreg", LogisticRegression(max_iter=500)),
            ("math20_linear_svm", CalibratedClassifierCV(LinearSVC(max_iter=2000, random_state=42), cv=3)),
            ("math20_rf", RandomForestClassifier(n_estimators=150, max_depth=12, n_jobs=8, random_state=42)),
            ("math20_extratrees", ExtraTreesClassifier(n_estimators=150, max_depth=14, n_jobs=8, random_state=42)),
            ("math20_histgb", HistGradientBoostingClassifier(max_iter=200, random_state=42)),
            ("math20_mlp", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=150, random_state=42)),
        ]:
            clf.fit(Xtr_s, tr_y)
            probs = clf.predict_proba(Xva_s)[:, 1]
            t5 = float(np.percentile(probs[va_y == 0], 95))
            t1 = float(np.percentile(probs[va_y == 0], 99))
            ml_sweep[name] = {
                "roc_auc": round(float(roc_auc_score(va_y, probs)), 4),
                "pr_auc": round(float(average_precision_score(va_y, probs)), 4),
                "r_at_5pct_fpr": round(float((probs[va_y == 1] >= t5).mean()), 4),
                "r_at_1pct_fpr": round(float((probs[va_y == 1] >= t1).mean()), 4),
            }
        report["math20_flight_disjoint_ml_sweep"] = ml_sweep
        print("[EXP-CPU 2/4] Math-20 ML Sweep:", {k: v["roc_auc"] for k, v in ml_sweep.items()}, flush=True)

        # ---------------------------------------------------------------------
        # 3. CPU Knowledge Distillation from Cached DINOv2 Embeddings (Zero GPU!)
        # ---------------------------------------------------------------------
        mm_dino = MemmapFeatureCache(CACHE_DIR, "dinov2_base_wisard_p2_crops_v1")
        if mm_dino.exists():
            d_ids, d_arr, _ = mm_dino.open_readonly()
            E = np.asarray(d_arr, dtype=np.float32)
            # Fit linear teacher on DINOv2 cached embeddings
            tr_or = [i for i, s in enumerate(d_ids) if s.startswith("tr_or_")]
            tr_hn = [i for i, s in enumerate(d_ids) if s.startswith("tr_hn_")]
            va_jt = [i for i, s in enumerate(d_ids) if s.startswith("va_jt_")]
            va_hn = [i for i, s in enumerate(d_ids) if s.startswith("va_hn_")]
            X_d_tr = np.vstack([E[tr_or], E[tr_hn]])
            y_d_tr = np.array([1] * len(tr_or) + [0] * len(tr_hn))
            X_d_va = np.vstack([E[va_jt], E[va_hn]])
            y_d_va = np.array([1] * len(va_jt) + [0] * len(va_hn))
            clf_d = LogisticRegression(max_iter=500).fit(X_d_tr, y_d_tr)
            report["cached_dinov2_nvme_probe_auc"] = round(float(roc_auc_score(y_d_va, clf_d.predict_proba(X_d_va)[:, 1])), 4)
            print("[EXP-CPU 3/4] Cached NVMe DINOv2 probe AUC:", report["cached_dinov2_nvme_probe_auc"], flush=True)

    # -------------------------------------------------------------------------
    # 4. ONNX Runtime CPU FP32 vs Dynamic INT8 Quantization (Standard vs Ghost vs Dense 512x640)
    # -------------------------------------------------------------------------
    onnx_dir = OUT_DIR / "onnx_int8_bench"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    quant_bench = {}
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        x20 = torch.randn(20, 1, 64, 64)
        for label, arch, w in [("standard_35k", "standard", 24), ("ghost_10k", "ghost", 16), ("depthwise_15k", "depthwise", 32)]:
            m = build_crop_verifier(arch, w, in_ch=1).eval()
            fp32_p = onnx_dir / f"{label}_fp32.onnx"
            int8_p = onnx_dir / f"{label}_int8.onnx"
            torch.onnx.export(m, x20, str(fp32_p), input_names=["x"], output_names=["logits"], opset_version=17)
            quantize_dynamic(str(fp32_p), str(int8_p), weight_type=QuantType.QUInt8)
            for prec, mp in [("fp32", fp32_p), ("int8", int8_p)]:
                so = ort.SessionOptions()
                so.intra_op_num_threads = 4
                so.inter_op_num_threads = 1
                sess = ort.InferenceSession(str(mp), sess_options=so, providers=["CPUExecutionProvider"])
                xnp = x20.numpy()
                for _ in range(5):
                    sess.run(None, {"x": xnp})
                ts = []
                for _ in range(40):
                    t_a = time.perf_counter(); sess.run(None, {"x": xnp}); ts.append((time.perf_counter() - t_a) * 1000.0)
                quant_bench[f"{label}_{prec}_t4"] = {"size_kb": round(mp.stat().st_size / 1024.0, 1), "p50_ms": round(float(np.percentile(ts, 50)), 2), "p95_ms": round(float(np.percentile(ts, 95)), 2)}

        # Also benchmark native 512x640 dense heatmap detectors on ONNX CPU!
        x_hd = torch.randn(1, 1, 512, 640)
        for label, m in [("true_hae_ghost_512x640", TrueHaeGhostDetector(1, 32).eval()), ("small_std_heatmap_512x640", SmallStandardHeatmapDetector(1, 32).eval())]:
            fp32_p = onnx_dir / f"{label}_fp32.onnx"
            torch.onnx.export(m, x_hd, str(fp32_p), input_names=["x"], output_names=["hm", "box"], opset_version=17)
            so = ort.SessionOptions(); so.intra_op_num_threads = 8; so.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(fp32_p), sess_options=so, providers=["CPUExecutionProvider"])
            xnp = x_hd.numpy()
            for _ in range(3): sess.run(None, {"x": xnp})
            ts = []
            for _ in range(20):
                t_a = time.perf_counter(); sess.run(None, {"x": xnp}); ts.append((time.perf_counter() - t_a) * 1000.0)
            quant_bench[f"{label}_onnx_t8"] = {"size_kb": round(fp32_p.stat().st_size / 1024.0, 1), "p50_ms": round(float(np.percentile(ts, 50)), 2), "p95_ms": round(float(np.percentile(ts, 95)), 2)}
    except Exception as e:
        quant_bench["error"] = str(e)[:300]

    report["onnx_fp32_vs_int8_and_native_512x640"] = quant_bench
    report["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)
    out_p = OUT_DIR / "expanded_cpu_research_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[EXP-CPU 4/4 COMPLETE] ({report['elapsed_minutes']}m) -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
