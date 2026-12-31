#!/usr/bin/env python3
"""Persistent Parallel CPU Research Lane for First-Principles Campaign (<= 12 vCPUs, Zero GPU)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from winter.data.shared_interface import MemmapFeatureCache
from winter.models.hae_true_arch import TrueHaeGhostDetector, build_crop_verifier
from scripts.run_first_principles_campaign import extract_14_math_features

CACHE_DIR = Path("/mnt/scratch/winter_cache")
OUT_DIR = Path("/mnt/scratch/winter_first_principles_out")

FEAT14_NAMES = [
    "mean", "std", "p95_minus_p50", "center_border_snr", "laplacian_var", "grad_mean",
    "entropy_16bin", "log_peak", "hu0", "hu1", "radial_slope", "compactness", "hog_aniso", "fft_hi_ratio",
]


def main() -> None:
    torch.set_num_threads(8)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Wait up to 10 min for FP1's shared candidate-centered memmap cache to appear (if GPU lane is still in FP0)
    mm_va = MemmapFeatureCache(CACHE_DIR, "shared_cand_bench_v1_val_patches")
    meta_p = CACHE_DIR / "shared_cand_bench_v1_meta.json"
    waited = 0
    while (not mm_va.exists() or not meta_p.exists()) and waited < 600:
        time.sleep(10)
        waited += 10

    report = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "status": "completed"}

    # 1. Per-feature flight-disjoint univariate AUCs on identical candidate-centered p2_val crops
    if mm_va.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text())
        _, va_arr, _ = mm_va.open_readonly()
        va_p = np.asarray(va_arr)
        va_y = np.array(meta["va_labels"])
        Xva = np.asarray([extract_14_math_features(p) for p in va_p], dtype=np.float32)
        univariate = {}
        for i, fname in enumerate(FEAT14_NAMES):
            auc = float(roc_auc_score(va_y, Xva[:, i]))
            univariate[fname] = round(max(auc, 1.0 - auc), 4)
        report["univariate_flight_disjoint_candidate_aucs"] = dict(sorted(univariate.items(), key=lambda kv: -kv[1]))
    else:
        report["univariate_flight_disjoint_candidate_aucs"] = {"status": "blocked_missing_fp1_cache"}

    # 2. CPU PyTorch latency benchmark for candidate verifiers & TrueHaeGhostDetector (batch=20 cands/frame!)
    lat_bench = {}
    x_batch20 = torch.randn(20, 1, 64, 64)
    for label, arch, w in [("standard_35k", "standard", 24), ("ghost_10k", "ghost", 16), ("depthwise_15k", "depthwise", 32), ("resnet_120k", "resnet", 32)]:
        m = build_crop_verifier(arch, w, in_ch=1).eval()
        with torch.no_grad():
            for _ in range(5):
                m(x_batch20)
            ts = []
            for _ in range(40):
                t_s = time.perf_counter()
                m(x_batch20)
                ts.append((time.perf_counter() - t_s) * 1000.0)
        lat_bench[f"{label}_20cands_cpu"] = {
            "params": sum(p.numel() for p in m.parameters()),
            "p50_ms": round(float(np.percentile(ts, 50)), 2),
            "p95_ms": round(float(np.percentile(ts, 95)), 2),
            "p99_ms": round(float(np.percentile(ts, 99)), 2),
        }

    hae_m = TrueHaeGhostDetector(1, 32).eval()
    x_frame = torch.randn(1, 1, 256, 320)
    with torch.no_grad():
        for _ in range(3):
            hae_m(x_frame)
        ts = []
        for _ in range(25):
            t_s = time.perf_counter()
            hae_m(x_frame)
            ts.append((time.perf_counter() - t_s) * 1000.0)
    lat_bench["true_hae_ghost_256x320_cpu"] = {
        "params": sum(p.numel() for p in hae_m.parameters()),
        "p50_ms": round(float(np.percentile(ts, 50)), 2),
        "p95_ms": round(float(np.percentile(ts, 95)), 2),
        "p99_ms": round(float(np.percentile(ts, 99)), 2),
    }
    report["cpu_latency_pareto"] = lat_bench
    report["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)
    out_p = OUT_DIR / "fp_cpu_lane_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
