#!/usr/bin/env python3
"""Concurrent CPU Research Lane for WINTER FP2.0 Revised (<= 12 vCPUs, Zero GPU Contention).

Runs continuously alongside R1-R7 GPU training:
  1. Multi-resolution (16/32/64px) & input-representation (Raw vs RobustNorm vs 3-ch Math)
     tiny CNN screening on the shared FP1 flight-disjoint candidate memmap cache.
  2. BIRDSAI diagnostic human-vs-animal crop discrimination (14-feature RF/HistGB/LogReg).
  3. ONNX Runtime CPU FP32 latency & thread-scaling benchmark (1, 4, 8 threads) for
     Standard-35K vs Ghost-10K vs Depthwise-15K (batch=20 cands/frame).
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from winter.data.shared_interface import MemmapFeatureCache, compute_thermal_representations
from winter.models.hae_true_arch import build_crop_verifier
from scripts.run_first_principles_campaign import extract_14_math_features

DATA_ROOT = Path("/mnt/scratch/winter_data")
CACHE_DIR = Path("/mnt/scratch/winter_cache")
OUT_DIR = Path("/mnt/scratch/winter_fp2_revised_out")


def main() -> None:
    torch.set_num_threads(8)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    report = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "status": "completed"}

    # 1. Tiny CNN resolution (16/32/64px) & representation (Raw vs RobustNorm) screen on shared FP1 cache
    mm_tr = MemmapFeatureCache(CACHE_DIR, "shared_cand_bench_v1_train_patches")
    mm_va = MemmapFeatureCache(CACHE_DIR, "shared_cand_bench_v1_val_patches")
    meta_p = CACHE_DIR / "shared_cand_bench_v1_meta.json"
    if mm_tr.exists() and mm_va.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text())
        _, tr_arr, _ = mm_tr.open_readonly()
        _, va_arr, _ = mm_va.open_readonly()
        tr_p, tr_y = np.asarray(tr_arr), np.array(meta["tr_labels"])
        va_p, va_y = np.asarray(va_arr), np.array(meta["va_labels"])

        def _prep(arr, mode):
            if mode == "raw":
                return torch.from_numpy(arr.astype(np.float32) / 255.0)[:, None]
            out = np.stack([compute_thermal_representations(p)["robust_p5_p95"] for p in arr])
            return torch.from_numpy(out.astype(np.float32) / 255.0)[:, None]

        res_screen = {}
        for mode in ("raw", "robust_norm"):
            tx_all, vx_all = _prep(tr_p, mode), _prep(va_p, mode)
            for sz in (16, 32, 64):
                torch.manual_seed(42)
                m = build_crop_verifier("standard", 16, in_ch=1)
                tx = F.interpolate(tx_all, size=(sz, sz), mode="bilinear", align_corners=False)
                vx = F.interpolate(vx_all, size=(sz, sz), mode="bilinear", align_corners=False)
                opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
                ty = torch.from_numpy(tr_y).long()
                for _ in range(10):
                    perm = torch.randperm(len(ty))
                    for i in range(0, len(ty), 128):
                        idx = perm[i : i + 128]
                        loss = F.cross_entropy(m(tx[idx]), ty[idx])
                        opt.zero_grad(); loss.backward(); opt.step()
                m.eval()
                with torch.no_grad():
                    probs = torch.softmax(m(vx), dim=-1)[:, 1].numpy()
                res_screen[f"std16_{mode}_{sz}px"] = round(float(roc_auc_score(va_y, probs)), 4)
        report["cpu_resolution_and_norm_screen"] = res_screen
        print("[CPU 1/3] Resolution & Norm Screen:", res_screen, flush=True)

    # 2. BIRDSAI Diagnostic Human vs Animal Crop Discrimination (read-only!)
    b_root = DATA_ROOT / "birdsai/test_real/TestReal"
    ann_dir, img_root = b_root / "annotations", b_root / "images"
    h_feats, a_feats = [], []
    for cp in sorted(ann_dir.glob("*.csv"))[:8]:
        sdir = img_root / cp.stem
        if not sdir.exists():
            continue
        by_fr = defaultdict(list)
        for line in cp.read_text().splitlines():
            p = line.strip().split(",")
            if len(p) >= 7:
                by_fr[int(p[0])].append((int(float(p[2])), int(float(p[3])), int(float(p[4])), int(float(p[5])), int(p[6])))
        for idx, ip in enumerate(sorted(sdir.glob("*.jpg"))[:60]):
            if len(h_feats) >= 400 and len(a_feats) >= 400:
                break
            g = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            hh, ww = g.shape[:2]
            for x, y, w, h, sp in by_fr.get(idx, []):
                cx, cy = x + w // 2, y + h // 2
                crop = g[max(0, cy - 16) : min(hh, cy + 16), max(0, cx - 16) : min(ww, cx + 16)]
                if crop.size == 0:
                    continue
                f = extract_14_math_features(cv2.resize(crop, (32, 32)))
                # BIRDSAI MOT CSV col 6 (class): 1 = human, 0 = animal
                if sp == 1 and len(h_feats) < 400:
                    h_feats.append(f)
                elif sp == 0 and len(a_feats) < 400:
                    a_feats.append(f)
    if len(h_feats) >= 40 and len(a_feats) >= 40:
        X = np.vstack([h_feats, a_feats])
        y = np.array([1] * len(h_feats) + [0] * len(a_feats))
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(y))
        sp_i = int(0.75 * len(y))
        sc = StandardScaler().fit(X[perm[:sp_i]])
        ha_res = {"n_humans": len(h_feats), "n_animals": len(a_feats)}
        for cname, clf in [("logreg", LogisticRegression(max_iter=500)), ("rf", RandomForestClassifier(n_estimators=100, n_jobs=8, random_state=42)), ("histgb", HistGradientBoostingClassifier(random_state=42))]:
            clf.fit(sc.transform(X[perm[:sp_i]]), y[perm[:sp_i]])
            ha_res[cname] = round(float(roc_auc_score(y[perm[sp_i:]], clf.predict_proba(sc.transform(X[perm[sp_i:]]))[:, 1])), 4)
        report["birdsai_diagnostic_human_vs_animal_auc"] = ha_res
        print("[CPU 2/3] BIRDSAI Human vs Animal AUCs:", ha_res, flush=True)

    # 3. ONNX Runtime CPU FP32 Latency & Thread Scaling (1 vs 4 vs 8 threads, batch=20 cands)
    onnx_dir = OUT_DIR / "onnx_bench"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    x_dummy = torch.randn(20, 1, 64, 64)
    x_np = x_dummy.numpy()
    onnx_bench = {}
    for label, arch, w in [("standard_35k", "standard", 24), ("ghost_10k", "ghost", 16), ("depthwise_15k", "depthwise", 32)]:
        m = build_crop_verifier(arch, w, in_ch=1).eval()
        op = onnx_dir / f"{label}.onnx"
        torch.onnx.export(m, x_dummy, str(op), input_names=["x"], output_names=["logits"], opset_version=17)
        for n_thr in (1, 4, 8):
            so = ort.SessionOptions()
            so.intra_op_num_threads = n_thr
            so.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(op), sess_options=so, providers=["CPUExecutionProvider"])
            for _ in range(5):
                sess.run(None, {"x": x_np})
            ts = []
            for _ in range(50):
                t_s = time.perf_counter()
                sess.run(None, {"x": x_np})
                ts.append((time.perf_counter() - t_s) * 1000.0)
            onnx_bench[f"{label}_onnx_t{n_thr}"] = {"p50_ms": round(float(np.percentile(ts, 50)), 2), "p95_ms": round(float(np.percentile(ts, 95)), 2)}
    report["onnx_cpu_thread_scaling_batch20"] = onnx_bench
    report["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)
    (OUT_DIR / "fp2_revised_cpu_lane_report.json").write_text(json.dumps(report, indent=2))
    print(f"[CPU LANE COMPLETE] ({report['elapsed_minutes']}m) ONNX={onnx_bench}", flush=True)


if __name__ == "__main__":
    main()
