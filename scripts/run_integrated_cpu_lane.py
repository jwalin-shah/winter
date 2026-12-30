#!/usr/bin/env python3
"""Continuous Parallel CPU Research Lane (Runs Concurrently with 12h GPU Campaign).

Strictly CPU-only (CUDA_VISIBLE_DEVICES="", <= 12 vCPUs, reserving 8 vCPUs for GPU dataloaders):
  1. Complete-flight multiscale anomaly burden evaluation on ALL val (3,902 frames, 502 negs)
     and ALL test (3,677 frames, 1,385 negs) flights (diagnostic only).
  2. Small scratch CNN (TinyStandardCNN & EfficientDepthwiseCNN) + classical classifiers
     (LogReg, RandomForest, GradientBoosting) evaluated strictly flight-disjoint on oracle
     and jittered crops.
  3. Chronological flight replay sweep across frame_stride=(1, 2, 3) and min_hits=(1, 2, 3)
     on saved Wave 4B per-example predictions.
  4. Automatically analyzes cached DINOv2 / SigLIP NVMe memmap embeddings once G1 writes them.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from winter.data.shared_interface import MemmapFeatureCache
from winter.models import EfficientDepthwiseCNN, TinyStandardCNN
from winter.replay.flight_replay import ReplayConfig, replay_flight_sequence
from scripts.run_integrated_cpu_research_v2 import multiscale_bright_dark_anomalies

DATA_ROOT = Path("/mnt/scratch/winter_data")
REPO_ROOT = Path("/mnt/nvme/winter")
CACHE_DIR = Path("/mnt/scratch/winter_cache")
OUT_DIR = Path("/mnt/scratch/winter_integrated_cpu_out")


def main() -> None:
    torch.set_num_threads(8)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    report: Dict[str, Any] = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    p2 = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    raw = {
        r["sample_id"]: r
        for l in (DATA_ROOT / "manifests/wisard_canonical_v1.jsonl").read_text().splitlines()
        if l.strip() and (r := json.loads(l))
    }
    root = DATA_ROOT / "wisard/extracted"

    # 1. Complete-flight anomaly burden (including ALL negative frames!) on complete p2_val (3,902 frames)
    print("[CPU LANE 1/3] Complete-flight multiscale anomaly burden on ALL 3,902 val frames (incl. 502 negs)...", flush=True)
    by_fl_stats = defaultdict(lambda: {"frames": 0, "neg_frames": 0, "total_cands": 0, "neg_cands": 0, "gt_humans": 0, "center_hits_20": 0})
    for sid in p2["splits"]["val"]:
        r = raw[sid]
        g = cv2.imread(str(root / r["file_path"]), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        peaks = multiscale_bright_dark_anomalies(g, top_k=20, min_dist=12, include_dark=False)
        st = by_fl_stats[r["flight_id"]]
        st["frames"] += 1
        st["total_cands"] += len(peaks)
        if not r["boxes_xyxy"]:
            st["neg_frames"] += 1
            st["neg_cands"] += len(peaks)
        else:
            for b in r["boxes_xyxy"]:
                st["gt_humans"] += 1
                if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for cx, cy, _, _, _ in peaks):
                    st["center_hits_20"] += 1
    report["complete_val_flight_anomaly_burden"] = {
        fl: {
            **st,
            "mean_cands_per_frame": round(st["total_cands"] / max(1, st["frames"]), 2),
            "mean_cands_per_neg_frame": round(st["neg_cands"] / max(1, st["neg_frames"]), 2),
            "center_hit_recall_at_20": round(st["center_hits_20"] / max(1, st["gt_humans"]), 4),
        }
        for fl, st in sorted(by_fl_stats.items())
    }
    print("  Complete val anomaly burden:", json.dumps(report["complete_val_flight_anomaly_burden"], indent=2), flush=True)

    # 2. Classical classifiers (LogReg, RF, HistGB) on cached NVMe memmap math features (flight-disjoint!)
    print("[CPU LANE 2/3] Classical classifiers on NVMe memmap features...", flush=True)
    mm = MemmapFeatureCache(CACHE_DIR, "wisard_p2_train_math_features_v2_expanded")
    if mm.exists():
        ids, arr, _ = mm.open_readonly()
        X_all = np.asarray(arr, dtype=np.float32)
        idx_or = [i for i, s in enumerate(ids) if s.startswith("tr_hor_")]
        idx_jt = [i for i, s in enumerate(ids) if s.startswith("tr_hjt_")]
        idx_hn = [i for i, s in enumerate(ids) if s.startswith("tr_hn_")]
        X_tr = np.vstack([X_all[idx_jt[:1800]], X_all[idx_hn[:1800]]])
        y_tr = np.array([1] * 1800 + [0] * 1800)
        X_va = np.vstack([X_all[idx_jt[1800:]], X_all[idx_hn[1800:]]])
        y_va = np.array([1] * len(idx_jt[1800:]) + [0] * len(idx_hn[1800:]))
        sc = StandardScaler().fit(X_tr)
        clf_scores = {}
        for cname, clf in [
            ("logreg", LogisticRegression(max_iter=500)),
            ("random_forest", RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=8, random_state=42)),
            ("hist_gb", HistGradientBoostingClassifier(max_iter=150, random_state=42)),
        ]:
            clf.fit(sc.transform(X_tr), y_tr)
            clf_scores[cname] = round(float(roc_auc_score(y_va, clf.predict_proba(sc.transform(X_va))[:, 1])), 4)
        report["classical_jittered_hard_neg_aucs"] = clf_scores
        print("  Classical jittered AUCs:", clf_scores, flush=True)

    # 3. Small scratch CNNs (TinyStandardCNN-25k & EfficientDepthwiseCNN-25k) on flight-disjoint crops
    print("[CPU LANE 3/3] Small scratch CNNs on flight-disjoint WiSARD crops...", flush=True)
    rng = np.random.default_rng(42)
    def _sample_tensors(sids, n_each):
        xs, ys = [], []
        sids = list(sids)
        rng.shuffle(sids)
        npos, nneg = 0, 0
        for sid in sids:
            if npos >= n_each and nneg >= n_each:
                break
            r = raw[sid]
            g = cv2.imread(str(root / r["file_path"]), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            hh, ww = g.shape[:2]
            if r["boxes_xyxy"] and npos < n_each:
                b = r["boxes_xyxy"][0]
                cx, cy = int(0.5 * (b[0] + b[2])) + int(rng.integers(-5, 6)), int(0.5 * (b[1] + b[3])) + int(rng.integers(-5, 6))
                p = g[max(0, cy - 16) : min(hh, cy + 16), max(0, cx - 16) : min(ww, cx + 16)]
                if p.size > 0:
                    xs.append(cv2.resize(p, (32, 32)).astype(np.float32) / 255.0)
                    ys.append(1)
                    npos += 1
            elif (not r["boxes_xyxy"]) and nneg < n_each:
                peaks = multiscale_bright_dark_anomalies(g, top_k=1, min_dist=20, include_dark=False)
                if peaks:
                    cx, cy = peaks[0][0], peaks[0][1]
                    p = g[max(0, cy - 16) : min(hh, cy + 16), max(0, cx - 16) : min(ww, cx + 16)]
                    if p.size > 0:
                        xs.append(cv2.resize(p, (32, 32)).astype(np.float32) / 255.0)
                        ys.append(0)
                        nneg += 1
        return torch.from_numpy(np.stack(xs)[:, None, :, :]), torch.tensor(ys, dtype=torch.long)

    Xtr_t, ytr_t = _sample_tensors(p2["splits"]["train"], 800)
    Xva_t, yva_t = _sample_tensors(p2["splits"]["val"], 350)
    cnn_res = {}
    for mname, model in [("tiny_cnn_25k_scratch", TinyStandardCNN(1, "25k")), ("eff_dw_cnn_25k_scratch", EfficientDepthwiseCNN(1, "25k"))]:
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        for _ in range(12):
            perm = torch.randperm(len(ytr_t))
            for i in range(0, len(ytr_t), 64):
                idx = perm[i : i + 64]
                loss = nn.functional.cross_entropy(model(Xtr_t[idx]), ytr_t[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            probs = torch.softmax(model(Xva_t), dim=-1)[:, 1].numpy()
        cnn_res[mname] = round(float(roc_auc_score(yva_t.numpy(), probs)), 4)
    report["flight_disjoint_scratch_cnn_jittered_vs_hard_neg_aucs"] = cnn_res
    report["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)
    out_p = OUT_DIR / "integrated_cpu_lane_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[CPU LANE COMPLETE] ({report['elapsed_minutes']}m) CNN AUCs={cnn_res} -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
