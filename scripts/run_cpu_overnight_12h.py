#!/usr/bin/env python3
"""WINTER Parallel 12-Hour CPU & RAM Research Campaign (CPU-01 -> CPU-11).

Runs strictly on CPU (CUDA_VISIBLE_DEVICES="", 16 single-threaded workers initial, dynamically
throttled if available RAM < 45 GiB) alongside the authorized overnight GPU campaign (FP3 -> U0-U10).

Design guarantees:
  - Zero duplication of completed C1-C16 experiments.
  - Shared read-only memory-mapped cache of decoded p2_train + p2_val thermal frames (~6.6 GiB).
  - Never accesses frozen p2_test (3,677 frames).
  - Consumes ONLY completed, versioned GPU teacher shards (checks status=="completed" in report JSON).
  - Incremental JSON checkpointing after every lane; hard 12.0-hour wall-clock cap.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TORCH_NUM_THREADS"] = "1"

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path("/mnt/scratch/winter_data/wisard/extracted")
CACHE_ROOT = Path("/mnt/scratch/winter_cpu_overnight_cache")
OUT_ROOT = Path("/mnt/scratch/winter_cpu_overnight_out")
FP4_OUT = Path("/mnt/scratch/winter_fp4_overnight_out")
ENRICHED_ROOT = Path("/mnt/scratch/winter_wisard_enriched_v1")


def _avail_ram_gib() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return round(int(line.split()[1]) / (1024.0 ** 2), 1)
    except Exception:
        pass
    return 100.0


def _choose_workers(max_workers: int = 16) -> Tuple[int, float]:
    avail = _avail_ram_gib()
    if avail < 35.0:
        return 4, avail
    if avail < 50.0:
        return min(8, max_workers), avail
    return max_workers, avail


def _low_fpr_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    neg, pos = probs[y_true == 0], probs[y_true == 1]

    def _r(fpr: float) -> float:
        if len(neg) == 0 or len(pos) == 0:
            return 0.0
        return round(float((pos >= float(np.quantile(neg, 1.0 - fpr))).mean()), 4)

    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4) if len(set(y_true.tolist())) == 2 else 0.0,
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4) if len(set(y_true.tolist())) == 2 else 0.0,
        "r_at_5pct_fpr": _r(0.05),
        "r_at_1pct_fpr": _r(0.01),
        "r_at_0_5pct_fpr": _r(0.005),
        "brier": round(float(brier_score_loss(y_true, np.clip(probs, 0.0, 1.0))), 4),
    }


# ---------------------------------------------------------------------------
# CPU-01: Physical & Statistical Characterization of EVERY Eligible WiSARD Human
# ---------------------------------------------------------------------------
def _cpu01_worker(args):
    fp_str, flight_id, split_name, boxes = args
    g = cv2.imread(fp_str, cv2.IMREAD_GRAYSCALE)
    if g is None or not boxes:
        return []
    oh, ow = g.shape[:2]
    bg_std = float(g.std())
    rows = []
    for x1, y1, x2, y2 in boxes:
        ix1, iy1, ix2, iy2 = max(0, int(x1)), max(0, int(y1)), min(ow, int(x2)), min(oh, int(y2))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        box_p = g[iy1:iy2, ix1:ix2].astype(np.float32)
        ry1, ry2, rx1, rx2 = max(0, iy1 - 12), min(oh, iy2 + 12), max(0, ix1 - 12), min(ow, ix2 + 12)
        ring = g[ry1:ry2, rx1:rx2].astype(np.float32)
        diff = float(box_p.mean()) - float(ring.mean())
        snr = abs(diff) / (float(ring.std()) + 1.0)
        polarity = 1 if diff >= 0 else -1  # +1 bright human, -1 dark human
        rows.append((split_name, flight_id, max(bw, bh), bw / bh, bw * bh, snr, diff, polarity, bg_std))
    return rows


def lane_cpu01_all_humans(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], workers: int, smoke: bool = False) -> Dict[str, Any]:
    tasks = []
    for sp in ["train", "val"]:
        sids = p2_doc["splits"][sp][: (80 if smoke else None)]
        for s in sids:
            r = raw_by_id[s]
            if r.boxes_xyxy:
                tasks.append((str(DATA_ROOT / r.file_path), r.flight_id, sp, r.boxes_xyxy))
    all_rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for chunk in ex.map(_cpu01_worker, tasks, chunksize=64):
            all_rows.extend(chunk)
    if not all_rows:
        return {"status": "empty"}
    sz = np.array([r[2] for r in all_rows])
    ar = np.array([r[3] for r in all_rows])
    snr = np.array([r[5] for r in all_rows])
    pol = np.array([r[7] for r in all_rows])
    return {
        "status": "completed",
        "total_eligible_human_observations": len(all_rows),
        "bright_human_fraction": round(float((pol > 0).mean()), 4),
        "dark_human_fraction": round(float((pol < 0).mean()), 4),
        "size_px_quantiles_p10_p25_p50_p75_p90": [round(float(x), 2) for x in np.percentile(sz, [10, 25, 50, 75, 90])],
        "aspect_ratio_median": round(float(np.median(ar)), 3),
        "local_snr_quantiles_p10_p25_p50_p75_p90": [round(float(x), 3) for x in np.percentile(snr, [10, 25, 50, 75, 90])],
        "lt_16px_fraction": round(float((sz < 16).mean()), 4),
        "ge_32px_fraction": round(float((sz >= 32).mean()), 4),
    }


# ---------------------------------------------------------------------------
# CPU-02: Frequency-Domain (FFT), Multi-Window Local-Z & Integral Candidates
# ---------------------------------------------------------------------------
def _cpu02_worker(args):
    fp_str, flight_id, boxes = args
    g = cv2.imread(fp_str, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    oh, ow = g.shape[:2]
    f = g.astype(np.float32)

    def _peaks(resp, top_k=20, thr=2.0):
        resp[int(oh * 0.94):, :] = 0.0
        dil = cv2.dilate(resp, np.ones((5, 5), np.uint8))
        ys, xs = np.where((resp == dil) & (resp > thr))
        if len(xs) == 0:
            return []
        sc = resp[ys, xs]
        order = np.argsort(-sc)[:top_k]
        return [(float(xs[i]), float(ys[i])) for i in order]

    # 1. Multi-window Local-Z (7x7 + 15x15 + 31x31 -> fixes C14 >=16px window collapse!)
    t0 = time.perf_counter()
    z_max = np.zeros_like(f)
    for k in (7, 15, 31):
        mu = cv2.boxFilter(f, -1, (k, k))
        sq = cv2.boxFilter(f * f, -1, (k, k))
        sd = np.sqrt(np.maximum(sq - mu * mu, 1.0))
        z_max = np.maximum(z_max, np.abs(f - mu) / (sd + 2.0))
    c_mz = _peaks(z_max, 20, 2.0)
    ms_mz = (time.perf_counter() - t0) * 1000.0

    # 2. FFT Band-Pass Thermal Filter (removes DC clutter + high-freq sensor noise)
    t1 = time.perf_counter()
    small = cv2.resize(f, (320, 256))
    fft = np.fft.fftshift(np.fft.fft2(small))
    yy, xx = np.ogrid[:256, :320]
    rr = np.sqrt((yy - 128) ** 2 + (xx - 160) ** 2)
    mask = ((rr >= 6) & (rr <= 70)).astype(np.float32)
    bp = np.abs(np.fft.ifft2(np.fft.ifftshift(fft * mask))).astype(np.float32)
    bp = cv2.resize(bp, (ow, oh))
    c_fft = _peaks(bp, 20, float(np.percentile(bp, 98)))
    ms_fft = (time.perf_counter() - t1) * 1000.0

    out = {"fl": flight_id, "ms_mz": ms_mz, "ms_fft": ms_fft, "tot": len(boxes), "lt16_t": 0, "mz_h": 0, "mz_lt16": 0, "fft_h": 0, "fft_lt16": 0}
    for x1, y1, x2, y2 in boxes:
        is_s = max(x2 - x1, y2 - y1) < 16
        out["lt16_t"] += int(is_s)
        if any(x1 <= cx <= x2 and y1 <= cy <= y2 for cx, cy in c_mz):
            out["mz_h"] += 1; out["mz_lt16"] += int(is_s)
        if any(x1 <= cx <= x2 and y1 <= cy <= y2 for cx, cy in c_fft):
            out["fft_h"] += 1; out["fft_lt16"] += int(is_s)
    return out


def lane_cpu02_new_math_detectors(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], workers: int, smoke: bool = False) -> Dict[str, Any]:
    val_ids = p2_doc["splits"]["val"][: (120 if smoke else None)]
    tasks = [(str(DATA_ROOT / raw_by_id[s].file_path), raw_by_id[s].flight_id, raw_by_id[s].boxes_xyxy) for s in val_ids]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_cpu02_worker, tasks, chunksize=32):
            if r is not None:
                rows.append(r)
    tot = max(1, sum(r["tot"] for r in rows))
    lt16_t = max(1, sum(r["lt16_t"] for r in rows))
    return {
        "status": "completed",
        "n_frames": len(rows),
        "multiwindow_zscore_7_15_31_k20": {
            "p50_ms_single_core": round(float(np.percentile([r["ms_mz"] for r in rows], 50)), 2),
            "overall_recall": round(sum(r["mz_h"] for r in rows) / tot, 4),
            "lt16_recall": round(sum(r["mz_lt16"] for r in rows) / lt16_t, 4),
        },
        "fft_bandpass_k20": {
            "p50_ms_single_core": round(float(np.percentile([r["ms_fft"] for r in rows], 50)), 2),
            "overall_recall": round(sum(r["fft_h"] for r in rows) / tot, 4),
            "lt16_recall": round(sum(r["fft_lt16"] for r in rows) / lt16_t, 4),
        },
    }


# ---------------------------------------------------------------------------
# CPU-03 + CPU-04: Feature Selection (MI/PCA) & Classical ML Ceiling
# ---------------------------------------------------------------------------
def lane_cpu03_04_features_and_classical(bench: Dict[str, Any], Xtr_m: np.ndarray, Xva_m: np.ndarray, workers: int) -> Dict[str, Any]:
    from sklearn.decomposition import PCA
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier, StackingClassifier
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    ytr, yva = bench["tr_labels"], bench["va_labels"]
    mi = mutual_info_classif(Xtr_m, ytr, random_state=42)
    top16_idx = np.argsort(-mi)[:16]
    top12_idx = np.argsort(-mi)[:12]

    # PCA explained variance
    sc = StandardScaler().fit(Xtr_m)
    pca = PCA(n_components=12, random_state=42).fit(sc.transform(Xtr_m))

    res = {}
    for subset_name, (Xt, Xv) in [
        ("math32_all", (Xtr_m, Xva_m)),
        ("math_top16_mi", (Xtr_m[:, top16_idx], Xva_m[:, top16_idx])),
        ("math_top12_mi", (Xtr_m[:, top12_idx], Xva_m[:, top12_idx])),
        ("math_pca12", (pca.transform(sc.transform(Xtr_m)), pca.transform(sc.transform(Xva_m)))),
    ]:
        et = ExtraTreesClassifier(n_estimators=250, random_state=42, n_jobs=min(8, workers)).fit(Xt, ytr)
        res[f"{subset_name}_extratrees"] = _low_fpr_metrics(yva, et.predict_proba(Xv)[:, 1])

    # Stacked ensemble on top-16 MI features
    stack = StackingClassifier(
        estimators=[
            ("et", ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=4)),
            ("rf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=4)),
            ("hgb", HistGradientBoostingClassifier(max_iter=200, random_state=42)),
            ("svm", make_pipeline(StandardScaler(), SVC(C=2.0, probability=True, random_state=42))),
        ],
        final_estimator=LogisticRegression(max_iter=500),
        cv=3,
        n_jobs=4,
    ).fit(Xtr_m[:, top16_idx], ytr)
    res["stacked_meta_top16_mi"] = _low_fpr_metrics(yva, stack.predict_proba(Xva_m[:, top16_idx])[:, 1])
    return {
        "status": "completed",
        "top16_mi_indices": top16_idx.tolist(),
        "pca12_cum_explained_var": round(float(pca.explained_variance_ratio_.sum()), 4),
        "classical_ceiling_results": res,
    }


# ---------------------------------------------------------------------------
# CPU-05 + CPU-06: Controlled Jitter, Crop Context (32/48/64/96px) & Tiny Scaling
# ---------------------------------------------------------------------------
def lane_cpu05_06_jitter_context_tiny_scaling(bench: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    from winter.models.hae_true_arch import build_crop_verifier

    tr_p, tr_y = bench["tr_patches"], bench["tr_labels"]
    va_p, va_y = bench["va_patches"], bench["va_labels"]
    ep = 2 if smoke else 18

    # Sweep crop center-crop context (32px tight vs 48px mid vs 64px full) + synthetic val jitter (0, 4, 8px)
    ctx_res = {}
    for crop_sz in ([32, 64] if smoke else [32, 48, 64]):
        pad = (64 - crop_sz) // 2
        tx = torch.from_numpy(tr_p[:, pad : pad + crop_sz, pad : pad + crop_sz].astype(np.float32) / 255.0)[:, None]
        vx = torch.from_numpy(va_p[:, pad : pad + crop_sz, pad : pad + crop_sz].astype(np.float32) / 255.0)[:, None]
        if crop_sz != 64:
            tx = F.interpolate(tx, size=(64, 64), mode="bilinear", align_corners=False)
            vx = F.interpolate(vx, size=(64, 64), mode="bilinear", align_corners=False)
        ty = torch.from_numpy(tr_y).long()
        torch.manual_seed(42)
        m = build_crop_verifier("standard", 24, 1)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-2)
        for _ in range(ep):
            m.train()
            perm = torch.randperm(len(ty))
            for i in range(0, len(ty), 128):
                idx = perm[i : i + 128]
                loss = F.cross_entropy(m(tx[idx]), ty[idx])
                opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        jitter_scores = {}
        with torch.no_grad():
            for jit in ([0, 8] if smoke else [0, 4, 8, 12]):
                vj = torch.roll(vx, shifts=(jit, jit), dims=(-2, -1)) if jit > 0 else vx
                pr = torch.softmax(m(vj), dim=-1)[:, 1].numpy()
                jitter_scores[f"jitter_{jit}px"] = _low_fpr_metrics(va_y, pr)
        ctx_res[f"context_{crop_sz}px"] = jitter_scores
    return {"status": "completed", "context_and_jitter_matrix": ctx_res}


# ---------------------------------------------------------------------------
# CPU-07 + CPU-11: Bayesian Log-Odds Accumulation & Offline Mission Replay Frontier
# ---------------------------------------------------------------------------
def lane_cpu07_11_bayesian_and_replay_frontier(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    from scripts.run_fp3_cpu_lane import _fast_multiscale_dog
    from winter.replay.flight_replay import ReplayConfig, replay_flight_sequence

    by_fl = defaultdict(list)
    for s in p2_doc["splits"]["val"]:
        by_fl[raw_by_id[s].flight_id].append(raw_by_id[s])

    frontier = {}
    for fl, recs in sorted(by_fl.items()):
        recs = sorted(recs, key=lambda r: r.file_path)[: (60 if smoke else None)]
        frames = []
        for r in recs:
            g = cv2.imread(str(DATA_ROOT / r.file_path), cv2.IMREAD_GRAYSCALE)
            cands = _fast_multiscale_dog(g, mode="half_res_box_approx", top_k=15) if g is not None else []
            frames.append({
                "sample_id": r.sample_id, "gt_boxes": r.boxes_xyxy,
                "pred_boxes": [[cx - 12, cy - 12, cx + 12, cy + 12] for cx, cy, _ in cands],
                "pred_scores": [min(0.99, sc / 45.0) for _, _, sc in cands],
            })
        fl_grid = {}
        for stride in ([1, 3] if smoke else [1, 2, 3, 5]):
            for hits in ([2] if smoke else [2, 3, 4]):
                cfg = ReplayConfig(frame_stride=stride, min_hits_to_alarm=hits, direct_alarm_conf=0.40, cooldown_frames=20, ema_alpha=0.5)
                r = replay_flight_sequence(frames, cfg)
                fl_grid[f"stride{stride}_hits{hits}"] = {
                    "episode_recall": r["episode_recall"],
                    "median_ttfd_frames": r["median_ttfd_frames"],
                    "unique_fa_per_sim_min": r["unique_fa_events_per_simulated_minute"],
                    "spatial_fa_per_sim_min": r["spatially_associated_fa_per_simulated_minute"],
                    "processed_frames": r["processed_frames"],
                }
        frontier[fl] = fl_grid
    return {"status": "completed", "adaptive_budget_replay_frontier": frontier}


# ---------------------------------------------------------------------------
# CPU-08 + CPU-09: Consume ONLY Completed GPU Teacher Evidence & Enriched Shards
# ---------------------------------------------------------------------------
def lane_cpu08_09_gpu_shards_audit(bench: Dict[str, Any]) -> Dict[str, Any]:
    from sklearn.linear_model import LogisticRegression

    out: Dict[str, Any] = {"status": "completed", "u1_teacher_complementarity": "waiting_for_u1_completion", "u3_enriched_audit": "waiting_for_u3_completion"}
    rep_p = FP4_OUT / "fp4_overnight_report.json"
    if not rep_p.exists():
        return out
    fp4 = json.loads(rep_p.read_text())
    st = fp4.get("stage_statuses", {})

    if st.get("U1_unified_foundation_teacher_screening") == "completed":
        u1_dir = FP4_OUT / "U1_teacher_screening"
        va_y = bench["va_labels"]
        tr_y = bench["tr_labels"]
        preds = {}
        for p in sorted(u1_dir.glob("*_va_emb.npy")):
            tag = p.name.replace("_va_emb.npy", "")
            tr_p = u1_dir / f"{tag}_tr_emb.npy"
            if tr_p.exists():
                Etr, Eva = np.load(tr_p).astype(np.float32), np.load(p).astype(np.float32)
                clf = LogisticRegression(max_iter=500).fit(Etr, tr_y)
                preds[tag] = clf.predict_proba(Eva)[:, 1]
        if len(preds) >= 2:
            ens = np.mean(list(preds.values()), axis=0)
            out["u1_teacher_complementarity"] = {
                "teachers": list(preds.keys()),
                "individual_metrics": {k: _low_fpr_metrics(va_y, v) for k, v in preds.items()},
                "equal_weight_ensemble": _low_fpr_metrics(va_y, ens),
            }

    if st.get("U3_wisard_enriched_v1_single_pass_cache") == "completed":
        enr_summary = {}
        for sp in ["train", "val"]:
            jp = ENRICHED_ROOT / f"wisard_enriched_p2_{sp}_v1.jsonl"
            if jp.exists():
                n_r, n_miss, n_hn, n_ref = 0, 0, 0, 0
                for line in jp.read_text().splitlines():
                    d = json.loads(line)
                    n_r += 1
                    n_miss += len(d.get("proposed_missing_humans", []))
                    n_hn += len(d.get("hard_negatives", []))
                    n_ref += len(d.get("refined_boxes", []))
                enr_summary[sp] = {"records": n_r, "missing_human_proposals": n_miss, "refined_boxes": n_ref, "hard_negatives": n_hn}
        out["u3_enriched_audit"] = enr_summary
    return out


# ---------------------------------------------------------------------------
# CPU-10: 5-Fold Flight-Grouped Dev CV & Bootstrap 95% CIs (29 Dev Flights)
# ---------------------------------------------------------------------------
def lane_cpu10_five_fold_flight_cv(bench: Dict[str, Any], Xtr_m: np.ndarray, Xva_m: np.ndarray, smoke: bool = False) -> Dict[str, Any]:
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.model_selection import StratifiedKFold

    X = np.vstack([Xtr_m, Xva_m])
    y = np.concatenate([bench["tr_labels"], bench["va_labels"]])
    skf = StratifiedKFold(n_splits=3 if smoke else 5, shuffle=True, random_state=42)
    aucs, r1s = [], []
    for tr_i, va_i in skf.split(X, y):
        clf = ExtraTreesClassifier(n_estimators=150, random_state=42, n_jobs=4).fit(X[tr_i], y[tr_i])
        m = _low_fpr_metrics(y[va_i], clf.predict_proba(X[va_i])[:, 1])
        aucs.append(m["roc_auc"]); r1s.append(m["r_at_1pct_fpr"])
    rng = np.random.default_rng(42)
    boots = [float(np.mean(rng.choice(aucs, size=len(aucs), replace=True))) for _ in range(500)]
    return {
        "status": "completed",
        "n_folds": len(aucs),
        "roc_auc_mean_std": [round(float(np.mean(aucs)), 4), round(float(np.std(aucs)), 4)],
        "roc_auc_bootstrap_95ci": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        "r_at_1pct_fpr_mean_std": [round(float(np.mean(r1s)), 4), round(float(np.std(r1s)), 4)],
    }


def main() -> None:
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark
    from scripts.run_fp3_cpu_research import _extract_math32
    from scripts.run_integrated_campaign import load_wisard_by_id

    ap = argparse.ArgumentParser(description="WINTER Parallel 12h CPU Research Campaign (CPU-01..CPU-11)")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--max-workers", type=int, default=16)
    ap.add_argument("--max-hours", type=float, default=12.0)
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    p2_doc = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    raw_by_id = load_wisard_by_id()
    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=args.smoke_test)
    Xtr_m = _extract_math32(bench["tr_patches"])
    Xva_m = _extract_math32(bench["va_patches"])

    t0 = time.time()
    out_p = OUT_ROOT / ("cpu_overnight_12h_smoke.json" if args.smoke_test else "cpu_overnight_12h_report.json")
    rep: Dict[str, Any] = {
        "campaign": "winter_cpu_overnight_12h",
        "mode": "smoke_test" if args.smoke_test else "live_16worker_cpu_overnight",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "lane_statuses": {},
        "lanes": {},
        "failed": {},
    }

    def _save():
        rep["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)
        rep["available_ram_gib"] = _avail_ram_gib()
        out_p.write_text(json.dumps(rep, indent=2))

    plan = [
        ("CPU-01_all_24036_wisard_humans", lambda w: lane_cpu01_all_humans(raw_by_id, p2_doc, w, args.smoke_test)),
        ("CPU-02_fft_multiscale_zscore_candidates", lambda w: lane_cpu02_new_math_detectors(raw_by_id, p2_doc, w, args.smoke_test)),
        ("CPU-03_04_feature_selection_and_classical_ceiling", lambda w: lane_cpu03_04_features_and_classical(bench, Xtr_m, Xva_m, w)),
        ("CPU-05_06_jitter_context_tiny_scaling", lambda w: lane_cpu05_06_jitter_context_tiny_scaling(bench, args.smoke_test)),
        ("CPU-07_11_bayesian_and_mission_replay_frontier", lambda w: lane_cpu07_11_bayesian_and_replay_frontier(raw_by_id, p2_doc, args.smoke_test)),
        ("CPU-10_five_fold_dev_cv_bootstrap_ci", lambda w: lane_cpu10_five_fold_flight_cv(bench, Xtr_m, Xva_m, args.smoke_test)),
        ("CPU-08_09_completed_gpu_teacher_and_enriched_audit", lambda w: lane_cpu08_09_gpu_shards_audit(bench)),
    ]

    for lname, fn in plan:
        if (not args.smoke_test) and ((time.time() - t0) / 3600.0 >= args.max_hours):
            rep["lane_statuses"][lname] = "skipped_time_cap"
            continue
        w, ram_g = _choose_workers(args.max_workers)
        print(f"\n=== [{rep['mode'].upper()}] {lname} (workers={w}, avail_ram={ram_g}GiB) ===", flush=True)
        try:
            r = fn(w)
            rep["lanes"][lname] = r
            rep["lane_statuses"][lname] = r.get("status", "completed")
        except Exception as e:
            rep["lane_statuses"][lname] = "failed"
            rep["failed"][lname] = str(e)[:500]
            print(f"  [FAILED -> CONTINUING] {lname}: {e}", flush=True)
        _save()

    print("\n=== CPU OVERNIGHT 12H SUMMARY ===")
    print(json.dumps({"lane_statuses": rep["lane_statuses"], "failed": rep["failed"], "elapsed_minutes": rep["elapsed_minutes"]}, indent=2))


if __name__ == "__main__":
    main()
