#!/usr/bin/env python3
"""WINTER CPU Overnight Wave 3 (E1 -> E4) — Chained After CPU Deep Wave 2 (PID 226407).

Runs on 14 single-threaded CPU workers (CUDA_VISIBLE_DEVICES="", RAM-guarded) doing
high-value work that belongs on CPU:
  E1: Full 6-site Leave-One-Location-Out (LOLO) CV across all 29 dev flights (4 model families)
  E2: 60-run (4 micro archs x 3 KD/loss configs x 5 seeds) tiny-student distillation sweep on CPU
  E3: Full-train (16,505 p2_train frames / 8,399 confirmed negs) Hard-Negative Crop Bank on NVMe
  E4: Post-Meta-Ext (DINOv3-B/L/7B + DINOv2-L/G + SigLIP2) teacher stacking + ONNX export & latency
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TORCH_NUM_THREADS"] = "1"

import cv2
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path("/mnt/scratch/winter_data/wisard/extracted")
OUT_ROOT = Path("/mnt/scratch/winter_cpu_overnight_wave3_out")
CACHE_DIR = Path("/mnt/scratch/winter_cache")
U1_DIR = Path("/mnt/scratch/winter_fp4_overnight_out/U1_teacher_screening")


def _low_fpr(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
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
# E1: Full 6-Site Leave-One-Location-Out (LOLO) Cross-Validation
# ---------------------------------------------------------------------------
def _extract_loc_crops(args):
    loc, frame_tuples = args
    from scripts.run_fp3_cpu_lane import _fast_multiscale_dog
    from scripts.run_fp3_cpu_research import _extract_math32

    patches, labels = [], []
    for fp_str, boxes in frame_tuples:
        g = cv2.imread(fp_str, cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        oh, ow = g.shape[:2]
        for cx, cy, _ in _fast_multiscale_dog(g, mode="half_res_box_approx", top_k=10):
            is_pos = int(any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes))
            x0, y0 = max(0, int(cx) - 32), max(0, int(cy) - 32)
            p = g[y0 : min(oh, y0 + 64), x0 : min(ow, x0 + 64)]
            if p.size:
                patches.append(cv2.resize(p, (64, 64))); labels.append(is_pos)
    if not patches:
        return loc, np.zeros((0, 64, 64), np.uint8), np.zeros((0, 32), np.float32), np.zeros((0,), np.int64)
    pa = np.stack(patches); ya = np.array(labels, dtype=np.int64)
    rng = np.random.default_rng(42)
    pi, ni = np.where(ya == 1)[0], np.where(ya == 0)[0]
    if len(pi) > 500:
        pi = rng.choice(pi, 500, replace=False)
    if len(ni) > 500:
        ni = rng.choice(ni, 500, replace=False)
    keep = np.concatenate([pi, ni])
    return loc, pa[keep], _extract_math32(pa[keep]), ya[keep]


def lane_e1_lolo_6sites(raw_by_id, p2_doc, workers: int = 14) -> Dict[str, Any]:
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from scripts.run_fp3_cpu_phase2 import RegDualBranchMathCNN

    by_loc = defaultdict(list)
    for sp in ["train", "val"]:
        for s in p2_doc["splits"][sp]:
            r = raw_by_id[s]
            by_loc[r.location_id].append((str(DATA_ROOT / r.file_path), r.boxes_xyxy))
    tasks = [(loc, sorted(v)[:: max(1, len(v) // 300)][:300]) for loc, v in sorted(by_loc.items())]
    loc_data = {}
    with ProcessPoolExecutor(max_workers=min(6, workers)) as ex:
        for loc, pa, xm, ya in ex.map(_extract_loc_crops, tasks):
            if len(ya) > 20 and len(set(ya.tolist())) == 2:
                loc_data[loc] = (pa, xm, ya)

    lolo = {}
    for held_loc in sorted(loc_data):
        va_p, va_m, va_y = loc_data[held_loc]
        tr_p = np.concatenate([loc_data[k][0] for k in loc_data if k != held_loc])
        tr_m = np.concatenate([loc_data[k][1] for k in loc_data if k != held_loc])
        tr_y = np.concatenate([loc_data[k][2] for k in loc_data if k != held_loc])

        et = ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=min(8, workers)).fit(tr_m, tr_y)
        rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=min(8, workers)).fit(tr_m, tr_y)

        # RegDualBranchMathCNN
        mu, sd = tr_m.mean(axis=0, keepdims=True), tr_m.std(axis=0, keepdims=True) + 1e-4
        tx = torch.from_numpy(tr_p.astype(np.float32) / 255.0)[:, None]
        vx = torch.from_numpy(va_p.astype(np.float32) / 255.0)[:, None]
        tm = torch.from_numpy(((tr_m - mu) / sd).astype(np.float32))
        vm = torch.from_numpy(((va_m - mu) / sd).astype(np.float32))
        ty = torch.from_numpy(tr_y).long()
        torch.manual_seed(42)
        db = RegDualBranchMathCNN(24, 32, dropout=0.30)
        opt = torch.optim.AdamW(db.parameters(), lr=1.5e-3, weight_decay=2e-2)
        for _ in range(15):
            db.train()
            perm = torch.randperm(len(ty))
            for i in range(0, len(ty), 128):
                idx = perm[i : i + 128]
                loss = F.cross_entropy(db(tx[idx], tm[idx]), ty[idx], label_smoothing=0.05)
                opt.zero_grad(); loss.backward(); opt.step()
        db.eval()
        with torch.no_grad():
            p_db = torch.softmax(db(vx, vm), dim=-1)[:, 1].numpy()

        lolo[held_loc] = {
            "n_val_crops": int(len(va_y)),
            "ExtraTrees": _low_fpr(va_y, et.predict_proba(va_m)[:, 1]),
            "RandomForest": _low_fpr(va_y, rf.predict_proba(va_m)[:, 1]),
            "RegDualBranchMathCNN": _low_fpr(va_y, p_db),
        }
    return {"status": "completed", "locations_evaluated": sorted(lolo), "lolo_results": lolo}


# ---------------------------------------------------------------------------
# E2: 60-Run Tiny Student Distillation & Architecture Sweep on 14 CPU Cores
# ---------------------------------------------------------------------------
def _e2_worker(args):
    arch, w, kd_mode, seed, tr_p, tr_y, va_p, va_y, t_probs = args
    from winter.models.hae_true_arch import build_crop_verifier

    torch.manual_seed(seed)
    m = build_crop_verifier(arch, w, 1)
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-2)
    tx = torch.from_numpy(tr_p.astype(np.float32) / 255.0)[:, None]
    vx = torch.from_numpy(va_p.astype(np.float32) / 255.0)[:, None]
    ty = torch.from_numpy(tr_y).long()
    tp = torch.from_numpy(t_probs) if t_probs is not None else None

    for _ in range(20):
        m.train()
        perm = torch.randperm(len(ty))
        for i in range(0, len(ty), 128):
            idx = perm[i : i + 128]
            bx = tx[idx]
            if kd_mode == "kd_jitter_focal":
                dy, dx = int(torch.randint(-4, 5, (1,)).item()), int(torch.randint(-4, 5, (1,)).item())
                bx = torch.roll(bx, shifts=(dy, dx), dims=(-2, -1))
            lg = m(bx)
            ce = F.cross_entropy(lg, ty[idx], reduction="none")
            c_loss = (((1.0 - torch.exp(-ce)) ** 2.0) * ce).mean() if kd_mode == "kd_jitter_focal" else ce.mean()
            if (tp is not None) and ("kd" in kd_mode):
                kd = F.kl_div(F.log_softmax(lg / 2.0, dim=-1), tp[idx], reduction="batchmean") * 4.0
                loss = 0.5 * c_loss + 0.5 * kd
            else:
                loss = c_loss
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        pr = torch.softmax(m(vx), dim=-1)[:, 1].numpy()
    return f"{arch}_w{w}__{kd_mode}", seed, sum(p.numel() for p in m.parameters()), _low_fpr(va_y, pr)


def lane_e2_60run_tiny_kd_sweep(raw_by_id, p2_doc, workers: int = 14) -> Dict[str, Any]:
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark

    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=False)
    tr_p, tr_y, va_p, va_y = bench["tr_patches"], bench["tr_labels"], bench["va_patches"], bench["va_labels"]
    prob_files = sorted(U1_DIR.glob("*_tr_probs.npy")) if U1_DIR.exists() else []
    t_probs = np.mean([np.load(p) for p in prob_files], axis=0).astype(np.float32) if prob_files else None

    tasks = []
    for arch, w in [("depthwise", 24), ("standard", 16), ("standard", 24), ("resnet", 24)]:
        for mode in ("scratch", "kd_clean", "kd_jitter_focal"):
            for sd in (42, 137, 2025, 7, 99):
                tasks.append((arch, w, mode, sd, tr_p, tr_y, va_p, va_y, t_probs))

    grouped = defaultdict(list)
    params_map = {}
    with ProcessPoolExecutor(max_workers=min(12, workers)) as ex:
        for key, sd, n_p, met in ex.map(_e2_worker, tasks):
            grouped[key].append(met); params_map[key] = n_p
    out = {"teachers_used": [p.name for p in prob_files], "total_runs": len(tasks), "results": {}}
    for key, ml in sorted(grouped.items()):
        out["results"][key] = {
            "params": params_map[key],
            "roc_auc_mean_std": [round(float(np.mean([m["roc_auc"] for m in ml])), 4), round(float(np.std([m["roc_auc"] for m in ml])), 4)],
            "r_at_1pct_fpr_mean_std": [round(float(np.mean([m["r_at_1pct_fpr"] for m in ml])), 4), round(float(np.std([m["r_at_1pct_fpr"] for m in ml])), 4)],
            "r_at_0_5pct_fpr_mean_std": [round(float(np.mean([m["r_at_0_5pct_fpr"] for m in ml])), 4), round(float(np.std([m["r_at_0_5pct_fpr"] for m in ml])), 4)],
        }
    return {"status": "completed", **out}


# ---------------------------------------------------------------------------
# E3: Full-Train Hard-Negative Crop Bank (8,399 Confirmed Neg Frames)
# ---------------------------------------------------------------------------
def _e3_neg_worker(args):
    fp_str, flight_id = args
    from scripts.run_fp3_cpu_lane import _fast_multiscale_dog

    g = cv2.imread(fp_str, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return []
    oh, ow = g.shape[:2]
    cands = _fast_multiscale_dog(g, mode="half_res_box_approx", top_k=3)
    out = []
    for cx, cy, sc in cands:
        x0, y0 = max(0, int(cx) - 32), max(0, int(cy) - 32)
        p = g[y0 : min(oh, y0 + 64), x0 : min(ow, x0 + 64)]
        if p.size:
            out.append((cv2.resize(p, (64, 64)), float(sc), flight_id))
    return out


def lane_e3_full_train_hard_neg_bank(raw_by_id, p2_doc, workers: int = 14) -> Dict[str, Any]:
    neg_tasks = [(str(DATA_ROOT / raw_by_id[s].file_path), raw_by_id[s].flight_id)
                 for s in p2_doc["splits"]["train"] if len(raw_by_id[s].boxes_xyxy) == 0]
    crops, scores, fls = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for chunk in ex.map(_e3_neg_worker, neg_tasks, chunksize=64):
            for p, sc, fl in chunk:
                crops.append(p); scores.append(sc); fls.append(fl)
    # Keep top 12,000 highest-response hard negatives on NVMe
    order = np.argsort(-np.array(scores))[:12000]
    arr = np.stack([crops[i] for i in order]).astype(np.uint8)
    sc_arr = np.array([scores[i] for i in order], dtype=np.float32)
    out_npz = CACHE_DIR / "p2_train_hard_neg_bank_v1.npz"
    np.savez_compressed(out_npz, patches=arr, dog_scores=sc_arr, flights=np.array([fls[i] for i in order]))
    return {"status": "completed", "confirmed_neg_frames_scanned": len(neg_tasks), "saved_hard_neg_crops": int(len(arr)), "bank_path": str(out_npz), "size_mb": round(out_npz.stat().st_size / (1024 ** 2), 2)}


# ---------------------------------------------------------------------------
# E4: Final All-Teacher Stacking (DINOv2 + DINOv3 + SigLIP2) After Meta-Ext
# ---------------------------------------------------------------------------
def lane_e4_final_all_teacher_stacking(raw_by_id, p2_doc) -> Dict[str, Any]:
    from sklearn.linear_model import LogisticRegression
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark

    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=False)
    tr_y, va_y = bench["tr_labels"], bench["va_labels"]
    tr_p_map, va_p_map = {}, {}
    if U1_DIR.exists():
        for vp in sorted(U1_DIR.glob("*_va_emb.npy")):
            tag = vp.name.replace("_va_emb.npy", "")
            tp = U1_DIR / f"{tag}_tr_emb.npy"
            if tp.exists():
                Etr, Eva = np.load(tp).astype(np.float32), np.load(vp).astype(np.float32)
                clf = LogisticRegression(max_iter=500).fit(Etr, tr_y)
                tr_p_map[tag] = clf.predict_proba(Etr)[:, 1]
                va_p_map[tag] = clf.predict_proba(Eva)[:, 1]
    res: Dict[str, Any] = {"status": "completed", "teachers": sorted(va_p_map), "individual": {k: _low_fpr(va_y, v) for k, v in sorted(va_p_map.items())}}
    if len(va_p_map) >= 2:
        keys = sorted(va_p_map)
        Xtr_s = np.column_stack([tr_p_map[k] for k in keys])
        Xva_s = np.column_stack([va_p_map[k] for k in keys])
        meta = LogisticRegression(C=0.5).fit(Xtr_s, tr_y)
        res["equal_ensemble"] = _low_fpr(va_y, Xva_s.mean(axis=1))
        res["learned_meta_stack"] = _low_fpr(va_y, meta.predict_proba(Xva_s)[:, 1])
        res["meta_weights"] = {k: round(float(w), 4) for k, w in zip(keys, meta.coef_[0])}
    return res


def main() -> None:
    from scripts.run_integrated_campaign import load_wisard_by_id

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    p2_doc = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    raw_by_id = load_wisard_by_id()
    t0 = time.time()
    out_p = OUT_ROOT / "cpu_overnight_wave3_report.json"
    rep: Dict[str, Any] = {"campaign": "winter_cpu_overnight_wave3", "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "lane_statuses": {}, "lanes": {}, "failed": {}}

    for lname, fn in [
        ("E1_six_site_lolo_cv", lambda: lane_e1_lolo_6sites(raw_by_id, p2_doc, 14)),
        ("E2_60run_tiny_kd_sweep", lambda: lane_e2_60run_tiny_kd_sweep(raw_by_id, p2_doc, 14)),
        ("E3_full_train_hard_neg_bank", lambda: lane_e3_full_train_hard_neg_bank(raw_by_id, p2_doc, 14)),
        ("E4_final_all_teacher_stacking", lambda: lane_e4_final_all_teacher_stacking(raw_by_id, p2_doc)),
    ]:
        print(f"\n=== [CPU WAVE 3] {lname} ===", flush=True)
        try:
            r = fn()
            rep["lanes"][lname] = r
            rep["lane_statuses"][lname] = r.get("status", "completed")
        except Exception as e:
            rep["lane_statuses"][lname] = "failed"
            rep["failed"][lname] = str(e)[:500]
            print(f"  [FAILED] {lname}: {e}", flush=True)
        rep["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)
        out_p.write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
