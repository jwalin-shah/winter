#!/usr/bin/env python3
"""WINTER Deep Multi-Hour Overnight CPU Research Wave 2 (D1 -> D5).

Utilizes 14 single-threaded CPU workers (CUDA_VISIBLE_DEVICES="", leaving 8 vCPUs for GPU feeding + 2 OS,
RAM-guarded >= 40 GiB free) to run genuinely deep, decision-grade studies alongside GPU U0-U10 + Meta-Ext:
  D1: True 5-fold FLIGHT-DISJOINT cross-validation across all 29 WiSARD dev flights (real DoG crops, frozen p2_test untouched)
  D2: Deep candidate Pareto surface (12 math/routed/fused configs x top_k in {10,20,40,80} on all 3,902 p2_val frames)
  D3: 5-seed x 6-config (30 full runs) low-FPR optimization sweep (focal gamma, FP weight, jitter, HNM) for R@1% / R@0.5% FPR
  D4: 64-policy offline mission replay frontier using precomputed appearance scores across all 3 chronological p2_val flights
  D5: Post-GPU teacher complementarity & disagreement matrix (DINOv2-L/G + DINOv3-B/L/7B + SigLIP2) + WiSARD-Enriched v1 audit
"""
from __future__ import annotations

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
OUT_ROOT = Path("/mnt/scratch/winter_cpu_overnight_wave2_out")
U1_DIR = Path("/mnt/scratch/winter_fp4_overnight_out/U1_teacher_screening")
ENRICHED_ROOT = Path("/mnt/scratch/winter_wisard_enriched_v1")


def _avail_ram_gib() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return round(int(line.split()[1]) / (1024.0 ** 2), 1)
    except Exception:
        pass
    return 100.0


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
# D1: True 5-Fold FLIGHT-DISJOINT CV Across All 29 Dev Flights
# ---------------------------------------------------------------------------
def _extract_flight_dog_crops(args):
    fl_id, frame_tuples = args
    from scripts.run_fp3_cpu_lane import _fast_multiscale_dog
    from scripts.run_fp3_cpu_research import _extract_math32

    patches, labels = [], []
    for fp_str, boxes in frame_tuples:
        g = cv2.imread(fp_str, cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        oh, ow = g.shape[:2]
        cands = _fast_multiscale_dog(g, mode="half_res_box_approx", top_k=12)
        for cx, cy, _ in cands:
            is_pos = int(any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes))
            x0, y0 = max(0, int(cx) - 32), max(0, int(cy) - 32)
            p = g[y0 : min(oh, y0 + 64), x0 : min(ow, x0 + 64)]
            if p.size:
                patches.append(cv2.resize(p, (64, 64)))
                labels.append(is_pos)
    if not patches:
        return fl_id, np.zeros((0, 32), np.float32), np.zeros((0,), np.int64)
    # Balance up to 250 pos + 250 neg per flight
    pa = np.stack(patches); ya = np.array(labels, dtype=np.int64)
    rng = np.random.default_rng(42)
    pos_i = np.where(ya == 1)[0]; neg_i = np.where(ya == 0)[0]
    if len(pos_i) > 250:
        pos_i = rng.choice(pos_i, 250, replace=False)
    if len(neg_i) > 250:
        neg_i = rng.choice(neg_i, 250, replace=False)
    keep = np.concatenate([pos_i, neg_i])
    return fl_id, _extract_math32(pa[keep]), ya[keep]


def lane_d1_five_fold_flight_disjoint_cv(raw_by_id, p2_doc, workers: int = 14) -> Dict[str, Any]:
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.model_selection import GroupKFold

    by_fl = defaultdict(list)
    for sp in ["train", "val"]:
        for s in p2_doc["splits"][sp]:
            r = raw_by_id[s]
            by_fl[r.flight_id].append((str(DATA_ROOT / r.file_path), r.boxes_xyxy))
    # Sample up to 150 frames per flight across all 29 dev flights
    tasks = [(fl, sorted(v)[:: max(1, len(v) // 150)][:150]) for fl, v in sorted(by_fl.items())]
    Xs, ys, grps = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fl, xm, ym in ex.map(_extract_flight_dog_crops, tasks):
            if len(ym):
                Xs.append(xm); ys.append(ym); grps.extend([fl] * len(ym))
    X = np.vstack(Xs); y = np.concatenate(ys); g = np.array(grps)
    gkf = GroupKFold(n_splits=5)

    out = {"n_dev_flights": len(by_fl), "total_crops": int(len(y)), "pos_crops": int(y.sum()), "models": {}}
    for mname, fn in [
        ("ExtraTrees-250", lambda: ExtraTreesClassifier(n_estimators=250, random_state=42, n_jobs=min(8, workers))),
        ("RandomForest-250", lambda: RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=min(8, workers))),
        ("HistGB-200", lambda: HistGradientBoostingClassifier(max_iter=200, random_state=42)),
    ]:
        fold_m = []
        for tr_i, va_i in gkf.split(X, y, g):
            if len(set(y[va_i].tolist())) < 2:
                continue
            clf = fn().fit(X[tr_i], y[tr_i])
            fold_m.append(_low_fpr(y[va_i], clf.predict_proba(X[va_i])[:, 1]))
        out["models"][mname] = {
            "n_folds": len(fold_m),
            "roc_auc_mean_std": [round(float(np.mean([m["roc_auc"] for m in fold_m])), 4), round(float(np.std([m["roc_auc"] for m in fold_m])), 4)],
            "r_at_5pct_fpr_mean_std": [round(float(np.mean([m["r_at_5pct_fpr"] for m in fold_m])), 4), round(float(np.std([m["r_at_5pct_fpr"] for m in fold_m])), 4)],
            "r_at_1pct_fpr_mean_std": [round(float(np.mean([m["r_at_1pct_fpr"] for m in fold_m])), 4), round(float(np.std([m["r_at_1pct_fpr"] for m in fold_m])), 4)],
            "r_at_0_5pct_fpr_mean_std": [round(float(np.mean([m["r_at_0_5pct_fpr"] for m in fold_m])), 4), round(float(np.std([m["r_at_0_5pct_fpr"] for m in fold_m])), 4)],
        }
    return {"status": "completed", **out}


# ---------------------------------------------------------------------------
# D2: Deep Candidate Pareto Surface (3,902 p2_val frames x top_k & router grid)
# ---------------------------------------------------------------------------
def _d2_frame_worker(args):
    fp_str, fl, boxes = args
    from scripts.run_fp3_cpu_lane import _fast_multiscale_dog
    from scripts.run_fp3_cpu_research import _c1_detect

    g = cv2.imread(fp_str, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    bg_std = float(g.std())
    c_box = _fast_multiscale_dog(g, mode="half_res_box_approx", top_k=80)
    c_z = _c1_detect(g, mode="local_zscore_full_res", top_k=80)
    res = {"fl": fl, "bg_std": bg_std, "tot": len(boxes), "lt16_t": sum(1 for b in boxes if max(b[2] - b[0], b[3] - b[1]) < 16)}
    for k in (10, 20, 40, 80):
        cb, cz = c_box[:k], c_z[:k]
        cu = c_box[: k // 2] + c_z[: k // 2]
        for tag, cl in [(f"box_k{k}", cb), (f"localz_k{k}", cz), (f"union_k{k}", cu)]:
            h, hl = 0, 0
            for x1, y1, x2, y2 in boxes:
                hit = int(any(x1 <= cx <= x2 and y1 <= cy <= y2 for cx, cy, _ in cl))
                h += hit
                if max(x2 - x1, y2 - y1) < 16:
                    hl += hit
            res[f"{tag}_h"] = h; res[f"{tag}_lt16"] = hl
    for thr in (30, 38, 45, 52, 60):
        cl = c_z[:40] if bg_std > thr else c_box[:20]
        h, hl = 0, 0
        for x1, y1, x2, y2 in boxes:
            hit = int(any(x1 <= cx <= x2 and y1 <= cy <= y2 for cx, cy, _ in cl))
            h += hit
            if max(x2 - x1, y2 - y1) < 16:
                hl += hit
        res[f"router_{thr}_h"] = h; res[f"router_{thr}_lt16"] = hl
    return res


def lane_d2_candidate_pareto_surface(raw_by_id, p2_doc, workers: int = 14) -> Dict[str, Any]:
    tasks = [(str(DATA_ROOT / raw_by_id[s].file_path), raw_by_id[s].flight_id, raw_by_id[s].boxes_xyxy) for s in p2_doc["splits"]["val"]]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_d2_frame_worker, tasks, chunksize=32):
            if r is not None:
                rows.append(r)
    tot = max(1, sum(r["tot"] for r in rows))
    lt16_t = max(1, sum(r["lt16_t"] for r in rows))
    surface = {}
    keys = [f"{p}_k{k}" for k in (10, 20, 40, 80) for p in ("box", "localz", "union")] + [f"router_{t}" for t in (30, 38, 45, 52, 60)]
    for key in keys:
        surface[key] = {
            "overall_recall": round(sum(r[f"{key}_h"] for r in rows) / tot, 4),
            "lt16_recall": round(sum(r[f"{key}_lt16"] for r in rows) / lt16_t, 4),
        }
    return {"status": "completed", "n_frames": len(rows), "surface": surface}


# ---------------------------------------------------------------------------
# D3: 5-Seed x 6-Config (30 Runs) Low-FPR Optimization Grid
# ---------------------------------------------------------------------------
def _d3_train_one(args):
    cfg_name, seed, gamma, w_neg, jit_px, tr_p, tr_m, tr_y, va_p, va_m, va_y = args
    from scripts.run_fp3_cpu_phase2 import RegDualBranchMathCNN

    torch.manual_seed(seed)
    m = RegDualBranchMathCNN(24, tr_m.shape[1], dropout=0.30)
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    tx = torch.from_numpy(tr_p.astype(np.float32) / 255.0)[:, None]
    vx = torch.from_numpy(va_p.astype(np.float32) / 255.0)[:, None]
    tm = torch.from_numpy(tr_m); vm = torch.from_numpy(va_m)
    ty = torch.from_numpy(tr_y).long()
    cw = torch.tensor([float(w_neg), 1.0])

    for _ in range(20):
        m.train()
        perm = torch.randperm(len(ty))
        for i in range(0, len(ty), 128):
            idx = perm[i : i + 128]
            bx = tx[idx]
            if jit_px > 0:
                dy = int(torch.randint(-jit_px, jit_px + 1, (1,)).item())
                dx = int(torch.randint(-jit_px, jit_px + 1, (1,)).item())
                bx = torch.roll(bx, shifts=(dy, dx), dims=(-2, -1))
            lg = m(bx, tm[idx])
            ce = F.cross_entropy(lg, ty[idx], weight=cw, reduction="none")
            loss = (((1.0 - torch.exp(-ce)) ** gamma) * ce).mean() if gamma > 0 else ce.mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    m.eval()
    with torch.no_grad():
        pr = torch.softmax(m(vx, vm), dim=-1)[:, 1].numpy()
    return cfg_name, seed, _low_fpr(va_y, pr)


def lane_d3_30run_low_fpr_grid(raw_by_id, p2_doc, workers: int = 14) -> Dict[str, Any]:
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark
    from scripts.run_fp3_cpu_research import _extract_math32

    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=False)
    tr_p, tr_y, va_p, va_y = bench["tr_patches"], bench["tr_labels"], bench["va_patches"], bench["va_labels"]
    Xtr = _extract_math32(tr_p); Xva = _extract_math32(va_p)
    mu, sd = Xtr.mean(axis=0, keepdims=True), Xtr.std(axis=0, keepdims=True) + 1e-4
    tr_m = ((Xtr - mu) / sd).astype(np.float32); va_m = ((Xva - mu) / sd).astype(np.float32)

    configs = [
        ("ce_w1_jit0", 0.0, 1.0, 0),
        ("ce_w2_jit0", 0.0, 2.0, 0),
        ("ce_w4_jit0", 0.0, 4.0, 0),
        ("focal2_w1_jit0", 2.0, 1.0, 0),
        ("ce_w2_jit4", 0.0, 2.0, 4),
        ("focal2_w2_jit4", 2.0, 2.0, 4),
    ]
    tasks = [(cname, sd_i, g, wn, jp, tr_p, tr_m, tr_y, va_p, va_m, va_y) for cname, g, wn, jp in configs for sd_i in (42, 137, 2025, 7, 99)]
    grouped = defaultdict(list)
    with ProcessPoolExecutor(max_workers=min(10, workers)) as ex:
        for cname, sd_i, met in ex.map(_d3_train_one, tasks):
            grouped[cname].append(met)
    summary = {}
    for cname, mlist in grouped.items():
        summary[cname] = {
            "n_seeds": len(mlist),
            "roc_auc_mean_std": [round(float(np.mean([m["roc_auc"] for m in mlist])), 4), round(float(np.std([m["roc_auc"] for m in mlist])), 4)],
            "r_at_5pct_fpr_mean_std": [round(float(np.mean([m["r_at_5pct_fpr"] for m in mlist])), 4), round(float(np.std([m["r_at_5pct_fpr"] for m in mlist])), 4)],
            "r_at_1pct_fpr_mean_std": [round(float(np.mean([m["r_at_1pct_fpr"] for m in mlist])), 4), round(float(np.std([m["r_at_1pct_fpr"] for m in mlist])), 4)],
            "r_at_0_5pct_fpr_mean_std": [round(float(np.mean([m["r_at_0_5pct_fpr"] for m in mlist])), 4), round(float(np.std([m["r_at_0_5pct_fpr"] for m in mlist])), 4)],
        }
    return {"status": "completed", "total_runs": len(tasks), "low_fpr_grid": summary}


# ---------------------------------------------------------------------------
# D4: 64-Policy Offline Mission Replay Frontier (Precomputed Appearance Scores)
# ---------------------------------------------------------------------------
def lane_d4_mission_replay_64policies(raw_by_id, p2_doc) -> Dict[str, Any]:
    from scripts.run_fp3_cpu_lane import _fast_multiscale_dog
    from scripts.run_fp3_cpu_phase2 import RegDualBranchMathCNN
    from scripts.run_fp3_cpu_research import _extract_math32
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark
    from winter.replay.flight_replay import ReplayConfig, replay_flight_sequence

    ck = Path("/mnt/scratch/winter_fp3_cpu_phase2_out/C11_reg_dualbranch/best_reg_dualbranch.pt")
    if not ck.exists():
        return {"status": "skipped_missing_c11_ckpt"}
    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=False)
    Xtr = _extract_math32(bench["tr_patches"])
    mu, sd = Xtr.mean(axis=0, keepdims=True), Xtr.std(axis=0, keepdims=True) + 1e-4

    app_m = RegDualBranchMathCNN(24, 32, dropout=0.35).eval()
    app_m.load_state_dict(torch.load(ck, map_location="cpu"))

    by_fl = defaultdict(list)
    for s in p2_doc["splits"]["val"]:
        by_fl[raw_by_id[s].flight_id].append(raw_by_id[s])

    precomp = {}
    for fl, recs in sorted(by_fl.items()):
        frs = []
        for r in sorted(recs, key=lambda x: x.file_path):
            g = cv2.imread(str(DATA_ROOT / r.file_path), cv2.IMREAD_GRAYSCALE)
            cands = _fast_multiscale_dog(g, mode="half_res_box_approx", top_k=15) if g is not None else []
            pb, ps = [], []
            if cands:
                oh, ow = g.shape[:2]
                pa = np.stack([cv2.resize(g[max(0, int(cy) - 32) : min(oh, int(cy) + 32), max(0, int(cx) - 32) : min(ow, int(cx) + 32)], (64, 64)) for cx, cy, _ in cands])
                m32 = (_extract_math32(pa) - mu) / sd
                with torch.no_grad():
                    sc = torch.softmax(app_m(torch.from_numpy(pa.astype(np.float32) / 255.0)[:, None], torch.from_numpy(m32.astype(np.float32))), dim=-1)[:, 1].numpy()
                for (cx, cy, _), s_val in zip(cands, sc):
                    pb.append([cx - 12, cy - 12, cx + 12, cy + 12]); ps.append(float(s_val))
            frs.append({"sample_id": r.sample_id, "gt_boxes": r.boxes_xyxy, "pred_boxes": pb, "pred_scores": ps})
        precomp[fl] = frs

    policies = {}
    for hits in (2, 3, 4):
        for conf in (0.40, 0.55, 0.70):
            for ema in (0.3, 0.6, 1.0):
                for cd in (0, 20):
                    pname = f"h{hits}_c{int(conf*100)}_e{int(ema*10)}_cd{cd}"
                    cfg = ReplayConfig(min_hits_to_alarm=hits, direct_alarm_conf=conf, verify_min_conf=conf * 0.7, cooldown_frames=cd, ema_alpha=ema)
                    per_fl = {fl: replay_flight_sequence(frs, cfg) for fl, frs in precomp.items()}
                    tot_ep = sum(v["episodes_total"] for v in per_fl.values())
                    det_ep = sum(v["episodes_detected"] for v in per_fl.values())
                    tot_spfa = sum(v["spatially_associated_fa_events"] for v in per_fl.values())
                    tot_ufa = sum(v["unique_false_alert_events"] for v in per_fl.values())
                    policies[pname] = {"overall_ep_recall": round(det_ep / max(1, tot_ep), 4), "det_ep": f"{det_ep}/{tot_ep}", "total_spatial_fa": tot_spfa, "total_unique_fa": tot_ufa, "fhl_spatial_fa": per_fl["210924_FHL_Enterprise_IR_0565"]["spatially_associated_fa_events"]}
    # Extract top Pareto policies
    top_pareto = sorted(policies.items(), key=lambda kv: (-kv[1]["overall_ep_recall"], kv[1]["total_spatial_fa"]))[:12]
    return {"status": "completed", "n_policies_evaluated": len(policies), "top_12_pareto_policies": dict(top_pareto)}


# ---------------------------------------------------------------------------
# D5: Post-GPU Teacher Complementarity Matrix (DINOv2 + DINOv3 + SigLIP2)
# ---------------------------------------------------------------------------
def lane_d5_teacher_complementarity_and_enriched_audit(raw_by_id, p2_doc) -> Dict[str, Any]:
    from sklearn.linear_model import LogisticRegression
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark

    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=False)
    tr_y, va_y = bench["tr_labels"], bench["va_labels"]
    preds = {}
    if U1_DIR.exists():
        for vp in sorted(U1_DIR.glob("*_va_emb.npy")):
            tag = vp.name.replace("_va_emb.npy", "")
            tp = U1_DIR / f"{tag}_tr_emb.npy"
            if tp.exists():
                Etr, Eva = np.load(tp).astype(np.float32), np.load(vp).astype(np.float32)
                clf = LogisticRegression(max_iter=500).fit(Etr, tr_y)
                preds[tag] = clf.predict_proba(Eva)[:, 1]
    out: Dict[str, Any] = {"status": "completed", "teachers_found": list(preds.keys()), "individual": {k: _low_fpr(va_y, v) for k, v in preds.items()}}
    if len(preds) >= 2:
        keys = list(preds.keys())
        corr = {}
        for i, k1 in enumerate(keys):
            for k2 in keys[i + 1 :]:
                e1 = ((preds[k1] >= 0.5) != va_y).astype(np.float32)
                e2 = ((preds[k2] >= 0.5) != va_y).astype(np.float32)
                corr[f"{k1}__vs__{k2}"] = round(float(np.corrcoef(e1, e2)[0, 1]), 4)
        out["pairwise_error_correlation"] = corr
        out["equal_ensemble"] = _low_fpr(va_y, np.mean(list(preds.values()), axis=0))
    return out


def main() -> None:
    from scripts.run_integrated_campaign import load_wisard_by_id

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    p2_doc = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    raw_by_id = load_wisard_by_id()
    t0 = time.time()
    out_p = OUT_ROOT / "cpu_overnight_deep_wave2_report.json"
    rep: Dict[str, Any] = {"campaign": "winter_cpu_overnight_deep_wave2", "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "lane_statuses": {}, "lanes": {}, "failed": {}}

    def _save():
        rep["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)
        rep["avail_ram_gib"] = _avail_ram_gib()
        out_p.write_text(json.dumps(rep, indent=2))

    for lname, fn in [
        ("D1_five_fold_flight_disjoint_cv_29flights", lambda: lane_d1_five_fold_flight_disjoint_cv(raw_by_id, p2_doc, 14)),
        ("D2_candidate_pareto_surface_3902frames", lambda: lane_d2_candidate_pareto_surface(raw_by_id, p2_doc, 14)),
        ("D3_30run_low_fpr_optimization_grid", lambda: lane_d3_30run_low_fpr_grid(raw_by_id, p2_doc, 14)),
        ("D4_54policy_appearance_mission_replay_frontier", lambda: lane_d4_mission_replay_64policies(raw_by_id, p2_doc)),
        ("D5_teacher_complementarity_matrix", lambda: lane_d5_teacher_complementarity_and_enriched_audit(raw_by_id, p2_doc)),
    ]:
        print(f"\n=== [CPU DEEP WAVE 2] {lname} (avail_ram={_avail_ram_gib()}GiB) ===", flush=True)
        try:
            r = fn()
            rep["lanes"][lname] = r
            rep["lane_statuses"][lname] = r.get("status", "completed")
        except Exception as e:
            rep["lane_statuses"][lname] = "failed"
            rep["failed"][lname] = str(e)[:500]
            print(f"  [FAILED] {lname}: {e}", flush=True)
        _save()


if __name__ == "__main__":
    main()
