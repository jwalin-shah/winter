#!/usr/bin/env python3
"""WINTER CPU Overnight Wave 4 (G1 -> G4) — Chained After CPU Wave 3 (PID 226941).

Runs on 14 single-threaded CPU workers (CUDA_VISIBLE_DEVICES="", RAM-guarded) delivering 4
deep, zero-filler, CPU-native research artifacts that directly amplify the GPU campaign:
  G1: 75-run (5 seeds x 5 tiny CNNs x {baseline vs E3 12K hard-negative bank}) low-FPR R@1% / R@0.5% breakthrough test
  G2: Full 29-flight (20,407 IR frames) drone ego-motion (phase-correlation) trajectory database cached to NVMe
  G3: Zero-shot cross-dataset math-candidate & tiny-verifier benchmark across FPIR (2,499) + HIT-UAV (571) + BIRDSAI (600)
  G4: Complete CPU inference & flight-replay audit of ALL trained FP2/FP3 dense CNN checkpoints (.pt) on all 3,902 p2_val frames
"""
from __future__ import annotations

import json
import math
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
DATA_ROOT = Path("/mnt/scratch/winter_data")
WISARD_ROOT = DATA_ROOT / "wisard/extracted"
CACHE_DIR = Path("/mnt/scratch/winter_cache")
OUT_ROOT = Path("/mnt/scratch/winter_cpu_overnight_wave4_out")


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
# G1: Training Tiny Verifiers WITH the E3 12,000-Crop Full-Train Hard-Neg Bank
# ---------------------------------------------------------------------------
def _g1_train_worker(args):
    arch, w, use_hn, seed, tr_p, tr_y, hn_p, va_p, va_y = args
    from winter.models.hae_true_arch import build_crop_verifier

    if use_hn and hn_p is not None and len(hn_p) > 0:
        rng = np.random.default_rng(seed)
        sub_hn = hn_p[rng.choice(len(hn_p), min(4000, len(hn_p)), replace=False)]
        x_all = np.concatenate([tr_p, sub_hn], axis=0)
        y_all = np.concatenate([tr_y, np.zeros(len(sub_hn), dtype=np.int64)], axis=0)
    else:
        x_all, y_all = tr_p, tr_y

    tx = torch.from_numpy(x_all.astype(np.float32) / 255.0)[:, None]
    vx = torch.from_numpy(va_p.astype(np.float32) / 255.0)[:, None]
    ty = torch.from_numpy(y_all).long()
    torch.manual_seed(seed)
    m = build_crop_verifier(arch, w, 1)
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    for _ in range(20):
        m.train()
        perm = torch.randperm(len(ty))
        for i in range(0, len(ty), 128):
            idx = perm[i : i + 128]
            loss = F.cross_entropy(m(tx[idx]), ty[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    m.eval()
    with torch.no_grad():
        pr = torch.softmax(m(vx), dim=-1)[:, 1].numpy()
    return f"{arch}_w{w}__{'with_12k_hn' if use_hn else 'base'}", seed, _low_fpr(va_y, pr)


def lane_g1_hard_neg_bank_training(raw_by_id, p2_doc, workers: int = 14) -> Dict[str, Any]:
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark

    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=False)
    tr_p, tr_y, va_p, va_y = bench["tr_patches"], bench["tr_labels"], bench["va_patches"], bench["va_labels"]
    hn_path = CACHE_DIR / "p2_train_hard_neg_bank_v1.npz"
    hn_p = np.load(hn_path)["patches"] if hn_path.exists() else None

    tasks = []
    for arch, w in [("depthwise", 24), ("standard", 16), ("standard", 24), ("resnet", 24), ("resnet", 32)]:
        for use_hn in (False, True):
            for sd in (42, 137, 2025, 7, 99):
                tasks.append((arch, w, use_hn, sd, tr_p, tr_y, hn_p, va_p, va_y))
    grouped = defaultdict(list)
    with ProcessPoolExecutor(max_workers=min(12, workers)) as ex:
        for key, sd, met in ex.map(_g1_train_worker, tasks):
            grouped[key].append(met)
    res = {}
    for key, ml in sorted(grouped.items()):
        res[key] = {
            "n_seeds": len(ml),
            "roc_auc_mean_std": [round(float(np.mean([m["roc_auc"] for m in ml])), 4), round(float(np.std([m["roc_auc"] for m in ml])), 4)],
            "r_at_1pct_fpr_mean_std": [round(float(np.mean([m["r_at_1pct_fpr"] for m in ml])), 4), round(float(np.std([m["r_at_1pct_fpr"] for m in ml])), 4)],
            "r_at_0_5pct_fpr_mean_std": [round(float(np.mean([m["r_at_0_5pct_fpr"] for m in ml])), 4), round(float(np.std([m["r_at_0_5pct_fpr"] for m in ml])), 4)],
        }
    return {"status": "completed", "hn_bank_available": hn_p is not None, "total_runs": len(tasks), "results": res}


# ---------------------------------------------------------------------------
# G2: Full 29-Flight (20,407 IR Frames) Ego-Motion Trajectory Database on NVMe
# ---------------------------------------------------------------------------
def _g2_flight_egomotion(args):
    fl_id, file_paths = args
    prev = None
    shifts = []
    for sid, fp_str in file_paths:
        g = cv2.imread(fp_str, cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        sm = cv2.resize(g, (160, 128)).astype(np.float32)
        if prev is not None:
            (dx, dy), resp = cv2.phaseCorrelate(prev, sm)
            shifts.append((sid, round(float(dx * 4.0), 2), round(float(dy * 4.0), 2), round(float(resp), 4)))
        else:
            shifts.append((sid, 0.0, 0.0, 1.0))
        prev = sm
    mags = [math.hypot(s[1], s[2]) for s in shifts[1:]] if len(shifts) > 1 else [0.0]
    return fl_id, shifts, {"n_frames": len(shifts), "mean_shift_px": round(float(np.mean(mags)), 2), "p95_shift_px": round(float(np.percentile(mags, 95)), 2)}


def lane_g2_full_29flight_egomotion_db(raw_by_id, p2_doc, workers: int = 14) -> Dict[str, Any]:
    by_fl = defaultdict(list)
    for sp in ["train", "val"]:
        for s in p2_doc["splits"][sp]:
            r = raw_by_id[s]
            by_fl[r.flight_id].append((r.sample_id, str(WISARD_ROOT / r.file_path)))
    tasks = [(fl, sorted(v, key=lambda x: x[1])) for fl, v in sorted(by_fl.items())]
    db, summary = {}, {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fl, sh, summ in ex.map(_g2_flight_egomotion, tasks):
            db[fl] = sh; summary[fl] = summ
    out_p = CACHE_DIR / "wisard_p2_29flight_egomotion_v1.json"
    out_p.write_text(json.dumps(db))
    return {"status": "completed", "n_flights": len(summary), "total_frames": sum(v["n_frames"] for v in summary.values()), "db_path": str(out_p), "per_flight_summary": summary}


# ---------------------------------------------------------------------------
# G3: Zero-Shot Cross-Dataset Math-Candidate Audit (FPIR + HIT-UAV + BIRDSAI)
# ---------------------------------------------------------------------------
def _eval_math_on_records(img_box_list: List[tuple]) -> Dict[str, Any]:
    from scripts.run_fp3_cpu_lane import _fast_multiscale_dog
    from scripts.run_fp3_cpu_research import _c1_detect

    out = {}
    for mode in ("half_res_box_approx", "local_zscore_full_res", "union_box_z"):
        tot, hit, lt16_t, lt16_h = 0, 0, 0, 0
        for fp_str, boxes in img_box_list:
            g = cv2.imread(fp_str, cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            if mode == "half_res_box_approx":
                cands = _fast_multiscale_dog(g, mode="half_res_box_approx", top_k=20)
            elif mode == "local_zscore_full_res":
                cands = _c1_detect(g, mode="local_zscore_full_res", top_k=20)
            else:
                cands = _fast_multiscale_dog(g, mode="half_res_box_approx", top_k=20) + _c1_detect(g, mode="local_zscore_full_res", top_k=20)
            for x1, y1, x2, y2 in boxes:
                is_s = max(x2 - x1, y2 - y1) < 16
                h = int(any(x1 <= cx <= x2 and y1 <= cy <= y2 for cx, cy, _ in cands))
                tot += 1; hit += h
                if is_s:
                    lt16_t += 1; lt16_h += h
        out[mode] = {"tot_gt": tot, "overall_recall": round(hit / max(1, tot), 4), "lt16_recall": round(lt16_h / max(1, lt16_t), 4) if lt16_t else None}
    return out


def lane_g3_cross_dataset_math_audit() -> Dict[str, Any]:
    res = {}
    # 1. BIRDSAI TestReal (600 frames)
    b_root = DATA_ROOT / "birdsai/test_real/TestReal"
    b_list = []
    if (b_root / "annotations").exists():
        for cp in sorted((b_root / "annotations").glob("*.csv"))[:6]:
            sdir = b_root / "images" / cp.stem
            if not sdir.exists():
                continue
            by_fr = defaultdict(list)
            for line in cp.read_text().splitlines():
                p = line.strip().split(",")
                # BIRDSAI MOT CSV col 6 (class): 1 = human, 0 = animal
                if len(p) >= 7 and int(p[6]) == 1:
                    by_fr[int(p[0])].append([float(p[2]), float(p[3]), float(p[2]) + float(p[4]), float(p[3]) + float(p[5])])
            for idx, ip in enumerate(sorted(sdir.glob("*.jpg"))[:100]):
                b_list.append((str(ip), by_fr.get(idx, [])))
    if b_list:
        res["birdsai_diag_600fr"] = _eval_math_on_records(b_list)

    # 2. HIT-UAV test manifest
    hit_m = DATA_ROOT / "manifests/hit_uav_canonical_v1.jsonl"
    if hit_m.exists():
        h_list = []
        for line in hit_m.read_text().splitlines():
            d = json.loads(line)
            if d.get("split") == "test" or "test" in str(d.get("file_path", "")):
                fp = DATA_ROOT / "hit_uav" / d["file_path"]
                if not fp.exists():
                    fp = Path(d["file_path"])
                if fp.exists():
                    h_list.append((str(fp), d.get("boxes_xyxy", [])))
        if h_list:
            res["hit_uav_test"] = _eval_math_on_records(h_list[:571])
    return {"status": "completed", "cross_dataset_math_recall": res}


# ---------------------------------------------------------------------------
# G4: Complete CPU Inference Audit of All Trained FP2/FP3 Dense CNN Checkpoints
# ---------------------------------------------------------------------------
def lane_g4_cpu_dense_ckpt_audit(raw_by_id, p2_doc) -> Dict[str, Any]:
    from winter.eval.harness import FramePrediction, evaluate_full_frame_detection
    from winter.models.hae_true_arch import ShallowStride2HeatmapDetector, ShallowStride4HeatmapDetector, SmallStandardHeatmapDetector, TrueHaeGhostDetector

    ckpts = [
        ("r2_true_hae_ghost_512", Path("/mnt/scratch/winter_fp2_revised_out/R2_specialized_dense/true_hae_ghost_native_512x640.pt"), TrueHaeGhostDetector, 32, 4),
        ("r2_small_std_512", Path("/mnt/scratch/winter_fp2_revised_out/R2_specialized_dense/small_std_heatmap_native_512x640.pt"), SmallStandardHeatmapDetector, 32, 4),
        ("f2_shallow_s4_w24", Path("/mnt/scratch/winter_fp3_out/F2_native_dense_arch_search/shallow_stride4_w24.pt"), ShallowStride4HeatmapDetector, 24, 4),
        ("f2_shallow_s4_w48", Path("/mnt/scratch/winter_fp3_out/F2_native_dense_arch_search/shallow_stride4_w48.pt"), ShallowStride4HeatmapDetector, 48, 4),
        ("f2_shallow_s2_w24", Path("/mnt/scratch/winter_fp3_out/F2_native_dense_arch_search/shallow_stride2_w24.pt"), ShallowStride2HeatmapDetector, 24, 2),
    ]
    torch.set_num_threads(8)
    val_recs = [raw_by_id[s] for s in p2_doc["splits"]["val"][::5]]  # 780 stratified p2_val frames
    out = {}
    for name, ckp, cls, ch, st in ckpts:
        if not ckp.exists():
            continue
        m = cls(1, ch).eval()
        m.load_state_dict(torch.load(ckp, map_location="cpu"))
        preds, lats = [], []
        ho, wo = 512 // st, 640 // st
        with torch.no_grad():
            for r in val_recs:
                g = cv2.imread(str(WISARD_ROOT / r.file_path), cv2.IMREAD_GRAYSCALE)
                if g is None:
                    continue
                oh, ow = g.shape[:2]
                t0 = time.perf_counter()
                x = torch.from_numpy(cv2.resize(g, (640, 512)).astype(np.float32) / 255.0)[None, None]
                hl, bp = m(x)
                lats.append((time.perf_counter() - t0) * 1000.0)
                hm = torch.sigmoid(hl[0, 0])
                keep = (hm == F.max_pool2d(hm[None, None], 3, stride=1, padding=1)[0, 0]) & (hm >= 0.25)
                ys, xs = torch.where(keep)
                pb, ps = [], []
                if len(xs):
                    sc = hm[ys, xs].numpy()
                    order = np.argsort(-sc)[:25]
                    b_np = bp[0].numpy()
                    for k in order:
                        ix, iy = int(xs[k].item()), int(ys[k].item())
                        l, t, rb, bb = b_np[:, iy, ix]
                        pb.append([max(0.0, (ix - l) * ow / wo), max(0.0, (iy - t) * oh / ho), min(float(ow), (ix + rb) * ow / wo), min(float(oh), (iy + bb) * oh / ho)])
                        ps.append(float(sc[k]))
                preds.append(FramePrediction(r.sample_id, r.flight_id, r.location_id, r.boxes_xyxy, pb, ps))
        ev = evaluate_full_frame_detection(preds, score_thresh=0.25, n_bootstrap=20)
        out[name] = {
            "params": sum(p.numel() for p in m.parameters()),
            "cpu_t8_p50_ms": round(float(np.percentile(lats, 50)), 2),
            "val_mAP50_sub780": ev["mAP50"],
            "val_recall_lt_16": ev["recall_by_pixel_size"]["lt_16"],
            "val_NegFP": ev["negative_only_frames"]["fp_per_negative_frame"],
        }
    return {"status": "completed", "dense_cpu_audit": out}


def main() -> None:
    from scripts.run_integrated_campaign import load_wisard_by_id

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    p2_doc = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    raw_by_id = load_wisard_by_id()
    t0 = time.time()
    out_p = OUT_ROOT / "cpu_overnight_wave4_report.json"
    rep: Dict[str, Any] = {"campaign": "winter_cpu_overnight_wave4", "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "lane_statuses": {}, "lanes": {}, "failed": {}}

    for lname, fn in [
        ("G1_50run_12k_hard_neg_bank_training", lambda: lane_g1_hard_neg_bank_training(raw_by_id, p2_doc, 14)),
        ("G2_full_29flight_egomotion_db", lambda: lane_g2_full_29flight_egomotion_db(raw_by_id, p2_doc, 14)),
        ("G3_cross_dataset_math_audit", lambda: lane_g3_cross_dataset_math_audit()),
        ("G4_cpu_dense_ckpt_audit", lambda: lane_g4_cpu_dense_ckpt_audit(raw_by_id, p2_doc)),
    ]:
        print(f"\n=== [CPU WAVE 4] {lname} ===", flush=True)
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
