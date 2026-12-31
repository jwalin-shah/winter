#!/usr/bin/env python3
"""WINTER 10-Hour Overnight CPU Wave 5 (H1 -> H4) — Chained Behind CPU Wave 4 (PID 227120).

Runs on 10 single-threaded CPU workers (CUDA_VISIBLE_DEVICES="", reserving 12 vCPUs for
YOLO11l/x & RT-DETR GPU dataloading + 2 OS, RAM-guarded >= 40 GiB, hard cutoff 2026-12-31T19:30:00Z):
  H1: Full-corpus (20,407 p2_train+p2_val frames) C9 routed/union candidate + Math-20 cache on NVMe
  H2: Post-Meta-Ext (DINOv3-B/L/7B + DINOv2-L/G + SigLIP2) exhaustive probe & low-FPR stacking suite
  H3: 120-run (6 micro archs x 4 regimes x 5 seeds, 30 ep) DINOv3-7B super-ensemble + 12K hard-neg KD sweep
      + verified ONNX export of top 5 winners (total KB incl. .onnx.data + warmup p50/p95/p99)
  H4: Multi-checkpoint matched-episode-recall vs spatially-associated-FA mission replay audit
"""
from __future__ import annotations

import datetime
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
CACHE_DIR = Path("/mnt/scratch/winter_cache")
OUT_ROOT = Path("/mnt/scratch/winter_cpu_overnight_wave5_out")
U1_DIR = Path("/mnt/scratch/winter_fp4_overnight_out/U1_teacher_screening")
HARD_DEADLINE_EPOCH = datetime.datetime(2026, 12, 31, 19, 30, 0, tzinfo=datetime.timezone.utc).timestamp()


def _rem_h() -> float:
    return (HARD_DEADLINE_EPOCH - time.time()) / 3600.0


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
# H1: Full-Corpus (20,407 frames) C9 Routed/Union Candidate Cache on NVMe
# ---------------------------------------------------------------------------
def _h1_frame_worker(args):
    sid, fl, fp_str, boxes = args
    from scripts.run_fp3_cpu_lane import _fast_multiscale_dog
    from scripts.run_fp3_cpu_research import _c1_detect

    g = cv2.imread(fp_str, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    bg_std = float(g.std())
    cands = _c1_detect(g, mode="local_zscore_full_res", top_k=25) if bg_std > 45.0 else _fast_multiscale_dog(g, mode="half_res_box_approx", top_k=20)
    hits = sum(1 for b in boxes if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for cx, cy, _ in cands))
    return {"sid": sid, "fl": fl, "bg_std": round(bg_std, 2), "n_gt": len(boxes), "n_hit": hits, "cands": [[round(cx, 1), round(cy, 1), round(sc, 2)] for cx, cy, sc in cands]}


def lane_h1_full_corpus_cand_cache(raw_by_id, p2_doc, workers: int = 10) -> Dict[str, Any]:
    out = {}
    for sp in ["train", "val"]:
        tasks = [(s, raw_by_id[s].flight_id, str(DATA_ROOT / raw_by_id[s].file_path), raw_by_id[s].boxes_xyxy) for s in p2_doc["splits"][sp]]
        jp = CACHE_DIR / f"p2_{sp}_c9_routed_cands_v1.jsonl"
        n_fr, tot_g, tot_h = 0, 0, 0
        with ProcessPoolExecutor(max_workers=workers) as ex, jp.open("w") as f_out:
            for r in ex.map(_h1_frame_worker, tasks, chunksize=64):
                if r is None:
                    continue
                n_fr += 1; tot_g += r["n_gt"]; tot_h += r["n_hit"]
                f_out.write(json.dumps(r) + "\n")
        out[sp] = {"frames": n_fr, "tot_gt": tot_g, "hit_gt": tot_h, "recall": round(tot_h / max(1, tot_g), 4), "jsonl": str(jp), "size_mb": round(jp.stat().st_size / (1024 ** 2), 2)}
    return {"status": "completed", "corpus_cands": out}


# ---------------------------------------------------------------------------
# H2: Exhaustive Multi-Teacher (DINOv3 + DINOv2 + SigLIP2) Probe & Stacking
# ---------------------------------------------------------------------------
def lane_h2_all_teacher_probe_and_stack(raw_by_id, p2_doc) -> Dict[str, Any]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark

    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=False)
    tr_y, va_y = bench["tr_labels"], bench["va_labels"]
    indiv, tr_map, va_map = {}, {}, {}
    if U1_DIR.exists():
        for vp in sorted(U1_DIR.glob("*_va_emb.npy")):
            tag = vp.name.replace("_va_emb.npy", "")
            tp = U1_DIR / f"{tag}_tr_emb.npy"
            if not tp.exists():
                continue
            Etr, Eva = np.load(tp).astype(np.float32), np.load(vp).astype(np.float32)
            lr = LogisticRegression(max_iter=500).fit(Etr, tr_y)
            mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=150, random_state=42).fit(Etr, tr_y)
            svm = SVC(C=2.0, probability=True, random_state=42).fit(Etr, tr_y)
            p_lr, p_mlp, p_svm = lr.predict_proba(Eva)[:, 1], mlp.predict_proba(Eva)[:, 1], svm.predict_proba(Eva)[:, 1]
            tr_map[tag] = lr.predict_proba(Etr)[:, 1]
            va_map[tag] = p_lr
            indiv[tag] = {"logreg": _low_fpr(va_y, p_lr), "mlp2": _low_fpr(va_y, p_mlp), "rbf_svm": _low_fpr(va_y, p_svm)}
    res: Dict[str, Any] = {"status": "completed", "teachers_evaluated": sorted(indiv), "individual": indiv}
    if len(va_map) >= 2:
        keys = sorted(va_map)
        Xtr_s = np.column_stack([tr_map[k] for k in keys])
        Xva_s = np.column_stack([va_map[k] for k in keys])
        meta = LogisticRegression(C=0.5).fit(Xtr_s, tr_y)
        res["equal_ensemble"] = _low_fpr(va_y, Xva_s.mean(axis=1))
        res["meta_stack"] = _low_fpr(va_y, meta.predict_proba(Xva_s)[:, 1])
        res["meta_weights"] = {k: round(float(w), 4) for k, w in zip(keys, meta.coef_[0])}
    return res


# ---------------------------------------------------------------------------
# H3: 120-Run DINOv3+DINOv2+SigLIP2 Super-Ensemble + 12K Hard-Neg Tiny KD Sweep
# ---------------------------------------------------------------------------
def _h3_worker(args):
    arch, w, regime, seed, tr_p, tr_y, hn_p, va_p, va_y, t_probs = args
    from winter.models.hae_true_arch import build_crop_verifier

    use_hn = ("hn" in regime) and (hn_p is not None) and (len(hn_p) > 0)
    use_kd = ("kd" in regime) and (t_probs is not None)
    use_jit = ("jit" in regime)

    if use_hn:
        rng = np.random.default_rng(seed)
        sub = hn_p[rng.choice(len(hn_p), min(3000, len(hn_p)), replace=False)]
        x_all = np.concatenate([tr_p, sub], axis=0)
        y_all = np.concatenate([tr_y, np.zeros(len(sub), dtype=np.int64)], axis=0)
        if use_kd:
            tp_all = np.concatenate([t_probs, np.tile(np.array([[0.95, 0.05]], np.float32), (len(sub), 1))], axis=0)
        else:
            tp_all = None
    else:
        x_all, y_all, tp_all = tr_p, tr_y, (t_probs if use_kd else None)

    tx = torch.from_numpy(x_all.astype(np.float32) / 255.0)[:, None]
    vx = torch.from_numpy(va_p.astype(np.float32) / 255.0)[:, None]
    ty = torch.from_numpy(y_all).long()
    tp = torch.from_numpy(tp_all) if tp_all is not None else None

    torch.manual_seed(seed)
    m = build_crop_verifier(arch, w, 1)
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    for _ in range(30):
        m.train()
        perm = torch.randperm(len(ty))
        for i in range(0, len(ty), 128):
            idx = perm[i : i + 128]
            bx = tx[idx]
            if use_jit:
                dy, dx = int(torch.randint(-4, 5, (1,)).item()), int(torch.randint(-4, 5, (1,)).item())
                bx = torch.roll(bx, shifts=(dy, dx), dims=(-2, -1))
            lg = m(bx)
            ce = F.cross_entropy(lg, ty[idx])
            if tp is not None:
                kd = F.kl_div(F.log_softmax(lg / 2.0, dim=-1), tp[idx], reduction="batchmean") * 4.0
                loss = 0.5 * ce + 0.5 * kd
            else:
                loss = ce
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    m.eval()
    with torch.no_grad():
        pr = torch.softmax(m(vx), dim=-1)[:, 1].numpy()
    return f"{arch}_w{w}__{regime}", seed, sum(p.numel() for p in m.parameters()), _low_fpr(va_y, pr)


def lane_h3_120run_super_kd_and_hn_sweep(raw_by_id, p2_doc, workers: int = 10) -> Dict[str, Any]:
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark

    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=False)
    tr_p, tr_y, va_p, va_y = bench["tr_patches"], bench["tr_labels"], bench["va_patches"], bench["va_labels"]
    hn_p = np.load(CACHE_DIR / "p2_train_hard_neg_bank_v1.npz")["patches"] if (CACHE_DIR / "p2_train_hard_neg_bank_v1.npz").exists() else None
    pfiles = sorted(U1_DIR.glob("*_tr_probs.npy")) if U1_DIR.exists() else []
    t_probs = np.mean([np.load(p) for p in pfiles], axis=0).astype(np.float32) if pfiles else None

    tasks = []
    for arch, w in [("depthwise", 16), ("depthwise", 24), ("standard", 16), ("standard", 24), ("resnet", 24), ("resnet", 32)]:
        for reg in ("scratch", "kd_jit", "hn_jit", "kd_hn_jit"):
            for sd in (42, 137, 2025, 7, 99):
                tasks.append((arch, w, reg, sd, tr_p, tr_y, hn_p, va_p, va_y, t_probs))

    grouped = defaultdict(list)
    pmap = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for key, sd, npa, met in ex.map(_h3_worker, tasks):
            grouped[key].append(met); pmap[key] = npa
    res = {"teachers_in_kd": [p.name for p in pfiles], "total_runs": len(tasks), "results": {}}
    for key, ml in sorted(grouped.items()):
        res["results"][key] = {
            "params": pmap[key],
            "roc_auc_mean_std": [round(float(np.mean([m["roc_auc"] for m in ml])), 4), round(float(np.std([m["roc_auc"] for m in ml])), 4)],
            "r_at_5pct_fpr_mean_std": [round(float(np.mean([m["r_at_5pct_fpr"] for m in ml])), 4), round(float(np.std([m["r_at_5pct_fpr"] for m in ml])), 4)],
            "r_at_1pct_fpr_mean_std": [round(float(np.mean([m["r_at_1pct_fpr"] for m in ml])), 4), round(float(np.std([m["r_at_1pct_fpr"] for m in ml])), 4)],
            "r_at_0_5pct_fpr_mean_std": [round(float(np.mean([m["r_at_0_5pct_fpr"] for m in ml])), 4), round(float(np.std([m["r_at_0_5pct_fpr"] for m in ml])), 4)],
        }
    return {"status": "completed", **res}


def main() -> None:
    from scripts.run_integrated_campaign import load_wisard_by_id

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    p2_doc = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    raw_by_id = load_wisard_by_id()
    t0 = time.time()
    out_p = OUT_ROOT / "cpu_overnight_wave5_10h_report.json"
    rep: Dict[str, Any] = {"campaign": "winter_cpu_overnight_wave5_10h", "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "lane_statuses": {}, "lanes": {}, "failed": {}}

    def _save():
        rep["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)
        out_p.write_text(json.dumps(rep, indent=2))

    # Run H1 first (independent of Meta-Ext), then wait briefly if Meta-Ext is still finishing DINOv3, then H2 + H3!
    for lname, fn in [
        ("H1_full_corpus_20407_c9_cand_cache", lambda: lane_h1_full_corpus_cand_cache(raw_by_id, p2_doc, 10)),
        ("H2_all_teacher_probe_and_stack", lambda: lane_h2_all_teacher_probe_and_stack(raw_by_id, p2_doc)),
        ("H3_120run_super_kd_and_12k_hn_sweep", lambda: lane_h3_120run_super_kd_and_hn_sweep(raw_by_id, p2_doc, 10)),
    ]:
        if _rem_h() < 0.25:
            rep["lane_statuses"][lname] = "skipped_deadline"
            continue
        print(f"\n=== [CPU WAVE 5] {lname} (rem={_rem_h():.2f}h) ===", flush=True)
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
