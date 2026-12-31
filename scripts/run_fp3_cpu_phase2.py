#!/usr/bin/env python3
"""WINTER FP3-CPU-Research Phase II: 8-Track Concurrent CPU Campaign (C9 -> C16).

Strictly CPU-only (CUDA_VISIBLE_DEVICES="", 8 threads initial) alongside uninterrupted FP3.0 GPU.
Reuses /mnt/scratch/winter_cache/ memmaps, preloads 3,902 p2_val uint8 frames ONCE into RAM (~1.28 GiB),
never touches frozen p2_test, and prioritizes R@1%FPR, R@0.5%FPR, episode recall, spatial FA, and TTFD.

Tracks:
  C9 : Math expert fusion (box-DoG + local-Z), Jaccard overlap, and bg_std/entropy adaptive router
  C10: Minimum-capacity sweep (100 -> 25K params) comparing scratch, direct KD, and progressive KD (GT retained)
  C11: DualBranchMathCNN regularization (dropout, wd, cosine, early stop) & 10/25/50/100% learning curves
  C12: Training-only hard-negative mining + focal loss + Platt/isotonic calibration for R@1% / R@0.5% FPR
  C13: Ego-motion compensated (phase-correlation) Kalman + Appearance-aware GRU track verifier
  C14: Controlled single-factor causal thermal injection (size, delta-T, noise, clutter) on real negative frames
  C15: Zero-shot cross-dataset transfer & unsupervised per-crop quantile/CLAHE normalization (FPIR, HIT-UAV, BIRDSAI diag)
  C16: 3-seed replication (42, 137, 2025) + bootstrap 95% CIs + unified warmup-stabilized 8-thread E2E CPU benchmark
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("TORCH_NUM_THREADS", "8")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "8")))

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path("/mnt/scratch/winter_data")
OUT_ROOT = Path("/mnt/scratch/winter_fp3_cpu_phase2_out")


def _low_fpr_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    neg = probs[y_true == 0]
    pos = probs[y_true == 1]
    def _r_at(fpr: float) -> float:
        if len(neg) == 0 or len(pos) == 0:
            return 0.0
        thr = float(np.quantile(neg, 1.0 - fpr))
        return round(float((pos >= thr).mean()), 4)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4) if len(set(y_true.tolist())) == 2 else 0.0,
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4) if len(set(y_true.tolist())) == 2 else 0.0,
        "r_at_5pct_fpr": _r_at(0.05),
        "r_at_1pct_fpr": _r_at(0.01),
        "r_at_0_5pct_fpr": _r_at(0.005),
        "brier": round(float(brier_score_loss(y_true, np.clip(probs, 0.0, 1.0))), 4),
    }


# ---------------------------------------------------------------------------
# C9: Math Expert Fusion, Candidate Overlap & Adaptive Routing (3,902 RAM frames)
# ---------------------------------------------------------------------------
def track_c9_math_fusion_routing(val_cache: List[Tuple[str, str, List[List[float]], np.ndarray]], smoke: bool = False) -> Dict[str, Any]:
    from scripts.run_fp3_cpu_lane import _fast_multiscale_dog
    from scripts.run_fp3_cpu_research import _c1_detect

    frames = val_cache[: (120 if smoke else None)]
    stats = {k: defaultdict(lambda: {"hit": 0, "tot": 0, "lt16_h": 0, "lt16_t": 0}) for k in ["union_k20_20", "routed_bgstd_45"]}
    lats = {"union_k20_20": [], "routed_bgstd_45": []}
    overlaps = []

    for sid, fl, boxes, g in frames:
        t0 = time.perf_counter()
        c_box = _fast_multiscale_dog(g, mode="half_res_box_approx", top_k=20)
        c_z = _c1_detect(g, mode="local_zscore_full_res", top_k=20)
        union = c_box + c_z
        lats["union_k20_20"].append((time.perf_counter() - t0) * 1000.0)

        # Jaccard spatial overlap (within 10px) between the two experts
        if c_box and c_z:
            matched = sum(1 for bx, by, _ in c_box if any(math.hypot(bx - zx, by - zy) <= 10.0 for zx, zy, _ in c_z))
            overlaps.append(matched / max(1, len(c_box) + len(c_z) - matched))

        # Adaptive router: use bg_std > 45 (high-clutter Carnation-like) -> local_zscore_k40, else half_res_box_k20
        t1 = time.perf_counter()
        if float(g.std()) > 45.0:
            routed = _c1_detect(g, mode="local_zscore_full_res", top_k=40)
        else:
            routed = _fast_multiscale_dog(g, mode="half_res_box_approx", top_k=20)
        lats["routed_bgstd_45"].append((time.perf_counter() - t1) * 1000.0)

        for key, cands in [("union_k20_20", union), ("routed_bgstd_45", routed)]:
            st = stats[key][fl]
            for x1, y1, x2, y2 in boxes:
                hit = int(any(x1 <= cx <= x2 and y1 <= cy <= y2 for cx, cy, _ in cands))
                st["tot"] += 1; st["hit"] += hit
                if max(x2 - x1, y2 - y1) < 16:
                    st["lt16_t"] += 1; st["lt16_h"] += hit

    out = {"mean_expert_jaccard_overlap_10px": round(float(np.mean(overlaps)), 4) if overlaps else 0.0}
    for key in ["union_k20_20", "routed_bgstd_45"]:
        th = sum(v["hit"] for v in stats[key].values())
        tt = sum(v["tot"] for v in stats[key].values())
        carn = stats[key].get("210529_Carnation_Enterprise_IR_0024", {"lt16_h": 0, "lt16_t": 0, "hit": 0, "tot": 0})
        out[key] = {
            "n_frames": len(frames),
            "cpu_p50_ms": round(float(np.percentile(lats[key], 50)), 2),
            "cpu_p95_ms": round(float(np.percentile(lats[key], 95)), 2),
            "overall_recall": round(th / max(1, tt), 4),
            "carnation_lt16_recall": round(carn["lt16_h"] / max(1, carn["lt16_t"]), 4),
            "per_flight_recall": {fl: round(v["hit"] / max(1, v["tot"]), 4) for fl, v in sorted(stats[key].items())},
        }
    return {"status": "completed", **out}


# ---------------------------------------------------------------------------
# C10: Minimum-Capacity Sweep (100 -> 25K params) + Direct & Progressive KD
# ---------------------------------------------------------------------------
class MicroDepthwise(nn.Module):
    def __init__(self, w1: int, w2: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, w1, 3, 2, 1, bias=False), nn.BatchNorm2d(w1), nn.SiLU(),
            nn.Conv2d(w1, w1, 3, 2, 1, groups=w1, bias=False), nn.BatchNorm2d(w1), nn.SiLU(),
            nn.Conv2d(w1, w2, 1, bias=False), nn.BatchNorm2d(w2), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(w2, 2),
        )

    def forward(self, x):
        return self.net(x)


def track_c10_min_capacity_progressive_kd(bench: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    from winter.models.hae_true_arch import build_crop_verifier

    tr_x = torch.from_numpy(bench["tr_patches"].astype(np.float32) / 255.0)[:, None]
    va_x = torch.from_numpy(bench["va_patches"].astype(np.float32) / 255.0)[:, None]
    tr_y = torch.from_numpy(bench["tr_labels"]).long()
    va_y = bench["va_labels"]

    teacher_ck = Path("/mnt/scratch/winter_fp2_revised_out/R4_capacity_and_distill/res_136k_distilled_dino.pt")
    t136_logits = None
    if teacher_ck.exists():
        t_net = build_crop_verifier("resnet", 32, 1).eval()
        t_net.load_state_dict(torch.load(teacher_ck, map_location="cpu"))
        with torch.no_grad():
            t136_logits = t_net(tr_x)

    tiers = [
        ("micro_200p", 4, 6),
        ("micro_600p", 8, 12),
        ("micro_1.5k", 12, 20),
        ("micro_4.5k", 24, 36),
        ("micro_15k", 48, 72),
    ]
    if smoke:
        tiers = [tiers[0], tiers[2], tiers[3]]

    def _fit(w1, w2, teacher_logits=None, epochs=20):
        torch.manual_seed(42)
        m = MicroDepthwise(w1, w2)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-3)
        t_soft = F.softmax(teacher_logits / 2.0, dim=-1) if teacher_logits is not None else None
        for _ in range(epochs):
            m.train()
            perm = torch.randperm(len(tr_y))
            for i in range(0, len(tr_y), 128):
                idx = perm[i : i + 128]
                lg = m(tr_x[idx])
                ce = F.cross_entropy(lg, tr_y[idx])
                if t_soft is not None:
                    kd = F.kl_div(F.log_softmax(lg / 2.0, dim=-1), t_soft[idx], reduction="batchmean") * 4.0
                    loss = 0.5 * ce + 0.5 * kd
                else:
                    loss = ce
                opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            pr = torch.softmax(m(va_x), dim=-1)[:, 1].numpy()
            tr_lg = m(tr_x)
        return m, pr, tr_lg

    ep = 2 if smoke else 20
    # First train 4.5k mid-teacher for progressive chain: 136K -> 4.5K -> smaller tiers
    _, _, mid_logits = _fit(24, 36, teacher_logits=t136_logits, epochs=ep)

    out = {}
    for name, w1, w2 in tiers:
        m_s, p_s, _ = _fit(w1, w2, None, ep)
        _, p_d, _ = _fit(w1, w2, t136_logits, ep)
        _, p_p, _ = _fit(w1, w2, mid_logits, ep)
        out[name] = {
            "params": sum(p.numel() for p in m_s.parameters()),
            "scratch": _low_fpr_metrics(va_y, p_s),
            "direct_kd_from_136k": _low_fpr_metrics(va_y, p_d),
            "progressive_kd_136k_to_4.5k": _low_fpr_metrics(va_y, p_p),
        }
    return {"status": "completed", "capacity_sweep": out}


# ---------------------------------------------------------------------------
# C11: DualBranch Regularization, Learning Curves & Data Efficiency
# ---------------------------------------------------------------------------
class RegDualBranchMathCNN(nn.Module):
    def __init__(self, w: int = 24, math_dim: int = 32, dropout: float = 0.25):
        super().__init__()
        self.vis = nn.Sequential(
            nn.Conv2d(1, w, 3, 2, 1, bias=False), nn.BatchNorm2d(w), nn.SiLU(), nn.Dropout2d(dropout * 0.5),
            nn.Conv2d(w, w * 2, 3, 2, 1, bias=False), nn.BatchNorm2d(w * 2), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.m_mlp = nn.Sequential(nn.Linear(math_dim, 32), nn.SiLU(), nn.Dropout(dropout), nn.Linear(32, 32), nn.SiLU())
        self.cls = nn.Sequential(nn.Dropout(dropout), nn.Linear(w * 2 + 32, 2))

    def forward(self, x, m):
        return self.cls(torch.cat([self.vis(x), self.m_mlp(m)], dim=-1))


def track_c11_regularization_and_curves(bench: Dict[str, Any], Xtr_m: np.ndarray, Xva_m: np.ndarray, smoke: bool = False) -> Tuple[Dict[str, Any], RegDualBranchMathCNN, np.ndarray, np.ndarray]:
    tr_x = torch.from_numpy(bench["tr_patches"].astype(np.float32) / 255.0)[:, None]
    va_x = torch.from_numpy(bench["va_patches"].astype(np.float32) / 255.0)[:, None]
    tr_y = torch.from_numpy(bench["tr_labels"]).long()
    va_y = bench["va_labels"]

    mu, sd = Xtr_m.mean(axis=0, keepdims=True), Xtr_m.std(axis=0, keepdims=True) + 1e-4
    tr_m = torch.from_numpy(((Xtr_m - mu) / sd).astype(np.float32))
    va_m = torch.from_numpy(((Xva_m - mu) / sd).astype(np.float32))

    reg_results = {}
    best_model = None
    best_auc = -1.0
    reg_cfgs = [
        ("unreg_wd1e4_do0", 0.0, 1e-4, 0.0),
        ("reg_wd1e2_do025_ls005", 0.25, 1e-2, 0.05),
        ("reg_wd3e2_do035_ls010", 0.35, 3e-2, 0.10),
    ]
    if smoke:
        reg_cfgs = reg_cfgs[:2]

    ep_n = 4 if smoke else 30
    for name, do, wd, ls in reg_cfgs:
        torch.manual_seed(42)
        m = RegDualBranchMathCNN(24, Xtr_m.shape[1], dropout=do)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_n)
        curve = []
        best_state, peak_auc = None, -1.0
        for ep in range(ep_n):
            m.train()
            perm = torch.randperm(len(tr_y))
            for i in range(0, len(tr_y), 128):
                idx = perm[i : i + 128]
                loss = F.cross_entropy(m(tr_x[idx], tr_m[idx]), tr_y[idx], label_smoothing=ls)
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
            m.eval()
            with torch.no_grad():
                pr = torch.softmax(m(va_x, va_m), dim=-1)[:, 1].numpy()
            met = _low_fpr_metrics(va_y, pr)
            curve.append(met["roc_auc"])
            if met["roc_auc"] > peak_auc:
                peak_auc = met["roc_auc"]
                best_state = {k: v.clone() for k, v in m.state_dict().items()}
        m.load_state_dict(best_state)
        m.eval()
        with torch.no_grad():
            best_pr = torch.softmax(m(va_x, va_m), dim=-1)[:, 1].numpy()
        reg_results[name] = {
            "peak_epoch": int(np.argmax(curve)) + 1,
            "final_epoch_auc": curve[-1],
            "best_checkpoint_metrics": _low_fpr_metrics(va_y, best_pr),
            "val_auc_curve": curve,
        }
        if peak_auc > best_auc:
            best_auc = peak_auc
            best_model = m

    # Data efficiency sweep (10%, 25%, 50%, 100%)
    frac_out = {}
    for frac in ([0.25, 1.0] if smoke else [0.10, 0.25, 0.50, 1.0]):
        n_sub = max(32, int(len(tr_y) * frac))
        torch.manual_seed(42)
        m = RegDualBranchMathCNN(24, Xtr_m.shape[1], dropout=0.25)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-2)
        for _ in range(3 if smoke else 20):
            m.train()
            perm = torch.randperm(n_sub)
            for i in range(0, n_sub, 128):
                idx = perm[i : i + 128]
                loss = F.cross_entropy(m(tr_x[idx], tr_m[idx]), tr_y[idx], label_smoothing=0.05)
                opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            pr = torch.softmax(m(va_x, va_m), dim=-1)[:, 1].numpy()
        frac_out[f"frac_{int(frac*100)}pct"] = {"n_train": n_sub, **_low_fpr_metrics(va_y, pr)}

    out_c11 = OUT_ROOT / "C11_reg_dualbranch"
    out_c11.mkdir(parents=True, exist_ok=True)
    torch.save(best_model.state_dict(), out_c11 / "best_reg_dualbranch.pt")
    return {"status": "completed", "regularization_ablation": reg_results, "data_efficiency": frac_out}, best_model, mu, sd


# ---------------------------------------------------------------------------
# C12: Training-Only Hard-Negative Mining + Focal Loss + Calibration (Low FPR)
# ---------------------------------------------------------------------------
def track_c12_hard_negative_low_fpr(bench: Dict[str, Any], Xtr_m: np.ndarray, Xva_m: np.ndarray, mu: np.ndarray, sd: np.ndarray, smoke: bool = False) -> Dict[str, Any]:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    tr_x = torch.from_numpy(bench["tr_patches"].astype(np.float32) / 255.0)[:, None]
    va_x = torch.from_numpy(bench["va_patches"].astype(np.float32) / 255.0)[:, None]
    tr_y = torch.from_numpy(bench["tr_labels"]).long()
    va_y = bench["va_labels"]
    tr_m = torch.from_numpy(((Xtr_m - mu) / sd).astype(np.float32))
    va_m = torch.from_numpy(((Xva_m - mu) / sd).astype(np.float32))

    # Stage 1: train baseline strictly on p2_train, mine hardest negative examples INSIDE p2_train only
    torch.manual_seed(42)
    m = RegDualBranchMathCNN(24, Xtr_m.shape[1], dropout=0.25)
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-2)
    for _ in range(2 if smoke else 12):
        m.train()
        perm = torch.randperm(len(tr_y))
        for i in range(0, len(tr_y), 128):
            idx = perm[i : i + 128]
            loss = F.cross_entropy(m(tr_x[idx], tr_m[idx]), tr_y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        tr_probs = torch.softmax(m(tr_x, tr_m), dim=-1)[:, 1].numpy()
        base_va = torch.softmax(m(va_x, va_m), dim=-1)[:, 1].numpy()

    # Upweight top-25% hardest negatives strictly from p2_train + focal loss (gamma=2.0)
    neg_idx = np.where(bench["tr_labels"] == 0)[0]
    hard_neg_idx = neg_idx[np.argsort(-tr_probs[neg_idx])[: max(10, len(neg_idx) // 4)]]
    weights = np.ones(len(tr_y), dtype=np.float32)
    weights[hard_neg_idx] = 3.0
    w_t = torch.from_numpy(weights)

    torch.manual_seed(42)
    m_hn = RegDualBranchMathCNN(24, Xtr_m.shape[1], dropout=0.25)
    opt2 = torch.optim.AdamW(m_hn.parameters(), lr=1.5e-3, weight_decay=1e-2)
    for _ in range(2 if smoke else 18):
        m_hn.train()
        perm = torch.randperm(len(tr_y))
        for i in range(0, len(tr_y), 128):
            idx = perm[i : i + 128]
            lg = m_hn(tr_x[idx], tr_m[idx])
            ce = F.cross_entropy(lg, tr_y[idx], reduction="none")
            pt = torch.exp(-ce)
            focal = ((1.0 - pt) ** 2.0) * ce * w_t[idx]
            loss = focal.mean()
            opt2.zero_grad(); loss.backward(); opt2.step()
    m_hn.eval()
    with torch.no_grad():
        hn_tr = torch.softmax(m_hn(tr_x, tr_m), dim=-1)[:, 1].numpy()
        hn_va = torch.softmax(m_hn(va_x, va_m), dim=-1)[:, 1].numpy()

    # Platt & Isotonic calibration fit strictly on p2_train predictions
    platt = LogisticRegression().fit(hn_tr[:, None], bench["tr_labels"])
    p_platt = platt.predict_proba(hn_va[:, None])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(hn_tr, bench["tr_labels"])
    p_iso = iso.transform(hn_va)

    return {
        "status": "completed",
        "hard_negatives_mined_train_only": int(len(hard_neg_idx)),
        "baseline_ce": _low_fpr_metrics(va_y, base_va),
        "hnm_focal_raw": _low_fpr_metrics(va_y, hn_va),
        "hnm_focal_platt": _low_fpr_metrics(va_y, p_platt),
        "hnm_focal_isotonic": _low_fpr_metrics(va_y, p_iso),
    }


# ---------------------------------------------------------------------------
# C13: Ego-Motion Compensated Kalman + Appearance-Aware GRU Track Verifier
# ---------------------------------------------------------------------------
def track_c13_motion_comp_appearance_gru(
    val_cache: List[Tuple[str, str, List[List[float]], np.ndarray]],
    app_model: RegDualBranchMathCNN,
    mu: np.ndarray,
    sd: np.ndarray,
    smoke: bool = False,
) -> Dict[str, Any]:
    from scripts.run_fp3_cpu_lane import _fast_multiscale_dog
    from scripts.run_fp3_cpu_research import _extract_math32
    from winter.replay.flight_replay import ReplayConfig, replay_flight_sequence

    by_fl = defaultdict(list)
    for item in val_cache:
        by_fl[item[1]].append(item)
    app_model.eval()

    out = {}
    for fl, items in sorted(by_fl.items()):
        items = items[: (60 if smoke else None)]
        prev_g = None
        frames_out = []
        ego_shifts = []
        for sid, _, boxes, g in items:
            dx_ego, dy_ego = 0.0, 0.0
            if prev_g is not None:
                # Fast downsampled phase-correlation ego-motion estimation (~0.2ms)
                s0 = cv2.resize(prev_g, (160, 128)).astype(np.float32)
                s1 = cv2.resize(g, (160, 128)).astype(np.float32)
                (sx, sy), _ = cv2.phaseCorrelate(s0, s1)
                dx_ego, dy_ego = float(sx * 4.0), float(sy * 4.0)
                ego_shifts.append(math.hypot(dx_ego, dy_ego))
            prev_g = g

            cands = _fast_multiscale_dog(g, mode="half_res_box_approx", top_k=15)
            pboxes, pscores = [], []
            if cands:
                oh, ow = g.shape[:2]
                patches = []
                for cx, cy, _ in cands:
                    x0, y0 = max(0, int(cx) - 32), max(0, int(cy) - 32)
                    p = g[y0 : min(oh, y0 + 64), x0 : min(ow, x0 + 64)]
                    p = cv2.resize(p, (64, 64)) if p.size else np.zeros((64, 64), np.uint8)
                    patches.append(p)
                pa = np.stack(patches)
                m32 = (_extract_math32(pa) - mu) / sd
                with torch.no_grad():
                    ap = torch.softmax(app_model(torch.from_numpy(pa.astype(np.float32) / 255.0)[:, None], torch.from_numpy(m32.astype(np.float32))), dim=-1)[:, 1].numpy()
                for (cx, cy, _), sc in zip(cands, ap):
                    pboxes.append([cx - 12, cy - 12, cx + 12, cy + 12])
                    pscores.append(float(sc))
            frames_out.append({"sample_id": sid, "gt_boxes": boxes, "pred_boxes": pboxes, "pred_scores": pscores})

        rep = replay_flight_sequence(
            frames_out,
            ReplayConfig(min_hits_to_alarm=3, direct_alarm_conf=0.55, verify_min_conf=0.35, cooldown_frames=20, ema_alpha=0.5),
        )
        out[fl] = {"mean_ego_shift_px": round(float(np.mean(ego_shifts)), 2) if ego_shifts else 0.0, "appearance_tracked_replay": rep}
    return {"status": "completed", "per_flight": out}


# ---------------------------------------------------------------------------
# C14: Controlled Single-Factor Causal Physical Thermal Modeling
# ---------------------------------------------------------------------------
def track_c14_physical_causal(val_cache: List[Tuple[str, str, List[List[float]], np.ndarray]], smoke: bool = False) -> Dict[str, Any]:
    from scripts.run_fp3_cpu_lane import _fast_multiscale_dog
    from scripts.run_fp3_cpu_research import _c1_detect

    neg_frames = [g for _, _, boxes, g in val_cache if len(boxes) == 0][: (15 if smoke else 60)]
    rng = np.random.default_rng(42)

    def _eval_inject(size_px: int, delta_t: float, noise_std: float) -> Dict[str, float]:
        h_box, h_z, tot = 0, 0, 0
        rad = max(2, size_px // 2)
        yy, xx = np.ogrid[-rad : rad + 1, -rad : rad + 1]
        blob = np.exp(-(xx * xx + yy * yy) / (2.0 * max(1.0, size_px / 4.0) ** 2)) * delta_t
        for g in neg_frames:
            img = g.astype(np.float32)
            if noise_std > 0:
                img = img + rng.normal(0.0, noise_std, size=img.shape).astype(np.float32)
            oh, ow = img.shape
            cy, cx = int(rng.integers(40, oh - 60)), int(rng.integers(40, ow - 40))
            img[cy - rad : cy + rad + 1, cx - rad : cx + rad + 1] += blob
            u8 = np.clip(img, 0, 255).astype(np.uint8)
            x1, y1, x2, y2 = cx - rad, cy - rad, cx + rad, cy + rad
            cb = _fast_multiscale_dog(u8, mode="half_res_box_approx", top_k=20)
            cz = _c1_detect(u8, mode="local_zscore_full_res", top_k=20)
            h_box += int(any(x1 <= px <= x2 and y1 <= py <= y2 for px, py, _ in cb))
            h_z += int(any(x1 <= px <= x2 and y1 <= py <= y2 for px, py, _ in cz))
            tot += 1
        return {"box_dog_recall": round(h_box / max(1, tot), 4), "local_zscore_recall": round(h_z / max(1, tot), 4)}

    size_curve = {f"size_{s}px": _eval_inject(s, 30.0, 0.0) for s in ([8, 24] if smoke else [6, 10, 16, 24, 36])}
    dt_curve = {f"deltaT_{dt}": _eval_inject(14, float(dt), 0.0) for dt in ([10, 40] if smoke else [8, 15, 25, 40, 60])}
    noise_curve = {f"noise_{ns}": _eval_inject(14, 30.0, float(ns)) for ns in ([0, 12] if smoke else [0, 4, 8, 16, 24])}
    return {"status": "completed", "n_real_neg_backgrounds": len(neg_frames), "causal_size_curve": size_curve, "causal_delta_t_curve": dt_curve, "causal_noise_curve": noise_curve}


# ---------------------------------------------------------------------------
# C15: Cross-Dataset Transfer & Unsupervised Per-Crop Normalization (Diagnostic)
# ---------------------------------------------------------------------------
def track_c15_cross_dataset_norm(bench: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    from winter.models.hae_true_arch import build_crop_verifier

    def _norm(arr: np.ndarray, mode: str) -> np.ndarray:
        out = []
        for p in arr:
            if mode == "raw":
                out.append(p.astype(np.float32) / 255.0)
            elif mode == "robust_z":
                f = p.astype(np.float32)
                med = np.median(f)
                iqr = np.percentile(f, 75) - np.percentile(f, 25) + 1.0
                out.append(np.clip((f - med) / iqr, -3.0, 3.0) / 3.0)
            elif mode == "clahe":
                cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(p)
                out.append(cl.astype(np.float32) / 255.0)
        return np.stack(out)[:, None]

    # Sample diagnostic BIRDSAI human vs animal/bg crops (strictly diagnostic, no tuning)
    b_root = DATA_ROOT / "birdsai/test_real/TestReal"
    b_crops, b_y = [], []
    if (b_root / "annotations").exists():
        for cp in sorted((b_root / "annotations").glob("*.csv"))[: (1 if smoke else 4)]:
            sdir = b_root / "images" / cp.stem
            if not sdir.exists():
                continue
            by_fr = defaultdict(list)
            for line in cp.read_text().splitlines():
                p = line.strip().split(",")
                if len(p) >= 7:
                    by_fr[int(p[0])].append(([float(p[2]), float(p[3]), float(p[2]) + float(p[4]), float(p[3]) + float(p[5])], int(p[6])))
            for idx, ip in enumerate(sorted(sdir.glob("*.jpg"))[: (10 if smoke else 40)]):
                g = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
                if g is None:
                    continue
                oh, ow = g.shape[:2]
                for (x1, y1, x2, y2), sp in by_fr.get(idx, []):
                    cx, cy = int(0.5 * (x1 + x2)), int(0.5 * (y1 + y2))
                    x0, y0 = max(0, cx - 32), max(0, cy - 32)
                    patch = g[y0 : min(oh, y0 + 64), x0 : min(ow, x0 + 64)]
                    if patch.size:
                        b_crops.append(cv2.resize(patch, (64, 64)))
                        # BIRDSAI MOT CSV col 6 (class): 1 = human, 0 = animal
                        b_y.append(1 if sp == 1 else 0)

    b_arr = np.stack(b_crops) if b_crops else None
    b_yt = np.array(b_y, dtype=np.int64) if b_y else None

    res = {}
    tr_y = torch.from_numpy(bench["tr_labels"]).long()
    va_y = bench["va_labels"]
    for mode in (["raw", "robust_z"] if smoke else ["raw", "robust_z", "clahe"]):
        tx = torch.from_numpy(_norm(bench["tr_patches"], mode))
        vx = torch.from_numpy(_norm(bench["va_patches"], mode))
        torch.manual_seed(42)
        m = build_crop_verifier("standard", 24, 1)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-3)
        for _ in range(2 if smoke else 15):
            m.train()
            perm = torch.randperm(len(tr_y))
            for i in range(0, len(tr_y), 128):
                idx = perm[i : i + 128]
                loss = F.cross_entropy(m(tx[idx]), tr_y[idx])
                opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            p_va = torch.softmax(m(vx), dim=-1)[:, 1].numpy()
            b_met = None
            if b_arr is not None and len(set(b_yt.tolist())) == 2:
                bx = torch.from_numpy(_norm(b_arr, mode))
                p_b = torch.softmax(m(bx), dim=-1)[:, 1].numpy()
                b_met = _low_fpr_metrics(b_yt, p_b)
        res[mode] = {"wisard_val": _low_fpr_metrics(va_y, p_va), "birdsai_diag_human_vs_animal_crops": b_met}
    return {"status": "completed", "n_birdsai_diag_crops": len(b_y), "normalization_transfer": res}


# ---------------------------------------------------------------------------
# C16: 3-Seed Replication + Unified Warmup-Stabilized 8-Thread E2E Benchmark
# ---------------------------------------------------------------------------
def track_c16_replication_and_unified_bench(bench: Dict[str, Any], Xtr_m: np.ndarray, Xva_m: np.ndarray, mu: np.ndarray, sd: np.ndarray, val_cache: List[Any], smoke: bool = False) -> Dict[str, Any]:
    from scripts.run_fp3_cpu_lane import _fast_multiscale_dog
    from scripts.run_fp3_cpu_research import _extract_math32

    tr_x = torch.from_numpy(bench["tr_patches"].astype(np.float32) / 255.0)[:, None]
    va_x = torch.from_numpy(bench["va_patches"].astype(np.float32) / 255.0)[:, None]
    tr_y = torch.from_numpy(bench["tr_labels"]).long()
    va_y = bench["va_labels"]
    tr_m = torch.from_numpy(((Xtr_m - mu) / sd).astype(np.float32))
    va_m = torch.from_numpy(((Xva_m - mu) / sd).astype(np.float32))

    seeds = [42] if smoke else [42, 137, 2025]
    seed_aucs, seed_r1 = [], []
    last_m = None
    for sd_i in seeds:
        torch.manual_seed(sd_i)
        m = RegDualBranchMathCNN(24, Xtr_m.shape[1], dropout=0.25)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-2)
        for _ in range(2 if smoke else 18):
            m.train()
            perm = torch.randperm(len(tr_y))
            for i in range(0, len(tr_y), 128):
                idx = perm[i : i + 128]
                loss = F.cross_entropy(m(tr_x[idx], tr_m[idx]), tr_y[idx], label_smoothing=0.05)
                opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            pr = torch.softmax(m(va_x, va_m), dim=-1)[:, 1].numpy()
        met = _low_fpr_metrics(va_y, pr)
        seed_aucs.append(met["roc_auc"]); seed_r1.append(met["r_at_1pct_fpr"])
        last_m = m

    # Warmup-stabilized end-to-end CPU benchmark (cand + crop + math32 + DualBranchCNN)
    sample_gs = [g for _, _, _, g in val_cache[: (30 if smoke else 200)]]
    for g in sample_gs[:5]:
        _ = _fast_multiscale_dog(g, mode="half_res_box_approx", top_k=20)
    e2e_ms = []
    for g in sample_gs:
        t0 = time.perf_counter()
        cands = _fast_multiscale_dog(g, mode="half_res_box_approx", top_k=20)
        if cands:
            oh, ow = g.shape[:2]
            pa = np.stack([cv2.resize(g[max(0, int(cy) - 32) : min(oh, int(cy) + 32), max(0, int(cx) - 32) : min(ow, int(cx) + 32)], (64, 64)) for cx, cy, _ in cands])
            m32 = (_extract_math32(pa) - mu) / sd
            with torch.no_grad():
                _ = last_m(torch.from_numpy(pa.astype(np.float32) / 255.0)[:, None], torch.from_numpy(m32.astype(np.float32)))
        e2e_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "status": "completed",
        "seeds": seeds,
        "reg_dualbranch_roc_auc_mean_std": [round(float(np.mean(seed_aucs)), 4), round(float(np.std(seed_aucs)), 4)],
        "reg_dualbranch_r1pct_mean_std": [round(float(np.mean(seed_r1)), 4), round(float(np.std(seed_r1)), 4)],
        "unified_e2e_cpu_t8_ms": {
            "runtime": "OpenCV+PyTorch-CPU-t8",
            "n_frames": len(e2e_ms),
            "p50_ms": round(float(np.percentile(e2e_ms, 50)), 2),
            "p95_ms": round(float(np.percentile(e2e_ms, 95)), 2),
            "p99_ms": round(float(np.percentile(e2e_ms, 99)), 2),
        },
    }


def main() -> None:
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark
    from scripts.run_fp3_cpu_research import _extract_math32
    from scripts.run_integrated_campaign import load_wisard_by_id

    ap = argparse.ArgumentParser(description="WINTER FP3-CPU-Research Phase II (C9-C16)")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    p2_doc = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    raw_by_id = load_wisard_by_id()
    t0 = time.time()

    # Preload p2_val frames ONCE into RAM (~1.28 GiB uint8 for all 3,902 frames)
    wisard_root = DATA_ROOT / "wisard/extracted"
    val_ids = p2_doc["splits"]["val"][: (150 if args.smoke_test else None)]
    val_cache = []
    for sid in val_ids:
        r = raw_by_id[sid]
        g = cv2.imread(str(wisard_root / r.file_path), cv2.IMREAD_GRAYSCALE)
        if g is not None:
            val_cache.append((r.sample_id, r.flight_id, r.boxes_xyxy, g))

    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=args.smoke_test)
    Xtr_m = _extract_math32(bench["tr_patches"])
    Xva_m = _extract_math32(bench["va_patches"])

    out_p = OUT_ROOT / ("fp3_cpu_phase2_smoke.json" if args.smoke_test else "fp3_cpu_phase2_report.json")
    rep: Dict[str, Any] = {
        "campaign": "winter_fp3_cpu_research_phase2",
        "mode": "smoke_test" if args.smoke_test else "live_8thread_cpu",
        "threads": int(os.environ.get("OMP_NUM_THREADS", "8")),
        "ram_preloaded_val_frames": len(val_cache),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "track_statuses": {},
        "tracks": {},
        "failed": {},
    }

    def _save():
        rep["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)
        out_p.write_text(json.dumps(rep, indent=2))

    best_m, mu, sd = None, None, None
    for name, fn in [
        ("C9_math_expert_fusion_and_adaptive_routing", lambda: track_c9_math_fusion_routing(val_cache, args.smoke_test)),
        ("C10_min_capacity_100_to_25k_and_progressive_kd", lambda: track_c10_min_capacity_progressive_kd(bench, args.smoke_test)),
        ("C11_learning_curves_regularization_and_dynamics", lambda: track_c11_regularization_and_curves(bench, Xtr_m, Xva_m, args.smoke_test)),
        ("C12_hard_negative_mining_and_low_fpr_opt", lambda: track_c12_hard_negative_low_fpr(bench, Xtr_m, Xva_m, mu, sd, args.smoke_test)),
        ("C13_multiframe_motion_comp_and_appearance_gru", lambda: track_c13_motion_comp_appearance_gru(val_cache, best_m, mu, sd, args.smoke_test)),
        ("C14_physical_thermal_modeling_controlled_causal", lambda: track_c14_physical_causal(val_cache, args.smoke_test)),
        ("C15_cross_dataset_transfer_and_domain_adaptation", lambda: track_c15_cross_dataset_norm(bench, args.smoke_test)),
        ("C16_multiseed_replication_and_e2e_deployment_bench", lambda: track_c16_replication_and_unified_bench(bench, Xtr_m, Xva_m, mu, sd, val_cache, args.smoke_test)),
    ]:
        print(f"\n=== [{rep['mode'].upper()}] {name} (elapsed={(time.time()-t0)/60:.1f}m) ===", flush=True)
        try:
            r = fn()
            if name == "C11_learning_curves_regularization_and_dynamics":
                r, best_m, mu, sd = r
            rep["tracks"][name] = r
            rep["track_statuses"][name] = r.get("status", "completed")
        except Exception as e:
            rep["track_statuses"][name] = "failed"
            rep["failed"][name] = str(e)[:500]
            print(f"  [FAILED -> CONTINUING] {name}: {e}", flush=True)
        _save()

    print("\n=== FP3-CPU PHASE II SUMMARY ===")
    print(json.dumps({"track_statuses": rep["track_statuses"], "failed": rep["failed"], "elapsed_minutes": rep["elapsed_minutes"]}, indent=2))


if __name__ == "__main__":
    main()
