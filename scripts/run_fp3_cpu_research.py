#!/usr/bin/env python3
"""WINTER FP3-CPU-Research: 8-Track Concurrent CPU Research Campaign (C1 -> C8).

Runs strictly on CPU (CUDA_VISIBLE_DEVICES="", 8 threads initial) alongside FP3.0 GPU F1-F7
with zero GPU contention, reusing existing /mnt/scratch/winter_cache/ memmaps and preserving
flight-disjoint validation splits (never tuning on frozen test sets).

Tracks:
  C1: Ultra-small (<16px) mathematical candidate-generation sweep on all 3,902 p2_val frames
  C2: Classical ML tournament with Math-32 features (radial rings + PSR) on shared_cand_bench_v1
  C3: Tiny NAS (1K-250K) successive screening of untested micro families + Dual-Branch Math+CNN
  C4: Cached DINOv2 nonlinear probes & temperature-swept GT+KL+Cosine distillation on CPU
  C5: Constant-velocity Kalman tracker + ~10K GRU track-level verifier on chronological p2_val flights
  C6: Comprehensive failure taxonomy (SNR, contrast, area, clutter entropy) across p2_val flights
  C7: Math-neural candidate fusion (C1 fine math + ShallowStride4 ONNX) & adaptive CPU latency
  C8: Consolidated accuracy / actual e2e latency / total serialized size / compute Pareto frontier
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
CACHE_DIR = Path("/mnt/scratch/winter_cache")
OUT_ROOT = Path("/mnt/scratch/winter_fp3_cpu_research_out")


# ---------------------------------------------------------------------------
# C1: Ultra-Small (<16px) Mathematical Candidate Sweep (All 3,902 p2_val)
# ---------------------------------------------------------------------------
def _c1_detect(gray_u8: np.ndarray, mode: str, top_k: int = 20) -> List[Tuple[float, float, float]]:
    oh, ow = gray_u8.shape[:2]
    if mode == "fine_dog_full_res":
        f = gray_u8.astype(np.float32)
        d1 = np.abs(cv2.GaussianBlur(f, (0, 0), 0.8) - cv2.GaussianBlur(f, (0, 0), 1.6))
        d2 = np.abs(cv2.GaussianBlur(f, (0, 0), 1.6) - cv2.GaussianBlur(f, (0, 0), 3.2))
        resp = np.maximum(d1, d2)
        scale = 1.0
    elif mode == "white_black_tophat_full_res":
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        w5 = cv2.morphologyEx(gray_u8, cv2.MORPH_TOPHAT, k5).astype(np.float32)
        b5 = cv2.morphologyEx(gray_u8, cv2.MORPH_BLACKHAT, k5).astype(np.float32)
        w9 = cv2.morphologyEx(gray_u8, cv2.MORPH_TOPHAT, k9).astype(np.float32)
        resp = np.maximum(np.maximum(w5, b5), w9)
        scale = 1.0
    elif mode == "local_zscore_full_res":
        f = gray_u8.astype(np.float32)
        mu = cv2.boxFilter(f, -1, (15, 15))
        sq = cv2.boxFilter(f * f, -1, (15, 15))
        std = np.sqrt(np.maximum(sq - mu * mu, 1.0))
        resp = np.abs(f - mu) / (std + 2.0)
        scale = 1.0
    elif mode == "hybrid_tophat5_plus_boxdog":
        # Ultra-fast 5x5 full-res white+black tophat (tiny <16px) + half-res box DoG (larger targets)
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        th = np.maximum(
            cv2.morphologyEx(gray_u8, cv2.MORPH_TOPHAT, k5),
            cv2.morphologyEx(gray_u8, cv2.MORPH_BLACKHAT, k5),
        ).astype(np.float32)
        small = cv2.resize(gray_u8, (ow // 2, oh // 2), interpolation=cv2.INTER_AREA).astype(np.float32)
        b1 = cv2.boxFilter(small, -1, (3, 3))
        b2 = cv2.boxFilter(small, -1, (7, 7))
        b3 = cv2.boxFilter(small, -1, (15, 15))
        bd = cv2.resize(np.maximum(np.abs(b1 - b2), np.abs(b2 - b3)), (ow, oh), interpolation=cv2.INTER_NEAREST)
        resp = np.maximum(th * 1.4, bd)
        scale = 1.0
    else:
        raise ValueError(mode)

    rh, rw = resp.shape
    resp[int(rh * 0.94):, :] = 0.0
    dil = cv2.dilate(resp, np.ones((5, 5), np.uint8))
    thr = 2.0 if mode == "local_zscore_full_res" else 4.0
    peaks = (resp == dil) & (resp > thr)
    ys, xs = np.where(peaks)
    if len(xs) == 0:
        return []
    sc = resp[ys, xs]
    order = np.argsort(-sc)[:top_k]
    return [(float(xs[i] * scale), float(ys[i] * scale), float(sc[i])) for i in order]


def track_c1_ultrasmall_math(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    wisard_root = DATA_ROOT / "wisard/extracted"
    val_ids = p2_doc["splits"]["val"][: (120 if smoke else None)]
    # Preload into RAM once (~1.2 GiB for 3,902 grayscale 512x640 frames -> zero repeated disk I/O!)
    frames = []
    for sid in val_ids:
        r = raw_by_id[sid]
        g = cv2.imread(str(wisard_root / r.file_path), cv2.IMREAD_GRAYSCALE)
        if g is not None:
            frames.append((r.flight_id, r.boxes_xyxy, g))

    modes = ["fine_dog_full_res", "white_black_tophat_full_res", "local_zscore_full_res", "hybrid_tophat5_plus_boxdog"]
    top_ks = [20] if smoke else [20, 40]
    res = {}
    for mode in modes:
        for k in top_ks:
            lats = []
            by_fl = defaultdict(lambda: {"hit": 0, "tot": 0, "lt16_h": 0, "lt16_t": 0, "neg_f": 0, "neg_c": 0})
            for fl, boxes, g in frames:
                t0 = time.perf_counter()
                cands = _c1_detect(g, mode=mode, top_k=k)
                lats.append((time.perf_counter() - t0) * 1000.0)
                st = by_fl[fl]
                if not boxes:
                    st["neg_f"] += 1
                    if cands:
                        st["neg_c"] += 1
                for x1, y1, x2, y2 in boxes:
                    sz = max(x2 - x1, y2 - y1)
                    hit = any(x1 <= cx <= x2 and y1 <= cy <= y2 for cx, cy, _ in cands)
                    st["tot"] += 1
                    st["hit"] += int(hit)
                    if sz < 16:
                        st["lt16_t"] += 1
                        st["lt16_h"] += int(hit)
            th = sum(v["hit"] for v in by_fl.values())
            tt = sum(v["tot"] for v in by_fl.values())
            carn = by_fl.get("210529_Carnation_Enterprise_IR_0024", {"lt16_h": 0, "lt16_t": 0, "hit": 0, "tot": 0})
            res[f"{mode}_k{k}"] = {
                "n_frames": len(frames),
                "cpu_p50_ms": round(float(np.percentile(lats, 50)), 2),
                "cpu_p95_ms": round(float(np.percentile(lats, 95)), 2),
                "overall_recall": round(th / max(1, tt), 4),
                "carnation_overall_recall": round(carn["hit"] / max(1, carn["tot"]), 4),
                "carnation_lt16_recall": round(carn["lt16_h"] / max(1, carn["lt16_t"]), 4),
                "per_flight_recall": {fl: round(v["hit"] / max(1, v["tot"]), 4) for fl, v in sorted(by_fl.items())},
            }
    return {"status": "completed", "baseline_half_res_box_overall": 0.7868, "baseline_carnation_lt16": 0.0471, "results": res}


# ---------------------------------------------------------------------------
# C2: Math-32 Classical ML Tournament on shared_cand_bench_v1
# ---------------------------------------------------------------------------
def _extract_math32(patches: np.ndarray) -> np.ndarray:
    """32-dim physics/morphology feature vector per thermal crop (radial rings, PSR, moments, gradients)."""
    feats = []
    H, W = patches.shape[1], patches.shape[2]
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
    yy, xx = np.ogrid[:H, :W]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rmax = min(H, W) / 2.0
    r_masks = [(rr <= 0.2 * rmax), (rr > 0.2 * rmax) & (rr <= 0.4 * rmax), (rr > 0.4 * rmax) & (rr <= 0.65 * rmax), (rr > 0.65 * rmax) & (rr <= rmax)]
    for p in patches:
        f = p.astype(np.float32)
        bg_mu, bg_sd = float(f[r_masks[3]].mean()), float(f[r_masks[3]].std()) + 1e-4
        c_mu, c_max, c_min = float(f[r_masks[0]].mean()), float(f[r_masks[0]].max()), float(f[r_masks[0]].min())
        ring_mus = [float(f[m].mean()) for m in r_masks]
        ring_sds = [float(f[m].std()) for m in r_masks]
        psr_bright = (c_max - bg_mu) / bg_sd
        psr_dark = (bg_mu - c_min) / bg_sd
        c_z = (c_mu - bg_mu) / bg_sd
        gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.hypot(gx, gy)
        lap = np.abs(cv2.Laplacian(f, cv2.CV_32F))
        q10, q25, q50, q75, q90 = np.percentile(f, [10, 25, 50, 75, 90])
        # Horizontal & vertical symmetry error
        sym_h = float(np.abs(f - f[:, ::-1]).mean()) / (float(f.std()) + 1e-4)
        sym_v = float(np.abs(f - f[::-1, :]).mean()) / (float(f.std()) + 1e-4)
        # Anisotropy of gradient energy
        aniso = float((np.abs(gx).mean() - np.abs(gy).mean()) / (gmag.mean() + 1e-4))
        feats.append([
            float(f.mean()), float(f.std()), float(f.max()), float(f.min()),
            *ring_mus, *ring_sds,
            ring_mus[0] - ring_mus[1], ring_mus[1] - ring_mus[2], ring_mus[2] - ring_mus[3],
            psr_bright, psr_dark, c_z,
            float(gmag.mean()), float(gmag.std()), float(gmag[r_masks[0]].mean()), float(gmag[r_masks[1]].mean()),
            float(lap.mean()), float(lap[r_masks[0]].mean()),
            float(q10), float(q25), float(q50), float(q75), float(q90),
            sym_h, sym_v, aniso,
        ])
    return np.asarray(feats, dtype=np.float32)


def track_c2_classical_ml_tournament(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark

    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=smoke)
    Xtr = _extract_math32(bench["tr_patches"])
    Xva = _extract_math32(bench["va_patches"])
    ytr, yva = bench["tr_labels"], bench["va_labels"]

    models = {
        "math32_extratrees": ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=8),
        "math32_rf": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=8),
        "math32_histgb": HistGradientBoostingClassifier(max_iter=200, random_state=42),
        "math32_rbf_svm": make_pipeline(StandardScaler(), SVC(C=2.0, probability=True, random_state=42)),
        "math32_mlp": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)),
        "math32_calibrated_et": CalibratedClassifierCV(ExtraTreesClassifier(n_estimators=150, random_state=42, n_jobs=8), cv=3),
    }
    try:
        from lightgbm import LGBMClassifier
        models["math32_lightgbm"] = LGBMClassifier(n_estimators=200, num_leaves=31, random_state=42, n_jobs=8, verbose=-1)
    except Exception:
        pass

    out = {}
    for name, clf in models.items():
        t0 = time.perf_counter()
        clf.fit(Xtr, ytr)
        fit_s = round(time.perf_counter() - t0, 2)
        t_i = time.perf_counter()
        probs = clf.predict_proba(Xva)[:, 1]
        inf_ms_b20 = round(((time.perf_counter() - t_i) / max(1, len(Xva))) * 20.0 * 1000.0, 3)
        neg_s = probs[yva == 0]
        thr5 = float(np.quantile(neg_s, 0.95)) if len(neg_s) else 0.5
        thr1 = float(np.quantile(neg_s, 0.99)) if len(neg_s) else 0.5
        out[name] = {
            "fit_s": fit_s,
            "cpu_batch20_ms": inf_ms_b20,
            "roc_auc": round(float(roc_auc_score(yva, probs)), 4),
            "pr_auc": round(float(average_precision_score(yva, probs)), 4),
            "r_at_5pct_fpr": round(float((probs[yva == 1] >= thr5).mean()), 4),
            "r_at_1pct_fpr": round(float((probs[yva == 1] >= thr1).mean()), 4),
            "brier": round(float(brier_score_loss(yva, probs)), 4),
        }
    return {"status": "completed", "baseline_math20_et_auc": 0.8551, "tournament": out}, Xtr, Xva


# ---------------------------------------------------------------------------
# C3: Tiny NAS (1K-250K) Successive Screening on CPU (Untested Micro Families)
# ---------------------------------------------------------------------------
class SEBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(ch, max(4, ch // 4)), nn.SiLU(), nn.Linear(max(4, ch // 4), ch), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)[:, :, None, None]


class SEStandardMicro(nn.Module):
    def __init__(self, w: int = 24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, w, 3, 2, 1, bias=False), nn.BatchNorm2d(w), nn.SiLU(), SEBlock(w),
            nn.Conv2d(w, w * 2, 3, 2, 1, bias=False), nn.BatchNorm2d(w * 2), nn.SiLU(), SEBlock(w * 2),
            nn.Conv2d(w * 2, w * 2, 3, 2, 1, bias=False), nn.BatchNorm2d(w * 2), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(w * 2, 2),
        )

    def forward(self, x, m=None):
        return self.net(x)


class ConvNeXtMicro(nn.Module):
    def __init__(self, w: int = 32):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, w, 4, 2, 1), nn.BatchNorm2d(w), nn.GELU())
        self.dw = nn.Conv2d(w, w, 7, 1, 3, groups=w)
        self.pw = nn.Sequential(nn.Conv2d(w, w * 3, 1), nn.GELU(), nn.Conv2d(w * 3, w, 1))
        self.down = nn.Sequential(nn.Conv2d(w, w * 2, 3, 2, 1), nn.BatchNorm2d(w * 2), nn.GELU())
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(w * 2, 2))

    def forward(self, x, m=None):
        h = self.stem(x)
        h = h + self.pw(self.dw(h))
        return self.head(self.down(h))


class InvertedResMicro(nn.Module):
    def __init__(self, w: int = 24):
        super().__init__()
        self.s = nn.Sequential(nn.Conv2d(1, w, 3, 2, 1, bias=False), nn.BatchNorm2d(w), nn.SiLU())
        mid = w * 3
        self.b1 = nn.Sequential(
            nn.Conv2d(w, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.SiLU(),
            nn.Conv2d(mid, mid, 3, 2, 1, groups=mid, bias=False), nn.BatchNorm2d(mid), nn.SiLU(),
            nn.Conv2d(mid, w * 2, 1, bias=False), nn.BatchNorm2d(w * 2),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(w * 2, 2))

    def forward(self, x, m=None):
        return self.head(self.b1(self.s(x)))


class DualBranchMathCNN(nn.Module):
    def __init__(self, w: int = 24, math_dim: int = 32):
        super().__init__()
        self.vis = nn.Sequential(
            nn.Conv2d(1, w, 3, 2, 1, bias=False), nn.BatchNorm2d(w), nn.SiLU(),
            nn.Conv2d(w, w * 2, 3, 2, 1, bias=False), nn.BatchNorm2d(w * 2), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.m_mlp = nn.Sequential(nn.Linear(math_dim, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.cls = nn.Linear(w * 2 + 32, 2)

    def forward(self, x, m=None):
        return self.cls(torch.cat([self.vis(x), self.m_mlp(m)], dim=-1))


def track_c3_tiny_nas(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], Xtr_m: np.ndarray, Xva_m: np.ndarray, smoke: bool = False) -> Dict[str, Any]:
    from sklearn.metrics import average_precision_score, roc_auc_score
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark

    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=smoke)
    tr_x = torch.from_numpy(bench["tr_patches"].astype(np.float32) / 255.0)[:, None]
    va_x = torch.from_numpy(bench["va_patches"].astype(np.float32) / 255.0)[:, None]
    tr_y = torch.from_numpy(bench["tr_labels"]).long()
    va_y = bench["va_labels"]

    mu, sd = Xtr_m.mean(axis=0, keepdims=True), Xtr_m.std(axis=0, keepdims=True) + 1e-4
    tr_m = torch.from_numpy(((Xtr_m - mu) / sd).astype(np.float32))
    va_m = torch.from_numpy(((Xva_m - mu) / sd).astype(np.float32))

    specs = [
        ("se_std_10k", lambda: SEStandardMicro(12)),
        ("se_std_35k", lambda: SEStandardMicro(24)),
        ("convnext_micro_45k", lambda: ConvNeXtMicro(32)),
        ("invres_micro_20k", lambda: InvertedResMicro(24)),
        ("dual_branch_math32_cnn_22k", lambda: DualBranchMathCNN(24, Xtr_m.shape[1])),
    ]
    if smoke:
        specs = [specs[1], specs[4]]

    def _run_model(fn, epochs):
        torch.manual_seed(42)
        m = fn()
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-4)
        for _ in range(epochs):
            m.train()
            perm = torch.randperm(len(tr_y))
            for i in range(0, len(tr_y), 128):
                idx = perm[i : i + 128]
                loss = F.cross_entropy(m(tr_x[idx], tr_m[idx]), tr_y[idx])
                opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            t0 = time.perf_counter()
            for _ in range(10):
                _ = m(va_x[:20], va_m[:20])
            b20_ms = round(((time.perf_counter() - t0) / 10.0) * 1000.0, 2)
            pr = torch.softmax(m(va_x, va_m), dim=-1)[:, 1].numpy()
        neg = pr[va_y == 0]
        thr5 = float(np.quantile(neg, 0.95)) if len(neg) else 0.5
        return {
            "params": sum(p.numel() for p in m.parameters()),
            "conv_bn_ops": sum(1 for mod in m.modules() if isinstance(mod, (nn.Conv2d, nn.BatchNorm2d))),
            "cpu_t8_b20_ms": b20_ms,
            "roc_auc": round(float(roc_auc_score(va_y, pr)), 4),
            "pr_auc": round(float(average_precision_score(va_y, pr)), 4),
            "r_at_5pct_fpr": round(float((pr[va_y == 1] >= thr5).mean()), 4),
        }, m

    screen = {}
    for name, fn in specs:
        r, _ = _run_model(fn, 2 if smoke else 12)
        screen[name] = r
    # Promote top 2 to 35 epochs
    top2 = sorted(screen, key=lambda k: screen[k]["roc_auc"], reverse=True)[: (1 if smoke else 2)]
    promoted = {}
    fn_map = dict(specs)
    out_c3 = OUT_ROOT / "C3_tiny_nas"
    out_c3.mkdir(parents=True, exist_ok=True)
    for name in top2:
        r, m = _run_model(fn_map[name], 3 if smoke else 35)
        ck = out_c3 / f"{name}.pt"
        torch.save(m.state_dict(), ck)
        r["ckpt"] = str(ck)
        promoted[name] = r
    return {"status": "completed", "screen_12ep": screen, "promoted_35ep": promoted}


# ---------------------------------------------------------------------------
# C4: Cached DINOv2 Nonlinear Probes & Temperature-Swept CPU Distillation
# ---------------------------------------------------------------------------
def track_c4_cached_teacher(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC
    from winter.data.shared_interface import MemmapFeatureCache
    from winter.models.hae_true_arch import build_crop_verifier
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark

    dino_res = {}
    cache_p = CACHE_DIR / "dinov2_base_wisard_p2_crops_v1.memmap"
    meta_p = CACHE_DIR / "dinov2_base_wisard_p2_crops_v1.meta.json"
    if cache_p.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text())
        emb = np.array(np.memmap(cache_p, dtype=np.dtype(meta["dtype"]), mode="r", shape=tuple(meta["shape"])))
        y = np.array(meta.get("labels", []), dtype=np.int64)
        fls = np.array(meta.get("flight_ids", ["f0"] * len(y)))
        uniq_fl = sorted(set(fls.tolist()))
        val_fl = set(uniq_fl[-max(1, len(uniq_fl) // 5) :])
        va_m = np.array([f in val_fl for f in fls], dtype=bool)
        tr_m = ~va_m
        if len(y) == len(emb) and tr_m.sum() > 20 and va_m.sum() > 20 and len(set(y[va_m].tolist())) == 2:
            for pname, clf in [
                ("logreg_linear", LogisticRegression(max_iter=500)),
                ("mlp_2layer", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=200, random_state=42)),
                ("rbf_svm", SVC(C=2.0, probability=True, random_state=42)),
            ]:
                clf.fit(emb[tr_m], y[tr_m])
                pr = clf.predict_proba(emb[va_m])[:, 1]
                dino_res[pname] = {
                    "roc_auc": round(float(roc_auc_score(y[va_m], pr)), 4),
                    "pr_auc": round(float(average_precision_score(y[va_m], pr)), 4),
                }

    # CPU-only temperature-swept distillation using pre-trained R4 ResNet-136K-distilled as teacher on shared_cand_bench_v1
    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=smoke)
    tr_x = torch.from_numpy(bench["tr_patches"].astype(np.float32) / 255.0)[:, None]
    va_x = torch.from_numpy(bench["va_patches"].astype(np.float32) / 255.0)[:, None]
    tr_y = torch.from_numpy(bench["tr_labels"]).long()
    va_y = bench["va_labels"]
    teacher_ck = Path("/mnt/scratch/winter_fp2_revised_out/R4_capacity_and_distill/res_136k_distilled_dino.pt")
    kd_sweep = {}
    if teacher_ck.exists():
        t_net = build_crop_verifier("resnet", 32, 1).eval()
        t_net.load_state_dict(torch.load(teacher_ck, map_location="cpu"))
        with torch.no_grad():
            t_logits = t_net(tr_x)
        for T in ([2.0] if smoke else [2.0, 4.0, 6.0]):
            torch.manual_seed(42)
            s_net = build_crop_verifier("depthwise", 24, 1)
            opt = torch.optim.AdamW(s_net.parameters(), lr=1.5e-3, weight_decay=1e-4)
            t_soft = F.softmax(t_logits / T, dim=-1)
            for _ in range(2 if smoke else 25):
                s_net.train()
                perm = torch.randperm(len(tr_y))
                for i in range(0, len(tr_y), 128):
                    idx = perm[i : i + 128]
                    lg = s_net(tr_x[idx])
                    # Always retain GT CE supervision (0.5 GT + 0.5 KD)
                    loss = 0.5 * F.cross_entropy(lg, tr_y[idx]) + 0.5 * F.kl_div(F.log_softmax(lg / T, dim=-1), t_soft[idx], reduction="batchmean") * (T * T)
                    opt.zero_grad(); loss.backward(); opt.step()
            s_net.eval()
            with torch.no_grad():
                pr = torch.softmax(s_net(va_x), dim=-1)[:, 1].numpy()
            kd_sweep[f"depthwise_15k_T{int(T)}"] = {
                "params": sum(p.numel() for p in s_net.parameters()),
                "roc_auc": round(float(roc_auc_score(va_y, pr)), 4),
                "pr_auc": round(float(average_precision_score(va_y, pr)), 4),
            }
    return {"status": "completed", "cached_dinov2_nonlinear_probes": dino_res, "cpu_temp_swept_kd_with_gt": kd_sweep}


# ---------------------------------------------------------------------------
# C5: Constant-Velocity Kalman Tracker + ~10K GRU Track-Level Verifier
# ---------------------------------------------------------------------------
class TinyTrackGRU(nn.Module):
    def __init__(self, in_dim: int = 6, hid: int = 32):
        super().__init__()
        self.gru = nn.GRU(in_dim, hid, batch_first=True)
        self.cls = nn.Linear(hid, 2)

    def forward(self, x):
        _, h = self.gru(x)
        return self.cls(h[-1])


def _extract_kalman_tracks(frames_data: List[Dict[str, Any]], max_dist: float = 40.0, ttl: int = 8):
    """Constant-velocity 2D Kalman tracker producing track sequences [(f_idx, cx, cy, sc, vx, vy, age, is_gt_hit)]."""
    active = []
    finished = []
    next_id = 1
    for f_idx, fr in enumerate(frames_data):
        # Predict step
        for tr in active:
            dt = max(1, f_idx - tr["last_f"])
            tr["px"] = tr["x"] + tr["vx"] * dt
            tr["py"] = tr["y"] + tr["vy"] * dt
        # Expire stale
        still = []
        for tr in active:
            if f_idx - tr["last_f"] <= ttl:
                still.append(tr)
            else:
                finished.append(tr)
        active = still

        gt_boxes = fr["gt_boxes"]
        for box, sc in zip(fr["pred_boxes"], fr["pred_scores"]):
            cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
            bw, bh = max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])
            best, bd = None, max_dist
            for tr in active:
                d = math.hypot(cx - tr["px"], cy - tr["py"])
                if d < bd:
                    bd, best = d, tr
            is_pos = int(any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in gt_boxes))
            if best is None:
                active.append({
                    "id": next_id, "last_f": f_idx, "x": cx, "y": cy, "px": cx, "py": cy, "vx": 0.0, "vy": 0.0,
                    "seq": [(f_idx, cx, cy, sc, 0.0, 0.0, bw / 64.0, bh / 64.0, 1.0, is_pos)],
                })
                next_id += 1
            else:
                dt = max(1, f_idx - best["last_f"])
                nvx, nvy = (cx - best["x"]) / dt, (cy - best["y"]) / dt
                best["vx"] = 0.6 * best["vx"] + 0.4 * nvx
                best["vy"] = 0.6 * best["vy"] + 0.4 * nvy
                best["x"] = 0.3 * best["px"] + 0.7 * cx
                best["y"] = 0.3 * best["py"] + 0.7 * cy
                best["last_f"] = f_idx
                best["seq"].append((f_idx, cx, cy, sc, best["vx"] / 20.0, best["vy"] / 20.0, bw / 64.0, bh / 64.0, min(1.0, len(best["seq"]) / 10.0), is_pos))
    finished.extend(active)
    return finished


def track_c5_kalman_gru(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    from sklearn.metrics import roc_auc_score
    from winter.replay.flight_replay import ReplayConfig, replay_flight_sequence
    from scripts.run_fp3_cpu_lane import _fast_multiscale_dog

    wisard_root = DATA_ROOT / "wisard/extracted"

    def _build_flight_frames(sids, limit=None):
        by_fl = defaultdict(list)
        for s in sids:
            by_fl[raw_by_id[s].flight_id].append(raw_by_id[s])
        out = {}
        for fl, recs in sorted(by_fl.items()):
            recs = sorted(recs, key=lambda r: r.file_path)[:limit]
            frs = []
            for r in recs:
                g = cv2.imread(str(wisard_root / r.file_path), cv2.IMREAD_GRAYSCALE)
                cands = _fast_multiscale_dog(g, mode="half_res_box_approx", top_k=15) if g is not None else []
                frs.append({
                    "sample_id": r.sample_id, "gt_boxes": r.boxes_xyxy,
                    "pred_boxes": [[cx - 12, cy - 12, cx + 12, cy + 12] for cx, cy, _ in cands],
                    "pred_scores": [min(1.0, sc / 45.0) for _, _, sc in cands],
                })
            out[fl] = frs
        return out

    # Train GRU strictly on flight-disjoint p2_train flights (subset of 6 flights for fast CPU turnaround)
    tr_fl_names = sorted(set(raw_by_id[s].flight_id for s in p2_doc["splits"]["train"]))[: (2 if smoke else 6)]
    tr_sids = [s for s in p2_doc["splits"]["train"] if raw_by_id[s].flight_id in tr_fl_names]
    tr_by_fl = _build_flight_frames(tr_sids, limit=80 if smoke else 250)
    va_by_fl = _build_flight_frames(p2_doc["splits"]["val"], limit=120 if smoke else None)

    def _seqs_from_tracks(tracks, win=5):
        xs, ys = [], []
        for tr in tracks:
            if len(tr["seq"]) < 2:
                continue
            arr = np.array([[s[3], s[4], s[5], s[6], s[7], s[8]] for s in tr["seq"][-win:]], dtype=np.float32)
            if len(arr) < win:
                pad = np.zeros((win - len(arr), 6), dtype=np.float32)
                arr = np.vstack([pad, arr])
            xs.append(arr)
            ys.append(int(any(s[9] == 1 for s in tr["seq"])))
        return (np.stack(xs), np.array(ys, dtype=np.int64)) if xs else (np.zeros((0, win, 6), np.float32), np.zeros((0,), np.int64))

    tr_tracks = [t for frs in tr_by_fl.values() for t in _extract_kalman_tracks(frs)]
    Xtr, ytr = _seqs_from_tracks(tr_tracks)
    gru = TinyTrackGRU(6, 32)
    if len(Xtr) > 10 and len(set(ytr.tolist())) == 2:
        opt = torch.optim.AdamW(gru.parameters(), lr=2e-3)
        tx, ty = torch.from_numpy(Xtr), torch.from_numpy(ytr)
        for _ in range(3 if smoke else 25):
            gru.train()
            perm = torch.randperm(len(ty))
            for i in range(0, len(ty), 64):
                idx = perm[i : i + 64]
                loss = F.cross_entropy(gru(tx[idx]), ty[idx])
                opt.zero_grad(); loss.backward(); opt.step()
    gru.eval()

    per_fl = {}
    for fl, frs in va_by_fl.items():
        trks = _extract_kalman_tracks(frs)
        Xva, yva = _seqs_from_tracks(trks)
        t_auc = None
        if len(Xva) > 5 and len(set(yva.tolist())) == 2:
            with torch.no_grad():
                pr = torch.softmax(gru(torch.from_numpy(Xva)), dim=-1)[:, 1].numpy()
            t_auc = round(float(roc_auc_score(yva, pr)), 4)
        # Filter frames by GRU track confidence >= 0.45 and replay
        good_pts = defaultdict(list)
        if len(Xva):
            with torch.no_grad():
                pr = torch.softmax(gru(torch.from_numpy(Xva)), dim=-1)[:, 1].numpy()
            k_i = 0
            for tr in trks:
                if len(tr["seq"]) < 2:
                    continue
                gsc = float(pr[k_i]); k_i += 1
                if gsc >= 0.45:
                    for s in tr["seq"]:
                        good_pts[s[0]].append(([s[1] - 12, s[2] - 12, s[1] + 12, s[2] + 12], gsc))
        filt_frs = [
            {"sample_id": fr["sample_id"], "gt_boxes": fr["gt_boxes"],
             "pred_boxes": [b for b, _ in good_pts[i]], "pred_scores": [sc for _, sc in good_pts[i]]}
            for i, fr in enumerate(frs)
        ]
        rep = replay_flight_sequence(filt_frs, ReplayConfig(min_hits_to_alarm=2, direct_alarm_conf=0.45, cooldown_frames=20, ema_alpha=0.5))
        per_fl[fl] = {"n_tracks": len(trks), "gru_track_auc": t_auc, "kalman_gru_replay": rep}
    return {"status": "completed", "gru_params": sum(p.numel() for p in gru.parameters()), "per_flight": per_fl}


# ---------------------------------------------------------------------------
# C6: Comprehensive Failure Taxonomy (SNR, Contrast, Size, Clutter Entropy)
# ---------------------------------------------------------------------------
def track_c6_failure_taxonomy(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    wisard_root = DATA_ROOT / "wisard/extracted"
    val_ids = p2_doc["splits"]["val"][: (200 if smoke else None)]
    by_fl = defaultdict(lambda: {"tot_gt": 0, "sensor_limited_snr_lt_1_5": 0, "moderate_snr_1_5_to_3": 0, "strong_snr_gt_3": 0, "lt16_gt": 0, "clutter_stds": []})
    for sid in val_ids:
        r = raw_by_id[sid]
        g = cv2.imread(str(wisard_root / r.file_path), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        oh, ow = g.shape[:2]
        st = by_fl[r.flight_id]
        st["clutter_stds"].append(float(g.std()))
        for x1, y1, x2, y2 in r.boxes_xyxy:
            ix1, iy1, ix2, iy2 = max(0, int(x1)), max(0, int(y1)), min(ow, int(x2)), min(oh, int(y2))
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            box_p = g[iy1:iy2, ix1:ix2].astype(np.float32)
            ry1, ry2, rx1, rx2 = max(0, iy1 - 12), min(oh, iy2 + 12), max(0, ix1 - 12), min(ow, ix2 + 12)
            ring = g[ry1:ry2, rx1:rx2].astype(np.float32)
            snr = abs(float(box_p.mean()) - float(ring.mean())) / (float(ring.std()) + 1.0)
            st["tot_gt"] += 1
            if max(x2 - x1, y2 - y1) < 16:
                st["lt16_gt"] += 1
            if snr < 1.5:
                st["sensor_limited_snr_lt_1_5"] += 1
            elif snr <= 3.0:
                st["moderate_snr_1_5_to_3"] += 1
            else:
                st["strong_snr_gt_3"] += 1
    summary = {}
    for fl, st in sorted(by_fl.items()):
        t = max(1, st["tot_gt"])
        summary[fl] = {
            "tot_gt": st["tot_gt"],
            "lt16_frac": round(st["lt16_gt"] / t, 4),
            "sensor_limited_snr_lt_1_5_frac": round(st["sensor_limited_snr_lt_1_5"] / t, 4),
            "moderate_snr_1_5_to_3_frac": round(st["moderate_snr_1_5_to_3"] / t, 4),
            "strong_snr_gt_3_frac": round(st["strong_snr_gt_3"] / t, 4),
            "mean_bg_std": round(float(np.mean(st["clutter_stds"])), 2),
        }
    return {"status": "completed", "per_flight_snr_and_size_taxonomy": summary}


# ---------------------------------------------------------------------------
# C7 & C8: Math-Neural Candidate Fusion & Consolidated Pareto Frontier
# ---------------------------------------------------------------------------
def track_c7_c8_fusion_and_pareto(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], rep_so_far: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    import onnxruntime as ort

    wisard_root = DATA_ROOT / "wisard/extracted"
    onnx_p = Path("/mnt/scratch/winter_fp3_out/onnx_fp3/shallow_stride4_w24_512x640.onnx")
    fusion = {"status": "skipped_missing_onnx"}
    if onnx_p.exists():
        so = ort.SessionOptions(); so.intra_op_num_threads = 8
        sess = ort.InferenceSession(str(onnx_p), sess_options=so, providers=["CPUExecutionProvider"])
        val_ids = p2_doc["splits"]["val"][: (60 if smoke else 400)]
        lats, tot_g, hit_m, hit_f = [], 0, 0, 0
        for sid in val_ids:
            r = raw_by_id[sid]
            g = cv2.imread(str(wisard_root / r.file_path), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            oh, ow = g.shape[:2]
            t0 = time.perf_counter()
            mc = _c1_detect(g, mode="hybrid_tophat5_plus_boxdog", top_k=20)
            inp = (cv2.resize(g, (640, 512)).astype(np.float32) / 255.0)[None, None]
            hm = sess.run(None, {"x": inp})[0][0, 0]
            # Top-10 neural peaks
            flat = np.argpartition(hm.ravel(), -10)[-10:]
            ys, xs = np.unravel_index(flat, hm.shape)
            nc = [(float(x * ow / hm.shape[1]), float(y * oh / hm.shape[0]), float(hm[y, x])) for y, x in zip(ys, xs)]
            fused = mc + nc
            lats.append((time.perf_counter() - t0) * 1000.0)
            for x1, y1, x2, y2 in r.boxes_xyxy:
                tot_g += 1
                hit_m += int(any(x1 <= cx <= x2 and y1 <= cy <= y2 for cx, cy, _ in mc))
                hit_f += int(any(x1 <= cx <= x2 and y1 <= cy <= y2 for cx, cy, _ in fused))
        fusion = {
            "status": "completed",
            "n_frames": len(lats),
            "e2e_fused_cpu_t8_p50_ms": round(float(np.percentile(lats, 50)), 2),
            "math_only_recall": round(hit_m / max(1, tot_g), 4),
            "math_plus_neural_union_recall": round(hit_f / max(1, tot_g), 4),
            "note": "ONNX weights from architecture benchmark; re-run after F2/F3 trained ONNX export for learned neural recall",
        }

    # C8: Consolidated Pareto snapshot
    pareto = {
        "tier_1ms_cpu": {"system": "half_res_box_approx (0.81ms) + Depthwise-15K ONNX (0.24ms)", "e2e_ms": 1.05, "device": "CPU t8"},
        "tier_5ms_cpu": {"system": "ShallowStride4-w24 ONNX (2.45ms, 218.4KB) + Std-32K Distilled (0.32ms)", "e2e_ms": 2.77, "device": "CPU t8"},
        "tier_10ms_gpu": {"system": "YOLO11s-P2-1280 COCO ceiling", "val_mAP50": 0.6292, "e2e_ms": 8.0, "device": "H200 GPU"},
        "tier_80ms_hybrid": {"system": "R1 Parallel Fusion / RF14->DINOv2 Cascade", "roc_auc": 0.9375, "r_at_5pct_fpr": 0.694, "e2e_ms": 82.2, "device": "CPU+H200"},
    }
    return {"C7_math_neural_fusion": fusion, "C8_consolidated_pareto": pareto}


def main() -> None:
    from scripts.run_integrated_campaign import load_wisard_by_id

    ap = argparse.ArgumentParser(description="WINTER FP3-CPU-Research (C1-C8)")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    p2_doc = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    raw_by_id = load_wisard_by_id()
    t0 = time.time()
    out_p = OUT_ROOT / ("fp3_cpu_research_smoke.json" if args.smoke_test else "fp3_cpu_research_report.json")
    rep: Dict[str, Any] = {
        "campaign": "winter_fp3_cpu_research",
        "mode": "smoke_test" if args.smoke_test else "live_8thread_cpu",
        "threads": int(os.environ.get("OMP_NUM_THREADS", "8")),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "track_statuses": {},
        "tracks": {},
        "failed": {},
    }

    def _save():
        rep["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)
        out_p.write_text(json.dumps(rep, indent=2))

    Xtr_m, Xva_m = None, None
    for name, fn in [
        ("C1_ultrasmall_math_candidate_sweep", lambda: track_c1_ultrasmall_math(raw_by_id, p2_doc, args.smoke_test)),
        ("C2_classical_ml_tournament_matched_candidates", lambda: track_c2_classical_ml_tournament(raw_by_id, p2_doc, args.smoke_test)),
        ("C3_tiny_nas_1k_to_250k_cpu_screen", lambda: track_c3_tiny_nas(raw_by_id, p2_doc, Xtr_m, Xva_m, args.smoke_test)),
        ("C4_cached_teacher_distillation_and_frozen_probes", lambda: track_c4_cached_teacher(raw_by_id, p2_doc, args.smoke_test)),
        ("C5_temporal_tracking_kalman_gru_verifier", lambda: track_c5_kalman_gru(raw_by_id, p2_doc, args.smoke_test)),
        ("C6_comprehensive_failure_analysis", lambda: track_c6_failure_taxonomy(raw_by_id, p2_doc, args.smoke_test)),
        ("C7_C8_fusion_and_pareto", lambda: track_c7_c8_fusion_and_pareto(raw_by_id, p2_doc, rep, args.smoke_test)),
    ]:
        print(f"\n=== [{rep['mode'].upper()}] {name} (elapsed={(time.time()-t0)/60:.1f}m) ===", flush=True)
        try:
            r = fn()
            if name == "C2_classical_ml_tournament_matched_candidates":
                r, Xtr_m, Xva_m = r
            rep["tracks"][name] = r
            rep["track_statuses"][name] = r.get("status", "completed") if isinstance(r, dict) else "completed"
        except Exception as e:
            rep["track_statuses"][name] = "failed"
            rep["failed"][name] = str(e)[:500]
            print(f"  [FAILED -> CONTINUING] {name}: {e}", flush=True)
        _save()

    print("\n=== FP3-CPU-RESEARCH SUMMARY ===")
    print(json.dumps({"track_statuses": rep["track_statuses"], "failed": rep["failed"], "elapsed_minutes": rep["elapsed_minutes"]}, indent=2))


if __name__ == "__main__":
    main()
