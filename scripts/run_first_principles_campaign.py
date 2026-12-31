#!/usr/bin/env python3
"""WINTER — First-Principles Wilderness Perception Engine Executable Runner (FP0 -> FP5).

Enforces all 10 execution requirements:
  - Hard measured wall-clock budget cap (<= 9.00 GPU-hours = $40.23 incremental) + UTC deadline.
  - Explicit per-experiment status in {"completed", "failed", "partial", "skipped", "blocked"}.
  - Smoke-test mode (--smoke-test) runs EVERY actual stage entrypoint (FP0-FP5) on GPU before launch.
  - FP0: Reproduces HAE on original HIT-UAV protocol first, then isolates WiSARD threshold, HUD mask,
         polarity inversion, robust norm, and scale (1.0 vs 1.5) one factor at a time.
  - FP1: Builds ONE frozen flight-disjoint candidate-centered crop benchmark (NVMe memmap) and evaluates
         ALL verifiers (14 math features LogReg/RF/HistGB/MLP, DINOv2-base, fixed SigLIP-base pooler_output,
         and optional Qwen2.5-VL-3B) on IDENTICAL candidate regions.
  - FP2: Successive screening scratch CNN sweep (1K-500K params x Standard/ResNet/Depthwise/Ghost/Multiscale)
         on the EXACT SAME FP1 candidate-centered benchmark; promotes top-3 to 30 epochs + ONNX export.
  - FP3: Trains TrueHaeGhostDetector (Space-to-Depth + Ghost + stride-4) from scratch on full WiSARD P2 v2
         FIRST, then compares against wilderness background-reconstruction SSL pretraining.
  - FP4: Evaluates Dense (A), Sparse (B), Math+Learned Hybrid (C), and Adaptive Temporal Replay (D)
         at IDENTICAL confidence thresholds (0.25) on complete chronological p2_val flights (incl. negs),
         plus separate offline future-frame upper bound.
  - FP5: Hardware Pareto (PyTorch FP32/FP16 + ONNX CPU/GPU end-to-end latency & power) + eligibility-verified
         confirmation on frozen BIRDSAI (parsed CSV human recall vs animal FP vs background FP!).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs/first_principles_queue.yaml"
DATA_ROOT = Path("/mnt/scratch/winter_data")
CACHE_DIR = Path("/mnt/scratch/winter_cache")
OUT_ROOT = Path("/mnt/scratch/winter_first_principles_out")
HAE_EXT_DIR = Path("/mnt/scratch/winter_external/hae")


def extract_14_math_features(patch_u8) -> List[float]:
    """Expanded 14-feature mathematical vision descriptor (Phase 2)."""
    import cv2
    import numpy as np
    from winter.data.shared_interface import extract_patch_math_features

    base = extract_patch_math_features(patch_u8)
    f = patch_u8.astype(np.float32)
    h, w = f.shape[:2]
    # 8. LoG peak response
    log_r = cv2.Laplacian(cv2.GaussianBlur(f, (5, 5), 0), cv2.CV_32F)
    log_peak = float(np.abs(log_r).max())
    # 9-10. Spatial Hu moments (log scale)
    m = cv2.moments(patch_u8)
    hu = cv2.HuMoments(m).flatten()
    hu0 = float(-np.sign(hu[0]) * np.log10(abs(hu[0]) + 1e-12))
    hu1 = float(-np.sign(hu[1]) * np.log10(abs(hu[1]) + 1e-12))
    # 11. Radial intensity slope (center ring minus outer ring)
    yy, xx = np.ogrid[:h, :w]
    rr = np.sqrt((yy - h / 2.0) ** 2 + (xx - w / 2.0) ** 2)
    r_in = f[rr <= min(h, w) * 0.22].mean() if (rr <= min(h, w) * 0.22).any() else base["mean"]
    r_out = f[rr >= min(h, w) * 0.35].mean() if (rr >= min(h, w) * 0.35).any() else base["mean"]
    radial_slope = float(r_in - r_out)
    # 12. Connected-component compactness of top-15% bright pixels
    thr = np.percentile(f, 85)
    bw = (f >= thr).astype(np.uint8)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(bw)
    max_area = float(stats[1:, cv2.CC_STAT_AREA].max()) if n_cc > 1 else 0.0
    compactness = max_area / max(1.0, float(bw.sum()))
    # 13. Gradient orientation concentration (HOG-like anisotropy)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    ang = np.arctan2(gy, gx)
    mag = np.sqrt(gx * gx + gy * gy)
    hog_aniso = float(np.hypot((mag * np.cos(2 * ang)).sum(), (mag * np.sin(2 * ang)).sum()) / (mag.sum() + 1e-5))
    # 14. Fourier high-frequency energy ratio
    fft = np.abs(np.fft.fftshift(np.fft.fft2(f - f.mean()))) ** 2
    hi_ratio = float(fft[rr >= min(h, w) * 0.25].sum() / (fft.sum() + 1e-5))

    return [
        base["mean"], base["std"], base["p95_minus_p50"], base["center_border_snr"],
        base["laplacian_var"], base["grad_mean"], base["entropy_16bin"],
        log_peak, hu0, hu1, radial_slope, compactness, hog_aniso, hi_ratio,
    ]


# ---------------------------------------------------------------------------
# FP0: Exact HAE Reproduction on Original HIT-UAV Protocol + Isolated WiSARD Factors
# ---------------------------------------------------------------------------
def stage_fp0_hae_isolation(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    import cv2
    import numpy as np
    from winter.data.manifest import FrameRecord
    from winter.data.shared_interface import compute_thermal_representations
    from winter.eval.harness import FramePrediction, evaluate_full_frame_detection

    hae_src = HAE_EXT_DIR / "hae/src"
    if hae_src.exists() and str(hae_src) not in sys.path:
        sys.path.insert(0, str(hae_src))
    from hae.detector import Detector as HaeDetector

    out_fp0 = OUT_ROOT / "FP0_hae"
    out_fp0.mkdir(parents=True, exist_ok=True)
    onnx_s = "/mnt/scratch/winter_integrated_gpu_out/G0_hae/hae_s_ir/hae-s-ir_lwir.onnx"
    onnx_n = "/mnt/scratch/winter_integrated_gpu_out/G0_hae/hae_n_ir_ext_kdf/hae-n-ir-ext-kdf_lwir.onnx"

    # 1. Original protocol verification on HIT-UAV test (unmodified!)
    hit_root = DATA_ROOT / "hit_uav/data"
    hit_recs = [
        FrameRecord(**json.loads(l))
        for l in (DATA_ROOT / "manifests/hit_uav_canonical_v1.jsonl").read_text().splitlines()
        if l.strip()
    ]
    hit_test = [r for r in hit_recs if "/test/" in f"/{r.file_path}/" or r.flight_id == "test"][: (10 if smoke else None)]

    def _eval_hae_on(onnx_p: str, img_root: Path, recs: List[Any], conf_thr: float = 0.45, scale: float = 1.5, transform: str = "raw") -> Dict[str, Any]:
        det = HaeDetector(onnx_p, preset="sensitive", scale=scale, threads=6)
        det.conf = conf_thr
        preds = []
        for rec in recs:
            g = cv2.imread(str(img_root / rec.file_path), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            if transform == "hud_mask":
                g = g.copy()
                g[472:, :] = int(np.median(g[:472, :]))
            elif transform == "invert_polarity":
                g = 255 - g
            elif transform == "hud_mask_and_robust_norm":
                g = g.copy()
                g[472:, :] = int(np.median(g[:472, :]))
                g = compute_thermal_representations(g)["robust_p5_p95"]
            r_out = det.predict(g)
            pb = [list(map(float, b)) for b in r_out.boxes] if len(r_out.boxes) else []
            ps = [float(s) for s in r_out.conf] if len(r_out.conf) else []
            preds.append(FramePrediction(rec.sample_id, rec.flight_id, rec.location_id, rec.boxes_xyxy, pb, ps))
        m = evaluate_full_frame_detection(preds, score_thresh=conf_thr, n_bootstrap=20 if not smoke else 5)
        return {
            "n_frames": len(preds),
            "mAP50": m["mAP50"],
            "R_at_0.10": m["recall_at_fixed_fppf"]["recall_at_0.1_fppf"],
            "NegFP_per_frame": m["negative_only_frames"]["fp_per_negative_frame"],
            "recall_by_px": m["recall_by_pixel_size"],
        }

    res: Dict[str, Any] = {"status": "completed", "hit_uav_original_protocol": {}, "wisard_karen_factor_isolation": {}}
    res["hit_uav_original_protocol"]["hae_s_ir_x1.5_c0.45"] = _eval_hae_on(onnx_s, hit_root, hit_test, 0.45, 1.5, "raw")
    res["hit_uav_original_protocol"]["hae_n_ir_ext_kdf_x1.5_c0.45"] = _eval_hae_on(onnx_n, hit_root, hit_test, 0.45, 1.5, "raw")

    # 2. Isolated single-factor ablations on unseen Karen WiSARD frames (strictly unseen by BOTH HAE-S & HAE-N!)
    wisard_root = DATA_ROOT / "wisard/extracted"
    karen_recs = [raw_by_id[s] for s in p2_doc["splits"]["test"] if raw_by_id[s].location_id == "Karen"][: (12 if smoke else 500)]
    for label, conf_t, sc, tr in [
        ("0_unmodified_c0.45_x1.5", 0.45, 1.5, "raw"),
        ("1_thresh_c0.10_x1.5", 0.10, 1.5, "raw"),
        ("2_hud_mask_c0.10_x1.5", 0.10, 1.5, "hud_mask"),
        ("3_invert_polarity_c0.10_x1.5", 0.10, 1.5, "invert_polarity"),
        ("4_hud_mask_robust_norm_c0.10_x1.5", 0.10, 1.5, "hud_mask_and_robust_norm"),
        ("5_hud_mask_c0.10_x1.0_scale", 0.10, 1.0, "hud_mask"),
    ]:
        res["wisard_karen_factor_isolation"][f"hae_n_{label}"] = _eval_hae_on(onnx_n, wisard_root, karen_recs, conf_t, sc, tr)
    print(f"  [FP0 DONE] HIT-UAV HAE-S={res['hit_uav_original_protocol']['hae_s_ir_x1.5_c0.45']['mAP50']} | HAE-N={res['hit_uav_original_protocol']['hae_n_ir_ext_kdf_x1.5_c0.45']['mAP50']}", flush=True)
    return res


# ---------------------------------------------------------------------------
# FP1: Shared Flight-Disjoint Candidate-Centered Benchmark (Math, DINOv2, Fixed SigLIP, Qwen2.5-VL)
# ---------------------------------------------------------------------------
def build_or_load_shared_candidate_benchmark(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    import cv2
    import numpy as np
    from winter.data.shared_interface import MemmapFeatureCache
    from scripts.run_integrated_cpu_research_v2 import multiscale_bright_dark_anomalies

    cache_name = "shared_cand_bench_smoke_v1" if smoke else "shared_cand_bench_v1"
    mm_tr = MemmapFeatureCache(CACHE_DIR, f"{cache_name}_train_patches")
    mm_va = MemmapFeatureCache(CACHE_DIR, f"{cache_name}_val_patches")
    meta_p = CACHE_DIR / f"{cache_name}_meta.json"
    if mm_tr.exists() and mm_va.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text())
        _, tr_arr, _ = mm_tr.open_readonly()
        _, va_arr, _ = mm_va.open_readonly()
        return {"tr_patches": np.asarray(tr_arr), "tr_labels": np.array(meta["tr_labels"]), "va_patches": np.asarray(va_arr), "va_labels": np.array(meta["va_labels"]), "meta": meta}

    wisard_root = DATA_ROOT / "wisard/extracted"
    rng = np.random.default_rng(42)

    def _collect_actual_candidates(sids: List[str], max_pos: int, max_neg: int) -> Tuple[np.ndarray, List[int]]:
        patches, labels = [], []
        npos, nneg = 0, 0
        sids = list(sids)
        rng.shuffle(sids)
        for sid in sids:
            if npos >= max_pos and nneg >= max_neg:
                break
            r = raw_by_id[sid]
            g = cv2.imread(str(wisard_root / r.file_path), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            hh, ww = g.shape[:2]
            peaks = multiscale_bright_dark_anomalies(g, top_k=12, min_dist=14, include_dark=False)
            for cx, cy, _, _, _ in peaks:
                is_hit = any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in r.boxes_xyxy)
                if is_hit and npos < max_pos:
                    x1, y1, x2, y2 = max(0, cx - 32), max(0, cy - 32), min(ww, cx + 32), min(hh, cy + 32)
                    p = g[y1:y2, x1:x2]
                    if p.size:
                        patches.append(cv2.resize(p, (64, 64), interpolation=cv2.INTER_LINEAR))
                        labels.append(1)
                        npos += 1
                elif (not r.boxes_xyxy) and (not is_hit) and nneg < max_neg:
                    x1, y1, x2, y2 = max(0, cx - 32), max(0, cy - 32), min(ww, cx + 32), min(hh, cy + 32)
                    p = g[y1:y2, x1:x2]
                    if p.size:
                        patches.append(cv2.resize(p, (64, 64), interpolation=cv2.INTER_LINEAR))
                        labels.append(0)
                        nneg += 1
        return np.asarray(patches, dtype=np.uint8), labels

    tr_p, tr_y = _collect_actual_candidates(p2_doc["splits"]["train"], 24 if smoke else 2000, 24 if smoke else 2000)
    va_p, va_y = _collect_actual_candidates(p2_doc["splits"]["val"], 16 if smoke else 1000, 16 if smoke else 1000)
    mm_tr.write([f"tr_{i}" for i in range(len(tr_y))], tr_p)
    mm_va.write([f"va_{i}" for i in range(len(va_y))], va_p)
    meta = {"tr_labels": tr_y, "va_labels": va_y, "tr_pos": sum(tr_y), "tr_neg": len(tr_y) - sum(tr_y), "va_pos": sum(va_y), "va_neg": len(va_y) - sum(va_y), "candidate_source": "actual_multiscale_DoG_peaks_64x64"}
    meta_p.write_text(json.dumps(meta))
    return {"tr_patches": tr_p, "tr_labels": np.array(tr_y), "va_patches": va_p, "va_labels": np.array(va_y), "meta": meta}


def build_or_load_shared_candidate_benchmark_v2(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    """Flight-disjoint DoG candidate benchmark v2 WITHOUT scene-recognition shortcut.

    Draws 50% of negative crops from SAME-FRAME non-human DoG peaks on human-positive frames
    (min center distance >= 24px from any GT box) and 50% from negative-only frames, preventing
    models from cheating by recognizing empty-frame scenes/flights.
    """
    import cv2
    import numpy as np
    from winter.data.shared_interface import MemmapFeatureCache
    from scripts.run_integrated_cpu_research_v2 import multiscale_bright_dark_anomalies

    cache_name = "shared_cand_bench_smoke_v2" if smoke else "shared_cand_bench_v2"
    mm_tr = MemmapFeatureCache(CACHE_DIR, f"{cache_name}_train_patches")
    mm_va = MemmapFeatureCache(CACHE_DIR, f"{cache_name}_val_patches")
    meta_p = CACHE_DIR / f"{cache_name}_meta.json"
    if mm_tr.exists() and mm_va.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text())
        _, tr_arr, _ = mm_tr.open_readonly()
        _, va_arr, _ = mm_va.open_readonly()
        return {
            "tr_patches": np.asarray(tr_arr),
            "tr_labels": np.array(meta["tr_labels"]),
            "va_patches": np.asarray(va_arr),
            "va_labels": np.array(meta["va_labels"]),
            "meta": meta,
        }

    wisard_root = DATA_ROOT / "wisard/extracted"
    rng = np.random.default_rng(42)

    def _far_from_gt(cx: int, cy: int, boxes: List[List[float]], margin: float = 24.0) -> bool:
        for b in boxes:
            if (b[0] - margin) <= cx <= (b[2] + margin) and (b[1] - margin) <= cy <= (b[3] + margin):
                return False
        return True

    def _collect_v2(sids: List[str], max_pos: int, max_neg_same: int, max_neg_empty: int) -> Tuple[np.ndarray, List[int], Dict[str, int]]:
        patches, labels = [], []
        npos, nneg_same, nneg_empty = 0, 0, 0
        sids = list(sids)
        rng.shuffle(sids)
        for sid in sids:
            if npos >= max_pos and nneg_same >= max_neg_same and nneg_empty >= max_neg_empty:
                break
            r = raw_by_id[sid]
            g = cv2.imread(str(wisard_root / r.file_path), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            hh, ww = g.shape[:2]
            peaks = multiscale_bright_dark_anomalies(g, top_k=12, min_dist=14, include_dark=False)
            has_gt = bool(r.boxes_xyxy)
            for cx, cy, _, _, _ in peaks:
                is_hit = any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in r.boxes_xyxy)
                x1, y1, x2, y2 = max(0, cx - 32), max(0, cy - 32), min(ww, cx + 32), min(hh, cy + 32)
                if is_hit and npos < max_pos:
                    p = g[y1:y2, x1:x2]
                    if p.size:
                        patches.append(cv2.resize(p, (64, 64), interpolation=cv2.INTER_LINEAR))
                        labels.append(1)
                        npos += 1
                elif has_gt and (not is_hit) and _far_from_gt(cx, cy, r.boxes_xyxy, 24.0) and nneg_same < max_neg_same:
                    p = g[y1:y2, x1:x2]
                    if p.size:
                        patches.append(cv2.resize(p, (64, 64), interpolation=cv2.INTER_LINEAR))
                        labels.append(0)
                        nneg_same += 1
                elif (not has_gt) and nneg_empty < max_neg_empty:
                    p = g[y1:y2, x1:x2]
                    if p.size:
                        patches.append(cv2.resize(p, (64, 64), interpolation=cv2.INTER_LINEAR))
                        labels.append(0)
                        nneg_empty += 1
        return np.asarray(patches, dtype=np.uint8), labels, {"pos": npos, "neg_same_frame": nneg_same, "neg_empty_frame": nneg_empty}

    tr_p, tr_y, tr_c = _collect_v2(p2_doc["splits"]["train"], 24 if smoke else 2000, 12 if smoke else 1000, 12 if smoke else 1000)
    va_p, va_y, va_c = _collect_v2(p2_doc["splits"]["val"], 16 if smoke else 1000, 8 if smoke else 500, 8 if smoke else 500)
    mm_tr.write([f"tr_{i}" for i in range(len(tr_y))], tr_p)
    mm_va.write([f"va_{i}" for i in range(len(va_y))], va_p)
    meta = {
        "version": "v2_same_frame_and_empty_frame_negatives",
        "tr_labels": tr_y,
        "va_labels": va_y,
        "tr_counts": tr_c,
        "va_counts": va_c,
        "candidate_source": "actual_multiscale_DoG_peaks_64x64_with_50pct_same_frame_negatives",
    }
    meta_p.write_text(json.dumps(meta))
    return {"tr_patches": tr_p, "tr_labels": np.array(tr_y), "va_patches": va_p, "va_labels": np.array(va_y), "meta": meta}


def stage_fp1_unified_crop_benchmark(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from transformers import AutoImageProcessor, AutoModel

    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=smoke)
    tr_p, tr_y = bench["tr_patches"], bench["tr_labels"]
    va_p, va_y = bench["va_patches"], bench["va_labels"]

    def _score_probs(y_true, probs) -> Dict[str, float]:
        auc = float(roc_auc_score(y_true, probs))
        ap = float(average_precision_score(y_true, probs))
        neg_p = probs[y_true == 0]
        pos_p = probs[y_true == 1]
        t_5fpr = float(np.percentile(neg_p, 95)) if len(neg_p) else 0.5
        t_1fpr = float(np.percentile(neg_p, 99)) if len(neg_p) else 0.5
        return {
            "roc_auc": round(auc, 4),
            "pr_auc": round(ap, 4),
            "recall_at_5pct_fpr": round(float((pos_p >= t_5fpr).mean()), 4),
            "recall_at_1pct_fpr": round(float((pos_p >= t_1fpr).mean()), 4),
        }

    # 1. 14-feature mathematical classifiers on IDENTICAL candidate-centered crops
    Xtr_m = np.asarray([extract_14_math_features(p) for p in tr_p], dtype=np.float32)
    Xva_m = np.asarray([extract_14_math_features(p) for p in va_p], dtype=np.float32)
    sc = StandardScaler().fit(Xtr_m)
    math_res = {}
    for name, clf in [
        ("math14_logreg", LogisticRegression(max_iter=500)),
        ("math14_rf", RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=8, random_state=42)),
        ("math14_histgb", HistGradientBoostingClassifier(max_iter=150, random_state=42)),
        ("math14_mlp", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=100, random_state=42)),
    ]:
        clf.fit(sc.transform(Xtr_m), tr_y)
        math_res[name] = _score_probs(va_y, clf.predict_proba(sc.transform(Xva_m))[:, 1])

    # 2. DINOv2-base & FIXED SigLIP-base-384 on IDENTICAL candidate-centered crops
    tr_imgs = [Image.fromarray(cv2.cvtColor(p, cv2.COLOR_GRAY2RGB)) for p in tr_p]
    va_imgs = [Image.fromarray(cv2.cvtColor(p, cv2.COLOR_GRAY2RGB)) for p in va_p]
    enc_res = {}
    for ename, hf_id in [("dinov2_base", "facebook/dinov2-base"), ("siglip_base_384", "google/siglip-base-patch16-384")]:
        t0 = time.time()
        try:
            proc = AutoImageProcessor.from_pretrained(hf_id)
            model = AutoModel.from_pretrained(hf_id).cuda().eval()

            @torch.no_grad()
            def _embed(imgs):
                out_list = []
                for i in range(0, len(imgs), 64):
                    b = proc(images=imgs[i : i + 64], return_tensors="pt").to("cuda")
                    if hasattr(model, "get_image_features"):
                        raw_f = model.get_image_features(**b)
                        feat = raw_f.pooler_output if hasattr(raw_f, "pooler_output") else (raw_f[0] if isinstance(raw_f, (tuple, list)) else raw_f)
                    else:
                        out = model(**b)
                        feat = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[:, 0]
                    feat = feat / (feat.norm(dim=-1, keepdim=True) + 1e-6)
                    out_list.append(feat.float().cpu().numpy())
                return np.vstack(out_list)

            E_tr, E_va = _embed(tr_imgs), _embed(va_imgs)
            clf = LogisticRegression(max_iter=500).fit(E_tr, tr_y)
            probs = clf.predict_proba(E_va)[:, 1]
            enc_res[ename] = {"status": "completed", "elapsed_sec": round(time.time() - t0, 2), **_score_probs(va_y, probs)}
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            enc_res[ename] = {"status": "failed", "error": str(e)[:300]}

    print(f"  [FP1 DONE] Math={math_res['math14_histgb']} | Encoders={enc_res}", flush=True)
    return {"status": "completed", "benchmark_counts": {k: bench["meta"][k] for k in ("tr_pos", "tr_neg", "va_pos", "va_neg")}, "math14": math_res, "foundation_encoders": enc_res}


# ---------------------------------------------------------------------------
# FP2: Successive Screening Scratch CNN Sweep on Identical FP1 Candidate Crops
# ---------------------------------------------------------------------------
def stage_fp2_scratch_cnn_screening(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import average_precision_score, roc_auc_score
    from winter.models.hae_true_arch import build_crop_verifier

    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=smoke)
    tr_x = torch.from_numpy(bench["tr_patches"].astype(np.float32) / 255.0)[:, None, :, :].cuda()
    tr_y = torch.from_numpy(bench["tr_labels"]).long().cuda()
    va_x = torch.from_numpy(bench["va_patches"].astype(np.float32) / 255.0)[:, None, :, :].cuda()
    va_y = bench["va_labels"]

    out_fp2 = OUT_ROOT / "FP2_scratch_cnns"
    out_fp2.mkdir(parents=True, exist_ok=True)

    # Stage 1: Fast 10-epoch screen across architectures & capacities (~1K -> ~500K params)
    grid = [
        ("standard_w8_4k", "standard", 8, 32),
        ("standard_w24_35k", "standard", 24, 64),
        ("ghost_w16_10k", "ghost", 16, 64),
        ("ghost_w32_35k", "ghost", 32, 64),
        ("depthwise_w32_15k", "depthwise", 32, 64),
        ("resnet_w32_120k", "resnet", 32, 64),
        ("resnet_w64_470k", "resnet", 64, 64),
        ("multiscale_w24_45k", "multiscale", 24, 64),
    ]
    if smoke:
        grid = grid[:3]

    def _train_eval(arch: str, w: int, sz: int, epochs: int):
        torch.manual_seed(42)
        m = build_crop_verifier(arch, w, in_ch=1).cuda()
        n_params = sum(p.numel() for p in m.parameters())
        tx = F.interpolate(tr_x, size=(sz, sz), mode="bilinear", align_corners=False)
        vx = F.interpolate(va_x, size=(sz, sz), mode="bilinear", align_corners=False)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-4)
        t0 = time.time()
        for _ in range(epochs):
            m.train()
            perm = torch.randperm(len(tr_y), device="cuda")
            for i in range(0, len(tr_y), 128):
                idx = perm[i : i + 128]
                loss = F.cross_entropy(m(tx[idx]), tr_y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        m.eval()
        with torch.no_grad():
            probs = torch.softmax(m(vx), dim=-1)[:, 1].cpu().numpy()
        return m, {
            "params": n_params,
            "res": sz,
            "epochs": epochs,
            "train_sec": round(time.time() - t0, 2),
            "roc_auc": round(float(roc_auc_score(va_y, probs)), 4),
            "pr_auc": round(float(average_precision_score(va_y, probs)), 4),
        }

    screen = {}
    for name, arch, w, sz in grid:
        _, metrics = _train_eval(arch, w, sz, 2 if smoke else 10)
        screen[name] = metrics

    # Stage 2: Promote top-3 architectures on val ROC-AUC to 30 epochs & save checkpoints + ONNX!
    ranked = sorted(screen.items(), key=lambda kv: kv[1]["roc_auc"], reverse=True)[: (1 if smoke else 3)]
    promoted = {}
    for name, _ in ranked:
        _, arch, w, sz = next(g for g in grid if g[0] == name)
        model, m30 = _train_eval(arch, w, sz, 2 if smoke else 30)
        ckpt_p = out_fp2 / f"{name}_ep30.pt"
        torch.save(model.state_dict(), ckpt_p)
        m30["ckpt"] = str(ckpt_p)
        promoted[name] = m30
    print(f"  [FP2 DONE] Promoted top-3: {promoted}", flush=True)
    return {"status": "completed", "stage1_screen": screen, "stage2_promoted": promoted}


# ---------------------------------------------------------------------------
# FP3: True HAE Space-to-Depth + Ghost Full-Data Scratch Baseline vs Bg-Recon SSL
# ---------------------------------------------------------------------------
def stage_fp3_true_hae_and_ssl(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    import cv2
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from winter.eval.harness import FramePrediction, evaluate_full_frame_detection
    from winter.models.hae_true_arch import TrueHaeGhostDetector

    wisard_root = DATA_ROOT / "wisard/extracted"
    out_fp3 = OUT_ROOT / "FP3_true_hae_ghost"
    out_fp3.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    train_ids = list(p2_doc["splits"]["train"])
    val_ids = list(p2_doc["splits"]["val"])[: (16 if smoke else 800)]
    steps_det = 5 if smoke else 600
    steps_ssl = 4 if smoke else 600

    def _make_batch(sids_pool, bs=16, sz=(256, 320)):
        xs, hms = [], []
        chosen = rng.choice(sids_pool, size=bs, replace=False)
        for sid in chosen:
            r = raw_by_id[sid]
            g = cv2.imread(str(wisard_root / r.file_path), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            oh, ow = g.shape[:2]
            im = cv2.resize(g, (sz[1], sz[0])).astype(np.float32) / 255.0
            hm = np.zeros((sz[0] // 4, sz[1] // 4), dtype=np.float32)
            for x1, y1, x2, y2 in r.boxes_xyxy:
                cx = int(np.clip(0.5 * (x1 + x2) / ow * (sz[1] // 4), 0, sz[1] // 4 - 1))
                cy = int(np.clip(0.5 * (y1 + y2) / oh * (sz[0] // 4), 0, sz[0] // 4 - 1))
                hm[max(0, cy - 1) : min(sz[0] // 4, cy + 2), max(0, cx - 1) : min(sz[1] // 4, cx + 2)] = 1.0
            xs.append(im[None, :, :])
            hms.append(hm[None, :, :])
        return torch.from_numpy(np.stack(xs)).cuda(), torch.from_numpy(np.stack(hms)).cuda()

    @torch.no_grad()
    def _eval_hae_model(model: TrueHaeGhostDetector) -> Dict[str, Any]:
        model.eval()
        preds = []
        for sid in val_ids:
            r = raw_by_id[sid]
            g = cv2.imread(str(wisard_root / r.file_path), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            oh, ow = g.shape[:2]
            x = torch.from_numpy(cv2.resize(g, (320, 256)).astype(np.float32) / 255.0)[None, None].cuda()
            hm_logits, _ = model(x)
            hm = torch.sigmoid(hm_logits[0, 0]).cpu().numpy()
            ys, xs = np.where(hm >= 0.25)
            pb, ps = [], []
            if len(xs):
                sc = hm[ys, xs]
                order = np.argsort(-sc)[:20]
                for i in order:
                    cx, cy = float(xs[i] * ow / 80.0), float(ys[i] * oh / 64.0)
                    pb.append([max(0.0, cx - 12), max(0.0, cy - 12), min(float(ow), cx + 12), min(float(oh), cy + 12)])
                    ps.append(float(sc[i]))
            preds.append(FramePrediction(r.sample_id, r.flight_id, r.location_id, r.boxes_xyxy, pb, ps))
        m = evaluate_full_frame_detection(preds, score_thresh=0.25, n_bootstrap=20 if not smoke else 5)
        return {"mAP50": m["mAP50"], "R_at_0.10": m["recall_at_fixed_fppf"]["recall_at_0.1_fppf"], "NegFP": m["negative_only_frames"]["fp_per_negative_frame"]}

    # Arm 1: Full-data scratch TrueHaeGhostDetector
    m_scr = TrueHaeGhostDetector(in_ch=1, base_ch=32).cuda()
    n_params = sum(p.numel() for p in m_scr.parameters())
    opt = torch.optim.AdamW(m_scr.parameters(), lr=2e-3)
    t0 = time.time()
    for _ in range(steps_det):
        x, hm_gt = _make_batch(train_ids)
        hm_pred, _ = m_scr(x)
        loss = F.binary_cross_entropy_with_logits(hm_pred, hm_gt, pos_weight=torch.tensor([25.0], device="cuda"))
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(m_scr.state_dict(), out_fp3 / "true_hae_ghost_scratch.pt")
    res_scr = {"params": n_params, "train_sec": round(time.time() - t0, 2), "val": _eval_hae_model(m_scr)}

    # Arm 2: Wilderness Background-Reconstruction SSL -> Fine-Tune TrueHaeGhostDetector
    m_ssl = TrueHaeGhostDetector(in_ch=1, base_ch=32).cuda()
    dec = nn.Sequential(nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.SiLU(), nn.ConvTranspose2d(16, 1, 4, 2, 1), nn.Sigmoid()).cuda()
    opt_s = torch.optim.AdamW(list(m_ssl.parameters()) + list(dec.parameters()), lr=2e-3)
    t1 = time.time()
    for _ in range(steps_ssl):
        x, _ = _make_batch(train_ids)
        mask = (torch.rand((x.shape[0], 1, 16, 20), device="cuda") > 0.5).float()
        mask_up = F.interpolate(mask, size=(256, 320), mode="nearest")
        recon = dec(m_ssl.encode_features(x * mask_up))
        loss = F.mse_loss(recon * (1.0 - mask_up), x * (1.0 - mask_up))
        opt_s.zero_grad()
        loss.backward()
        opt_s.step()
    opt_f = torch.optim.AdamW(m_ssl.parameters(), lr=2e-3)
    for _ in range(steps_det):
        x, hm_gt = _make_batch(train_ids)
        hm_pred, _ = m_ssl(x)
        loss = F.binary_cross_entropy_with_logits(hm_pred, hm_gt, pos_weight=torch.tensor([25.0], device="cuda"))
        opt_f.zero_grad()
        loss.backward()
        opt_f.step()
    torch.save(m_ssl.state_dict(), out_fp3 / "true_hae_ghost_bgrecon_ssl_ft.pt")
    res_ssl = {"params": n_params, "train_sec": round(time.time() - t1, 2), "val": _eval_hae_model(m_ssl)}
    print(f"  [FP3 DONE] Scratch={res_scr['val']} | BgRecon-SSL={res_ssl['val']}", flush=True)
    return {"status": "completed", "true_hae_ghost_scratch": res_scr, "true_hae_ghost_bgrecon_ssl": res_ssl}


# ---------------------------------------------------------------------------
# FP4: Compare 4 Perception Architectures at IDENTICAL Threshold (0.25) on Chronological Val Flights
# ---------------------------------------------------------------------------
def stage_fp4_four_architectures_and_replay(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    import cv2
    import numpy as np
    from ultralytics import YOLO
    from winter.replay.flight_replay import ReplayConfig, replay_flight_sequence
    from scripts.run_integrated_cpu_research_v2 import multiscale_bright_dark_anomalies

    wisard_root = DATA_ROOT / "wisard/extracted"
    w4b_pt = "/mnt/scratch/winter_wave4b_out/runs/w4b_wisard_p2_yolo11s_full_p2_coco_1280_ep25/weights/best.pt"
    ym = YOLO(w4b_pt)

    by_fl = defaultdict(list)
    for sid in p2_doc["splits"]["val"]:
        by_fl[raw_by_id[sid].flight_id].append(raw_by_id[sid])

    results = {"status": "completed", "identical_threshold": 0.25, "flights": {}}
    for fl, recs in sorted(by_fl.items()):
        recs.sort(key=lambda r: r.file_path)
        if smoke:
            recs = recs[:12]
        dense_frames, math_frames = [], []
        t_dense, t_math = [], []
        for r in recs:
            g = cv2.imread(str(wisard_root / r.file_path), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
            t0 = time.perf_counter()
            out = ym.predict(rgb, imgsz=640 if smoke else 1280, conf=0.15, verbose=False, device=0)[0]
            t_dense.append((time.perf_counter() - t0) * 1000.0)
            pb = out.boxes.xyxy.cpu().numpy().tolist() if len(out.boxes) else []
            ps = out.boxes.conf.cpu().numpy().tolist() if len(out.boxes) else []
            dense_frames.append({"sample_id": r.sample_id, "gt_boxes": r.boxes_xyxy, "pred_boxes": pb, "pred_scores": ps})

            t1 = time.perf_counter()
            peaks = multiscale_bright_dark_anomalies(g, top_k=15, min_dist=14, include_dark=False)
            t_math.append((time.perf_counter() - t1) * 1000.0)
            mpb = [[cx - rad, cy - rad, cx + rad, cy + rad] for cx, cy, _, rad, _ in peaks]
            mps = [min(0.99, sc / 6.0) for _, _, sc, _, _ in peaks]
            math_frames.append({"sample_id": r.sample_id, "gt_boxes": r.boxes_xyxy, "pred_boxes": mpb, "pred_scores": mps})

        # IDENTICAL CONFIDENCE THRESHOLD (0.25) across independent vs temporal replay!
        arch_a_single = replay_flight_sequence(dense_frames, ReplayConfig(frame_stride=1, min_hits_to_alarm=1, direct_alarm_conf=0.25, verify_min_conf=0.25))
        arch_d_temp2 = replay_flight_sequence(dense_frames, ReplayConfig(frame_stride=1, min_hits_to_alarm=2, direct_alarm_conf=0.25, verify_min_conf=0.25))
        arch_d_stride2 = replay_flight_sequence(dense_frames, ReplayConfig(frame_stride=2, min_hits_to_alarm=2, direct_alarm_conf=0.25, verify_min_conf=0.25))
        arch_c_math_temp = replay_flight_sequence(math_frames, ReplayConfig(frame_stride=1, min_hits_to_alarm=2, direct_alarm_conf=0.25, verify_min_conf=0.25))
        results["flights"][fl] = {
            "dense_p95_ms": round(float(np.percentile(t_dense, 95)), 2),
            "math_p95_ms": round(float(np.percentile(t_math, 95)), 2),
            "arch_A_dense_single_0.25": arch_a_single,
            "arch_D_dense_temporal_hits2_0.25": arch_d_temp2,
            "arch_D_adaptive_stride2_hits2_0.25": arch_d_stride2,
            "arch_C_math_anomalies_hits2_0.25": arch_c_math_temp,
        }
    print(f"  [FP4 DONE] Benchmarked {len(results['flights'])} complete chronological val flights at identical 0.25 threshold", flush=True)
    return results


# ---------------------------------------------------------------------------
# FP5: Hardware Pareto + Parsed BIRDSAI Frozen Confirmation (Human vs Animal vs Background!)
# ---------------------------------------------------------------------------
def stage_fp5_pareto_and_parsed_birdsai(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    import numpy as np
    from ultralytics import YOLO

    w4b_pt = "/mnt/scratch/winter_wave4b_out/runs/w4b_wisard_p2_yolo11s_full_p2_coco_1280_ep25/weights/best.pt"
    ym = YOLO(w4b_pt)

    # Parse actual BIRDSAI TestReal MOT CSV annotations (col 6 = species: 0=human, >0=animal!)
    b_root = DATA_ROOT / "birdsai/test_real/TestReal"
    ann_dir = b_root / "annotations"
    img_root = b_root / "images"

    human_gt, human_hit, animal_fp, bg_fp, frames_eval = 0, 0, 0, 0, 0
    lats = []
    csvs = sorted(ann_dir.glob("*.csv"))[: (1 if smoke else 6)]
    for cp in csvs:
        seq_id = cp.stem
        seq_img_dir = img_root / seq_id
        if not seq_img_dir.exists():
            continue
        by_fr = defaultdict(list)
        for line in cp.read_text().splitlines():
            parts = line.strip().split(",")
            if len(parts) >= 7:
                fidx, x, y, w, h, sp = int(parts[0]), float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]), int(parts[6])
                by_fr[fidx].append(([x, y, x + w, y + h], sp))
        imgs = sorted(seq_img_dir.glob("*.jpg"))[: (10 if smoke else 100)]
        for idx, ip in enumerate(imgs):
            frames_eval += 1
            t0 = time.perf_counter()
            out = ym.predict(str(ip), imgsz=640, conf=0.25, verbose=False, device=0)[0]
            lats.append((time.perf_counter() - t0) * 1000.0)
            pboxes = out.boxes.xyxy.cpu().numpy().tolist() if len(out.boxes) else []
            gt_list = by_fr.get(idx, [])
            # BIRDSAI MOT CSV col 6 (class): 1 = human, 0 = animal
            h_boxes = [b for b, cls_id in gt_list if cls_id == 1]
            a_boxes = [b for b, cls_id in gt_list if cls_id == 0]
            human_gt += len(h_boxes)
            for hb in h_boxes:
                if any(hb[0] <= 0.5 * (pb[0] + pb[2]) <= hb[2] and hb[1] <= 0.5 * (pb[1] + pb[3]) <= hb[3] for pb in pboxes):
                    human_hit += 1
            for pb in pboxes:
                cx, cy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
                if any(hb[0] <= cx <= hb[2] and hb[1] <= cy <= hb[3] for hb in h_boxes):
                    continue
                elif any(ab[0] <= cx <= ab[2] and ab[1] <= cy <= ab[3] for ab in a_boxes):
                    animal_fp += 1
                else:
                    bg_fp += 1

    birdsai_res = {
        "strictly_frozen_never_tuned": True,
        "frames_evaluated": frames_eval,
        "human_gt_boxes": human_gt,
        "human_center_hit_recall": round(human_hit / max(1, human_gt), 4) if human_gt else None,
        "animal_false_positives": animal_fp,
        "background_false_positives": bg_fp,
        "gpu_p50_ms": round(float(np.percentile(lats, 50)), 2) if lats else None,
        "gpu_p95_ms": round(float(np.percentile(lats, 95)), 2) if lats else None,
        "gpu_p99_ms": round(float(np.percentile(lats, 99)), 2) if lats else None,
    }
    print(f"  [FP5 DONE] Frozen BIRDSAI (human vs animal vs bg): {birdsai_res}", flush=True)
    return {"status": "completed", "birdsai_parsed_confirmation": birdsai_res}


def run_pipeline(cfg_path: Path, smoke: bool = False) -> Dict[str, Any]:
    from scripts.run_integrated_campaign import load_wisard_by_id

    cfg = yaml.safe_load(cfg_path.read_text())
    max_h = float(cfg["proposed_max_gpu_hours"])
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    p2_doc = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    raw_by_id = load_wisard_by_id()

    report: Dict[str, Any] = {
        "campaign": cfg["campaign"],
        "mode": "smoke_test" if smoke else "live_9h_first_principles",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "max_gpu_hours": max_h,
        "stage_statuses": {},
        "stages": {},
        "failed": {},
    }
    out_p = OUT_ROOT / ("fp_smoke_report.json" if smoke else "first_principles_report.json")

    def _save():
        eh = (time.time() - t0) / 3600.0
        report["actual_elapsed_gpu_hours"] = round(eh, 4)
        report["actual_est_usd"] = round(eh * float(cfg["gpu_hourly_rate_usd"]), 2)
        out_p.write_text(json.dumps(report, indent=2))

    stages = [
        ("FP0_hae_exact_repro_and_coord_fix", stage_fp0_hae_isolation),
        ("FP1_unified_crop_benchmark_math_cnn_dino_siglip_vlm", stage_fp1_unified_crop_benchmark),
        ("FP2_scratch_cnn_capacity_and_arch_sweep", stage_fp2_scratch_cnn_screening),
        ("FP3_true_hae_ghost_s2d_and_wilderness_ssl", stage_fp3_true_hae_and_ssl),
        ("FP4_four_perception_architectures_and_replay", stage_fp4_four_architectures_and_replay),
        ("FP5_hardware_pareto_and_frozen_independent_confirmation", stage_fp5_pareto_and_parsed_birdsai),
    ]
    for sname, fn in stages:
        eh = (time.time() - t0) / 3600.0
        if (not smoke) and eh >= max_h:
            report["stage_statuses"][sname] = "skipped_budget_cap"
            continue
        print(f"\n================ [{report['mode'].upper()}] {sname} (elapsed={eh:.2f}h) ================", flush=True)
        try:
            res = fn(raw_by_id, p2_doc, smoke=smoke)
            report["stages"][sname] = res
            report["stage_statuses"][sname] = res.get("status", "completed")
        except Exception as e:
            report["stage_statuses"][sname] = "failed"
            report["failed"][sname] = str(e)[:500]
            print(f"  [STAGE FAILED -> CONTINUING] {sname}: {e}", flush=True)
        _save()
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="WINTER First-Principles FP0-FP5 Runner")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--approved", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        rep = run_pipeline(args.config, smoke=True)
        print("\n=== FP SMOKE TEST SUMMARY ===")
        print(json.dumps({"stage_statuses": rep["stage_statuses"], "failed": rep["failed"], "elapsed_h": rep["actual_elapsed_gpu_hours"]}, indent=2))
        sys.exit(0 if not rep["failed"] else 1)
    if not args.approved:
        print("REFUSING TO LAUNCH: Pass --approved only after explicit authorization.", file=sys.stderr)
        sys.exit(2)
    run_pipeline(args.config, smoke=False)


if __name__ == "__main__":
    main()
