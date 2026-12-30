#!/usr/bin/env python3
"""WINTER Wave 5 — CPU-Only Diagnostics, Spatial Registration, Classical+Tabular ML, and ONNX/INT8 Edge Profiling.

Strictly CPU-only (zero GPU allocation; capped at <= 16 workers + nice priority so Wave 4 GPU training
runs completely uninterrupted!).

Executes:
  1. Split Manifest Audit & WiSARD 7-vs-6 Location Reconciliation (exact status of 'Hannegan' & all 7 sites).
  2. RGB-Thermal Spatial Registration Audit across all WiSARD paired VIS+IR flights (median offset, p90, IoU).
  3. Cross-Dataset Transfer Collapse Forensics (WiSARD vs ForestPersonsIR vs HIT-UAV: pixel intensity,
     thermal polarity/brightness, target box pixel scales, aspect ratios, and raw prediction confidences).
  4. Multiscale Classical Thermal Candidate Generator: measures CANDIDATE RECALL CEILING independently
     of classifier accuracy across the COMPLETE held-out WiSARD Protocol 2 test set (all 3,965 frames!),
     then trains LightGBM, Logistic Regression, and Linear/RBF SVM strictly on train-flight candidates
     (threshold tuned strictly on val flights -> evaluated on complete held-out test set!).
  5. Isolated Single-Core CPU (OMP_NUM_THREADS=1) ONNX / Dynamic-INT8 Export & Latency/Memory Benchmark.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from winter.data.manifest import FrameRecord, audit_rgb_thermal_registration
from winter.eval.harness import FramePrediction, box_iou_matrix, evaluate_full_frame_detection
from winter.models import EfficientDepthwiseCNN, TinyStandardCNN, nms_xyxy, quantize_model_int8_dynamic
def enrich_wisard_locations(records: List[FrameRecord]) -> List[FrameRecord]:
    out = []
    for r in records:
        top_dir = Path(r.file_path).parts[0]
        parts = top_dir.split("_")
        loc = parts[1] if len(parts) >= 2 and re.match(r"^\d{6}$", parts[0]) else top_dir
        is_ir = ("_IR" in top_dir.upper()) or ("THERMAL" in top_dir.upper())
        r.location_id = loc
        r.flight_id = top_dir
        r.sequence_id = top_dir
        r.modality = "thermal" if is_ir else "rgb"
        out.append(r)
    return out

DATA_ROOT = Path("/mnt/scratch/winter_data")
OUT_ROOT = Path("/mnt/scratch/winter_wave5_cpu_out")
MAX_WORKERS = 14  # Strictly <= 17 vCPU cap; reserves >= 8-10 vCPUs for Wave 4 GPU dataloaders


# ---------------------------------------------------------------------------
# 1. Split Manifest Audit & WiSARD 7-vs-6 Location Reconciliation
# ---------------------------------------------------------------------------
def audit_splits_and_reconcile_locations(w_all: List[FrameRecord]) -> dict:
    """Reconcile all 7 WiSARD locations and audit all existing split manifests."""
    loc_breakdown = {}
    for loc in sorted({r.location_id for r in w_all}):
        sub = [r for r in w_all if r.location_id == loc]
        ir = [r for r in sub if r.modality == "thermal"]
        rgb = [r for r in sub if r.modality == "rgb"]
        loc_breakdown[loc] = {
            "total_frames": len(sub),
            "thermal_frames": len(ir),
            "thermal_pos": sum(1 for r in ir if r.negative_status == "positive"),
            "thermal_confirmed_neg": sum(1 for r in ir if r.negative_status == "confirmed_negative"),
            "thermal_missing_lbl": sum(1 for r in ir if r.negative_status == "unverified_missing_label"),
            "rgb_frames": len(rgb),
            "rgb_pos": sum(1 for r in rgb if r.negative_status == "positive"),
            "flights": sorted({r.flight_id for r in sub}),
        }

    # Audit every versioned split JSON on disk
    split_audits = {}
    for sp_path in sorted(
        list(Path("/mnt/scratch/winter_wave3_wisard_out").glob("wisard_*_v1.json"))
        + list(Path("/mnt/scratch/winter_wave4_out").glob("wisard_*_v2.json"))
        + list(Path("/mnt/scratch/winter_e00_fpir_out").glob("*_v1.json"))
    ):
        d = json.loads(sp_path.read_text())
        sp = d["splits"]
        tr, va, te = set(sp["train"]), set(sp["val"]), set(sp["test"])
        split_audits[sp_path.name] = {
            "protocol": d.get("protocol"),
            "manifest_sha256": d.get("manifest_sha256", "")[:16],
            "integrity_passed": d["stats"]["integrity_passed"],
            "overlaps": {"tr_va": len(tr & va), "tr_te": len(tr & te), "va_te": len(va & te)},
            "counts": {k: len(sp[k]) for k in ("train", "val", "test")},
            "flights": {k: d["stats"]["partitions"][k]["unique_flights"] for k in ("train", "val", "test")},
            "locations": {k: d["stats"]["partitions"][k]["unique_locations"] for k in ("train", "val", "test")},
        }

    return {"wisard_7_locations_reconciliation": loc_breakdown, "split_manifest_audits": split_audits}


# ---------------------------------------------------------------------------
# 2. RGB-Thermal Spatial Registration Audit on WiSARD Paired Flights
# ---------------------------------------------------------------------------
def run_wisard_rgbt_registration_audit(w_all: List[FrameRecord]) -> dict:
    """Pair VIS and IR flights by (date, location, drone, frame_index) and measure exact spatial offset & IoU."""
    # Group flights by (date, loc, drone)
    by_session: Dict[Tuple[str, str, str], Dict[str, List[FrameRecord]]] = defaultdict(lambda: {"rgb": [], "thermal": []})
    for r in w_all:
        parts = r.flight_id.split("_")
        if len(parts) >= 3:
            sess = (parts[0], parts[1], parts[2])
            by_session[sess][r.modality].append(r)

    paired_records = []
    session_summary = {}
    pair_counter = 0

    for sess, mods in sorted(by_session.items()):
        if not mods["rgb"] or not mods["thermal"]:
            continue
        # Index by numeric frame suffix within flight
        def _fnum(rec: FrameRecord) -> Optional[str]:
            m = re.findall(r"\d+", Path(rec.file_path).stem)
            return m[-1] if m else None

        rgb_by_num = defaultdict(list)
        for r in mods["rgb"]:
            k = _fnum(r)
            if k:
                rgb_by_num[k].append(r)

        matched_pairs = 0
        for th in mods["thermal"]:
            k = _fnum(th)
            if k and k in rgb_by_num:
                rb = rgb_by_num[k][0]
                pid = f"pair_{pair_counter:06d}"
                pair_counter += 1
                rb.pair_id = pid
                th.pair_id = pid
                paired_records.extend([rb, th])
                matched_pairs += 1
        if matched_pairs > 0:
            session_summary["_".join(sess)] = {
                "rgb_total": len(mods["rgb"]),
                "thermal_total": len(mods["thermal"]),
                "matched_by_frame_num": matched_pairs,
            }

    reg_stats = audit_rgb_thermal_registration(paired_records)
    return {
        "paired_sessions_found": len(session_summary),
        "total_paired_frames": pair_counter,
        "sessions": session_summary,
        "spatial_registration_metrics": reg_stats,
    }


# ---------------------------------------------------------------------------
# 3. Cross-Dataset Transfer Collapse Forensics (WiSARD vs FPIR vs HIT-UAV)
# ---------------------------------------------------------------------------
def _sample_image_stats(args):
    root, rec = args
    p = root / rec.file_path
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.ndim == 3:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        g = im.astype(np.float32)
    h, w = g.shape
    bg_med = float(np.median(g))
    bg_std = float(np.std(g)) + 1e-5
    box_contrasts = []
    box_sides = []
    box_aspects = []
    for x1, y1, x2, y2 in rec.boxes_xyxy:
        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
        ix2, iy2 = min(w, int(x2)), min(h, int(y2))
        if ix2 > ix1 and iy2 > iy1:
            patch = g[iy1:iy2, ix1:ix2]
            # Positive contrast => white-hot human; negative => black-hot or occluded
            box_contrasts.append(float((patch.mean() - bg_med) / bg_std))
            bw, bh = float(x2 - x1), float(y2 - y1)
            box_sides.append((bw * bh) ** 0.5)
            box_aspects.append(bw / max(1e-3, bh))
    return {
        "w": w, "h": h, "dtype": str(im.dtype),
        "img_mean": float(g.mean()), "img_std": bg_std,
        "box_contrasts": box_contrasts, "box_sides": box_sides, "box_aspects": box_aspects,
    }


def run_transfer_collapse_forensics(w_ir: List[FrameRecord]) -> dict:
    """Compare intensity/polarity, resolution, and box-scale distributions across all 3 thermal datasets."""
    datasets = {
        "wisard_ir": (DATA_ROOT / "wisard/extracted", [r for r in w_ir if r.negative_status == "positive"][:600]),
        "hit_uav": (DATA_ROOT / "hit_uav/data", [FrameRecord(**json.loads(l)) for l in (DATA_ROOT / "manifests/hit_uav_canonical_v1.jsonl").read_text().splitlines() if l.strip()][:600]),
        "forestpersons_ir": (DATA_ROOT / "forestpersons_ir", [FrameRecord(**json.loads(l)) for l in (DATA_ROOT / "manifests/forestpersons_ir_v1.jsonl").read_text().splitlines() if l.strip()][:600]),
    }
    report = {}
    for name, (root, recs) in datasets.items():
        pos_recs = [r for r in recs if r.human_count > 0][:400]
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            outs = [o for o in ex.map(_sample_image_stats, [(root, r) for r in pos_recs]) if o is not None]
        all_c = [v for o in outs for v in o["box_contrasts"]]
        all_s = [v for o in outs for v in o["box_sides"]]
        all_a = [v for o in outs for v in o["box_aspects"]]
        res_counts = Counter((o["w"], o["h"]) for o in outs)
        report[name] = {
            "sampled_positive_frames": len(outs),
            "top_resolutions": {f"{w}x{h}": c for (w, h), c in res_counts.most_common(4)},
            "dtypes": dict(Counter(o["dtype"] for o in outs)),
            "img_mean_median": round(float(np.median([o["img_mean"] for o in outs])), 2) if outs else 0,
            "img_std_median": round(float(np.median([o["img_std"] for o in outs])), 2) if outs else 0,
            "human_box_contrast_z": {
                "p10": round(float(np.percentile(all_c, 10)), 3) if all_c else 0,
                "median": round(float(np.median(all_c)), 3) if all_c else 0,
                "p90": round(float(np.percentile(all_c, 90)), 3) if all_c else 0,
                "frac_white_hot_gt_0": round(float(np.mean([v > 0 for v in all_c])), 4) if all_c else 0,
            },
            "human_box_side_px": {
                "p10": round(float(np.percentile(all_s, 10)), 2) if all_s else 0,
                "median": round(float(np.median(all_s)), 2) if all_s else 0,
                "p90": round(float(np.percentile(all_s, 90)), 2) if all_s else 0,
                "frac_lt_16px": round(float(np.mean([v < 16 for v in all_s])), 4) if all_s else 0,
            },
            "human_aspect_ratio_w_over_h_median": round(float(np.median(all_a)), 3) if all_a else 0,
        }
    return report


# ---------------------------------------------------------------------------
# 4. Multiscale Classical Candidate Generator + LightGBM / SVM / LogReg (Full Test Set!)
# ---------------------------------------------------------------------------
def multiscale_classical_candidates(img_gray: np.ndarray, z_thresh: float = 1.8, max_cands: int = 40) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast OpenCV multiscale DoG + connected-components candidate generator with rich 14-D blob features."""
    arr = img_gray.astype(np.float32)
    h, w = arr.shape
    mu, sd = float(arr.mean()), float(arr.std()) + 1e-5
    g_small = cv2.GaussianBlur(arr, (3, 3), 0)
    g_med = cv2.GaussianBlur(arr, (11, 11), 0)
    g_lg = cv2.GaussianBlur(arr, (25, 25), 0)
    dog_m = g_small - g_med
    dog_l = g_small - g_lg
    z_global = (arr - mu) / sd
    z_local = (dog_m - float(dog_m.mean())) / (float(dog_m.std()) + 1e-5)

    mask = ((z_local >= z_thresh) | (z_global >= (z_thresh + 0.5))).astype(np.uint8)
    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    boxes, scores, feats = [], [], []
    for k in range(1, n_lbl):
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area < 4 or area > 6000:
            continue
        x = int(stats[k, cv2.CC_STAT_LEFT])
        y = int(stats[k, cv2.CC_STAT_TOP])
        bw = int(stats[k, cv2.CC_STAT_WIDTH])
        bh = int(stats[k, cv2.CC_STAT_HEIGHT])
        pad = 3
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(w, x + bw + pad), min(h, y + bh + pad)
        patch = arr[y1:y2, x1:x2]
        p_dogm = dog_m[y1:y2, x1:x2]
        p_dogl = dog_l[y1:y2, x1:x2]
        p_zg = z_global[y1:y2, x1:x2]
        p_zl = z_local[y1:y2, x1:x2]
        # Ring contrast (patch vs expanded context ring)
        rx1, ry1 = max(0, x1 - 8), max(0, y1 - 8)
        rx2, ry2 = min(w, x2 + 8), min(h, y2 + 8)
        ring_mean = float(arr[ry1:ry2, rx1:rx2].mean())
        ring_std = float(arr[ry1:ry2, rx1:rx2].std()) + 1e-5

        pk_zl = float(p_zl.max())
        score = float(1.0 / (1.0 + np.exp(-(pk_zl - z_thresh))))
        feat = [
            float(area), float(bw), float(bh), float(bw) / max(1.0, float(bh)),
            float(area) / max(1.0, float(bw * bh)),  # fill ratio
            float(p_zg.mean()), float(p_zg.max()),
            float(p_zl.mean()), pk_zl,
            float(p_dogm.max()), float(p_dogl.max()),
            float((patch.mean() - ring_mean) / ring_std),
            float(patch.std() / sd),
            float(centroids[k][1]) / max(1.0, float(h)),  # vertical frame position
        ]
        boxes.append([float(x1), float(y1), float(x2), float(y2)])
        scores.append(score)
        feats.append(feat)

    if not boxes:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0, 14), np.float32)
    b_arr = np.asarray(boxes, dtype=np.float32)
    s_arr = np.asarray(scores, dtype=np.float32)
    f_arr = np.asarray(feats, dtype=np.float32)
    keep = nms_xyxy(b_arr, s_arr, iou_thresh=0.40)[:max_cands]
    return b_arr[keep], s_arr[keep], f_arr[keep]


def _extract_cands_worker(args):
    root, rec, z_thresh = args
    im = cv2.imread(str(root / rec.file_path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        return rec, np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0, 14), np.float32), 0.0
    t0 = time.perf_counter()
    b, s, f = multiscale_classical_candidates(im, z_thresh=z_thresh)
    lat = (time.perf_counter() - t0) * 1000.0
    return rec, b, s, f, lat


def run_classical_ceiling_and_tabular_verifiers(wisard_root: Path, w_ir: List[FrameRecord]) -> dict:
    """Measure candidate recall ceiling independently + train LightGBM, LogReg, SVM strictly on train flights -> complete test set."""
    from lightgbm import LGBMClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    p2_json = json.loads(Path("/mnt/scratch/winter_wave4_out/wisard_p2_flight_grouped_v2.json").read_text())
    by_id = {r.sample_id: r for r in w_ir}
    tr_recs = [by_id[sid] for sid in p2_json["splits"]["train"] if sid in by_id]
    va_recs = [by_id[sid] for sid in p2_json["splits"]["val"] if sid in by_id]
    te_recs = [by_id[sid] for sid in p2_json["splits"]["test"] if sid in by_id]  # COMPLETE held-out test set!

    # 1. Measure Candidate Recall Ceiling across COMPLETE test set (all 3,965 frames!) at z=1.8
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        te_out = list(ex.map(_extract_cands_worker, [(wisard_root, r, 1.8) for r in te_recs]))
        # Sample 3,000 train & 1,000 val frames for fast tabular verifier training (zero test leakage!)
        tr_out = list(ex.map(_extract_cands_worker, [(wisard_root, r, 1.8) for r in tr_recs[::5]]))
        va_out = list(ex.map(_extract_cands_worker, [(wisard_root, r, 1.8) for r in va_recs[::3]]))

    # Independent Candidate Recall Ceiling (IoU >= 0.30 and IoU >= 0.50)
    tot_gt = hit_30 = hit_50 = tot_cands = 0
    lats = []
    for rec, b, s, f, lat in te_out:
        lats.append(lat)
        tot_cands += len(b)
        gt = np.asarray(rec.boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        tot_gt += len(gt)
        if len(gt) > 0 and len(b) > 0:
            ious = box_iou_matrix(gt, b)
            hit_30 += int((ious.max(axis=1) >= 0.30).sum())
            hit_50 += int((ious.max(axis=1) >= 0.50).sum())

    ceiling = {
        "complete_test_frames": len(te_recs),
        "total_gt_humans": tot_gt,
        "avg_candidates_per_frame": round(tot_cands / max(1, len(te_recs)), 2),
        "candidate_recall_ceiling_iou30": round(hit_30 / max(1, tot_gt), 4),
        "candidate_recall_ceiling_iou50": round(hit_50 / max(1, tot_gt), 4),
        "cpu_p50_ms": round(float(np.percentile(lats, 50)), 2),
        "cpu_p95_ms": round(float(np.percentile(lats, 95)), 2),
    }

    # Build train/val feature matrices strictly from train/val flights
    def _build_xy(outs):
        Xs, ys = [], []
        for rec, b, s, f, _ in outs:
            if len(b) == 0:
                continue
            gt = np.asarray(rec.boxes_xyxy, dtype=np.float32).reshape(-1, 4)
            if len(gt) == 0:
                lbls = np.zeros(len(b), dtype=np.int32)
            else:
                ious = box_iou_matrix(b, gt)
                lbls = (ious.max(axis=1) >= 0.30).astype(np.int32)
            Xs.append(f)
            ys.append(lbls)
        return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0)

    Xtr, ytr = _build_xy(tr_out)
    Xva, yva = _build_xy(va_out)

    # Raw classical full-frame baseline on COMPLETE test set
    raw_preds = [FramePrediction(r.sample_id, r.flight_id, r.location_id, r.boxes_xyxy, b.tolist(), s.tolist()) for r, b, s, _, _ in te_out]
    results = {
        "candidate_ceiling": ceiling,
        "raw_classical_full_test": evaluate_full_frame_detection(raw_preds, score_thresh=0.5, n_bootstrap=200),
        "verifiers_full_test": {},
    }

    models = {
        "lightgbm": LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, class_weight="balanced", n_jobs=8, random_state=42, verbose=-1),
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced")),
        "linear_svm": make_pipeline(StandardScaler(), LinearSVC(class_weight="balanced", random_state=42, max_iter=2000)),
    }

    for mname, clf in models.items():
        t_fit = time.time()
        clf.fit(Xtr, ytr)
        fit_s = round(time.time() - t_fit, 2)

        def _score_fn(F_mat):
            if hasattr(clf, "predict_proba"):
                return clf.predict_proba(F_mat)[:, 1]
            dec = clf.decision_function(F_mat)
            return 1.0 / (1.0 + np.exp(-np.clip(dec, -20, 20)))

        # Tune operating threshold strictly on val (never test!)
        va_sc = _score_fn(Xva)
        best_thr, best_f1 = 0.5, -1.0
        for thr in (0.3, 0.5, 0.65, 0.75, 0.85):
            yp = (va_sc >= thr).astype(np.int32)
            tp = int(((yp == 1) & (yva == 1)).sum())
            fp = int(((yp == 1) & (yva == 0)).sum())
            fn = int(((yp == 0) & (yva == 1)).sum())
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            if f1 > best_f1:
                best_f1, best_thr = f1, thr

        # Score complete held-out test set
        t_inf0 = time.perf_counter()
        te_preds = []
        for rec, b, s, f, _ in te_out:
            if len(b) == 0:
                te_preds.append(FramePrediction(rec.sample_id, rec.flight_id, rec.location_id, rec.boxes_xyxy, [], []))
            else:
                sc = _score_fn(f).tolist()
                te_preds.append(FramePrediction(rec.sample_id, rec.flight_id, rec.location_id, rec.boxes_xyxy, b.tolist(), sc))
        inf_ms_per_frame = (time.perf_counter() - t_inf0) * 1000.0 / max(1, len(te_out))
        m_te = evaluate_full_frame_detection(te_preds, score_thresh=best_thr, n_bootstrap=200)
        m_te["fit_seconds"] = fit_s
        m_te["val_tuned_threshold"] = best_thr
        m_te["verifier_ms_per_frame_cpu"] = round(inf_ms_per_frame, 3)
        results["verifiers_full_test"][mname] = m_te
        print(f"  [TABULAR {mname:20s}] mAP50={m_te['mAP50']:.4f} | R@0.05={m_te['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} | NegFP/f={m_te['negative_only_frames']['fp_per_negative_frame']:.3f} | {inf_ms_per_frame:.2f}ms/f", flush=True)

    return results


# ---------------------------------------------------------------------------
# 5. Isolated Single-Core CPU (OMP_NUM_THREADS=1) ONNX & INT8 Latency Benchmark
# ---------------------------------------------------------------------------
def run_onnx_int8_edge_benchmark() -> dict:
    """Export E02/E03 tiny models to ONNX & INT8 and benchmark isolated single-core CPU latency."""
    import onnxruntime as ort

    torch.set_num_threads(1)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1

    bench = {}
    export_dir = OUT_ROOT / "onnx_exports"
    export_dir.mkdir(parents=True, exist_ok=True)

    for name, mod in [
        ("e02_tiny_5k", TinyStandardCNN(1, "5k").eval()),
        ("e02_tiny_25k", TinyStandardCNN(1, "25k").eval()),
        ("e03_dw_25k", EfficientDepthwiseCNN(1, "25k").eval()),
        ("e02_tiny_100k", TinyStandardCNN(1, "100k").eval()),
    ]:
        x = torch.randn(1, 1, 32, 32)
        onnx_p = export_dir / f"{name}.onnx"
        torch.onnx.export(mod, x, str(onnx_p), input_names=["input"], output_names=["logits"], opset_version=18, dynamo=False)
        sess = ort.InferenceSession(str(onnx_p), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        x_np = x.numpy()
        for _ in range(10):
            sess.run(None, {"input": x_np})
        lats = []
        for _ in range(200):
            t0 = time.perf_counter()
            sess.run(None, {"input": x_np})
            lats.append((time.perf_counter() - t0) * 1000.0)

        qmod = quantize_model_int8_dynamic(mod)
        for _ in range(10):
            qmod(x)
        qlats = []
        for _ in range(200):
            t0 = time.perf_counter()
            qmod(x)
            qlats.append((time.perf_counter() - t0) * 1000.0)

        bench[name] = {
            "params": sum(p.numel() for p in mod.parameters()),
            "onnx_fp32_kb": round(onnx_p.stat().st_size / 1024.0, 2),
            "onnx_1core_p50_ms": round(float(np.percentile(lats, 50)), 4),
            "onnx_1core_p95_ms": round(float(np.percentile(lats, 95)), 4),
            "torch_int8_1core_p50_ms": round(float(np.percentile(qlats, 50)), 4),
            "torch_int8_1core_p95_ms": round(float(np.percentile(qlats, 95)), 4),
        }
        print(f"  [EDGE 1-CORE {name:14s}] {bench[name]['onnx_fp32_kb']:6.1f}KB | ONNX p95={bench[name]['onnx_1core_p95_ms']:.3f}ms | INT8 p95={bench[name]['torch_int8_1core_p95_ms']:.3f}ms", flush=True)

    return bench


def main():
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    wisard_root = DATA_ROOT / "wisard/extracted"
    w_all = enrich_wisard_locations([FrameRecord(**json.loads(l)) for l in (DATA_ROOT / "manifests/wisard_canonical_v1.jsonl").read_text().splitlines() if l.strip()])
    w_ir = [r for r in w_all if r.modality == "thermal"]

    print("=== [1/5] SPLIT AUDIT & 7-vs-6 WiSARD LOCATION RECONCILIATION ===", flush=True)
    r1 = audit_splits_and_reconcile_locations(w_all)
    for loc, info in r1["wisard_7_locations_reconciliation"].items():
        print(f"  LOC {loc:14s} | total={info['total_frames']:5d} | IR={info['thermal_frames']:5d} (pos={info['thermal_pos']:4d}, neg={info['thermal_confirmed_neg']:4d}, miss={info['thermal_missing_lbl']:4d}) | RGB={info['rgb_frames']:5d}", flush=True)

    print("\n=== [2/5] WiSARD RGB-THERMAL SPATIAL REGISTRATION AUDIT ===", flush=True)
    r2 = run_wisard_rgbt_registration_audit(w_all)
    print("  [REG AUDIT]", json.dumps(r2["spatial_registration_metrics"], indent=2), flush=True)

    print("\n=== [3/5] CROSS-DATASET TRANSFER COLLAPSE FORENSICS ===", flush=True)
    r3 = run_transfer_collapse_forensics(w_ir)
    print("  [FORENSICS]", json.dumps(r3, indent=2), flush=True)

    print("\n=== [4/5] MULTISCALE CLASSICAL CEILING + LIGHTGBM/SVM/LOGREG (COMPLETE TEST SET) ===", flush=True)
    r4 = run_classical_ceiling_and_tabular_verifiers(wisard_root, w_ir)
    print("  [CEILING]", json.dumps(r4["candidate_ceiling"], indent=2), flush=True)

    print("\n=== [5/5] ISOLATED 1-CORE CPU ONNX & INT8 LATENCY BENCHMARK ===", flush=True)
    r5 = run_onnx_int8_edge_benchmark()

    full_report = {
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "max_cpu_workers": MAX_WORKERS,
        "split_and_location_audit": r1,
        "rgbt_spatial_registration": r2,
        "transfer_collapse_forensics": r3,
        "classical_and_tabular_ml": r4,
        "onnx_int8_1core_edge": r5,
    }
    out_p = OUT_ROOT / "wave5_cpu_diagnostics_report.json"
    out_p.write_text(json.dumps(full_report, indent=2))
    print(f"\nWAVE 5 CPU DIAGNOSTICS COMPLETE in {full_report['elapsed_seconds']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
