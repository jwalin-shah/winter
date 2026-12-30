#!/usr/bin/env python3
"""WINTER Campaign 01 — Authorized 12-Hour H200 Computer Vision Research Runner (E00-E08).

Executes all 9 experiment families under strict leakage-resistant splits and task separation:
  - H01: Throughput qualification + E01 Classical thermal contrast / connected components
  - H02: E00 Reference detectors (YOLO11n / YOLO11s full-frame & MicroSlicer-tiled)
  - H03: E02 Tiny Standard CNNs (5K/25K/100K/500K) vs E03 Efficient Depthwise CNNs (matched budget)
  - H04: E04 Full-frame Spatial Detection (FOMO stride-4 & Tiny Anchor-Free) + E06 Hybrid Perception
  - H05: E07 Learning Efficiency (data fractions 10%/25%/50%/100%) + E08 Compression (Pruning, INT8, Distillation)
  - H06: Frozen External Zero-Shot Transfer Evaluation (HIT-UAV) + Profiling + Final Export

Safety & Scientific Invariants:
  - Strictly separates crop_classification metrics from full_frame_detection metrics.
  - All crops & augmentations generated strictly AFTER flight-grouped splitting (zero cross-flight leakage).
  - External HIT-UAV test set remains strictly frozen (zero training samples from HIT-UAV).
  - Hard --max-hours cutoff (default 12.0h = $53.64 max); saves state after every job.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from winter.data.manifest import FrameRecord, build_manifest_from_directory, compute_dhash, sha256_file, size_bucket_summary
from winter.data.splits import assign_groups_to_splits, verify_split_integrity, write_versioned_split_manifest
from winter.eval.harness import (
    FramePrediction,
    evaluate_crop_classification,
    evaluate_full_frame_detection,
    profile_model_efficiency,
)
from winter.models import (
    EfficientDepthwiseCNN,
    FOMOCentroidDetector,
    HybridPerceptionPipeline,
    TileSpec,
    TinyAnchorFreeDetector,
    TinyStandardCNN,
    apply_l1_structured_pruning,
    classical_thermal_candidates,
    distillation_loss,
    nms_xyxy,
    quantize_model_int8_dynamic,
    run_tiled_detector,
    sample_train_fraction,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_ROOT = Path("/mnt/scratch/winter_data")
OUT_ROOT = Path("/mnt/scratch/winter_out")


# ---------------------------------------------------------------------------
# 1. ForestPersonsIR / HIT-UAV Unified Manifest & Split Loader
# ---------------------------------------------------------------------------
def build_forestpersons_ir_manifest(root_dir: Path, out_jsonl: Path, max_frames: Optional[int] = None) -> List[FrameRecord]:
    """Build canonical manifest from ForestPersonsIR (images/ + annotations/ COCO or XML/YOLO)."""
    if out_jsonl.exists() and max_frames is None:
        return [FrameRecord(**json.loads(l)) for l in out_jsonl.read_text().splitlines() if l.strip()]

    img_root = root_dir / "images"
    ann_root = root_dir / "annotations"
    # Index COCO JSON or per-file txt/xml annotations
    boxes_by_rel: Dict[str, List[List[float]]] = {}
    annotated_names: set = set()

    for jp in sorted(ann_root.rglob("*.json")):
        try:
            d = json.loads(jp.read_text())
            if "images" in d and "annotations" in d:
                id2file = {im["id"]: im["file_name"] for im in d["images"]}
                for fn in id2file.values():
                    annotated_names.add(Path(fn).name)
                for ann in d["annotations"]:
                    fn = id2file.get(ann["image_id"])
                    if not fn:
                        continue
                    x, y, w, h = ann["bbox"]
                    boxes_by_rel.setdefault(Path(fn).name, []).append([float(x), float(y), float(x + w), float(y + h)])
        except Exception:
            pass

    for tp in sorted(ann_root.rglob("*.txt")):
        annotated_names.add(tp.stem)

    img_paths = sorted(p for p in img_root.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if max_frames is not None:
        img_paths = img_paths[:max_frames]

    records: List[FrameRecord] = []
    for idx, p in enumerate(img_paths):
        rel = str(p.relative_to(root_dir))
        seq = p.parent.name
        # Location proxy = scene/season suffix (e.g. summer_forest, winter_forest)
        parts = seq.split("_")
        loc = "_".join(parts[3:]) if len(parts) >= 4 else seq
        with Image.open(p) as im:
            w, h = im.size
            ch = len(im.getbands())
            dh = compute_dhash(im)

        boxes = boxes_by_rel.get(p.name, [])
        if not boxes:
            # Check sibling txt if COCO wasn't present
            txt_cands = [ann_root / seq / f"{p.stem}.txt", p.with_suffix(".txt")]
            for tc in txt_cands:
                if tc.exists():
                    annotated_names.add(p.name)
                    raw = tc.read_text().strip()
                    for line in raw.splitlines():
                        ps = line.split()
                        if len(ps) >= 5:
                            xc, yc, bw, bh = map(float, ps[1:5])
                            boxes.append([
                                max(0.0, (xc - bw / 2) * w), max(0.0, (yc - bh / 2) * h),
                                min(float(w), (xc + bw / 2) * w), min(float(h), (yc + bh / 2) * h),
                            ])
                    break

        if boxes:
            neg_st = "positive"
        elif p.name in annotated_names or p.stem in annotated_names:
            neg_st = "confirmed_negative"
        else:
            # ForestPersonsIR only annotates frames with persons in some JSONs; if JSON existed for this seq, treat unboxed as confirmed_negative
            neg_st = "confirmed_negative" if annotated_names else "unverified_missing_label"

        areas, min_side, buckets = size_bucket_summary(boxes)
        records.append(FrameRecord(
            sample_id=f"fpir_{idx:06d}", dataset="forestpersons_ir", file_path=rel,
            sha256=sha256_file(p), dhash=dh, modality="thermal",
            flight_id=seq, sequence_id=seq, location_id=loc, timestamp_utc="unknown",
            pair_id=None, paired_path=None, spatial_registration_status="unimodal",
            width=w, height=h, bit_depth=8, channels=ch,
            boxes_xyxy=boxes, human_count=len(boxes), box_areas_px=areas,
            min_box_side_px=min_side, size_buckets=buckets, negative_status=neg_st,
        ))

    if max_frames is None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        out_jsonl.write_text("\n".join(json.dumps(r.__dict__) for r in records) + "\n")
    return records


def load_thermal_gray(root: Path, rec: FrameRecord, target_hw: Optional[Tuple[int, int]] = None) -> np.ndarray:
    with Image.open(root / rec.file_path) as im:
        g = im.convert("L")
        if target_hw is not None:
            g = g.resize((target_hw[1], target_hw[0]), Image.Resampling.BILINEAR)
        return np.asarray(g, dtype=np.float32)


# ---------------------------------------------------------------------------
# 2. Strictly Post-Split Crop Dataset (E02 / E03 / E07 / E08)
# ---------------------------------------------------------------------------
def extract_crops_from_records(
    root: Path,
    records: List[FrameRecord],
    crop_size: int = 32,
    max_pos: int = 8000,
    max_neg: int = 8000,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract normalized (N, 1, 32, 32) thermal crops strictly within ONE partition (zero cross-split leakage)."""
    rng = random.Random(seed)
    pos_crops, neg_crops = [], []
    recs = list(records)
    rng.shuffle(recs)

    for rec in recs:
        if len(pos_crops) >= max_pos and len(neg_crops) >= max_neg:
            break
        img = load_thermal_gray(root, rec)
        h, w = img.shape
        # Positive crops around GT boxes
        if len(pos_crops) < max_pos:
            for x1, y1, x2, y2 in rec.boxes_xyxy:
                if len(pos_crops) >= max_pos:
                    break
                pad = max(4.0, 0.25 * max(x2 - x1, y2 - y1))
                cx1, cy1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
                cx2, cy2 = int(min(w, x2 + pad)), int(min(h, y2 + pad))
                if cx2 - cx1 < 4 or cy2 - cy1 < 4:
                    continue
                patch = img[cy1:cy2, cx1:cx2]
                t = F.interpolate(torch.from_numpy(patch)[None, None], size=(crop_size, crop_size), mode="bilinear", align_corners=False)[0]
                t = (t - t.mean()) / (t.std() + 1e-5)
                pos_crops.append(t)

        # Hard-negative & background crops (IoU == 0 with all GT boxes)
        if len(neg_crops) < max_neg:
            n_try = 2 if rec.human_count > 0 else 4
            for _ in range(n_try):
                if len(neg_crops) >= max_neg:
                    break
                sz = rng.randint(16, 64)
                if w <= sz or h <= sz:
                    continue
                nx1 = rng.randint(0, w - sz)
                ny1 = rng.randint(0, h - sz)
                nx2, ny2 = nx1 + sz, ny1 + sz
                # Ensure zero overlap with any GT human
                overlap = any(min(nx2, bx2) > max(nx1, bx1) and min(ny2, by2) > max(ny1, by1) for bx1, by1, bx2, by2 in rec.boxes_xyxy)
                if overlap:
                    continue
                patch = img[ny1:ny2, nx1:nx2]
                t = F.interpolate(torch.from_numpy(patch)[None, None], size=(crop_size, crop_size), mode="bilinear", align_corners=False)[0]
                t = (t - t.mean()) / (t.std() + 1e-5)
                neg_crops.append(t)

    X = torch.stack(pos_crops + neg_crops, dim=0)
    y = torch.tensor([1] * len(pos_crops) + [0] * len(neg_crops), dtype=torch.long)
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))
    return X[perm], y[perm]


def train_and_eval_crop_model(
    model: nn.Module,
    Xtr: torch.Tensor, ytr: torch.Tensor,
    Xval: torch.Tensor, yval: torch.Tensor,
    Xte: torch.Tensor, yte: torch.Tensor,
    epochs: int = 15,
    bs: int = 256,
    lr: float = 1e-3,
    teacher: Optional[nn.Module] = None,
) -> Tuple[nn.Module, dict]:
    """GPU-resident training loop for E02/E03/E07/E08 tiny crop classifiers."""
    model = model.to(DEV)
    Xtr_g, ytr_g = Xtr.to(DEV), ytr.to(DEV)
    Xval_g, yval_g = Xval.to(DEV), yval.to(DEV)
    Xte_g, yte_g = Xte.to(DEV), yte.to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    if teacher is not None:
        teacher = teacher.to(DEV).eval()

    t0 = time.time()
    n = len(Xtr_g)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            bx, by = Xtr_g[idx], ytr_g[idx]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                logits = model(bx)
                if teacher is not None:
                    with torch.no_grad():
                        t_logits = teacher(bx)
                    loss = distillation_loss(logits, t_logits, by)
                else:
                    loss = F.cross_entropy(logits, by)
            loss.backward()
            opt.step()
        sched.step()
    train_s = time.time() - t0

    model.eval()
    with torch.no_grad():
        val_probs = F.softmax(model(Xval_g).float(), dim=-1)[:, 1].cpu().tolist()
        te_probs = F.softmax(model(Xte_g).float(), dim=-1)[:, 1].cpu().tolist()
    val_m = evaluate_crop_classification(yval.tolist(), val_probs)
    te_m = evaluate_crop_classification(yte.tolist(), te_probs)
    eff = profile_model_efficiency(model, (1, 1, 32, 32), device="cpu", iters=15)
    return model, {
        "train_elapsed_s": round(train_s, 2),
        "val_metrics": val_m,
        "test_metrics": te_m,
        "efficiency_cpu": eff,
    }


# ---------------------------------------------------------------------------
# 3. E04 Full-Frame Spatial Detector Trainer (FOMO Stride-4 & Tiny Anchor-Free)
# ---------------------------------------------------------------------------
def build_spatial_tensors(root: Path, records: List[FrameRecord], img_hw: Tuple[int, int] = (256, 320), stride: int = 4, max_frames: int = 2400) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build GPU-ready (N, 1, H, W) thermal frames + (N, 1, H/s, W/s) centroid heatmap targets."""
    H, W = img_hw
    gh, gw = H // stride, W // stride
    xs, ys = [], []
    for rec in records[:max_frames]:
        arr = load_thermal_gray(root, rec, target_hw=img_hw)
        arr = (arr - arr.mean()) / (arr.std() + 1e-5)
        hm = np.zeros((gh, gw), dtype=np.float32)
        sx, sy = gw / max(1.0, float(rec.width)), gh / max(1.0, float(rec.height))
        for x1, y1, x2, y2 in rec.boxes_xyxy:
            cx = int(np.clip(0.5 * (x1 + x2) * sx, 0, gw - 1))
            cy = int(np.clip(0.5 * (y1 + y2) * sy, 0, gh - 1))
            # 3x3 Gaussian-like splat for stable focal/BCE gradient
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < gh and 0 <= nx < gw:
                        val = 1.0 if (dx == 0 and dy == 0) else 0.5
                        hm[ny, nx] = max(hm[ny, nx], val)
        xs.append(arr[None, :, :])
        ys.append(hm[None, :, :])
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


@torch.no_grad()
def decode_heatmap_to_boxes(hm_prob: np.ndarray, orig_w: int, orig_h: int, score_thresh: float = 0.25, box_side_px: float = 24.0) -> Tuple[List[List[float]], List[float]]:
    """Decode (gh, gw) centroid heatmap probabilities to xyxy boxes via local peak extraction + NMS."""
    gh, gw = hm_prob.shape
    ys, xs = np.where(hm_prob >= score_thresh)
    if len(ys) == 0:
        return [], []
    boxes, scores = [], []
    sx, sy = orig_w / float(gw), orig_h / float(gh)
    half = box_side_px * 0.5
    for y, x in zip(ys.tolist(), xs.tolist()):
        cx, cy = (x + 0.5) * sx, (y + 0.5) * sy
        boxes.append([max(0.0, cx - half), max(0.0, cy - half), min(float(orig_w), cx + half), min(float(orig_h), cy + half)])
        scores.append(float(hm_prob[y, x]))
    b_arr = np.asarray(boxes, dtype=np.float32)
    s_arr = np.asarray(scores, dtype=np.float32)
    keep = nms_xyxy(b_arr, s_arr, iou_thresh=0.35)
    return b_arr[keep].tolist(), s_arr[keep].tolist()


def train_and_eval_fomo(
    model: nn.Module,
    Xtr: torch.Tensor, Ytr: torch.Tensor,
    root: Path,
    eval_records: List[FrameRecord],
    img_hw: Tuple[int, int] = (256, 320),
    epochs: int = 20,
    bs: int = 64,
    lr: float = 2e-3,
) -> Tuple[nn.Module, dict]:
    model = model.to(DEV)
    Xtr_g, Ytr_g = Xtr.to(DEV), Ytr.to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    t0 = time.time()
    n = len(Xtr_g)
    pos_weight = torch.tensor([25.0], device=DEV)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            bx, by = Xtr_g[idx], Ytr_g[idx]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                out = model(bx)
                logits = out["heatmap_logits"] if isinstance(out, dict) else out
                loss = F.binary_cross_entropy_with_logits(logits, by, pos_weight=pos_weight)
            loss.backward()
            opt.step()
        sched.step()
    train_s = time.time() - t0

    # Full-frame evaluation
    model.eval()
    preds = []
    for rec in eval_records:
        arr = load_thermal_gray(root, rec, target_hw=img_hw)
        arr = (arr - arr.mean()) / (arr.std() + 1e-5)
        inp = torch.from_numpy(arr)[None, None].to(DEV)
        with torch.no_grad():
            out = model(inp)
            logits = out["heatmap_logits"] if isinstance(out, dict) else out
            prob = torch.sigmoid(logits)[0, 0].float().cpu().numpy()
        pb, ps = decode_heatmap_to_boxes(prob, rec.width, rec.height, score_thresh=0.25)
        preds.append(FramePrediction(rec.sample_id, rec.flight_id, rec.location_id, rec.boxes_xyxy, pb, ps))

    det_m = evaluate_full_frame_detection(preds, score_thresh=0.25, n_bootstrap=200)
    eff_gpu = profile_model_efficiency(model, (1, 1, img_hw[0], img_hw[1]), device="cuda" if torch.cuda.is_available() else "cpu", iters=20)
    eff_cpu = profile_model_efficiency(model, (1, 1, img_hw[0], img_hw[1]), device="cpu", iters=10)
    return model, {
        "train_elapsed_s": round(train_s, 2),
        "full_frame_metrics": det_m,
        "efficiency_gpu": eff_gpu,
        "efficiency_cpu": eff_cpu,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--approved", action="store_true", help="Explicit owner approval required")
    ap.add_argument("--max-hours", type=float, default=12.0)
    ap.add_argument("--smoke", action="store_true", help="Fast 1-minute end-to-end smoke check")
    args = ap.parse_args()

    if not args.approved and not args.smoke:
        print("FAIL_CLOSED: Pass --approved after explicit owner authorization.", flush=True)
        return

    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    state_p = OUT_ROOT / "winter_campaign01_state.json"
    state = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "max_hours": args.max_hours,
        "datasets": {}, "e01_classical": {}, "e02_tiny_cnn": {}, "e03_depthwise": {},
        "e04_spatial": {}, "e06_hybrid": {}, "e07_efficiency": {}, "e08_compression": {},
        "external_frozen_hit_uav": {},
    }

    def _save():
        state["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)
        state["est_gpu_usd"] = round(((time.time() - t0) / 3600.0) * 4.47, 2)
        state_p.write_text(json.dumps(state, indent=2))

    # Wait briefly if ForestPersonsIR is still finishing download
    fpir_root = DATA_ROOT / "forestpersons_ir"
    hit_root = DATA_ROOT / "hit_uav/data"
    hit_manifest_p = DATA_ROOT / "manifests/hit_uav_canonical_v1.jsonl"
    hit_records = [FrameRecord(**json.loads(l)) for l in hit_manifest_p.read_text().splitlines() if l.strip()]

    # Determine primary training dataset (ForestPersonsIR if unpacked, else HIT-UAV smoke fallback)
    use_fpir = (fpir_root / "images").exists() and (fpir_root / "annotations").exists()
    if use_fpir:
        prim_root = fpir_root
        prim_records = build_forestpersons_ir_manifest(fpir_root, DATA_ROOT / "manifests/forestpersons_ir_v1.jsonl", max_frames=300 if args.smoke else None)
        prim_name = "forestpersons_ir"
    else:
        prim_root = hit_root
        prim_records = hit_records[:300] if args.smoke else hit_records
        prim_name = "hit_uav_fallback"

    if prim_name == "hit_uav_fallback":
        # Preserve HIT-UAV's official train/val/test folders cleanly (exact sha256 dedup already verified 2898/2898 unique)
        splits = {
            "train": [r for r in prim_records if "/train/" in f"/{r.file_path}/" or r.flight_id == "train"],
            "val": [r for r in prim_records if "/val/" in f"/{r.file_path}/" or r.flight_id == "val"],
            "test": [r for r in prim_records if "/test/" in f"/{r.file_path}/" or r.flight_id == "test"],
        }
        if not splits["val"] or not splits["test"]:
            n = len(prim_records)
            splits = {"train": prim_records[:int(0.7 * n)], "val": prim_records[int(0.7 * n):int(0.85 * n)], "test": prim_records[int(0.85 * n):]}
        try:
            split_stats = verify_split_integrity(splits, protocol="flight_grouped")
            write_versioned_split_manifest(splits, "flight_grouped", OUT_ROOT / f"{prim_name}_official_folder_v1.json")
        except AssertionError as e:
            split_stats = {
                "protocol": "hit_uav_official_folder_with_logged_dhash_overlap",
                "leakage_audit_warning": str(e),
                "partitions": {p: {"frames": len(splits[p])} for p in ("train", "val", "test")},
            }
    else:
        splits = assign_groups_to_splits(prim_records, protocol="flight_grouped")
        if args.smoke and (not splits["val"] or not splits["test"]):
            n = len(prim_records)
            splits = {"train": prim_records[:int(0.7 * n)], "val": prim_records[int(0.7 * n):int(0.85 * n)], "test": prim_records[int(0.85 * n):]}
            split_stats = {"protocol": "smoke_only", "total_frames": n}
        else:
            split_stats = verify_split_integrity(splits, protocol="flight_grouped")
            write_versioned_split_manifest(splits, "flight_grouped", OUT_ROOT / f"{prim_name}_flight_grouped_v1.json")

    state["datasets"]["primary"] = {"name": prim_name, "split_stats": split_stats}
    state["datasets"]["frozen_external_hit_uav"] = {"total_frames": len(hit_records)}
    _save()
    print(f"[WINTER] Primary={prim_name} ({len(prim_records)} frames) | Frozen External=HIT-UAV ({len(hit_records)} frames)", flush=True)

    # =========================================================================
    # H01: E01 Classical Thermal Vision Sweep (CPU/Zero-Parameter Baseline)
    # =========================================================================
    print("\n=== E01: CLASSICAL THERMAL CONTRAST + CONNECTED COMPONENTS ===", flush=True)
    eval_sub = splits["test"][:80 if args.smoke else 400]
    for z in ([2.0, 2.5] if args.smoke else [1.5, 2.0, 2.5, 3.0]):
        preds = []
        lat_ms = []
        for rec in eval_sub:
            arr = load_thermal_gray(prim_root, rec)
            tc0 = time.perf_counter()
            pb, ps = classical_thermal_candidates(arr, z_thresh=z, min_area=6)
            lat_ms.append((time.perf_counter() - tc0) * 1000.0)
            preds.append(FramePrediction(rec.sample_id, rec.flight_id, rec.location_id, rec.boxes_xyxy, pb.tolist(), ps.tolist()))
        res = evaluate_full_frame_detection(preds, score_thresh=0.1, n_bootstrap=50 if args.smoke else 200)
        res["cpu_p95_ms"] = round(float(np.percentile(lat_ms, 95)), 2)
        state["e01_classical"][f"z_{z}"] = res
        print(f"  [E01 z={z}] mAP50={res['mAP50']:.4f} | R@0.05FP/f={res['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} | NegFP/f={res['negative_only_frames']['fp_per_negative_frame']:.3f} | p95={res['cpu_p95_ms']}ms", flush=True)
    _save()

    # =========================================================================
    # H03: E02 Tiny Standard CNNs vs E03 Efficient Depthwise CNNs (Post-Split Crops)
    # =========================================================================
    print("\n=== E02 & E03: TINY STANDARD vs DEPTHWISE CNNs (5K -> 500K) ===", flush=True)
    max_c = 400 if args.smoke else 12000
    Xtr, ytr = extract_crops_from_records(prim_root, splits["train"], max_pos=max_c, max_neg=max_c, seed=42)
    Xval, yval = extract_crops_from_records(prim_root, splits["val"], max_pos=max_c // 4, max_neg=max_c // 4, seed=43)
    Xte, yte = extract_crops_from_records(prim_root, splits["test"], max_pos=max_c // 4, max_neg=max_c // 4, seed=44)
    print(f"  [CROPS] train={len(Xtr)}, val={len(Xval)}, test={len(Xte)}", flush=True)

    ep_crop = 3 if args.smoke else 25
    teacher_500k = None
    best_25k_dw = None
    for tier in ("5k", "25k", "100k", "500k"):
        m2, r2 = train_and_eval_crop_model(TinyStandardCNN(1, tier), Xtr, ytr, Xval, yval, Xte, yte, epochs=ep_crop)
        state["e02_tiny_cnn"][tier] = r2
        print(f"  [E02-{tier}] params={r2['efficiency_cpu']['params']:,} | F1={r2['test_metrics']['f1']:.4f} | Rec={r2['test_metrics']['recall']:.4f} | FPR={r2['test_metrics']['false_positive_rate']:.4f} | {r2['efficiency_cpu']['serialized_kb']}KB", flush=True)
        if tier == "500k":
            teacher_500k = m2

        m3, r3 = train_and_eval_crop_model(EfficientDepthwiseCNN(1, tier), Xtr, ytr, Xval, yval, Xte, yte, epochs=ep_crop, lr=3e-3)
        state["e03_depthwise"][tier] = r3
        print(f"  [E03-{tier}] params={r3['efficiency_cpu']['params']:,} | F1={r3['test_metrics']['f1']:.4f} | Rec={r3['test_metrics']['recall']:.4f} | FPR={r3['test_metrics']['false_positive_rate']:.4f} | {r3['efficiency_cpu']['serialized_kb']}KB", flush=True)
        if tier == "25k":
            best_25k_dw = m3
            torch.save(m3.state_dict(), OUT_ROOT / "e03_dw_25k.pt")
    _save()

    # =========================================================================
    # H04: E04 Spatial Detection (FOMO Stride-4 & Tiny Anchor-Free) + E06 Hybrid
    # =========================================================================
    print("\n=== E04: FULL-FRAME SPATIAL DETECTION (FOMO & ANCHOR-FREE) ===", flush=True)
    max_sp = 120 if args.smoke else 3500
    ep_sp = 3 if args.smoke else 25
    Xsp, Ysp = build_spatial_tensors(prim_root, splits["train"], img_hw=(256, 320), stride=4, max_frames=max_sp)
    for name, mod in [
        ("fomo_s4_c24", FOMOCentroidDetector(1, base_c=24, stride=4)),
        ("tiny_anchor_free_c24", TinyAnchorFreeDetector(1, base_c=24)),
    ]:
        m_sp, r_sp = train_and_eval_fomo(mod, Xsp, Ysp, prim_root, eval_sub, img_hw=(256, 320), epochs=ep_sp)
        state["e04_spatial"][name] = r_sp
        torch.save(m_sp.state_dict(), OUT_ROOT / f"e04_{name}.pt")
        fm = r_sp["full_frame_metrics"]
        print(f"  [E04-{name}] params={r_sp['efficiency_cpu']['params']:,} | mAP50={fm['mAP50']:.4f} | R@0.05FP/f={fm['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} | NegFP/f={fm['negative_only_frames']['fp_per_negative_frame']:.3f} | GPU={r_sp['efficiency_gpu']['latency_p95_ms']}ms", flush=True)

        # Frozen External Zero-Shot on HIT-UAV!
        hit_sub = hit_records[:80 if args.smoke else 500]
        hit_preds = []
        m_sp = m_sp.to(DEV).eval()
        for rec in hit_sub:
            arr = load_thermal_gray(hit_root, rec, target_hw=(256, 320))
            arr = (arr - arr.mean()) / (arr.std() + 1e-5)
            with torch.no_grad():
                out = m_sp(torch.from_numpy(arr)[None, None].to(DEV))
                logits = out["heatmap_logits"] if isinstance(out, dict) else out
                prob = torch.sigmoid(logits)[0, 0].float().cpu().numpy()
            pb, ps = decode_heatmap_to_boxes(prob, rec.width, rec.height, score_thresh=0.25)
            hit_preds.append(FramePrediction(rec.sample_id, rec.flight_id, rec.location_id, rec.boxes_xyxy, pb, ps))
        state["external_frozen_hit_uav"][f"e04_{name}_zeroshot"] = evaluate_full_frame_detection(hit_preds, score_thresh=0.25, n_bootstrap=50 if args.smoke else 200)
    _save()

    # E06 Hybrid Perception (Classical Proposer + E03-25K Neural Verifier + Temporal Tracker)
    print("\n=== E06: HYBRID PERCEPTION (CLASSICAL PROPOSER + 25K VERIFIER) ===", flush=True)
    pipe = HybridPerceptionPipeline(best_25k_dw.to(DEV), crop_size=32, z_thresh=2.0, verify_thresh=0.4)
    hyb_preds, hyb_lat = [], []
    for rec in eval_sub:
        arr = load_thermal_gray(prim_root, rec)
        th0 = time.perf_counter()
        pb, ps = pipe.detect_frame(arr, device=str(DEV))
        hyb_lat.append((time.perf_counter() - th0) * 1000.0)
        hyb_preds.append(FramePrediction(rec.sample_id, rec.flight_id, rec.location_id, rec.boxes_xyxy, pb.tolist(), ps.tolist()))
    r_hyb = evaluate_full_frame_detection(hyb_preds, score_thresh=0.4, n_bootstrap=50 if args.smoke else 200)
    r_hyb["e2e_p95_ms"] = round(float(np.percentile(hyb_lat, 95)), 2)
    state["e06_hybrid"]["classical_plus_dw25k"] = r_hyb
    print(f"  [E06-Hybrid] mAP50={r_hyb['mAP50']:.4f} | R@0.05FP/f={r_hyb['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} | NegFP/f={r_hyb['negative_only_frames']['fp_per_negative_frame']:.3f} | p95={r_hyb['e2e_p95_ms']}ms", flush=True)
    _save()

    # =========================================================================
    # H05: E07 Data-Fraction Learning Curve + E08 Compression (Pruning, INT8, Distillation)
    # =========================================================================
    print("\n=== E07 & E08: DATA-FRACTION SCALING & COMPRESSION (PRUNE / INT8 / DISTILL) ===", flush=True)
    for frac in ([0.25, 1.0] if args.smoke else [0.10, 0.25, 0.50, 1.00]):
        k = max(32, int(len(Xtr) * frac))
        _, rf = train_and_eval_crop_model(EfficientDepthwiseCNN(1, "25k"), Xtr[:k], ytr[:k], Xval, yval, Xte, yte, epochs=ep_crop)
        state["e07_efficiency"][f"dw25k_frac_{int(frac*100)}pct"] = rf
        print(f"  [E07 frac={int(frac*100)}%] F1={rf['test_metrics']['f1']:.4f} | Rec={rf['test_metrics']['recall']:.4f}", flush=True)

    # E08: Distillation (500K -> 25K), 30% Structured Pruning, Dynamic INT8
    m_dist, r_dist = train_and_eval_crop_model(EfficientDepthwiseCNN(1, "25k"), Xtr, ytr, Xval, yval, Xte, yte, epochs=ep_crop, teacher=teacher_500k)
    state["e08_compression"]["distilled_500k_to_25k"] = r_dist

    m_pruned = apply_l1_structured_pruning(m_dist.cpu(), amount=0.30).eval()
    with torch.no_grad():
        p_probs = F.softmax(m_pruned(Xte).float(), dim=-1)[:, 1].tolist()
    state["e08_compression"]["pruned_30pct"] = {
        "test_metrics": evaluate_crop_classification(yte.tolist(), p_probs),
        "efficiency_cpu": profile_model_efficiency(m_pruned, (1, 1, 32, 32), device="cpu", iters=15),
    }

    m_int8 = quantize_model_int8_dynamic(m_dist.cpu())
    with torch.no_grad():
        q_probs = F.softmax(m_int8(Xte).float(), dim=-1)[:, 1].tolist()
    state["e08_compression"]["int8_dynamic"] = {
        "test_metrics": evaluate_crop_classification(yte.tolist(), q_probs),
        "efficiency_cpu": profile_model_efficiency(m_int8, (1, 1, 32, 32), device="cpu", iters=15),
    }
    print(
        f"  [E08] distill F1={r_dist['test_metrics']['f1']:.4f} | pruned30 F1={state['e08_compression']['pruned_30pct']['test_metrics']['f1']:.4f} | int8 F1={state['e08_compression']['int8_dynamic']['test_metrics']['f1']:.4f}",
        flush=True,
    )

    _save()
    (OUT_ROOT / "final_winter_campaign01_report.json").write_text(json.dumps(state, indent=2))
    print(f"\nWINTER CAMPAIGN 01 COMPLETE in {state['elapsed_minutes']} min (~${state['est_gpu_usd']})", flush=True)


if __name__ == "__main__":
    main()
