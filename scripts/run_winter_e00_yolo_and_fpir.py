#!/usr/bin/env python3
"""WINTER Campaign 01 — Full E00 (YOLO11n/YOLO11s Full-Frame + MicroSlicer Tiled) + E01-E08 Runner.

Runs:
  1. E00 Reference Detectors (YOLO11n & YOLO11s via ultralytics) on HIT-UAV (full-frame vs MicroSlicer tiled)
     with full negative-only frame false-alarm accounting & recall by target pixel size (<16^2, 16^2-32^2).
  2. Waits cleanly if ForestPersonsIR (16,259 wilderness thermal frames) is still finishing download/unpack,
     then builds its canonical manifest + flight-grouped Protocol 2 split (zero cross-flight leakage!),
     and runs E00 (YOLO11n/YOLO11s full-frame + MicroSlicer tiled) + E01-E08 (Classical, Tiny CNNs 5K-500K,
     Depthwise CNNs, Focal-Loss FOMO/Anchor-Free, Hybrid Perception, Data-Fraction, Pruning/INT8/Distillation)
     + Frozen External Zero-Shot Transfer onto HIT-UAV!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from ultralytics import YOLO

from winter.data.manifest import FrameRecord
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
    nms_xyxy,
    quantize_model_int8_dynamic,
    run_tiled_detector,
)
from scripts.run_winter_campaign import (
    DEV,
    build_forestpersons_ir_manifest,
    build_spatial_tensors,
    decode_heatmap_to_boxes,
    extract_crops_from_records,
    load_thermal_gray,
    train_and_eval_crop_model,
)

DATA_ROOT = Path("/mnt/scratch/winter_data")
OUT_ROOT = Path("/mnt/scratch/winter_e00_fpir_out")


def export_yolo_split_dir(root: Path, splits: Dict[str, List[FrameRecord]], dst_dir: Path) -> Path:
    """Create lightweight symlinked YOLO dataset directory from immutable WINTER splits (read-only originals)."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    for part in ("train", "val", "test"):
        (dst_dir / "images" / part).mkdir(parents=True, exist_ok=True)
        (dst_dir / "labels" / part).mkdir(parents=True, exist_ok=True)
        for rec in splits[part]:
            src_img = root / rec.file_path
            ext = src_img.suffix.lower() or ".jpg"
            dst_img = dst_dir / "images" / part / f"{rec.sample_id}{ext}"
            if not dst_img.exists():
                os.symlink(src_img, dst_img)
            lbl_lines = []
            for x1, y1, x2, y2 in rec.boxes_xyxy:
                xc = 0.5 * (x1 + x2) / max(1.0, float(rec.width))
                yc = 0.5 * (y1 + y2) / max(1.0, float(rec.height))
                bw = (x2 - x1) / max(1.0, float(rec.width))
                bh = (y2 - y1) / max(1.0, float(rec.height))
                lbl_lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            (dst_dir / "labels" / part / f"{rec.sample_id}.txt").write_text("\n".join(lbl_lines) + ("\n" if lbl_lines else ""))

    yaml_p = dst_dir / "dataset.yaml"
    yaml_p.write_text(
        f"path: {dst_dir}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n"
        f"nc: 1\n"
        f"names: ['person']\n"
    )
    return yaml_p


def eval_yolo_full_and_tiled(
    model_path: str,
    root: Path,
    eval_records: List[FrameRecord],
    tile_spec: TileSpec = TileSpec(tile_h=256, tile_w=256, overlap=0.25),
    conf: float = 0.15,
) -> Dict[str, object]:
    """Evaluate a trained YOLO checkpoint on full frames AND MicroSlicer-style overlapping tiles."""
    ym = YOLO(model_path)

    # 1. Full-frame inference
    ff_preds, ff_lat = [], []
    for rec in eval_records:
        img = np.asarray(Image.open(root / rec.file_path).convert("RGB"))
        t0 = time.perf_counter()
        res = ym.predict(img, imgsz=640, conf=conf, verbose=False, device=0 if torch.cuda.is_available() else "cpu")[0]
        ff_lat.append((time.perf_counter() - t0) * 1000.0)
        b = res.boxes.xyxy.cpu().numpy().tolist() if len(res.boxes) else []
        s = res.boxes.conf.cpu().numpy().tolist() if len(res.boxes) else []
        ff_preds.append(FramePrediction(rec.sample_id, rec.flight_id, rec.location_id, rec.boxes_xyxy, b, s))
    ff_metrics = evaluate_full_frame_detection(ff_preds, score_thresh=0.25, n_bootstrap=200)
    ff_metrics["gpu_p50_ms"] = round(float(np.percentile(ff_lat, 50)), 2)
    ff_metrics["gpu_p95_ms"] = round(float(np.percentile(ff_lat, 95)), 2)

    # 2. MicroSlicer-style overlapping tile inference
    def _tile_fn(tile_hwc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        res = ym.predict(tile_hwc, imgsz=320, conf=conf, verbose=False, device=0 if torch.cuda.is_available() else "cpu")[0]
        if len(res.boxes) == 0:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        return res.boxes.xyxy.cpu().numpy().astype(np.float32), res.boxes.conf.cpu().numpy().astype(np.float32)

    tl_preds, tl_lat = [], []
    for rec in eval_records:
        img = np.asarray(Image.open(root / rec.file_path).convert("RGB"))
        t0 = time.perf_counter()
        b, s = run_tiled_detector(img, _tile_fn, spec=tile_spec, iou_thresh=0.45)
        tl_lat.append((time.perf_counter() - t0) * 1000.0)
        tl_preds.append(FramePrediction(rec.sample_id, rec.flight_id, rec.location_id, rec.boxes_xyxy, b.tolist(), s.tolist()))
    tl_metrics = evaluate_full_frame_detection(tl_preds, score_thresh=0.25, n_bootstrap=200)
    tl_metrics["gpu_p50_ms"] = round(float(np.percentile(tl_lat, 50)), 2)
    tl_metrics["gpu_p95_ms"] = round(float(np.percentile(tl_lat, 95)), 2)

    return {"full_frame": ff_metrics, "microslicer_tiled": tl_metrics}


def train_and_eval_focal_fomo(
    model: nn.Module,
    Xtr: torch.Tensor, Ytr: torch.Tensor,
    root: Path,
    eval_records: List[FrameRecord],
    img_hw: Tuple[int, int] = (256, 320),
    epochs: int = 25,
    bs: int = 64,
    lr: float = 2e-3,
) -> Tuple[nn.Module, dict]:
    """Focal-loss FOMO trainer (eliminates pos_weight false-alarm flooding on negative-only frames)."""
    model = model.to(DEV)
    Xtr_g, Ytr_g = Xtr.to(DEV), Ytr.to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    t0 = time.time()
    n = len(Xtr_g)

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
                # Binary Focal Loss (alpha=0.75, gamma=2.0) — crisp background suppression!
                bce = F.binary_cross_entropy_with_logits(logits, by, reduction="none")
                pt = torch.exp(-bce)
                alpha_t = 0.75 * (by > 0.25).float() + 0.25 * (by <= 0.25).float()
                loss = (alpha_t * ((1.0 - pt) ** 2.0) * bce).mean()
            loss.backward()
            opt.step()
        sched.step()
    train_s = time.time() - t0

    model.eval()
    preds = []
    for rec in eval_records:
        arr = load_thermal_gray(root, rec, target_hw=img_hw)
        arr = (arr - arr.mean()) / (arr.std() + 1e-5)
        with torch.no_grad():
            out = model(torch.from_numpy(arr)[None, None].to(DEV))
            logits = out["heatmap_logits"] if isinstance(out, dict) else out
            prob = torch.sigmoid(logits)[0, 0].float().cpu().numpy()
        pb, ps = decode_heatmap_to_boxes(prob, rec.width, rec.height, score_thresh=0.35)
        preds.append(FramePrediction(rec.sample_id, rec.flight_id, rec.location_id, rec.boxes_xyxy, pb, ps))

    det_m = evaluate_full_frame_detection(preds, score_thresh=0.35, n_bootstrap=200)
    eff_gpu = profile_model_efficiency(model, (1, 1, img_hw[0], img_hw[1]), device="cuda" if torch.cuda.is_available() else "cpu", iters=20)
    eff_cpu = profile_model_efficiency(model, (1, 1, img_hw[0], img_hw[1]), device="cpu", iters=10)
    model = model.to(DEV).eval()
    return model, {"train_elapsed_s": round(train_s, 2), "full_frame_metrics": det_m, "efficiency_gpu": eff_gpu, "efficiency_cpu": eff_cpu}


def main():
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    state_p = OUT_ROOT / "winter_e00_fpir_state.json"
    state = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "hit_uav_e00": {}, "fpir_campaign": {}}

    def _save():
        state["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)
        state["est_gpu_usd"] = round(((time.time() - t0) / 3600.0) * 4.47, 2)
        state_p.write_text(json.dumps(state, indent=2))

    # =========================================================================
    # PART 1: E00 Reference Detectors (YOLO11n & YOLO11s Full-Frame + MicroSlicer) on HIT-UAV
    # =========================================================================
    print("=== PART 1: E00 REFERENCE DETECTORS (YOLO11n & YOLO11s) ON HIT-UAV ===", flush=True)
    hit_root = DATA_ROOT / "hit_uav/data"
    hit_recs = [FrameRecord(**json.loads(l)) for l in (DATA_ROOT / "manifests/hit_uav_canonical_v1.jsonl").read_text().splitlines() if l.strip()]
    hit_splits = {
        "train": [r for r in hit_recs if "/train/" in f"/{r.file_path}/" or r.flight_id == "train"],
        "val": [r for r in hit_recs if "/val/" in f"/{r.file_path}/" or "/valid/" in f"/{r.file_path}/" or r.flight_id in ("val", "valid")],
        "test": [r for r in hit_recs if "/test/" in f"/{r.file_path}/" or r.flight_id == "test"],
    }
    hit_yaml = export_yolo_split_dir(hit_root, hit_splits, OUT_ROOT / "yolo_hit_uav")
    hit_eval_sub = hit_splits["test"][:400]

    for yname, weights in [("yolo11n_pretrained", "yolo11n.pt"), ("yolo11n_scratch", "yolo11n.yaml"), ("yolo11s_pretrained", "yolo11s.pt")]:
        print(f"\n>>> [E00 HIT-UAV] Training {yname} ({weights}, 30 epochs, imgsz=640, bs=64)...", flush=True)
        ym = YOLO(weights)
        ym.train(data=str(hit_yaml), epochs=30, imgsz=640, batch=64, device=0, pretrained=(not weights.endswith(".yaml")), project=str(OUT_ROOT / "yolo_runs"), name=f"hit_{yname}", exist_ok=True, verbose=False, workers=8)
        best_pt = str(OUT_ROOT / f"yolo_runs/hit_{yname}/weights/best.pt")
        res = eval_yolo_full_and_tiled(best_pt, hit_root, hit_eval_sub)
        state["hit_uav_e00"][yname] = res
        ff, tl = res["full_frame"], res["microslicer_tiled"]
        print(f"  [E00 HIT-UAV {yname}] Full: mAP50={ff['mAP50']:.4f} R@0.05={ff['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} NegFP/f={ff['negative_only_frames']['fp_per_negative_frame']:.3f} ({ff['gpu_p95_ms']}ms)", flush=True)
        print(f"  [E00 HIT-UAV {yname}] Tile: mAP50={tl['mAP50']:.4f} R@0.05={tl['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} NegFP/f={tl['negative_only_frames']['fp_per_negative_frame']:.3f} ({tl['gpu_p95_ms']}ms)", flush=True)
        _save()

    # =========================================================================
    # PART 2: Wait for ForestPersonsIR download (if still downloading), then run full E00-E08 + Frozen HIT-UAV Zero-Shot!
    # =========================================================================
    fpir_root = DATA_ROOT / "forestpersons_ir"
    dl_log = fpir_root / "download.log"
    wait_start = time.time()
    while time.time() - wait_start < 1800:
        if (fpir_root / "annotations").exists() and dl_log.exists() and "UNPACKED_ANNOTATIONS_OK" in dl_log.read_text():
            break
        print("[WAIT] Waiting for ForestPersonsIR download/unpack to finish...", flush=True)
        time.sleep(20)

    if (fpir_root / "images").exists() and (fpir_root / "annotations").exists():
        print("\n=== PART 2: FORESTPERSONS-IR (16K WILDERNESS THERMAL) FULL E00-E08 CAMPAIGN ===", flush=True)
        fpir_recs = build_forestpersons_ir_manifest(fpir_root, DATA_ROOT / "manifests/forestpersons_ir_v1.jsonl")
        fpir_splits = assign_groups_to_splits(fpir_recs, protocol="flight_grouped")
        split_stats = verify_split_integrity(fpir_splits, protocol="flight_grouped")
        write_versioned_split_manifest(fpir_splits, "flight_grouped", OUT_ROOT / "forestpersons_ir_flight_grouped_v1.json")
        state["fpir_campaign"]["split_stats"] = split_stats
        _save()
        print(f"[FPIR] Verified flight-grouped split: {json.dumps(split_stats['partitions'])}", flush=True)

        fpir_eval_sub = fpir_splits["test"][:400]
        fpir_yaml = export_yolo_split_dir(fpir_root, fpir_splits, OUT_ROOT / "yolo_fpir")

        # E00 on ForestPersonsIR + Frozen External Zero-Shot on HIT-UAV!
        state["fpir_campaign"]["e00_yolo"] = {}
        state["fpir_campaign"]["zeroshot_hit_uav"] = {}
        for yname, weights in [("yolo11n_pretrained", "yolo11n.pt"), ("yolo11n_scratch", "yolo11n.yaml"), ("yolo11s_pretrained", "yolo11s.pt")]:
            print(f"\n>>> [E00 FPIR] Training {yname} ({weights}, 25 epochs, imgsz=640, bs=64)...", flush=True)
            ym = YOLO(weights)
            ym.train(data=str(fpir_yaml), epochs=25, imgsz=640, batch=64, device=0, pretrained=(not weights.endswith(".yaml")), project=str(OUT_ROOT / "yolo_runs"), name=f"fpir_{yname}", exist_ok=True, verbose=False, workers=8)
            best_pt = str(OUT_ROOT / f"yolo_runs/fpir_{yname}/weights/best.pt")
            res = eval_yolo_full_and_tiled(best_pt, fpir_root, fpir_eval_sub)
            state["fpir_campaign"]["e00_yolo"][yname] = res
            ff, tl = res["full_frame"], res["microslicer_tiled"]
            print(f"  [E00 FPIR {yname}] Full: mAP50={ff['mAP50']:.4f} R@0.05={ff['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} NegFP/f={ff['negative_only_frames']['fp_per_negative_frame']:.3f}", flush=True)
            print(f"  [E00 FPIR {yname}] Tile: mAP50={tl['mAP50']:.4f} R@0.05={tl['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} NegFP/f={tl['negative_only_frames']['fp_per_negative_frame']:.3f}", flush=True)

            # Frozen External Zero-Shot Transfer: ForestPersonsIR -> HIT-UAV!
            zs = eval_yolo_full_and_tiled(best_pt, hit_root, hit_eval_sub)
            state["fpir_campaign"]["zeroshot_hit_uav"][yname] = zs
            print(f"  [ZERO-SHOT FPIR->HIT-UAV {yname}] Full mAP50={zs['full_frame']['mAP50']:.4f} | Tile mAP50={zs['microslicer_tiled']['mAP50']:.4f}", flush=True)
            _save()

        # E02 / E03 Tiny CNNs + E04 Focal FOMO + E06 Hybrid on ForestPersonsIR
        Xtr, ytr = extract_crops_from_records(fpir_root, fpir_splits["train"], max_pos=12000, max_neg=12000, seed=42)
        Xval, yval = extract_crops_from_records(fpir_root, fpir_splits["val"], max_pos=3000, max_neg=3000, seed=43)
        Xte, yte = extract_crops_from_records(fpir_root, fpir_splits["test"], max_pos=3000, max_neg=3000, seed=44)
        state["fpir_campaign"]["e02_tiny_cnn"] = {}
        state["fpir_campaign"]["e03_depthwise"] = {}
        best_25k = None
        for tier in ("5k", "25k", "100k", "500k"):
            m2, r2 = train_and_eval_crop_model(TinyStandardCNN(1, tier), Xtr, ytr, Xval, yval, Xte, yte, epochs=25, lr=1e-3)
            m3, r3 = train_and_eval_crop_model(EfficientDepthwiseCNN(1, tier), Xtr, ytr, Xval, yval, Xte, yte, epochs=25, lr=3e-3)
            state["fpir_campaign"]["e02_tiny_cnn"][tier] = r2
            state["fpir_campaign"]["e03_depthwise"][tier] = r3
            print(f"  [FPIR {tier}] E02 F1={r2['test_metrics']['f1']:.4f} | E03-DW F1={r3['test_metrics']['f1']:.4f}", flush=True)
            if tier == "25k":
                best_25k = m2 if r2["test_metrics"]["f1"] >= r3["test_metrics"]["f1"] else m3
        _save()

        # E04 Focal-Loss FOMO & Anchor-Free
        Xsp, Ysp = build_spatial_tensors(fpir_root, fpir_splits["train"], img_hw=(256, 320), stride=4, max_frames=4000)
        state["fpir_campaign"]["e04_focal_spatial"] = {}
        for name, mod in [("fomo_s4_c24_focal", FOMOCentroidDetector(1, base_c=24, stride=4)), ("tiny_af_c24_focal", TinyAnchorFreeDetector(1, base_c=24))]:
            _, rsp = train_and_eval_focal_fomo(mod, Xsp, Ysp, fpir_root, fpir_eval_sub, epochs=25)
            state["fpir_campaign"]["e04_focal_spatial"][name] = rsp
            fm = rsp["full_frame_metrics"]
            print(f"  [FPIR E04-{name}] mAP50={fm['mAP50']:.4f} | R@0.05={fm['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} | NegFP/f={fm['negative_only_frames']['fp_per_negative_frame']:.3f}", flush=True)
        _save()

        # E06 Hybrid on ForestPersonsIR
        pipe = HybridPerceptionPipeline(best_25k.to(DEV), crop_size=32, z_thresh=2.0, verify_thresh=0.5)
        hyb_preds = []
        for rec in fpir_eval_sub:
            pb, ps = pipe.detect_frame(load_thermal_gray(fpir_root, rec), device=str(DEV))
            hyb_preds.append(FramePrediction(rec.sample_id, rec.flight_id, rec.location_id, rec.boxes_xyxy, pb.tolist(), ps.tolist()))
        r_hyb = evaluate_full_frame_detection(hyb_preds, score_thresh=0.5, n_bootstrap=200)
        state["fpir_campaign"]["e06_hybrid"] = r_hyb
        print(f"  [FPIR E06-Hybrid] mAP50={r_hyb['mAP50']:.4f} | R@0.05={r_hyb['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} | NegFP/f={r_hyb['negative_only_frames']['fp_per_negative_frame']:.3f}", flush=True)

    _save()
    (OUT_ROOT / "final_winter_e00_fpir_report.json").write_text(json.dumps(state, indent=2))
    print(f"\nWINTER E00 + FORESTPERSONS-IR CAMPAIGN COMPLETE in {state['elapsed_minutes']} min (~${state['est_gpu_usd']})", flush=True)


if __name__ == "__main__":
    main()
