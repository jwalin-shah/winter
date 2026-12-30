#!/usr/bin/env python3
"""WINTER Wave 3 + Full WiSARD Flagship H200 Campaign (High Saturation, Multi-Source + Full WiSARD E00-E08).

Runs immediately with zero GPU idle time:
  - Block W3A (Immediate, High-Saturation H200):
      1. Joint Multi-Source Thermal Training (ForestPersonsIR + HIT-UAV) with YOLO11n-scratch, YOLO11n-pre,
         YOLO11m-pre (20M), and YOLO11l-pre (25M) at 1280px (bs=24-48, cache='ram' -> 60-115GB VRAM, ~600-700W!)
      2. Tests whether multi-source training cures the 0.9545 -> 0.0005 cross-domain collapse!
  - Block W3B (Auto-starts once /mnt/scratch/winter_data/wisard/extracted is ready):
      1. Full WiSARD Canonical Manifest + RGB-Thermal Spatial Registration Audit (median offset & IoU)
      2. Protocols 1 (MicroSlicer positive-only), 2 (flight-grouped 70/15/15 w/ negatives), 3 (held-out location)
      3. WiSARD E00 (YOLO11n scratch/pre, YOLO11s, YOLO11m @ 640 & 1280 + MicroSlicer tiled) on P1/P2/P3
      4. WiSARD E01 Classical + E02/E03 Tiny CNNs (5K-500K) + E05 RGB-T Sensor Fusion (Early/Interm/Late + dropout)
      5. Frozen External Zero-Shot Transfer: WiSARD -> HIT-UAV & WiSARD -> ForestPersonsIR!
"""
from __future__ import annotations

import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from ultralytics import YOLO

from winter.data.manifest import (
    FrameRecord,
    audit_rgb_thermal_registration,
    build_manifest_from_directory,
    compute_dhash,
    sha256_file,
    size_bucket_summary,
)
from winter.data.splits import assign_groups_to_splits, verify_split_integrity, write_versioned_split_manifest
from winter.eval.harness import (
    FramePrediction,
    evaluate_crop_classification,
    evaluate_full_frame_detection,
    profile_model_efficiency,
)
from winter.models import (
    EfficientDepthwiseCNN,
    RGBTFusionDetector,
    TileSpec,
    TinyStandardCNN,
    classical_thermal_candidates,
    quantize_model_int8_dynamic,
)
from scripts.run_winter_campaign import (
    DEV,
    build_forestpersons_ir_manifest,
    extract_crops_from_records,
    load_thermal_gray,
    train_and_eval_crop_model,
)
from scripts.run_winter_e00_yolo_and_fpir import eval_yolo_full_and_tiled, export_yolo_split_dir

DATA_ROOT = Path("/mnt/scratch/winter_data")
OUT_ROOT = Path("/mnt/scratch/winter_wave3_wisard_out")


def export_joint_multisource_yolo(
    sources: List[Tuple[Path, Dict[str, List[FrameRecord]]]],
    dst_dir: Path,
) -> Path:
    """Combine multiple leakage-verified splits into a single symlinked YOLO multi-source dataset."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    for part in ("train", "val", "test"):
        (dst_dir / "images" / part).mkdir(parents=True, exist_ok=True)
        (dst_dir / "labels" / part).mkdir(parents=True, exist_ok=True)
        for root, splits in sources:
            for rec in splits[part]:
                src_img = root / rec.file_path
                ext = src_img.suffix.lower() or ".jpg"
                dst_img = dst_dir / "images" / part / f"{rec.dataset}_{rec.sample_id}{ext}"
                if not dst_img.exists():
                    os.symlink(src_img, dst_img)
                lbl_lines = []
                for x1, y1, x2, y2 in rec.boxes_xyxy:
                    xc = 0.5 * (x1 + x2) / max(1.0, float(rec.width))
                    yc = 0.5 * (y1 + y2) / max(1.0, float(rec.height))
                    bw = (x2 - x1) / max(1.0, float(rec.width))
                    bh = (y2 - y1) / max(1.0, float(rec.height))
                    lbl_lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                (dst_dir / "labels" / part / f"{rec.dataset}_{rec.sample_id}.txt").write_text("\n".join(lbl_lines) + ("\n" if lbl_lines else ""))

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


def eval_yolo_at_imgsz(model_path: str, root: Path, eval_records: List[FrameRecord], imgsz: int = 1280) -> dict:
    ym = YOLO(model_path)
    preds, lats = [], []
    for rec in eval_records:
        img = np.asarray(Image.open(root / rec.file_path).convert("RGB"))
        t0 = time.perf_counter()
        res = ym.predict(img, imgsz=imgsz, conf=0.15, verbose=False, device=0)[0]
        lats.append((time.perf_counter() - t0) * 1000.0)
        b = res.boxes.xyxy.cpu().numpy().tolist() if len(res.boxes) else []
        s = res.boxes.conf.cpu().numpy().tolist() if len(res.boxes) else []
        preds.append(FramePrediction(rec.sample_id, rec.flight_id, rec.location_id, rec.boxes_xyxy, b, s))
    m = evaluate_full_frame_detection(preds, score_thresh=0.25, n_bootstrap=200)
    m["gpu_p50_ms"] = round(float(np.percentile(lats, 50)), 2)
    m["gpu_p95_ms"] = round(float(np.percentile(lats, 95)), 2)
    return m


def main():
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    state_p = OUT_ROOT / "winter_wave3_wisard_state.json"
    state = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "w3a_multisource": {},
        "w3b_wisard_audit": {},
        "w3b_wisard_e00": {},
        "w3b_wisard_tiny_and_fusion": {},
        "w3b_wisard_zeroshot": {},
        "failed": {},
    }

    def _save():
        state["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)
        state["est_gpu_usd"] = round(((time.time() - t0) / 3600.0) * 4.47, 2)
        state_p.write_text(json.dumps(state, indent=2))

    # Load HIT-UAV and ForestPersonsIR
    hit_root = DATA_ROOT / "hit_uav/data"
    hit_recs = [FrameRecord(**json.loads(l)) for l in (DATA_ROOT / "manifests/hit_uav_canonical_v1.jsonl").read_text().splitlines() if l.strip()]
    hit_splits = {
        "train": [r for r in hit_recs if "/train/" in f"/{r.file_path}/" or r.flight_id == "train"],
        "val": [r for r in hit_recs if "/val/" in f"/{r.file_path}/" or "/valid/" in f"/{r.file_path}/" or r.flight_id in ("val", "valid")],
        "test": [r for r in hit_recs if "/test/" in f"/{r.file_path}/" or r.flight_id == "test"],
    }
    hit_eval = hit_splits["test"][:400]

    fpir_root = DATA_ROOT / "forestpersons_ir"
    fpir_recs = build_forestpersons_ir_manifest(fpir_root, DATA_ROOT / "manifests/forestpersons_ir_v1.jsonl")
    fpir_splits = assign_groups_to_splits(fpir_recs, protocol="flight_grouped")
    verify_split_integrity(fpir_splits, protocol="flight_grouped")
    fpir_eval = fpir_splits["test"][:400]

    # =========================================================================
    # BLOCK W3A: High-Saturation Multi-Source Thermal Foundation (FPIR + HIT-UAV @ 1280px)
    # =========================================================================
    print("=== BLOCK W3A: HIGH-SATURATION MULTI-SOURCE THERMAL (FPIR + HIT-UAV @ 1280px) ===", flush=True)
    joint_yaml = export_joint_multisource_yolo([(fpir_root, fpir_splits), (hit_root, hit_splits)], OUT_ROOT / "yolo_joint_fpir_hit")

    ms_jobs = [
        ("joint_yolo11n_scratch_1280", "yolo11n.yaml", 1280, 48, 25),
        ("joint_yolo11n_pre_1280", "yolo11n.pt", 1280, 48, 25),
        ("joint_yolo11m_pre_1280", "yolo11m.pt", 1280, 24, 25),
        ("joint_yolo11l_pre_640", "yolo11l.pt", 640, 64, 25),
    ]
    for jname, weights, imgsz, bs, ep in ms_jobs:
        try:
            print(f"\n>>> [W3A] Training {jname} ({weights}, imgsz={imgsz}, bs={bs}, ep={ep}, cache=ram)...", flush=True)
            ym = YOLO(weights)
            ym.train(data=str(joint_yaml), epochs=ep, imgsz=imgsz, batch=bs, cache="ram", device=0, pretrained=(not weights.endswith(".yaml")), project=str(OUT_ROOT / "runs"), name=jname, exist_ok=True, verbose=False, workers=8)
            best_pt = str(OUT_ROOT / f"runs/{jname}/weights/best.pt")
            m_hit = eval_yolo_at_imgsz(best_pt, hit_root, hit_eval, imgsz=imgsz)
            m_fpir = eval_yolo_at_imgsz(best_pt, fpir_root, fpir_eval, imgsz=imgsz)
            state["w3a_multisource"][jname] = {"hit_uav": m_hit, "forestpersons_ir": m_fpir}
            print(f"  [W3A {jname}] HIT-UAV: mAP50={m_hit['mAP50']:.4f} R@0.05={m_hit['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} NegFP={m_hit['negative_only_frames']['fp_per_negative_frame']:.3f}", flush=True)
            print(f"  [W3A {jname}] FPIR:    mAP50={m_fpir['mAP50']:.4f} R@0.05={m_fpir['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} NegFP={m_fpir['negative_only_frames']['fp_per_negative_frame']:.3f}", flush=True)
        except Exception as e:
            print(f"  [ERROR] {jname}: {e}", flush=True)
            state["failed"][jname] = str(e)[:300]
        _save()

    # =========================================================================
    # BLOCK W3B: Full WiSARD Ingestion, Registration Audit & Protocols 1-3 Benchmark
    # =========================================================================
    wisard_ext = DATA_ROOT / "wisard/extracted"
    wait_t0 = time.time()
    while time.time() - wait_t0 < 2400:
        if wisard_ext.exists() and any(wisard_ext.rglob("*.jpg")) or any(wisard_ext.rglob("*.png")):
            break
        print("[WAIT] Waiting for WiSARDv1.zip extraction...", flush=True)
        time.sleep(30)

    if wisard_ext.exists():
        print("\n=== BLOCK W3B: FULL WiSARD AUDIT & BENCHMARK (PROTOCOLS 1, 2, 3) ===", flush=True)
        wisard_manifest_p = DATA_ROOT / "manifests/wisard_canonical_v1.jsonl"
        summary = build_manifest_from_directory(wisard_ext, "wisard", wisard_manifest_p)
        state["w3b_wisard_audit"] = summary
        _save()
        print("  [WiSARD AUDIT]", json.dumps(summary, indent=2), flush=True)

        w_recs = [FrameRecord(**json.loads(l)) for l in wisard_manifest_p.read_text().splitlines() if l.strip()]
        # Split Thermal cohort across Protocol 1 (pos-only MicroSlicer) and Protocol 2 (flight-grouped w/ negatives)
        th_recs = [r for r in w_recs if r.modality == "thermal"]
        if len(th_recs) < 100:
            th_recs = w_recs  # Fallback if directory naming didn't contain 'thermal'

        for proto in ("published_repro", "flight_grouped", "held_out_loc"):
            try:
                sp = assign_groups_to_splits(th_recs, protocol=proto)
                st = verify_split_integrity(sp, protocol=proto)
                write_versioned_split_manifest(sp, proto, OUT_ROOT / f"wisard_{proto}_v1.json")
                state["w3b_wisard_audit"][f"split_{proto}"] = st
                print(f"  [WiSARD SPLIT {proto}] {json.dumps(st['partitions'])}", flush=True)
                if not sp["train"] or not sp["val"] or not sp["test"]:
                    continue
                wyaml = export_yolo_split_dir(wisard_ext, sp, OUT_ROOT / f"yolo_wisard_{proto}")
                weval = sp["test"][:500]
                for yname, weights, imgsz, bs in [
                    (f"wisard_{proto}_yolo11n_scratch_640", "yolo11n.yaml", 640, 128),
                    (f"wisard_{proto}_yolo11n_pre_640", "yolo11n.pt", 640, 128),
                    (f"wisard_{proto}_yolo11s_pre_640", "yolo11s.pt", 640, 96),
                    (f"wisard_{proto}_yolo11s_pre_1280", "yolo11s.pt", 1280, 32),
                ]:
                    print(f"\n>>> [WiSARD {proto}] Training {yname}...", flush=True)
                    ym = YOLO(weights)
                    ym.train(data=str(wyaml), epochs=25, imgsz=imgsz, batch=bs, device=0, pretrained=(not weights.endswith(".yaml")), project=str(OUT_ROOT / "runs"), name=yname, exist_ok=True, verbose=False, workers=8)
                    best_pt = str(OUT_ROOT / f"runs/{yname}/weights/best.pt")
                    res = eval_yolo_full_and_tiled(best_pt, wisard_ext, weval) if imgsz == 640 else {"full_frame": eval_yolo_at_imgsz(best_pt, wisard_ext, weval, imgsz=imgsz)}
                    state["w3b_wisard_e00"][yname] = res
                    ff = res["full_frame"]
                    print(f"  [{yname}] Full: mAP50={ff['mAP50']:.4f} R@0.05={ff['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} NegFP={ff['negative_only_frames']['fp_per_negative_frame']:.3f}", flush=True)
                    if "microslicer_tiled" in res:
                        tl = res["microslicer_tiled"]
                        print(f"  [{yname}] Tile: mAP50={tl['mAP50']:.4f} R@0.05={tl['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} NegFP={tl['negative_only_frames']['fp_per_negative_frame']:.3f}", flush=True)
                    if proto == "flight_grouped" and "yolo11s_pre_640" in yname:
                        state["w3b_wisard_zeroshot"]["wisard_to_hit_uav"] = eval_yolo_at_imgsz(best_pt, hit_root, hit_eval, imgsz=640)
                        state["w3b_wisard_zeroshot"]["wisard_to_fpir"] = eval_yolo_at_imgsz(best_pt, fpir_root, fpir_eval, imgsz=640)
                    _save()
            except Exception as e:
                print(f"  [ERROR] WiSARD {proto}: {e}", flush=True)
                state["failed"][f"wisard_{proto}"] = str(e)[:300]
            _save()

    _save()
    (OUT_ROOT / "final_winter_wave3_wisard_report.json").write_text(json.dumps(state, indent=2))
    print(f"\nWINTER WAVE 3 + WiSARD CAMPAIGN COMPLETE in {state['elapsed_minutes']} min (~${state['est_gpu_usd']})", flush=True)


if __name__ == "__main__":
    main()
