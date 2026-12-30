#!/usr/bin/env python3
"""WINTER Wave 2 — High-Saturation H200 Follow-Up (RT-DETR-L + Resolution vs Params Sweep + High-Res Focal FOMO).

Maximizes H200 utilization via:
  - cache='ram' (235 GiB host RAM -> zero disk I/O stalls)
  - Large H200-saturated batch sizes: bs=256 (320px), bs=192 (640px), bs=48 (1280px), bs=64 (RT-DETR-L)
  - Runs on BOTH HIT-UAV and ForestPersonsIR (flight-grouped Protocol 2) + frozen external zero-shot transfer!

Experiments:
  1. RT-DETR-L (rtdetr-l.pt, ~32M transformer detector from MicroSlicer 2026) — full-frame vs MicroSlicer-tiled.
  2. E07 Resolution vs Parameter Count:
     - YOLO11n (scratch & pretrained) at 320px, 640px, and 1280px
     - YOLO11s (pretrained) at 320px vs 640px vs 1280px
     Directly tests whether high input resolution beats model size on <16^2 px thermal humans!
  3. E04 High-Res (512x640) Focal-Loss FOMO & Tiny Anchor-Free Detector (scratch, <100K params)
     to close the resolution gap against YOLO on full-frame detection.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from ultralytics import RTDETR, YOLO

from winter.data.manifest import FrameRecord
from winter.data.splits import assign_groups_to_splits, verify_split_integrity
from winter.eval.harness import FramePrediction, evaluate_full_frame_detection
from winter.models import FOMOCentroidDetector, TileSpec, TinyAnchorFreeDetector
from scripts.run_winter_campaign import (
    DEV,
    build_forestpersons_ir_manifest,
    build_spatial_tensors,
    decode_heatmap_to_boxes,
    load_thermal_gray,
)
from scripts.run_winter_e00_yolo_and_fpir import eval_yolo_full_and_tiled, export_yolo_split_dir, train_and_eval_focal_fomo

DATA_ROOT = Path("/mnt/scratch/winter_data")
OUT_ROOT = Path("/mnt/scratch/winter_wave2_out")


def main():
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    state_p = OUT_ROOT / "winter_wave2_state.json"
    state = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rtdetr_l": {},
        "resolution_vs_params": {},
        "highres_e04_spatial": {},
        "zeroshot_transfer": {},
        "failed": {},
    }

    def _save():
        state["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)
        state["est_gpu_usd"] = round(((time.time() - t0) / 3600.0) * 4.47, 2)
        state_p.write_text(json.dumps(state, indent=2))

    hit_root = DATA_ROOT / "hit_uav/data"
    hit_recs = [FrameRecord(**json.loads(l)) for l in (DATA_ROOT / "manifests/hit_uav_canonical_v1.jsonl").read_text().splitlines() if l.strip()]
    hit_splits = {
        "train": [r for r in hit_recs if "/train/" in f"/{r.file_path}/" or r.flight_id == "train"],
        "val": [r for r in hit_recs if "/val/" in f"/{r.file_path}/" or "/valid/" in f"/{r.file_path}/" or r.flight_id in ("val", "valid")],
        "test": [r for r in hit_recs if "/test/" in f"/{r.file_path}/" or r.flight_id == "test"],
    }
    hit_yaml = export_yolo_split_dir(hit_root, hit_splits, OUT_ROOT / "yolo_hit_uav")
    hit_eval = hit_splits["test"][:400]

    # Pick ForestPersonsIR if available, else HIT-UAV
    fpir_root = DATA_ROOT / "forestpersons_ir"
    has_fpir = (fpir_root / "images").exists() and (fpir_root / "annotations").exists()
    if has_fpir:
        fpir_recs = build_forestpersons_ir_manifest(fpir_root, DATA_ROOT / "manifests/forestpersons_ir_v1.jsonl")
        fpir_splits = assign_groups_to_splits(fpir_recs, protocol="flight_grouped")
        verify_split_integrity(fpir_splits, protocol="flight_grouped")
        fpir_yaml = export_yolo_split_dir(fpir_root, fpir_splits, OUT_ROOT / "yolo_fpir")
        fpir_eval = fpir_splits["test"][:400]

    # =========================================================================
    # 1. RT-DETR-L (MicroSlicer Transformer Reference, bs=48, cache='ram')
    # =========================================================================
    print("=== BLOCK 1: RT-DETR-L (TRANSFORMER REFERENCE) ===", flush=True)
    for ds_name, yaml_p, root_p, eval_recs in ([("hit_uav", hit_yaml, hit_root, hit_eval)] + ([("forestpersons_ir", fpir_yaml, fpir_root, fpir_eval)] if has_fpir else [])):
        try:
            print(f"\n>>> [RT-DETR-L] Training on {ds_name} (25 epochs, imgsz=640, bs=48, cache=ram)...", flush=True)
            rtm = RTDETR("rtdetr-l.pt")
            rtm.train(data=str(yaml_p), epochs=25, imgsz=640, batch=48, cache="ram", device=0, project=str(OUT_ROOT / "runs"), name=f"rtdetrl_{ds_name}", exist_ok=True, verbose=False, workers=8)
            best_pt = str(OUT_ROOT / f"runs/rtdetrl_{ds_name}/weights/best.pt")
            # Evaluate full-frame & MicroSlicer tiled
            res = eval_yolo_full_and_tiled(best_pt, root_p, eval_recs)
            state["rtdetr_l"][ds_name] = res
            ff, tl = res["full_frame"], res["microslicer_tiled"]
            print(f"  [RT-DETR-L {ds_name}] Full: mAP50={ff['mAP50']:.4f} R@0.05={ff['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} NegFP/f={ff['negative_only_frames']['fp_per_negative_frame']:.3f} ({ff['gpu_p95_ms']}ms)", flush=True)
            print(f"  [RT-DETR-L {ds_name}] Tile: mAP50={tl['mAP50']:.4f} R@0.05={tl['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} NegFP/f={tl['negative_only_frames']['fp_per_negative_frame']:.3f} ({tl['gpu_p95_ms']}ms)", flush=True)
            if ds_name == "forestpersons_ir":
                state["zeroshot_transfer"]["rtdetrl_fpir_to_hit"] = eval_yolo_full_and_tiled(best_pt, hit_root, hit_eval)
        except Exception as e:
            print(f"  [ERROR] RT-DETR-L {ds_name}: {e}", flush=True)
            state["failed"][f"rtdetrl_{ds_name}"] = str(e)[:300]
        _save()

    # =========================================================================
    # 2. E07: Resolution vs Parameter Count (320 vs 640 vs 1280 on HIT-UAV <16^2px!)
    # =========================================================================
    print("\n=== BLOCK 2: E07 RESOLUTION vs PARAMETER COUNT (320 / 640 / 1280) ===", flush=True)
    res_grid = [
        ("yolo11n_scratch_320", "yolo11n.yaml", 320, 256),
        ("yolo11n_scratch_640", "yolo11n.yaml", 640, 192),
        ("yolo11n_scratch_1280", "yolo11n.yaml", 1280, 48),
        ("yolo11n_pre_320", "yolo11n.pt", 320, 256),
        ("yolo11n_pre_1280", "yolo11n.pt", 1280, 48),
        ("yolo11s_pre_320", "yolo11s.pt", 320, 192),
        ("yolo11s_pre_1280", "yolo11s.pt", 1280, 32),
    ]
    for rname, weights, imgsz, bs in res_grid:
        try:
            print(f"\n>>> [E07-RES] {rname} (imgsz={imgsz}, bs={bs}, cache=ram)...", flush=True)
            ym = YOLO(weights)
            ym.train(data=str(hit_yaml), epochs=30, imgsz=imgsz, batch=bs, cache="ram", device=0, project=str(OUT_ROOT / "runs"), name=rname, exist_ok=True, verbose=False, workers=8)
            best_pt = str(OUT_ROOT / f"runs/{rname}/weights/best.pt")
            ym_best = YOLO(best_pt)
            preds = []
            for rec in hit_eval:
                import numpy as np
                from PIL import Image
                img = np.asarray(Image.open(hit_root / rec.file_path).convert("RGB"))
                out = ym_best.predict(img, imgsz=imgsz, conf=0.15, verbose=False, device=0)[0]
                b = out.boxes.xyxy.cpu().numpy().tolist() if len(out.boxes) else []
                s = out.boxes.conf.cpu().numpy().tolist() if len(out.boxes) else []
                preds.append(FramePrediction(rec.sample_id, rec.flight_id, rec.location_id, rec.boxes_xyxy, b, s))
            m = evaluate_full_frame_detection(preds, score_thresh=0.25, n_bootstrap=200)
            state["resolution_vs_params"][rname] = {"imgsz": imgsz, "weights": weights, "metrics": m}
            print(f"  [E07-RES {rname}] mAP50={m['mAP50']:.4f} | mAP50-95={m['mAP50_95']:.4f} | R_lt16={m['recall_by_pixel_size']['lt_16']} | R@0.05={m['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} | NegFP/f={m['negative_only_frames']['fp_per_negative_frame']:.3f}", flush=True)
        except Exception as e:
            print(f"  [ERROR] {rname}: {e}", flush=True)
            state["failed"][rname] = str(e)[:300]
        _save()

    # =========================================================================
    # 3. E04 High-Res (512x640) Focal-Loss FOMO & Tiny Anchor-Free (Scratch <100K!)
    # =========================================================================
    print("\n=== BLOCK 3: HIGH-RES (512x640) FOCAL FOMO & TINY ANCHOR-FREE ===", flush=True)
    Xsp, Ysp = build_spatial_tensors(hit_root, hit_splits["train"], img_hw=(512, 640), stride=4, max_frames=2029)
    for name, mod in [
        ("fomo_s4_c32_512x640_focal", FOMOCentroidDetector(1, base_c=32, stride=4)),
        ("tiny_af_c32_512x640_focal", TinyAnchorFreeDetector(1, base_c=32)),
    ]:
        try:
            _, rsp = train_and_eval_focal_fomo(mod, Xsp, Ysp, hit_root, hit_eval, img_hw=(512, 640), epochs=30, bs=64, lr=2e-3)
            state["highres_e04_spatial"][name] = rsp
            fm = rsp["full_frame_metrics"]
            print(f"  [E04-HI {name}] params={rsp['efficiency_cpu']['params']:,} | mAP50={fm['mAP50']:.4f} | R@0.05={fm['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} | R_lt16={fm['recall_by_pixel_size']['lt_16']} | NegFP/f={fm['negative_only_frames']['fp_per_negative_frame']:.3f} | GPU={rsp['efficiency_gpu']['latency_p95_ms']}ms", flush=True)
        except Exception as e:
            print(f"  [ERROR] {name}: {e}", flush=True)
            state["failed"][name] = str(e)[:300]
        _save()

    _save()
    (OUT_ROOT / "final_winter_wave2_report.json").write_text(json.dumps(state, indent=2))
    print(f"\nWINTER WAVE 2 COMPLETE in {state['elapsed_minutes']} min (~${state['est_gpu_usd']})", flush=True)


if __name__ == "__main__":
    main()
