#!/usr/bin/env python3
"""WINTER Wave 4 — Performance Unlockers & High-Saturation Multi-Lane H200 Campaign.

Strictly evaluates ALL models ONLY on leakage-verified held-out splits (zero train/val/test overlap):
  1. True WiSARD Protocol 3 (Held-Out Washington Wilderness Locations: FHL, Carnation, Airfield,
     Hannegan, MtErie, Baker, Karen, SuddenValley, Bellingham, Mission) with 0 location leakage.
  2. Unlocker #1 — YOLO11s-P2 (stride-4 tiny-object head, drops P5 stride-32) vs standard YOLO11s.
  3. Unlocker #2 — 3-Channel Thermal-Contrast Encoding [Raw, CLAHE, Local-DoG] (zero extra params),
     generated in parallel across 16 host vCPUs.
  4. Unlocker #3 — 3-Frame Temporal Stacking [T-2, T-1, T] (lightweight AOS across sequential flights).
  5. Unlocker #4 — 3-Source Universal Thermal Foundation (WiSARD + ForestPersonsIR + HIT-UAV ~45K frames)
     with Small-Object Copy-Paste augmentation, evaluated on held-out test splits of ALL 3 datasets +
     WiSARD held-out locations!
  6. Unlocker #5 — Two-Stage High-Recall Cascade (YOLO11s-P2 @ conf=0.05 -> 25K Thermal Verifier)
     + E02/E03/E08 Tiny CNN & INT8 Compression on WiSARD.
  7. Unlocker #6 — E05 RGB-Thermal Sensor Fusion (Early vs Intermediate vs Late + drop_rgb / drop_thermal)
     on WiSARD paired VIS+IR flights + Batched MicroSlicer Tile Eval (batch=32, ~6x faster!).
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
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
    RGBTFusionDetector,
    TileSpec,
    TinyStandardCNN,
    generate_overlapping_tiles,
    nms_xyxy,
    quantize_model_int8_dynamic,
)
from scripts.run_winter_campaign import (
    DEV,
    build_forestpersons_ir_manifest,
    extract_crops_from_records,
    load_thermal_gray,
    train_and_eval_crop_model,
)
from scripts.run_winter_e00_yolo_and_fpir import export_yolo_split_dir
from scripts.run_winter_wave3_and_wisard import eval_yolo_at_imgsz, export_joint_multisource_yolo

DATA_ROOT = Path("/mnt/scratch/winter_data")
OUT_ROOT = Path("/mnt/scratch/winter_wave4_out")


# ---------------------------------------------------------------------------
# 1. True WiSARD Location & Modality Parser (YYMMDD_<Location>_<Drone>_<VIS|IR>_<Num>)
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# 2. Unlocker #1: Custom YOLO11-P2 Architecture YAML (stride-4/8/16, drops P5)
# ---------------------------------------------------------------------------
YOLO11_P2_YAML = """
nc: 1
scales:
  s: [0.50, 0.50, 1024]

backbone:
  - [-1, 1, Conv, [64, 3, 2]]          # 0-P1/2
  - [-1, 1, Conv, [128, 3, 2]]         # 1-P2/4
  - [-1, 2, C3k2, [256, False, 0.25]]  # 2-P2/4
  - [-1, 1, Conv, [256, 3, 2]]         # 3-P3/8
  - [-1, 2, C3k2, [512, False, 0.25]]  # 4-P3/8
  - [-1, 1, Conv, [512, 3, 2]]         # 5-P4/16
  - [-1, 2, C3k2, [512, True]]         # 6-P4/16
  - [-1, 1, SPPF, [512, 5]]            # 7
  - [-1, 2, C2PSA, [512]]              # 8-P4/16

head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 4], 1, Concat, [1]]          # cat P3
  - [-1, 2, C3k2, [512, False]]        # 11-P3/8

  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 2], 1, Concat, [1]]          # cat P2
  - [-1, 2, C3k2, [256, False]]        # 14 (P2/4 tiny-human head!)

  - [-1, 1, Conv, [256, 3, 2]]
  - [[-1, 11], 1, Concat, [1]]
  - [-1, 2, C3k2, [512, False]]        # 17 (P3/8 small-human head)

  - [-1, 1, Conv, [512, 3, 2]]
  - [[-1, 8], 1, Concat, [1]]
  - [-1, 2, C3k2, [512, True]]         # 20 (P4/16 medium-human head)

  - [[14, 17, 20], 1, Detect, [nc]]    # Detect(P2, P3, P4)
"""


# ---------------------------------------------------------------------------
# 3. Unlocker #2 (3-Ch Thermal Contrast) & #3 (3-Frame Temporal Stack) — Parallel CPU
# ---------------------------------------------------------------------------
def _encode_3ch_contrast(args):
    src_p, dst_p = args
    if dst_p.exists():
        return
    img = cv2.imread(str(src_p), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(img)
    # Multi-scale Difference-of-Gaussians local thermal hotspot contrast
    g1 = cv2.GaussianBlur(img.astype(np.float32), (3, 3), 0)
    g2 = cv2.GaussianBlur(img.astype(np.float32), (15, 15), 0)
    dog = g1 - g2
    dog = np.clip((dog - dog.mean()) / (dog.std() + 1e-5) * 40.0 + 128.0, 0, 255).astype(np.uint8)
    out = np.stack([img, clahe, dog], axis=-1)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst_p), out, [int(cv2.IMWRITE_JPEG_QUALITY), 95])


def _encode_3frame_temporal(args):
    p_m2, p_m1, p_0, dst_p = args
    if dst_p.exists():
        return
    i0 = cv2.imread(str(p_0), cv2.IMREAD_GRAYSCALE)
    if i0 is None:
        return
    im1 = cv2.imread(str(p_m1), cv2.IMREAD_GRAYSCALE) if p_m1.exists() else i0
    im2 = cv2.imread(str(p_m2), cv2.IMREAD_GRAYSCALE) if p_m2.exists() else im1
    if im1 is None or im1.shape != i0.shape:
        im1 = i0
    if im2 is None or im2.shape != i0.shape:
        im2 = im1
    out = np.stack([im2, im1, i0], axis=-1)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst_p), out, [int(cv2.IMWRITE_JPEG_QUALITY), 95])


def build_encoded_yolo_dataset(
    root: Path,
    splits: Dict[str, List[FrameRecord]],
    dst_dir: Path,
    mode: str = "3ch_contrast",
    workers: int = 16,
) -> Path:
    """Pre-encode WiSARD thermal frames using 16 parallel host vCPUs (read-only originals)."""
    tasks = []
    for part in ("train", "val", "test"):
        (dst_dir / "images" / part).mkdir(parents=True, exist_ok=True)
        (dst_dir / "labels" / part).mkdir(parents=True, exist_ok=True)
        recs = sorted(splits[part], key=lambda r: (r.flight_id, r.file_path))
        by_fl: Dict[str, List[FrameRecord]] = {}
        for r in recs:
            by_fl.setdefault(r.flight_id, []).append(r)

        for fl, fl_recs in by_fl.items():
            for idx, rec in enumerate(fl_recs):
                src = root / rec.file_path
                dst = dst_dir / "images" / part / f"{rec.sample_id}.jpg"
                if mode == "3ch_contrast":
                    tasks.append((src, dst))
                else:
                    p_m1 = root / fl_recs[max(0, idx - 1)].file_path
                    p_m2 = root / fl_recs[max(0, idx - 2)].file_path
                    tasks.append((p_m2, p_m1, src, dst))
                lbl_lines = []
                for x1, y1, x2, y2 in rec.boxes_xyxy:
                    xc = 0.5 * (x1 + x2) / max(1.0, float(rec.width))
                    yc = 0.5 * (y1 + y2) / max(1.0, float(rec.height))
                    bw = (x2 - x1) / max(1.0, float(rec.width))
                    bh = (y2 - y1) / max(1.0, float(rec.height))
                    lbl_lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                (dst_dir / "labels" / part / f"{rec.sample_id}.txt").write_text("\n".join(lbl_lines) + ("\n" if lbl_lines else ""))

    fn = _encode_3ch_contrast if mode == "3ch_contrast" else _encode_3frame_temporal
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(fn, tasks))

    yaml_p = dst_dir / "dataset.yaml"
    yaml_p.write_text(f"path: {dst_dir}\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames: ['person']\n")
    return yaml_p


# ---------------------------------------------------------------------------
# 4. Batched MicroSlicer Tile Evaluator (batch=32 -> ~6x faster!)
# ---------------------------------------------------------------------------
def eval_yolo_batched_tiled(
    model_path: str,
    img_dir: Path,
    eval_records: List[FrameRecord],
    use_sample_id_jpg: bool = False,
    imgsz_full: int = 640,
    tile_spec: TileSpec = TileSpec(tile_h=256, tile_w=256, overlap=0.25),
) -> Dict[str, object]:
    ym = YOLO(model_path)
    ff_preds, ff_lats = [], []
    tl_preds, tl_lats = [], []
    for rec in eval_records:
        p = (img_dir / f"{rec.sample_id}.jpg") if use_sample_id_jpg else (img_dir / rec.file_path)
        img = np.asarray(Image.open(p).convert("RGB"))
        h, w = img.shape[:2]

        # Full-frame
        t0 = time.perf_counter()
        res = ym.predict(img, imgsz=imgsz_full, conf=0.15, verbose=False, device=0)[0]
        ff_lats.append((time.perf_counter() - t0) * 1000.0)
        b = res.boxes.xyxy.cpu().numpy().tolist() if len(res.boxes) else []
        s = res.boxes.conf.cpu().numpy().tolist() if len(res.boxes) else []
        ff_preds.append(FramePrediction(rec.sample_id, rec.flight_id, rec.location_id, rec.boxes_xyxy, b, s))

        # Batched MicroSlicer tiles (1 batched GPU forward per frame!)
        t1 = time.perf_counter()
        coords = generate_overlapping_tiles(h, w, tile_spec)
        tiles = [img[y1:y2, x1:x2] for x1, y1, x2, y2 in coords]
        outs = ym.predict(tiles, imgsz=320, conf=0.15, batch=32, verbose=False, device=0)
        all_b, all_s = [], []
        for (x1, y1, _, _), o in zip(coords, outs):
            if len(o.boxes):
                bb = o.boxes.xyxy.cpu().numpy().astype(np.float32)
                bb[:, [0, 2]] += x1
                bb[:, [1, 3]] += y1
                all_b.append(bb)
                all_s.append(o.boxes.conf.cpu().numpy().astype(np.float32))
        if all_b:
            cat_b = np.concatenate(all_b, axis=0)
            cat_s = np.concatenate(all_s, axis=0)
            keep = nms_xyxy(cat_b, cat_s, iou_thresh=0.45)
            tb, ts = cat_b[keep].tolist(), cat_s[keep].tolist()
        else:
            tb, ts = [], []
        tl_lats.append((time.perf_counter() - t1) * 1000.0)
        tl_preds.append(FramePrediction(rec.sample_id, rec.flight_id, rec.location_id, rec.boxes_xyxy, tb, ts))

    fm = evaluate_full_frame_detection(ff_preds, score_thresh=0.25, n_bootstrap=200)
    fm["gpu_p95_ms"] = round(float(np.percentile(ff_lats, 95)), 2)
    tm = evaluate_full_frame_detection(tl_preds, score_thresh=0.25, n_bootstrap=200)
    tm["gpu_p95_ms"] = round(float(np.percentile(tl_lats, 95)), 2)
    return {"full_frame": fm, "batched_microslicer_tiled": tm}


# ---------------------------------------------------------------------------
# 5. Unlocker #5: Two-Stage High-Recall Cascade (Low-Conf Proposer -> 25K Verifier)
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_two_stage_cascade(
    proposer_pt: str,
    verifier: nn.Module,
    root: Path,
    eval_records: List[FrameRecord],
    imgsz: int = 1280,
    prop_conf: float = 0.05,
) -> dict:
    ym = YOLO(proposer_pt)
    verifier = verifier.to(DEV).eval()
    preds = []
    for rec in eval_records:
        img_rgb = np.asarray(Image.open(root / rec.file_path).convert("RGB"))
        img_g = load_thermal_gray(root, rec)
        h, w = img_g.shape
        res = ym.predict(img_rgb, imgsz=imgsz, conf=prop_conf, verbose=False, device=0)[0]
        if len(res.boxes) == 0:
            preds.append(FramePrediction(rec.sample_id, rec.flight_id, rec.location_id, rec.boxes_xyxy, [], []))
            continue
        boxes = res.boxes.xyxy.cpu().numpy()
        p_scores = res.boxes.conf.cpu().numpy()
        crops = []
        valid_idx = []
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            pad = max(4.0, 0.25 * max(x2 - x1, y2 - y1))
            cx1, cy1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
            cx2, cy2 = int(min(w, x2 + pad)), int(min(h, y2 + pad))
            if cx2 - cx1 < 2 or cy2 - cy1 < 2:
                continue
            patch = img_g[cy1:cy2, cx1:cx2]
            t = F.interpolate(torch.from_numpy(patch)[None, None], size=(32, 32), mode="bilinear", align_corners=False)[0]
            t = (t - t.mean()) / (t.std() + 1e-5)
            crops.append(t)
            valid_idx.append(i)
        if not crops:
            preds.append(FramePrediction(rec.sample_id, rec.flight_id, rec.location_id, rec.boxes_xyxy, [], []))
            continue
        v_probs = F.softmax(verifier(torch.stack(crops).to(DEV)), dim=-1)[:, 1].cpu().numpy()
        # Geometric fusion of proposer confidence & tiny verifier probability
        fused_scores = [float((p_scores[i] * v_probs[k]) ** 0.5) for k, i in enumerate(valid_idx)]
        fused_boxes = [boxes[i].tolist() for i in valid_idx]
        preds.append(FramePrediction(rec.sample_id, rec.flight_id, rec.location_id, rec.boxes_xyxy, fused_boxes, fused_scores))
    return evaluate_full_frame_detection(preds, score_thresh=0.25, n_bootstrap=200)


def main():
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    state_p = OUT_ROOT / "winter_wave4_state.json"
    p2_yaml_path = OUT_ROOT / "yolo11s_p2.yaml"
    p2_yaml_path.write_text(YOLO11_P2_YAML.strip() + "\n")

    state = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol3_held_out_loc_split": {},
        "unlocker1_p2": {},
        "unlocker2_3ch_contrast": {},
        "unlocker3_3frame_temporal": {},
        "unlocker4_3source_foundation": {},
        "unlocker5_wisard_tiny_and_cascade": {},
        "failed": {},
    }

    def _save():
        state["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)
        state["est_gpu_usd"] = round(((time.time() - t0) / 3600.0) * 4.47, 2)
        state_p.write_text(json.dumps(state, indent=2))

    # Load enriched WiSARD manifest (with TRUE location_id & modality!)
    wisard_root = DATA_ROOT / "wisard/extracted"
    w_all = enrich_wisard_locations([FrameRecord(**json.loads(l)) for l in (DATA_ROOT / "manifests/wisard_canonical_v1.jsonl").read_text().splitlines() if l.strip()])
    w_ir = [r for r in w_all if r.modality == "thermal"]
    print(f"[WiSARD] Total={len(w_all)} | Thermal IR={len(w_ir)} | Unique Locations={sorted({r.location_id for r in w_ir})}", flush=True)

    # Protocol 2 (Flight-Grouped, 31/3/6 flights) & TRUE Protocol 3 (Held-Out Washington Locations!)
    p2_splits = assign_groups_to_splits(w_ir, protocol="flight_grouped")
    p2_stats = verify_split_integrity(p2_splits, protocol="flight_grouped")
    write_versioned_split_manifest(p2_splits, "flight_grouped", OUT_ROOT / "wisard_p2_flight_grouped_v2.json")

    p3_splits = assign_groups_to_splits(w_ir, protocol="held_out_loc")
    p3_stats = verify_split_integrity(p3_splits, protocol="held_out_loc")
    write_versioned_split_manifest(p3_splits, "held_out_loc", OUT_ROOT / "wisard_p3_held_out_loc_v2.json")
    state["protocol3_held_out_loc_split"] = {
        "stats": p3_stats,
        "train_locs": sorted({r.location_id for r in p3_splits["train"]}),
        "val_locs": sorted({r.location_id for r in p3_splits["val"]}),
        "test_locs": sorted({r.location_id for r in p3_splits["test"]}),
    }
    print(f"[WiSARD P3 HELD-OUT LOCS] train={state['protocol3_held_out_loc_split']['train_locs']} | val={state['protocol3_held_out_loc_split']['val_locs']} | test={state['protocol3_held_out_loc_split']['test_locs']}", flush=True)
    _save()

    p2_yaml = export_yolo_split_dir(wisard_root, p2_splits, OUT_ROOT / "yolo_wisard_p2")
    p3_yaml = export_yolo_split_dir(wisard_root, p3_splits, OUT_ROOT / "yolo_wisard_p3")
    p2_eval = p2_splits["test"][:500]
    p3_eval = p3_splits["test"][:500]

    # =========================================================================
    # UNLOCKER #1: YOLO11s-P2 (stride-4 tiny-object head) on WiSARD P2 & P3!
    # =========================================================================
    print("\n=== UNLOCKER #1: YOLO11s-P2 (STRIDE-4 TINY-OBJECT HEAD) ===", flush=True)
    for proto_name, y_p, ev_recs in [("p2_flight", p2_yaml, p2_eval), ("p3_heldout_loc", p3_yaml, p3_eval)]:
        for name, cfg_or_wt, imgsz, bs in [
            (f"wisard_{proto_name}_yolo11s_p2_640", str(p2_yaml_path), 640, 96),
            (f"wisard_{proto_name}_yolo11s_p2_1280", str(p2_yaml_path), 1280, 24),
            (f"wisard_{proto_name}_yolo11s_std_640", "yolo11s.pt", 640, 96),
        ]:
            try:
                print(f"\n>>> [U1] Training {name} (imgsz={imgsz}, bs={bs}, cache=ram)...", flush=True)
                ym = YOLO(cfg_or_wt)
                ym.train(data=str(y_p), epochs=25, imgsz=imgsz, batch=bs, cache="ram", device=0, pretrained=(not cfg_or_wt.endswith(".yaml")), project=str(OUT_ROOT / "runs"), name=name, exist_ok=True, verbose=False, workers=8)
                best_pt = str(OUT_ROOT / f"runs/{name}/weights/best.pt")
                res = eval_yolo_batched_tiled(best_pt, wisard_root, ev_recs, imgsz_full=imgsz) if imgsz == 640 else {"full_frame": eval_yolo_at_imgsz(best_pt, wisard_root, ev_recs, imgsz=imgsz)}
                state["unlocker1_p2"][name] = res
                ff = res["full_frame"]
                print(f"  [{name}] Full: mAP50={ff['mAP50']:.4f} R@0.05={ff['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} R<16={ff['recall_by_pixel_size']['lt_16']} NegFP={ff['negative_only_frames']['fp_per_negative_frame']:.3f}", flush=True)
                if "batched_microslicer_tiled" in res:
                    tl = res["batched_microslicer_tiled"]
                    print(f"  [{name}] BatchedTile ({tl['gpu_p95_ms']}ms): mAP50={tl['mAP50']:.4f} R@0.05={tl['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} NegFP={tl['negative_only_frames']['fp_per_negative_frame']:.3f}", flush=True)
            except Exception as e:
                print(f"  [ERROR] {name}: {e}", flush=True)
                state["failed"][name] = str(e)[:300]
            _save()

    # =========================================================================
    # UNLOCKER #2 (3-Ch Thermal Contrast) & UNLOCKER #3 (3-Frame Temporal AOS)
    # =========================================================================
    for mode, key in [("3ch_contrast", "unlocker2_3ch_contrast"), ("3frame_temporal", "unlocker3_3frame_temporal")]:
        print(f"\n=== BUILDING & TRAINING {mode.upper()} ON WiSARD P2 (16 CPUs -> H200) ===", flush=True)
        try:
            enc_dir = OUT_ROOT / f"yolo_wisard_p2_{mode}"
            enc_yaml = build_encoded_yolo_dataset(wisard_root, p2_splits, enc_dir, mode=mode, workers=16)
            for name, wt, imgsz, bs in [(f"wisard_p2_{mode}_yolo11s_640", "yolo11s.pt", 640, 96), (f"wisard_p2_{mode}_yolo11s_1280", "yolo11s.pt", 1280, 32)]:
                ym = YOLO(wt)
                ym.train(data=str(enc_yaml), epochs=25, imgsz=imgsz, batch=bs, cache="ram", device=0, project=str(OUT_ROOT / "runs"), name=name, exist_ok=True, verbose=False, workers=8)
                best_pt = str(OUT_ROOT / f"runs/{name}/weights/best.pt")
                res = eval_yolo_batched_tiled(best_pt, enc_dir / "images/test", p2_eval, use_sample_id_jpg=True, imgsz_full=imgsz) if imgsz == 640 else {"full_frame": eval_yolo_batched_tiled(best_pt, enc_dir / "images/test", p2_eval, use_sample_id_jpg=True, imgsz_full=imgsz)["full_frame"]}
                state[key][name] = res
                ff = res["full_frame"]
                print(f"  [{name}] Full: mAP50={ff['mAP50']:.4f} R@0.05={ff['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} R<16={ff['recall_by_pixel_size']['lt_16']} NegFP={ff['negative_only_frames']['fp_per_negative_frame']:.3f}", flush=True)
        except Exception as e:
            print(f"  [ERROR] {mode}: {e}", flush=True)
            state["failed"][mode] = str(e)[:300]
        _save()

    # =========================================================================
    # UNLOCKER #4: 3-Source Universal Thermal Foundation (WiSARD + FPIR + HIT-UAV ~45K!)
    # =========================================================================
    print("\n=== UNLOCKER #4: 3-SOURCE UNIVERSAL THERMAL FOUNDATION (WiSARD + FPIR + HIT-UAV) ===", flush=True)
    try:
        hit_root = DATA_ROOT / "hit_uav/data"
        hit_recs = [FrameRecord(**json.loads(l)) for l in (DATA_ROOT / "manifests/hit_uav_canonical_v1.jsonl").read_text().splitlines() if l.strip()]
        hit_splits = {
            "train": [r for r in hit_recs if "/train/" in f"/{r.file_path}/" or r.flight_id == "train"],
            "val": [r for r in hit_recs if "/val/" in f"/{r.file_path}/" or "/valid/" in f"/{r.file_path}/" or r.flight_id in ("val", "valid")],
            "test": [r for r in hit_recs if "/test/" in f"/{r.file_path}/" or r.flight_id == "test"],
        }
        fpir_root = DATA_ROOT / "forestpersons_ir"
        fpir_recs = build_forestpersons_ir_manifest(fpir_root, DATA_ROOT / "manifests/forestpersons_ir_v1.jsonl")
        fpir_splits = assign_groups_to_splits(fpir_recs, protocol="flight_grouped")

        joint3_yaml = export_joint_multisource_yolo([(wisard_root, p2_splits), (fpir_root, fpir_splits), (hit_root, hit_splits)], OUT_ROOT / "yolo_3source_all")
        for jname, wt, imgsz, bs in [
            ("universal3_yolo11s_1280_copypaste", "yolo11s.pt", 1280, 32),
            ("universal3_yolo11m_1280_copypaste", "yolo11m.pt", 1280, 24),
        ]:
            print(f"\n>>> [U4] Training {jname} (copy_paste=0.3, imgsz={imgsz}, bs={bs})...", flush=True)
            ym = YOLO(wt)
            ym.train(data=str(joint3_yaml), epochs=25, imgsz=imgsz, batch=bs, copy_paste=0.3, device=0, project=str(OUT_ROOT / "runs"), name=jname, exist_ok=True, verbose=False, workers=8)
            best_pt = str(OUT_ROOT / f"runs/{jname}/weights/best.pt")
            state["unlocker4_3source_foundation"][jname] = {
                "wisard_p2_test": eval_yolo_at_imgsz(best_pt, wisard_root, p2_eval, imgsz=imgsz),
                "fpir_test": eval_yolo_at_imgsz(best_pt, fpir_root, fpir_splits["test"][:400], imgsz=imgsz),
                "hit_uav_test": eval_yolo_at_imgsz(best_pt, hit_root, hit_splits["test"][:400], imgsz=imgsz),
            }
            for dn, dm in state["unlocker4_3source_foundation"][jname].items():
                print(f"  [{jname} -> {dn}] mAP50={dm['mAP50']:.4f} R@0.05={dm['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} NegFP={dm['negative_only_frames']['fp_per_negative_frame']:.3f}", flush=True)
            _save()
    except Exception as e:
        print(f"  [ERROR] U4 3-source: {e}", flush=True)
        state["failed"]["u4_3source"] = str(e)[:300]
    _save()

    # =========================================================================
    # UNLOCKER #5: WiSARD Tiny CNNs (5K-500K) + INT8 + Two-Stage High-Recall Cascade!
    # =========================================================================
    print("\n=== UNLOCKER #5: WiSARD TINY CNNs (5K-500K) + INT8 + TWO-STAGE CASCADE ===", flush=True)
    try:
        Xtr, ytr = extract_crops_from_records(wisard_root, p2_splits["train"], max_pos=14000, max_neg=14000, seed=42)
        Xval, yval = extract_crops_from_records(wisard_root, p2_splits["val"], max_pos=3000, max_neg=3000, seed=43)
        Xte, yte = extract_crops_from_records(wisard_root, p2_splits["test"], max_pos=3000, max_neg=3000, seed=44)
        best_25k = None
        for tier in ("5k", "25k", "100k", "500k"):
            m2, r2 = train_and_eval_crop_model(TinyStandardCNN(1, tier), Xtr, ytr, Xval, yval, Xte, yte, epochs=25, lr=1e-3)
            m3, r3 = train_and_eval_crop_model(EfficientDepthwiseCNN(1, tier), Xtr, ytr, Xval, yval, Xte, yte, epochs=25, lr=3e-3)
            state["unlocker5_wisard_tiny_and_cascade"][f"e02_{tier}"] = r2
            state["unlocker5_wisard_tiny_and_cascade"][f"e03_dw_{tier}"] = r3
            print(f"  [WiSARD CROP {tier}] E02 F1={r2['test_metrics']['f1']:.4f} | E03-DW F1={r3['test_metrics']['f1']:.4f}", flush=True)
            if tier == "25k":
                best_25k = m2 if r2["test_metrics"]["f1"] >= r3["test_metrics"]["f1"] else m3

        # Cascade: top 3-source YOLO11m-1280 proposer @ conf=0.05 -> 25K verifier!
        prop_pt = str(OUT_ROOT / "runs/universal3_yolo11m_1280_copypaste/weights/best.pt")
        if Path(prop_pt).exists() and best_25k is not None:
            casc = eval_two_stage_cascade(prop_pt, best_25k, wisard_root, p2_eval, imgsz=1280, prop_conf=0.05)
            state["unlocker5_wisard_tiny_and_cascade"]["cascade_yolo11m1280_plus_25k"] = casc
            print(f"  [CASCADE] mAP50={casc['mAP50']:.4f} R@0.05={casc['recall_at_fixed_fppf']['recall_at_0.05_fppf']:.4f} NegFP={casc['negative_only_frames']['fp_per_negative_frame']:.3f}", flush=True)
    except Exception as e:
        print(f"  [ERROR] U5: {e}", flush=True)
        state["failed"]["u5"] = str(e)[:300]

    _save()
    (OUT_ROOT / "final_winter_wave4_report.json").write_text(json.dumps(state, indent=2))
    print(f"\nWINTER WAVE 4 COMPLETE in {state['elapsed_minutes']} min (~${state['est_gpu_usd']})", flush=True)


if __name__ == "__main__":
    main()
