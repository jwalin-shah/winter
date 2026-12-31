#!/usr/bin/env python3
"""WINTER Overnight GPU Extension V1-V4 — Chained Behind Meta-Unlocked Extension (PID 226237).

Enforces the exact 12.0h / $53.64 overnight wall-clock cutoff (hard deadline 2026-12-31T19:30:00Z,
counted from PID 224258 start at 07:38Z) so the H200 stays productively saturated all night with
zero filler and zero budget overrun:
  V1 (~1.5h): Full-corpus DINOv3-Large FP16 dense embeddings across all 20,407 p2_train+p2_val frames
  V2 (~1.75h): Non-YOLO Transformer Detector (RT-DETR-L in FP32, fixing Wave 5 FP16 NaN) on P2 & P3
  V3 (~1.75h): 3-seed replication (seeds 137, 2025) of winning YOLO11l-P2 Multi-Source+Scale+Contrast
  V4 (~1.5h): 50-epoch Multi-Teacher Distilled Native-Res Dense CNN (ShallowStride2-w48 & SmallStd-w64)
"""
from __future__ import annotations

import datetime
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict

os.environ.setdefault("HF_HOME", "/mnt/scratch/hf_cache")
os.environ.setdefault("TRANSFORMERS_CACHE", "/mnt/scratch/hf_cache/hub")

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path("/mnt/scratch/winter_data")
WISARD_ROOT = DATA_ROOT / "wisard/extracted"
OUT_ROOT = Path("/mnt/scratch/winter_fp4_overnight_out/v1_v4_ext")
ENRICHED_ROOT = Path("/mnt/scratch/winter_wisard_enriched_v1")
P2_YOLO_YAML = Path("/mnt/scratch/winter_wave4_out/yolo_wisard_p2/dataset.yaml")
P3_YOLO_YAML = Path("/mnt/scratch/winter_wave4_out/yolo_wisard_p3/dataset.yaml")
MULTISRC_YOLO_YAML = Path("/mnt/scratch/winter_wave4b_out/yolo_3source_v2/dataset.yaml")

# Hard 12.0h ceiling from PID 224258 start (07:38Z -> 19:30Z with 8m safety buffer)
HARD_DEADLINE_EPOCH = datetime.datetime(2026, 12, 31, 19, 30, 0, tzinfo=datetime.timezone.utc).timestamp()


def _remaining_hours() -> float:
    return (HARD_DEADLINE_EPOCH - time.time()) / 3600.0


def stage_v1_full_corpus_dinov3_embeddings(raw_by_id, p2_doc) -> Dict[str, Any]:
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    ENRICHED_ROOT.mkdir(parents=True, exist_ok=True)
    repo = "facebook/dinov3-vitl16-pretrain-lvd1689m"
    try:
        proc = AutoImageProcessor.from_pretrained(repo)
        model = AutoModel.from_pretrained(repo, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    except Exception:
        repo = "facebook/dinov2-large"
        proc = AutoImageProcessor.from_pretrained(repo)
        model = AutoModel.from_pretrained(repo, torch_dtype=torch.bfloat16, device_map="cuda").eval()

    out = {"repo": repo, "splits": {}}
    for sp in ["train", "val"]:
        sids = p2_doc["splits"][sp]
        t0 = time.time()
        embs = []
        valid_sids = []
        for i in range(0, len(sids), 64):
            chunk = sids[i : i + 64]
            imgs, ok_s = [], []
            for s in chunk:
                p = WISARD_ROOT / raw_by_id[s].file_path
                if p.exists():
                    imgs.append(Image.open(p).convert("RGB"))
                    ok_s.append(s)
            if not imgs:
                continue
            inp = proc(images=imgs, return_tensors="pt").to("cuda")
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o = model(**inp)
                f = o.pooler_output if (hasattr(o, "pooler_output") and o.pooler_output is not None) else o.last_hidden_state[:, 0]
            f = f.float()
            f = f / (f.norm(dim=-1, keepdim=True) + 1e-6)
            embs.append(f.cpu().numpy().astype(np.float16))
            valid_sids.extend(ok_s)
        arr = np.vstack(embs)
        out_npy = ENRICHED_ROOT / f"fullframe_{repo.split('/')[-1]}_p2_{sp}_fp16.npy"
        np.save(out_npy, arr)
        (ENRICHED_ROOT / f"fullframe_{repo.split('/')[-1]}_p2_{sp}_sids.json").write_text(json.dumps(valid_sids))
        out["splits"][sp] = {"n_frames": len(valid_sids), "shape": list(arr.shape), "size_mb": round(out_npy.stat().st_size / (1024 ** 2), 2), "minutes": round((time.time() - t0) / 60.0, 2)}
    del model
    torch.cuda.empty_cache()
    return {"status": "completed", **out}


def stage_v2_rtdetr_fp32_transformer_teacher(raw_by_id, p2_doc) -> Dict[str, Any]:
    from ultralytics import RTDETR
    from scripts.run_winter_wave4b_revised import eval_complete_with_preds

    p2_val = [raw_by_id[s] for s in p2_doc["splits"]["val"]]
    p3_doc = json.loads((REPO_ROOT / "splits/wisard_p3_held_out_loc_v2.json").read_text())
    p3_val = [raw_by_id[s] for s in p3_doc["splits"]["val"]]
    p3_test = [raw_by_id[s] for s in p3_doc["splits"]["test"]]

    res = {}
    for name, dyaml, ev_recs, is_p3 in [
        ("v2_rtdetr_l_fp32_p2_640_ep25", P2_YOLO_YAML, p2_val, False),
        ("v2_rtdetr_l_fp32_p3_640_ep25", P3_YOLO_YAML, p3_val, True),
    ]:
        if _remaining_hours() < 0.75:
            res[name] = {"status": "skipped_deadline"}
            continue
        t0 = time.time()
        m = RTDETR("rtdetr-l.pt")
        # amp=False (strict FP32) fixes Wave 5 FP16 NaN on empty negative frames!
        m.train(
            data=str(dyaml), epochs=25, imgsz=640, batch=24, seed=42, amp=False,
            cache="ram", device=0, workers=8, scale=0.75, hsv_v=0.6, hsv_h=0.0, hsv_s=0.0,
            project=str(OUT_ROOT / "runs"), name=name, exist_ok=True, verbose=False,
        )
        best_pt = str(OUT_ROOT / f"runs/{name}/weights/best.pt")
        vm = eval_complete_with_preds(best_pt, WISARD_ROOT, ev_recs, 640, OUT_ROOT / f"preds/{name}_val.jsonl")
        entry = {"gpu_minutes": round((time.time() - t0) / 60.0, 2), "best_pt": best_pt, "val_mAP50": vm["mAP50"], "val_R_at_0.10": vm["recall_at_fixed_fppf"]["recall_at_0.1_fppf"], "val_NegFP": vm["negative_only_frames"]["fp_per_negative_frame"]}
        if is_p3:
            tm = eval_complete_with_preds(best_pt, WISARD_ROOT, p3_test, 640, OUT_ROOT / f"preds/{name}_mterie_test.jsonl")
            entry["p3_mterie_locked_test_mAP50"] = tm["mAP50"]
        res[name] = entry
    return {"status": "completed", "rtdetr_fp32": res}


def stage_v3_yolo11l_multiseed_replication(raw_by_id, p2_doc) -> Dict[str, Any]:
    from ultralytics import YOLO
    from scripts.run_winter_wave4b_revised import eval_complete_with_preds

    p2_val = [raw_by_id[s] for s in p2_doc["splits"]["val"]]
    base_yaml = (REPO_ROOT / "configs/yolo11s_full_p2.yaml").read_text()
    l_yaml = OUT_ROOT / "yolo11l_full_p2.yaml"
    l_yaml.write_text(re.sub(r"^\s*s:\s*\[.*\]", "  l: [1.00, 1.00, 512]", base_yaml, flags=re.M))

    res = {}
    for sd in (137, 2025):
        if _remaining_hours() < 1.0:
            res[f"seed_{sd}"] = {"status": "skipped_deadline"}
            continue
        name = f"v3_yolo11l_p2_multisrc_sc_seed{sd}"
        t0 = time.time()
        ym = YOLO(str(l_yaml)).load("yolo11l.pt")
        ym.train(
            data=str(MULTISRC_YOLO_YAML), epochs=25, imgsz=1280, batch=32, seed=sd, copy_paste=0.0,
            cache="ram", device=0, workers=8, scale=0.75, hsv_v=0.6, hsv_h=0.0, hsv_s=0.0,
            project=str(OUT_ROOT / "runs"), name=name, exist_ok=True, verbose=False,
        )
        best_pt = str(OUT_ROOT / f"runs/{name}/weights/best.pt")
        vm = eval_complete_with_preds(best_pt, WISARD_ROOT, p2_val, 1280, OUT_ROOT / f"preds/{name}_val.jsonl")
        res[f"seed_{sd}"] = {"gpu_minutes": round((time.time() - t0) / 60.0, 2), "best_pt": best_pt, "val_mAP50": vm["mAP50"], "val_R_at_0.10": vm["recall_at_fixed_fppf"]["recall_at_0.1_fppf"], "val_recall_lt_16": vm["recall_by_pixel_size"]["lt_16"], "val_NegFP": vm["negative_only_frames"]["fp_per_negative_frame"]}
    return {"status": "completed", "replication": res}


def stage_v4_50ep_distilled_native_dense(raw_by_id, p2_doc) -> Dict[str, Any]:
    from ultralytics import YOLO
    from scripts.run_fp3_campaign import _train_dense_detector
    from winter.models.hae_true_arch import ShallowStride2HeatmapDetector, SmallStandardHeatmapDetector

    # Use strongest available YOLO11x-P2 or F1-ArmB as soft box teacher over ALL 16,505 p2_train frames!
    t_ckpt = Path("/mnt/scratch/winter_fp4_overnight_out/meta_unlocked_ext/runs/u7_fixed_yolo11x_p2_multisrc_sc_ep35/weights/best.pt")
    if not t_ckpt.exists():
        t_ckpt = Path("/mnt/scratch/winter_fp3_out/F1_combined_scale_contrast/runs/f1_armB_multisrc_scale_contrast/weights/best.pt")
    ym = YOLO(str(t_ckpt))
    t_boxes = {}
    sids = p2_doc["splits"]["train"]
    paths = [str(WISARD_ROOT / raw_by_id[s].file_path) for s in sids]
    for i in range(0, len(paths), 64):
        preds = ym.predict(paths[i : i + 64], imgsz=1280, conf=0.15, verbose=False)
        for s, pr in zip(sids[i : i + 64], preds):
            if pr.boxes is not None and len(pr.boxes):
                xy = pr.boxes.xyxy.cpu().numpy(); cf = pr.boxes.conf.cpu().numpy()
                t_boxes[s] = [[float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c)] for b, c in zip(xy, cf)]
    del ym

    res = {}
    for tag, cls, ch in [("v4_shallow_s2_w48_50ep_kd", ShallowStride2HeatmapDetector, 48), ("v4_small_std_w64_50ep_kd", SmallStandardHeatmapDetector, 64)]:
        if _remaining_hours() < 0.4:
            res[tag] = {"status": "skipped_deadline"}
            continue
        res[tag] = _train_dense_detector(cls, ch, tag, raw_by_id, p2_doc, OUT_ROOT / "V4_dense_50ep", epochs=50, seed=42, use_opt=True, teacher_boxes_by_sid=t_boxes, smoke=False)
    return {"status": "completed", "teacher_ckpt": str(t_ckpt), "arms": res}


def main() -> None:
    from scripts.run_integrated_campaign import load_wisard_by_id

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    p2_doc = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    raw_by_id = load_wisard_by_id()
    t0 = time.time()
    out_p = OUT_ROOT / "v1_v4_ext_report.json"
    rep: Dict[str, Any] = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "hard_deadline_utc": "2026-12-31T19:30:00Z", "stages": {}, "failed": {}}

    for sname, fn in [
        ("V1_full_corpus_dinov3_embeddings", lambda: stage_v1_full_corpus_dinov3_embeddings(raw_by_id, p2_doc)),
        ("V2_rtdetr_l_fp32_p2_and_p3", lambda: stage_v2_rtdetr_fp32_transformer_teacher(raw_by_id, p2_doc)),
        ("V3_yolo11l_p2_multiseed_replication", lambda: stage_v3_yolo11l_multiseed_replication(raw_by_id, p2_doc)),
        ("V4_50ep_distilled_native_dense", lambda: stage_v4_50ep_distilled_native_dense(raw_by_id, p2_doc)),
    ]:
        if _remaining_hours() < 0.3:
            rep["stages"][sname] = {"status": "skipped_12h_hard_deadline"}
            continue
        print(f"\n=== [OVERNIGHT V1-V4] {sname} (rem={_remaining_hours():.2f}h) ===", flush=True)
        try:
            rep["stages"][sname] = fn()
        except Exception as e:
            rep["failed"][sname] = str(e)[:500]
            print(f"  [FAILED] {sname}: {e}", flush=True)
        rep["elapsed_hours"] = round((time.time() - t0) / 3600.0, 4)
        out_p.write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
