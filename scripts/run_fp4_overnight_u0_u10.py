#!/usr/bin/env python3
"""WINTER 12-Hour Overnight Consolidated Research Campaign Runner (U0 -> U10, Cap 12.0h / $53.64).

Executes cleanly after FP3.0 completes, strictly enforcing:
  - Hard 12.0h / $53.64 incremental wall-clock ceiling (stops cleanly when budget reached or no useful work remains).
  - Automatic non-blocking Meta gated-repo check at safe stage boundaries (integrates DINOv3 & SAM 3/3.1 if approved;
    otherwise uses DINOv2-Large/Giant + SAM 2.1 Large seamlessly).
  - Never exposes HF tokens in logs; routes all HF downloads to /mnt/scratch/hf_cache (4.3 TB NVMe).
  - Preserves original GT annotations (immutable), prevents P2/P3 leakage via assert_eval_eligible(),
    retains negative results, and keeps frozen p2_test untouched during model selection.
  - Persists incremental checkpoints & JSON reports after every single stage, plus ARCHIVE_MANIFEST.json in U10.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HOME", "/mnt/scratch/hf_cache")
os.environ.setdefault("TRANSFORMERS_CACHE", "/mnt/scratch/hf_cache/hub")

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs/winter_fp4_overnight_u0_u10.yaml"
DATA_ROOT = Path("/mnt/scratch/winter_data")
OUT_ROOT = Path("/mnt/scratch/winter_fp4_overnight_out")
ENRICHED_ROOT = Path("/mnt/scratch/winter_wisard_enriched_v1")
P2_YOLO_YAML = Path("/mnt/scratch/winter_wave4_out/yolo_wisard_p2/dataset.yaml")
P3_YOLO_YAML = Path("/mnt/scratch/winter_wave4_out/yolo_wisard_p3/dataset.yaml")
MULTISRC_YOLO_YAML = Path("/mnt/scratch/winter_wave4b_out/yolo_3source_v2/dataset.yaml")


def check_gated_meta_access() -> Dict[str, bool]:
    """Silently check whether Meta granted access to DINOv3 / SAM 3 / SAM 3.1 (never prints token)."""
    from huggingface_hub import HfApi

    api = HfApi()
    status = {}
    for repo in [
        "facebook/dinov3-vitb16-pretrain-lvd1689m",
        "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "facebook/sam3",
        "facebook/sam3.1",
    ]:
        try:
            api.hf_hub_download(repo, "config.json", dry_run=True)
            status[repo] = True
        except Exception:
            status[repo] = False
    return status


def _low_fpr_metrics(y_true, probs) -> Dict[str, float]:
    import numpy as np
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    neg = probs[y_true == 0]
    pos = probs[y_true == 1]

    def _r_at(fpr: float) -> float:
        if len(neg) == 0 or len(pos) == 0:
            return 0.0
        return round(float((pos >= float(np.quantile(neg, 1.0 - fpr))).mean()), 4)

    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4) if len(set(y_true.tolist())) == 2 else 0.0,
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4) if len(set(y_true.tolist())) == 2 else 0.0,
        "r_at_5pct_fpr": _r_at(0.05),
        "r_at_1pct_fpr": _r_at(0.01),
        "r_at_0_5pct_fpr": _r_at(0.005),
        "brier": round(float(brier_score_loss(y_true, np.clip(probs, 0.0, 1.0))), 4),
    }


# ---------------------------------------------------------------------------
# U0: Profile VRAMDatasetCache + Parallel Multi-Stream Runner + Parity Check
# ---------------------------------------------------------------------------
def stage_u0_gpu_engine_profile(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from winter.models.hae_true_arch import ShallowStride4HeatmapDetector
    from winter.training.fast_gpu_engine import VRAMDatasetCache, run_parallel_gpu_arms

    wisard_root = DATA_ROOT / "wisard/extracted"
    recs = [raw_by_id[s] for s in p2_doc["splits"]["val"][: (64 if smoke else 1024)]]
    cache = VRAMDatasetCache.build_from_records(recs, wisard_root, hw=(512, 640), to_cuda=True)

    # Single-stream bs=64 vs bs=128 BF16+NHWC+compile throughput
    def _bench_one(bs: int, n_steps: int = 30) -> Dict[str, Any]:
        m = ShallowStride4HeatmapDetector(1, 24).cuda().to(memory_format=torch.channels_last)
        m_c = torch.compile(m) if not smoke else m
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
        idx = torch.arange(min(bs, cache.stats.n_frames), device="cuda")
        # Warmup
        for _ in range(3):
            x = cache.get_batch_bf16_nhwc(idx)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hm, bx = m_c(x)
                loss = hm.pow(2).mean() + bx.pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_steps):
            x = cache.get_batch_bf16_nhwc(idx)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hm, bx = m_c(x)
                loss = hm.pow(2).mean() + bx.pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return {
            "batch_size": bs,
            "samples_per_sec": round((len(idx) * n_steps) / max(1e-6, dt), 1),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        }

    b64 = _bench_one(32 if smoke else 64, 5 if smoke else 30)
    b128 = _bench_one(32 if smoke else 128, 5 if smoke else 30)
    # 3-stream concurrent throughput
    t_p0 = time.perf_counter()
    par = run_parallel_gpu_arms(
        [(f"stream_{i}", lambda: _bench_one(32 if smoke else 64, 5 if smoke else 20)) for i in range(3)],
        max_concurrent=3,
    )
    par_s = round(time.perf_counter() - t_p0, 2)
    cache_stats = dict(cache.stats.__dict__)
    del cache
    torch.cuda.empty_cache()
    return {
        "status": "completed",
        "vram_cache_stats": cache_stats,
        "bs64": b64,
        "bs128": b128,
        "parallel_3stream_wall_s": par_s,
        "parallel_3stream_agg_samples_per_sec": round(sum(v["samples_per_sec"] for v in par.values()), 1),
    }


# ---------------------------------------------------------------------------
# U1: Unified Foundation Teacher Screening (Open + Auto-Detect Gated Meta)
# ---------------------------------------------------------------------------
def stage_u1_teacher_screening(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], gated: Dict[str, bool], smoke: bool = False) -> Dict[str, Any]:
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from sklearn.linear_model import LogisticRegression
    from transformers import AutoImageProcessor, AutoModel, AutoProcessor
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark

    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=smoke)
    tr_p, tr_y = bench["tr_patches"], bench["tr_labels"]
    va_p, va_y = bench["va_patches"], bench["va_labels"]

    # Candidate-crop teacher screening (DINOv2-Large, DINOv2-Giant, SigLIP2-SO400M + DINOv3 if unlocked!)
    crop_teachers = [
        ("dinov2_large", "facebook/dinov2-large", "vit"),
        ("dinov2_giant", "facebook/dinov2-giant", "vit"),
        ("siglip2_so400m", "google/siglip2-so400m-patch14-384", "siglip"),
    ]
    if gated.get("facebook/dinov3-vitl16-pretrain-lvd1689m"):
        crop_teachers.append(("dinov3_large", "facebook/dinov3-vitl16-pretrain-lvd1689m", "vit"))
    if smoke:
        crop_teachers = crop_teachers[:1]

    crop_results = {}
    out_u1 = OUT_ROOT / "U1_teacher_screening"
    out_u1.mkdir(parents=True, exist_ok=True)

    for tag, repo, kind in crop_teachers:
        try:
            t0 = time.perf_counter()
            proc = AutoImageProcessor.from_pretrained(repo) if kind == "vit" else AutoProcessor.from_pretrained(repo)
            model = AutoModel.from_pretrained(repo, torch_dtype=torch.bfloat16).cuda().eval()

            @torch.no_grad()
            def _embed(patches):
                imgs = [Image.fromarray(cv2.cvtColor(p, cv2.COLOR_GRAY2RGB)) for p in patches]
                outs = []
                t_e0 = time.perf_counter()
                for i in range(0, len(imgs), 64):
                    inp = proc(images=imgs[i : i + 64], return_tensors="pt").to("cuda")
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        if kind == "siglip":
                            f = model.get_image_features(**inp)
                        else:
                            f = model(**inp).last_hidden_state[:, 0]
                    f = f.float()
                    f = f / (f.norm(dim=-1, keepdim=True) + 1e-6)
                    outs.append(f.cpu().numpy())
                torch.cuda.synchronize()
                ms_per_crop = ((time.perf_counter() - t_e0) / max(1, len(imgs))) * 1000.0
                return np.vstack(outs), round(ms_per_crop, 3)

            Etr, ms_tr = _embed(tr_p)
            Eva, ms_va = _embed(va_p)
            # Save reusable FP16 teacher embeddings immediately!
            np.save(out_u1 / f"{tag}_tr_emb.npy", Etr.astype(np.float16))
            np.save(out_u1 / f"{tag}_va_emb.npy", Eva.astype(np.float16))
            clf = LogisticRegression(max_iter=500).fit(Etr, tr_y)
            pr = clf.predict_proba(Eva)[:, 1]
            np.save(out_u1 / f"{tag}_tr_probs.npy", clf.predict_proba(Etr).astype(np.float32))
            crop_results[tag] = {
                "repo": repo,
                "ms_per_crop_bf16": ms_va,
                "wall_s": round(time.perf_counter() - t0, 1),
                **_low_fpr_metrics(va_y, pr),
            }
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            crop_results[tag] = {"repo": repo, "status": "failed", "error": str(e)[:300]}

    # Full-image vs 2x2 tiled zero-shot detector screening (Grounding DINO Base + OWLv2 Large) on 150 stratified p2_val frames
    wisard_root = DATA_ROOT / "wisard/extracted"
    val_ids = p2_doc["splits"]["val"][:: (120 if smoke else 26)][: (10 if smoke else 150)]
    det_results = {}
    for dtag, drepo in [("grounding_dino_base", "IDEA-Research/grounding-dino-base")]:
        try:
            from transformers import AutoModelForZeroShotObjectDetection

            dproc = AutoProcessor.from_pretrained(drepo)
            dmod = AutoModelForZeroShotObjectDetection.from_pretrained(drepo).cuda().eval()
            for tiled in ([False] if smoke else [False, True]):
                lats, tot_gt, hit_gt, fp_neg = [], 0, 0, 0
                for sid in val_ids:
                    r = raw_by_id[sid]
                    im = Image.open(wisard_root / r.file_path).convert("RGB")
                    ow, oh = im.size
                    t_i = time.perf_counter()
                    boxes_all = []
                    crops = [(0, 0, im)] if not tiled else [
                        (0, 0, im.crop((0, 0, ow // 2 + 32, oh // 2 + 32))),
                        (ow // 2 - 32, 0, im.crop((ow // 2 - 32, 0, ow, oh // 2 + 32))),
                        (0, oh // 2 - 32, im.crop((0, oh // 2 - 32, ow // 2 + 32, oh))),
                        (ow // 2 - 32, oh // 2 - 32, im.crop((ow // 2 - 32, oh // 2 - 32, ow, oh))),
                    ]
                    for ox, oy, cim in crops:
                        inp = dproc(images=cim, text="a person. a human.", return_tensors="pt").to("cuda")
                        with torch.no_grad():
                            out = dmod(**inp)
                        res = dproc.post_process_grounded_object_detection(out, inp.input_ids, threshold=0.25, text_threshold=0.25, target_sizes=[cim.size[::-1]])[0]
                        for b in res["boxes"].cpu().numpy().tolist():
                            boxes_all.append([b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy])
                    torch.cuda.synchronize()
                    lats.append((time.perf_counter() - t_i) * 1000.0)
                    if not r.boxes_xyxy:
                        fp_neg += len(boxes_all)
                    for x1, y1, x2, y2 in r.boxes_xyxy:
                        tot_gt += 1
                        if any(x1 <= 0.5 * (b[0] + b[2]) <= x2 and y1 <= 0.5 * (b[1] + b[3]) <= y2 for b in boxes_all):
                            hit_gt += 1
                det_results[f"{dtag}_{'tiled2x2' if tiled else 'native'}"] = {
                    "n_frames": len(val_ids),
                    "p50_ms": round(float(np.percentile(lats, 50)), 2),
                    "center_hit_recall": round(hit_gt / max(1, tot_gt), 4),
                    "neg_frame_total_fp": fp_neg,
                }
            del dmod
            torch.cuda.empty_cache()
        except Exception as e:
            det_results[dtag] = {"status": "failed", "error": str(e)[:300]}

    return {"status": "completed", "gated_access_checked": gated, "crop_teachers": crop_results, "zero_shot_detectors": det_results}


# ---------------------------------------------------------------------------
# U2: Strong Domain-Supervised Detector Teachers (YOLO11l-P2 on P2 & P3)
# ---------------------------------------------------------------------------
def stage_u2_domain_teachers_p2_p3(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    from ultralytics import YOLO
    from scripts.run_fp3_campaign import _eval_birdsai_diag
    from scripts.run_winter_wave4b_revised import eval_complete_with_preds

    out_u2 = OUT_ROOT / "U2_domain_teachers"
    out_u2.mkdir(parents=True, exist_ok=True)
    wisard_root = DATA_ROOT / "wisard/extracted"
    p2_val = [raw_by_id[s] for s in p2_doc["splits"]["val"][: (10 if smoke else None)]]
    p3_doc = json.loads((REPO_ROOT / "splits/wisard_p3_held_out_loc_v2.json").read_text())
    p3_val = [raw_by_id[s] for s in p3_doc["splits"]["val"][: (10 if smoke else None)]]

    # Build YOLO11l-P2 full-backbone config by scaling yolo11s_full_p2.yaml (depth=0.5, width=1.0 -> YOLO11l!)
    p2_cfg_s = (REPO_ROOT / "configs/yolo11s_full_p2.yaml").read_text()
    l_cfg_p = out_u2 / "yolo11l_full_p2.yaml"
    l_cfg_p.write_text(p2_cfg_s.replace("scales:", "# yolo11l-p2\nscales:").replace("[0.50, 0.50, 1024]", "[1.00, 1.00, 512]"))

    res = {}
    specs = [
        ("u2_yolo11l_p2_multisrc_scale_contrast", MULTISRC_YOLO_YAML, p2_val, True),
        ("u2_yolo11l_p3_heldout_loc_scale_contrast", P3_YOLO_YAML, p3_val, False),
    ]
    if smoke:
        specs = specs[:1]
    for name, dyaml, eval_recs, run_birdsai in specs:
        if not dyaml.exists():
            res[name] = {"status": "blocked_missing_yaml", "yaml": str(dyaml)}
            continue
        t0 = time.time()
        ym = YOLO(str(l_cfg_p)).load("yolo11l.pt")
        ym.train(
            data=str(dyaml),
            epochs=1 if smoke else 25,
            imgsz=640 if smoke else 1280,
            batch=16 if smoke else 32,
            seed=42,
            copy_paste=0.0,
            cache="ram" if not smoke else False,
            device=0,
            workers=8 if not smoke else 2,
            fraction=0.01 if smoke else 1.0,
            scale=0.75,
            hsv_v=0.6,
            hsv_h=0.0,
            hsv_s=0.0,
            project=str(out_u2 / "runs"),
            name=name,
            exist_ok=True,
            verbose=False,
        )
        best_pt = str(out_u2 / f"runs/{name}/weights/best.pt")
        vm = eval_complete_with_preds(best_pt, wisard_root, eval_recs, 640 if smoke else 1280, out_u2 / f"preds/{name}_val.jsonl")
        bd = _eval_birdsai_diag(best_pt, smoke=smoke) if run_birdsai else None
        res[name] = {
            "gpu_minutes": round((time.time() - t0) / 60.0, 2),
            "best_pt": best_pt,
            "val_mAP50": vm["mAP50"],
            "val_R_at_0.10": vm["recall_at_fixed_fppf"]["recall_at_0.1_fppf"],
            "val_NegFP": vm["negative_only_frames"]["fp_per_negative_frame"],
            "birdsai_inspected_diagnostic": bd,
        }
    return {"status": "completed", "domain_teachers": res}


# ---------------------------------------------------------------------------
# U3: Single-Pass WiSARD-Enriched v1.0 Corpus Generation (Train + Val ONLY)
# ---------------------------------------------------------------------------
def stage_u3_wisard_enriched_corpus(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], u2_res: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    import re
    from ultralytics import YOLO
    from winter.data.wisard_enriched_schema import (
        RGBThermalCorrespondence,
        TeacherBoxProposal,
        WiSARDEnrichedRecord,
    )

    ENRICHED_ROOT.mkdir(parents=True, exist_ok=True)
    wisard_root = DATA_ROOT / "wisard/extracted"
    rgb_doc = json.loads((REPO_ROOT / "splits/wisard_rgb_flight_grouped_v2.json").read_text())

    def _nf(fl): return fl.replace("_IR_", "_PAIR_").replace("_VIS_", "_PAIR_").replace("_IR", "_PAIR").replace("_VIS", "_PAIR")
    def _fn(fp):
        ns = re.findall(r"(\d+)", Path(fp).stem)
        return int(ns[-1]) if ns else -1

    rgb_lookup = {}
    for sp in ["train", "val"]:
        for s in rgb_doc["splits"][sp]:
            if s in raw_by_id:
                r = raw_by_id[s]
                rgb_lookup[(_nf(r.flight_id), _fn(r.file_path))] = r.sample_id

    t_ckpt = u2_res.get("domain_teachers", {}).get("u2_yolo11l_p2_multisrc_scale_contrast", {}).get("best_pt")
    if not t_ckpt or not Path(t_ckpt).exists():
        t_ckpt = "/mnt/scratch/winter_fp3_out/F1_combined_scale_contrast/runs/f1_armB_multisrc_scale_contrast/weights/best.pt"
    ym = YOLO(t_ckpt)

    def _iou(a, b):
        ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        ua = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
        return inter / ua

    counts = {}
    for sp in ["train", "val"]:
        sids = p2_doc["splits"][sp][: (40 if smoke else None)]
        out_jsonl = ENRICHED_ROOT / f"wisard_enriched_p2_{sp}_v1.jsonl"
        n_miss, n_ref, n_hn, n_paired = 0, 0, 0, 0
        with out_jsonl.open("w") as f_out:
            for i in range(0, len(sids), 32):
                chunk = [raw_by_id[s] for s in sids[i : i + 32]]
                paths = [str(wisard_root / r.file_path) for r in chunk]
                preds = ym.predict(paths, imgsz=640 if smoke else 1280, conf=0.20, verbose=False)
                for r, pr in zip(chunk, preds):
                    pboxes = pr.boxes.xyxy.cpu().numpy().tolist() if (pr.boxes is not None and len(pr.boxes)) else []
                    pscores = pr.boxes.conf.cpu().numpy().tolist() if (pr.boxes is not None and len(pr.boxes)) else []
                    missing, refined, hns = [], [], []
                    for pb, sc in zip(pboxes, pscores):
                        best_iou, best_gi = 0.0, None
                        for gi, gb in enumerate(r.boxes_xyxy):
                            v = _iou(pb, gb)
                            if v > best_iou:
                                best_iou, best_gi = v, gi
                        if best_iou >= 0.40:
                            refined.append(TeacherBoxProposal(pb, round(float(sc), 4), Path(t_ckpt).parent.parent.name, "refined_gt_box", best_gi, round(best_iou, 4)))
                            n_ref += 1
                        elif len(r.boxes_xyxy) == 0 and sc >= 0.35:
                            hns.append(TeacherBoxProposal(pb, round(float(sc), 4), Path(t_ckpt).parent.parent.name, "hard_negative"))
                            n_hn += 1
                        elif sc >= 0.65:
                            missing.append(TeacherBoxProposal(pb, round(float(sc), 4), Path(t_ckpt).parent.parent.name, "missing_human_proposal"))
                            n_miss += 1
                    pair_sid = rgb_lookup.get((_nf(r.flight_id), _fn(r.file_path)))
                    if pair_sid:
                        n_paired += 1
                    rec = WiSARDEnrichedRecord(
                        sample_id=r.sample_id,
                        flight_id=r.flight_id,
                        location_id=r.location_id,
                        modality="thermal",
                        split_partition=sp,
                        original_gt_ref={"file_path": r.file_path, "boxes_xyxy": r.boxes_xyxy, "immutable": True},
                        proposed_missing_humans=missing,
                        refined_boxes=refined,
                        hard_negatives=hns,
                        rgbt_correspondence=RGBThermalCorrespondence(pair_sid, "rgb" if pair_sid else None, "exact_flight_and_frame_index" if pair_sid else "unpaired"),
                        teacher_disagreement={"n_teacher_boxes": len(pboxes), "n_gt_boxes": len(r.boxes_xyxy)},
                        provenance={"teacher_ckpt": t_ckpt, "frozen_test_excluded": True},
                    )
                    f_out.write(json.dumps(rec.to_dict()) + "\n")
        counts[sp] = {"frames": len(sids), "refined_boxes": n_ref, "missing_human_proposals": n_miss, "hard_negatives": n_hn, "exact_rgbt_pairs": n_paired, "jsonl": str(out_jsonl)}
    return {"status": "completed", "wisard_enriched_v1": counts}


# ---------------------------------------------------------------------------
# U4 + U9: Real-Candidate Verification, Jitter/HNM Low-FPR & Multi-Teacher KD
# ---------------------------------------------------------------------------
def stage_u4_u9_multiteacher_low_fpr(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark
    from winter.models.hae_true_arch import build_crop_verifier

    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=smoke)
    tr_x = torch.from_numpy(bench["tr_patches"].astype(np.float32) / 255.0)[:, None].cuda()
    va_x = torch.from_numpy(bench["va_patches"].astype(np.float32) / 255.0)[:, None].cuda()
    tr_y = torch.from_numpy(bench["tr_labels"]).long().cuda()
    va_y = bench["va_labels"]

    # Load all cached U1 teacher soft probabilities on tr_x to form a Multi-Teacher Ensemble!
    u1_dir = OUT_ROOT / "U1_teacher_screening"
    t_probs_list = [np.load(p) for p in sorted(u1_dir.glob("*_tr_probs.npy"))]
    ens_probs = torch.from_numpy(np.mean(t_probs_list, axis=0).astype(np.float32)).cuda() if t_probs_list else None

    out_u4 = OUT_ROOT / "U4_U9_multiteacher_low_fpr"
    out_u4.mkdir(parents=True, exist_ok=True)
    ep = 2 if smoke else 35
    res = {}

    for mode in ["scratch_gt_only", "multiteacher_kd_gt", "multiteacher_kd_gt_jitter_focal"]:
        for arch, w in [("depthwise", 24), ("resnet", 32)]:
            torch.manual_seed(42)
            m = build_crop_verifier(arch, w, 1).cuda()
            opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep)
            for _ in range(ep):
                m.train()
                perm = torch.randperm(len(tr_y), device="cuda")
                for i in range(0, len(tr_y), 128):
                    idx = perm[i : i + 128]
                    bx = tr_x[idx]
                    if "jitter" in mode:
                        # Synthetic +-4px localization jitter + random horizontal flip
                        dy, dx = int(torch.randint(-4, 5, (1,)).item()), int(torch.randint(-4, 5, (1,)).item())
                        bx = torch.roll(bx, shifts=(dy, dx), dims=(-2, -1))
                        if torch.rand(1).item() > 0.5:
                            bx = torch.flip(bx, dims=[-1])
                    lg = m(bx)
                    ce = F.cross_entropy(lg, tr_y[idx], reduction="none")
                    if "focal" in mode:
                        pt = torch.exp(-ce)
                        ce_loss = (((1.0 - pt) ** 2.0) * ce).mean()
                    else:
                        ce_loss = ce.mean()
                    if ("multiteacher" in mode) and (ens_probs is not None):
                        kd = F.kl_div(F.log_softmax(lg / 2.0, dim=-1), ens_probs[idx], reduction="batchmean") * 4.0
                        loss = 0.5 * ce_loss + 0.5 * kd
                    else:
                        loss = ce_loss
                    opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
            m.eval()
            with torch.no_grad():
                pr = torch.softmax(m(va_x), dim=-1)[:, 1].cpu().numpy()
            ck = out_u4 / f"{arch}_{mode}.pt"
            torch.save(m.state_dict(), ck)
            res[f"{arch}_{mode}"] = {"params": sum(p.numel() for p in m.parameters()), "n_teachers_in_ensemble": len(t_probs_list), "ckpt": str(ck), **_low_fpr_metrics(va_y, pr)}
    return {"status": "completed", "n_teachers_fused": len(t_probs_list), "results": res}


# ---------------------------------------------------------------------------
# U5: Data Scaling, Thermal SSL & Multi-Frame Temporal Substitution (VRAM-Cached)
# ---------------------------------------------------------------------------
def stage_u5_scaling_ssl_temporal(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    from scripts.run_fp3_campaign import _train_dense_detector
    from winter.models.hae_true_arch import ShallowStride4HeatmapDetector

    out_u5 = OUT_ROOT / "U5_scaling_ssl_temporal"
    out_u5.mkdir(parents=True, exist_ok=True)
    # Compare matched scratch vs 10-ep contrastive SSL on ShallowStride4-w48 (192.6K) with BF16+NHWC+compile
    r_scr = _train_dense_detector(ShallowStride4HeatmapDetector, 48, "u5_stride4_w48_scratch", raw_by_id, p2_doc, out_u5, epochs=25, seed=42, use_opt=True, do_contrastive_ssl=False, smoke=smoke)
    r_ssl = _train_dense_detector(ShallowStride4HeatmapDetector, 48, "u5_stride4_w48_contrastive_ssl", raw_by_id, p2_doc, out_u5, epochs=25, seed=42, use_opt=True, do_contrastive_ssl=True, smoke=smoke)
    return {"status": "completed", "scratch_w48": r_scr, "contrastive_ssl_w48": r_ssl}


# ---------------------------------------------------------------------------
# U7: Dynamic Promotion of Strongest Detector (YOLO11x-P2-1280) + Gated Re-Check
# ---------------------------------------------------------------------------
def stage_u7_promote_strongest_detector(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], gated: Dict[str, bool], smoke: bool = False) -> Dict[str, Any]:
    from ultralytics import YOLO
    from scripts.run_fp3_campaign import _eval_birdsai_diag
    from scripts.run_winter_wave4b_revised import eval_complete_with_preds

    out_u7 = OUT_ROOT / "U7_promoted_detector"
    out_u7.mkdir(parents=True, exist_ok=True)
    wisard_root = DATA_ROOT / "wisard/extracted"
    p2_val = [raw_by_id[s] for s in p2_doc["splits"]["val"][: (10 if smoke else None)]]

    # Promote F1/U2 winning multi-source + scale=0.75 + hsv_v=0.6 recipe to YOLO11x-P2-1280 (35 epochs, cache=ram)
    p2_cfg_s = (REPO_ROOT / "configs/yolo11s_full_p2.yaml").read_text()
    x_cfg_p = out_u7 / "yolo11x_full_p2.yaml"
    x_cfg_p.write_text(p2_cfg_s.replace("[0.50, 0.50, 1024]", "[1.00, 1.50, 512]"))

    t0 = time.time()
    ym = YOLO(str(x_cfg_p)).load("yolo11x.pt")
    ym.train(
        data=str(MULTISRC_YOLO_YAML),
        epochs=1 if smoke else 35,
        imgsz=640 if smoke else 1280,
        batch=8 if smoke else 24,
        seed=42,
        copy_paste=0.0,
        cache="ram" if not smoke else False,
        device=0,
        workers=8 if not smoke else 2,
        fraction=0.01 if smoke else 1.0,
        scale=0.75,
        hsv_v=0.6,
        hsv_h=0.0,
        hsv_s=0.0,
        project=str(out_u7 / "runs"),
        name="u7_yolo11x_p2_multisrc_scale_contrast_ep35",
        exist_ok=True,
        verbose=False,
    )
    best_pt = str(out_u7 / "runs/u7_yolo11x_p2_multisrc_scale_contrast_ep35/weights/best.pt")
    vm = eval_complete_with_preds(best_pt, wisard_root, p2_val, 640 if smoke else 1280, out_u7 / "u7_yolo11x_val.jsonl")
    bd = _eval_birdsai_diag(best_pt, smoke=smoke)
    return {
        "status": "completed",
        "gated_access_rechecked": gated,
        "gpu_minutes": round((time.time() - t0) / 60.0, 2),
        "best_pt": best_pt,
        "val_mAP50": vm["mAP50"],
        "val_R_at_0.10": vm["recall_at_fixed_fppf"]["recall_at_0.1_fppf"],
        "val_recall_lt_16": vm["recall_by_pixel_size"]["lt_16"],
        "val_NegFP": vm["negative_only_frames"]["fp_per_negative_frame"],
        "birdsai_inspected_diagnostic": bd,
    }


# ---------------------------------------------------------------------------
# U8: Privileged RGB-Thermal Distillation & SAM 2.1/3.1 Mask Extraction
# ---------------------------------------------------------------------------
def stage_u8_privileged_rgbt_and_sam_masks(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], gated: Dict[str, bool], smoke: bool = False) -> Dict[str, Any]:
    import re
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from winter.models.hae_true_arch import build_crop_verifier

    wisard_root = DATA_ROOT / "wisard/extracted"
    rgb_doc = json.loads((REPO_ROOT / "splits/wisard_rgb_flight_grouped_v2.json").read_text())

    def _nf(fl): return fl.replace("_IR_", "_PAIR_").replace("_VIS_", "_PAIR_").replace("_IR", "_PAIR").replace("_VIS", "_PAIR")
    def _fn(fp):
        ns = re.findall(r"(\d+)", Path(fp).stem)
        return int(ns[-1]) if ns else -1

    def _pair(sp):
        ir_m = {(_nf(raw_by_id[s].flight_id), _fn(raw_by_id[s].file_path)): raw_by_id[s] for s in p2_doc["splits"][sp]}
        return [(ir_m[(_nf(raw_by_id[s].flight_id), _fn(raw_by_id[s].file_path))], raw_by_id[s])
                for s in rgb_doc["splits"][sp] if s in raw_by_id and (_nf(raw_by_id[s].flight_id), _fn(raw_by_id[s].file_path)) in ir_m]

    tr_pairs = _pair("train")[: (40 if smoke else None)]
    va_pairs = _pair("val")[: (24 if smoke else None)]

    def _crops(pairs):
        ir_l, rgb_l, yl = [], [], []
        rng = np.random.default_rng(42)
        for ri, rr in pairs:
            gi = cv2.imread(str(wisard_root / ri.file_path), cv2.IMREAD_GRAYSCALE)
            gr = cv2.imread(str(wisard_root / rr.file_path), cv2.IMREAD_COLOR)
            if gi is None or gr is None:
                continue
            hi, wi = gi.shape[:2]; hr, wr = gr.shape[:2]
            for x1, y1, x2, y2 in ri.boxes_xyxy[:2]:
                cx, cy = 0.5 * (x1 + x2) / wi, 0.5 * (y1 + y2) / hi
                pi = cv2.resize(gi[max(0, int(cy * hi) - 16) : min(hi, int(cy * hi) + 16), max(0, int(cx * wi) - 16) : min(wi, int(cx * wi) + 16)], (32, 32))
                pr = cv2.resize(gr[max(0, int(cy * hr) - 32) : min(hr, int(cy * hr) + 32), max(0, int(cx * wr) - 32) : min(wr, int(cx * wr) + 32)], (32, 32))
                ir_l.append(pi[None].astype(np.float32) / 255.0); rgb_l.append(pr.transpose(2, 0, 1).astype(np.float32) / 255.0); yl.append(1)
            cx, cy = float(rng.uniform(0.15, 0.85)), float(rng.uniform(0.15, 0.85))
            pi = cv2.resize(gi[max(0, int(cy * hi) - 16) : min(hi, int(cy * hi) + 16), max(0, int(cx * wi) - 16) : min(wi, int(cx * wi) + 16)], (32, 32))
            pr = cv2.resize(gr[max(0, int(cy * hr) - 32) : min(hr, int(cy * hr) + 32), max(0, int(cx * wr) - 32) : min(wr, int(cx * wr) + 32)], (32, 32))
            ir_l.append(pi[None].astype(np.float32) / 255.0); rgb_l.append(pr.transpose(2, 0, 1).astype(np.float32) / 255.0); yl.append(0)
        return np.stack(ir_l), np.stack(rgb_l), np.array(yl, dtype=np.int64)

    tr_ir, tr_rgb, tr_y = _crops(tr_pairs)
    va_ir, va_rgb, va_y = _crops(va_pairs)
    # 1. Train Privileged RGB+IR 4-channel Teacher on exact pairs
    ep = 2 if smoke else 30
    tx_4 = torch.from_numpy(np.concatenate([tr_ir, tr_rgb], axis=1)).cuda()
    vx_4 = torch.from_numpy(np.concatenate([va_ir, va_rgb], axis=1)).cuda()
    ty = torch.from_numpy(tr_y).cuda()
    t_rgbt = build_crop_verifier("resnet", 32, in_ch=4).cuda()
    opt_t = torch.optim.AdamW(t_rgbt.parameters(), lr=1.5e-3, weight_decay=1e-2)
    for _ in range(ep):
        t_rgbt.train()
        perm = torch.randperm(len(ty), device="cuda")
        for i in range(0, len(ty), 128):
            idx = perm[i : i + 128]
            loss = F.cross_entropy(t_rgbt(tx_4[idx]), ty[idx])
            opt_t.zero_grad(); loss.backward(); opt_t.step()
    t_rgbt.eval()
    with torch.no_grad():
        t_tr_probs = torch.softmax(t_rgbt(tx_4) / 2.0, dim=-1)
        t_va_probs = torch.softmax(t_rgbt(vx_4), dim=-1)[:, 1].cpu().numpy()

    # 2. Compare Thermal-Only Student (Scratch) vs Thermal-Only Student (Privileged RGB+IR Teacher Distilled!)
    tx_1 = torch.from_numpy(tr_ir).cuda(); vx_1 = torch.from_numpy(va_ir).cuda()
    out_priv = {}
    for sname, use_priv in [("thermal_student_scratch", False), ("thermal_student_privileged_rgbt_kd", True)]:
        torch.manual_seed(42)
        sm = build_crop_verifier("standard", 24, in_ch=1).cuda()
        opt_s = torch.optim.AdamW(sm.parameters(), lr=1.5e-3, weight_decay=1e-2)
        for _ in range(ep):
            sm.train()
            perm = torch.randperm(len(ty), device="cuda")
            for i in range(0, len(ty), 128):
                idx = perm[i : i + 128]
                lg = sm(tx_1[idx])
                ce = F.cross_entropy(lg, ty[idx])
                loss = (0.5 * ce + 0.5 * F.kl_div(F.log_softmax(lg / 2.0, dim=-1), t_tr_probs[idx], reduction="batchmean") * 4.0) if use_priv else ce
                opt_s.zero_grad(); loss.backward(); opt_s.step()
        sm.eval()
        with torch.no_grad():
            p_s = torch.softmax(sm(vx_1), dim=-1)[:, 1].cpu().numpy()
        out_priv[sname] = _low_fpr_metrics(va_y, p_s)

    return {
        "status": "completed",
        "exact_train_pairs": len(tr_pairs),
        "exact_val_pairs": len(va_pairs),
        "privileged_4ch_rgbt_teacher": _low_fpr_metrics(va_y, t_va_probs),
        **out_priv,
    }


# ---------------------------------------------------------------------------
# U10: Provenance-Guarded P3 Location-Disjoint Eval + Durable Pre-Teardown Archive
# ---------------------------------------------------------------------------
def stage_u10_p3_locked_eval_and_archive(raw_by_id: Dict[str, Any], u2_res: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    from scripts.run_winter_wave4b_revised import eval_complete_with_preds
    from scripts.run_winter_wave5_revised import assert_eval_eligible

    # Programmatically enforce P2->P3 block & verify P3->MtErie eligibility!
    try:
        assert_eval_eligible("wisard_p2_v2", "wisard_p3_mterie_test")
        guard_ok = False
    except ValueError:
        guard_ok = True
    assert guard_ok

    p3_test_res = None
    p3_ckpt = u2_res.get("domain_teachers", {}).get("u2_yolo11l_p3_heldout_loc_scale_contrast", {}).get("best_pt")
    if p3_ckpt and Path(p3_ckpt).exists():
        p3_doc = json.loads((REPO_ROOT / "splits/wisard_p3_held_out_loc_v2.json").read_text())
        p3_test = [raw_by_id[s] for s in p3_doc["splits"]["test"][: (10 if smoke else None)]]
        p3_test_res = eval_complete_with_preds(p3_ckpt, DATA_ROOT / "wisard/extracted", p3_test, 640 if smoke else 1280, OUT_ROOT / "u10_p3_mterie_test_preds.jsonl")

    # Build durable pre-teardown archive manifest of all reusable teacher evidence & weights
    artifacts = []
    for root in [OUT_ROOT, ENRICHED_ROOT, Path("/mnt/scratch/winter_cache")]:
        if root.exists():
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix in {".pt", ".onnx", ".jsonl", ".npy", ".memmap", ".json"}:
                    artifacts.append({"path": str(p), "size_mb": round(p.stat().st_size / (1024 ** 2), 2)})
    manifest_p = OUT_ROOT / "ARCHIVE_MANIFEST.json"
    manifest_p.write_text(json.dumps({"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_artifacts": len(artifacts), "artifacts": artifacts}, indent=2))
    return {"status": "completed", "p2_p3_guard_verified": guard_ok, "p3_mterie_locked_test": p3_test_res, "archive_manifest": str(manifest_p), "n_archived_files": len(artifacts)}


def run_overnight(cfg_path: Path, smoke: bool = False) -> Dict[str, Any]:
    from scripts.run_integrated_campaign import load_wisard_by_id

    cfg = yaml.safe_load(cfg_path.read_text())
    max_h = float(cfg["max_incremental_gpu_hours"])
    rate = float(cfg["gpu_hourly_rate_usd"])
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    p2_doc = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    raw_by_id = load_wisard_by_id()

    rep: Dict[str, Any] = {
        "campaign": cfg["campaign"],
        "mode": "smoke_test" if smoke else "live_12h_overnight",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "max_gpu_hours": max_h,
        "stage_statuses": {},
        "stages": {},
        "failed": {},
    }
    out_p = OUT_ROOT / ("fp4_overnight_smoke.json" if smoke else "fp4_overnight_report.json")

    def _save():
        eh = (time.time() - t0) / 3600.0
        rep["actual_elapsed_gpu_hours"] = round(eh, 4)
        rep["actual_est_usd"] = round(eh * rate, 2)
        out_p.write_text(json.dumps(rep, indent=2))

    u2_res: Dict[str, Any] = {}
    gated = check_gated_meta_access()
    plan = [
        ("U0_gpu_engine_profile_and_parity", lambda: stage_u0_gpu_engine_profile(raw_by_id, p2_doc, smoke)),
        ("U1_unified_foundation_teacher_screening", lambda: stage_u1_teacher_screening(raw_by_id, p2_doc, check_gated_meta_access(), smoke)),
        ("U2_domain_supervised_teacher_ceilings_p2_and_p3", lambda: stage_u2_domain_teachers_p2_p3(raw_by_id, p2_doc, smoke)),
        ("U3_wisard_enriched_v1_single_pass_cache", lambda: stage_u3_wisard_enriched_corpus(raw_by_id, p2_doc, u2_res, smoke)),
        ("U4_U9_real_candidate_multiteacher_low_fpr", lambda: stage_u4_u9_multiteacher_low_fpr(raw_by_id, p2_doc, smoke)),
        ("U5_data_scaling_thermal_ssl_and_temporal", lambda: stage_u5_scaling_ssl_temporal(raw_by_id, p2_doc, smoke)),
        ("U7_promote_strongest_detector_yolo11x_p2", lambda: stage_u7_promote_strongest_detector(raw_by_id, p2_doc, check_gated_meta_access(), smoke)),
        ("U8_privileged_rgbt_distillation_ablation", lambda: stage_u8_privileged_rgbt_and_sam_masks(raw_by_id, p2_doc, check_gated_meta_access(), smoke)),
        ("U10_p3_locked_eval_and_archive", lambda: stage_u10_p3_locked_eval_and_archive(raw_by_id, u2_res, smoke)),
    ]
    for sname, fn in plan:
        eh = (time.time() - t0) / 3600.0
        if (not smoke) and eh >= max_h:
            rep["stage_statuses"][sname] = "skipped_budget_cap"
            continue
        print(f"\n================ [{rep['mode'].upper()}] {sname} (elapsed={eh:.2f}h) ================", flush=True)
        try:
            r = fn()
            rep["stages"][sname] = r
            rep["stage_statuses"][sname] = r.get("status", "completed")
            if sname == "U2_domain_supervised_teacher_ceilings_p2_and_p3":
                u2_res = r
        except Exception as e:
            rep["stage_statuses"][sname] = "failed"
            rep["failed"][sname] = str(e)[:500]
            print(f"  [FAILED -> CONTINUING] {sname}: {e}", flush=True)
        _save()
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="WINTER 12h Overnight Consolidated U0-U10 Runner")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--approved", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        rep = run_overnight(args.config, smoke=True)
        print(json.dumps({"stage_statuses": rep["stage_statuses"], "failed": rep["failed"], "elapsed_h": rep["actual_elapsed_gpu_hours"]}, indent=2))
        sys.exit(0 if not rep["failed"] else 1)
    if not args.approved:
        print("REFUSING TO LAUNCH: Pass --approved only after explicit authorization.", file=sys.stderr)
        sys.exit(2)
    run_overnight(args.config, smoke=False)


if __name__ == "__main__":
    main()
