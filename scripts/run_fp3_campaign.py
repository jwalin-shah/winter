#!/usr/bin/env python3
"""WINTER FP3.0 Executable 7-Stage GPU Campaign Runner (F1 -> F7, Max 6.16 GPU-Hours / $27.55).

Consolidates FP2.0 discoveries into reliable, computationally efficient end-to-end perception systems:
  F1 (1.25h): Combined Scale + Contrast cross-domain generalization (WiSARD-only & Multi-source)
  F2 (1.00h): Native 512x640 dense CNN arch search (ShallowStride4-w24/w48, SmallStd-w32, ShallowStride2-w24)
              with verified BF16 + NHWC + torch.compile (logging compile overhead + FP32 parity)
  F3 (1.00h): Dual-teacher distillation (YOLO11s-P2 -> dense detector & DINOv2 -> sub-ms verifiers)
  F4 (0.75h): Head-to-head comparison of 4 complete perception systems on identical p2_val flights
              (Conventional YOLO, Optimized Math Cascade, Learned Lightweight Cascade, Adaptive Temporal Hybrid)
  F5 (0.75h): Masked + NT-Xent Contrastive SSL (10 epochs) vs matched scratch on F2 winner
  F6 (0.65h): Paired flight-disjoint WiSARD RGB-Thermal late fusion (completing omitted R6 task)
  F7 (0.76h): Provenance-guarded independent confirmation + 3-seed replication of strongest findings

Refuses full execution unless --approved is explicitly passed.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs/winter_fp3_queue.yaml"
DATA_ROOT = Path("/mnt/scratch/winter_data")
OUT_ROOT = Path("/mnt/scratch/winter_fp3_out")
YOLO_CEILING_CKPT = Path("/mnt/scratch/winter_wave4b_out/runs/w4b_wisard_p2_yolo11s_full_p2_coco_1280_ep25/weights/best.pt")
R3_P2_YAML = Path("/mnt/scratch/winter_wave4_out/yolo_wisard_p2/dataset.yaml")
R3_MULTISRC_YAML = Path("/mnt/scratch/winter_wave4b_out/yolo_3source_v2/dataset.yaml")


# ---------------------------------------------------------------------------
# Shared BF16 + NHWC + torch.compile Dense Heatmap Trainer (stride-2 or stride-4)
# ---------------------------------------------------------------------------
def _verify_bf16_nhwc_compile_parity(model_cls, base_ch: int = 24) -> Dict[str, Any]:
    import torch

    torch.manual_seed(0)
    m_fp32 = model_cls(1, base_ch).cuda().eval()
    m_opt = model_cls(1, base_ch).cuda().eval()
    m_opt.load_state_dict(m_fp32.state_dict())
    m_opt = m_opt.to(memory_format=torch.channels_last)
    t_c0 = time.perf_counter()
    m_comp = torch.compile(m_opt)
    x = torch.randn(2, 1, 512, 640, device="cuda")
    with torch.no_grad():
        hm32, bx32 = m_fp32(x)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hm16, bx16 = m_comp(x.to(memory_format=torch.channels_last))
    torch.cuda.synchronize()
    compile_s = round(time.perf_counter() - t_c0, 2)
    hm_diff = float((hm32 - hm16.float()).abs().max().item())
    bx_diff = float((bx32 - bx16.float()).abs().max().item())
    return {
        "compile_first_call_overhead_s": compile_s,
        "hm_max_abs_diff_bf16_vs_fp32": round(hm_diff, 5),
        "box_max_abs_diff_bf16_vs_fp32": round(bx_diff, 5),
        "parity_ok": (hm_diff < 0.15) and (bx_diff < 0.15),
    }


def _train_dense_detector(
    model_cls,
    base_ch: int,
    tag: str,
    raw_by_id: Dict[str, Any],
    p2_doc: Dict[str, Any],
    out_dir: Path,
    epochs: int = 20,
    seed: int = 42,
    use_opt: bool = True,
    teacher_boxes_by_sid: Optional[Dict[str, List[List[float]]]] = None,
    do_contrastive_ssl: bool = False,
    smoke: bool = False,
) -> Dict[str, Any]:
    import cv2
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from winter.eval.harness import FramePrediction, evaluate_full_frame_detection
    from winter.models.hae_true_arch import ContrastiveProjectionHead

    out_dir.mkdir(parents=True, exist_ok=True)
    wisard_root = DATA_ROOT / "wisard/extracted"
    h_in, w_in = 512, 640
    stride = getattr(model_cls, "out_stride", 4)
    h_o, w_o = h_in // stride, w_in // stride
    yy, xx = np.ogrid[:h_o, :w_o]
    sigma = 2.0 if stride == 2 else 1.5

    def _encode(r):
        g = cv2.imread(str(wisard_root / r.file_path), cv2.IMREAD_GRAYSCALE)
        if g is None:
            return None
        oh, ow = g.shape[:2]
        im = cv2.resize(g, (w_in, h_in)).astype(np.float32) / 255.0
        hm = np.zeros((h_o, w_o), dtype=np.float32)
        ltrb = np.zeros((4, h_o, w_o), dtype=np.float32)
        pm = np.zeros((1, h_o, w_o), dtype=np.float32)
        boxes = list(r.boxes_xyxy)
        # Optional YOLO soft-teacher boxes blended at 0.65 peak weight for distillation
        t_boxes = teacher_boxes_by_sid.get(r.sample_id, []) if teacher_boxes_by_sid else []
        for x1, y1, x2, y2 in boxes:
            sx1, sy1, sx2, sy2 = x1 * w_o / ow, y1 * h_o / oh, x2 * w_o / ow, y2 * h_o / oh
            cx, cy = 0.5 * (sx1 + sx2), 0.5 * (sy1 + sy2)
            gauss = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma ** 2))
            hm = np.maximum(hm, gauss.astype(np.float32))
            ix, iy = int(np.clip(round(cx), 0, w_o - 1)), int(np.clip(round(cy), 0, h_o - 1))
            hm[iy, ix] = 1.0
            ltrb[0, iy, ix] = max(0.5, cx - sx1)
            ltrb[1, iy, ix] = max(0.5, cy - sy1)
            ltrb[2, iy, ix] = max(0.5, sx2 - cx)
            ltrb[3, iy, ix] = max(0.5, sy2 - cy)
            pm[0, iy, ix] = 1.0
        for x1, y1, x2, y2, sc in t_boxes:
            sx1, sy1, sx2, sy2 = x1 * w_o / ow, y1 * h_o / oh, x2 * w_o / ow, y2 * h_o / oh
            cx, cy = 0.5 * (sx1 + sx2), 0.5 * (sy1 + sy2)
            gauss = (0.7 * float(sc)) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma ** 2))
            hm = np.maximum(hm, gauss.astype(np.float32))
        return im[None], hm[None], ltrb, pm

    def _loss(hl, bp, hm_gt, lb_gt, pm):
        p = torch.sigmoid(hl.float()).clamp(1e-4, 1.0 - 1e-4)
        pos_i = hm_gt.eq(1.0).float()
        nw = torch.pow(1.0 - hm_gt, 4.0)
        fl = ((-torch.log(p) * torch.pow(1.0 - p, 2.0) * pos_i).sum() + (-torch.log(1.0 - p) * torch.pow(p, 2.0) * nw * (1.0 - pos_i)).sum()) / pos_i.sum().clamp(min=1.0)
        bl = (F.smooth_l1_loss(bp.float(), lb_gt, reduction="none") * pm).sum() / pm.sum().clamp(min=1.0)
        return fl + 0.5 * bl

    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    m_raw = model_cls(1, base_ch).cuda()
    nn.init.constant_(m_raw.hm_head.bias, -2.19)
    n_params = sum(p.numel() for p in m_raw.parameters())
    op_count = sum(1 for mod in m_raw.modules() if isinstance(mod, (nn.Conv2d, nn.BatchNorm2d)))
    if use_opt:
        m_raw = m_raw.to(memory_format=torch.channels_last)

    sids_tr = p2_doc["splits"]["train"][: (32 if smoke else None)]
    items = [it for s in sids_tr if (it := _encode(raw_by_id[s])) is not None]
    ax = np.stack([i[0] for i in items])
    ahm = np.stack([i[1] for i in items])
    alb = np.stack([i[2] for i in items])
    apm = np.stack([i[3] for i in items])

    rng = np.random.default_rng(seed)
    bs = 16 if stride == 2 else 32
    ssl_loss_end = None

    if do_contrastive_ssl:
        proj = ContrastiveProjectionHead(base_ch, 128).cuda()
        opt_s = torch.optim.AdamW(list(m_raw.parameters()) + list(proj.parameters()), lr=2e-3, weight_decay=1e-4)
        ssl_eps = 1 if smoke else 10
        for _ in range(ssl_eps):
            perm = rng.permutation(len(ax))
            for i in range(0, len(ax), bs):
                bx = torch.from_numpy(ax[perm[i : i + bs]]).cuda()
                if bx.shape[0] < 4:
                    continue
                # View 1: random 40% patch mask + jitter; View 2: horizontal flip + contrast jitter
                mk1 = (torch.rand((bx.shape[0], 1, h_in // 16, w_in // 16), device="cuda") > 0.4).float()
                v1 = bx * F.interpolate(mk1, size=(h_in, w_in), mode="nearest")
                v2 = torch.flip(bx, dims=[-1]) * (0.85 + 0.3 * torch.rand((bx.shape[0], 1, 1, 1), device="cuda"))
                v2 = v2.clamp(0.0, 1.0)
                if use_opt:
                    v1, v2 = v1.to(memory_format=torch.channels_last), v2.to(memory_format=torch.channels_last)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_opt):
                    z1 = proj(m_raw.encode_features(v1))
                    z2 = proj(m_raw.encode_features(v2))
                    sim = torch.matmul(z1.float(), z2.float().T) / 0.2
                    labels = torch.arange(z1.shape[0], device="cuda")
                    loss = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))
                opt_s.zero_grad()
                loss.backward()
                opt_s.step()
                ssl_loss_end = round(float(loss.item()), 4)
        del proj, opt_s

    t_comp0 = time.perf_counter()
    m_exec = torch.compile(m_raw) if (use_opt and not smoke) else m_raw
    compile_overhead_s = 0.0

    ep_n = 2 if smoke else epochs
    opt = torch.optim.AdamW(m_raw.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_n)
    curve = []
    first_step_done = False
    for _ in range(ep_n):
        m_raw.train()
        perm = rng.permutation(len(ax))
        el, nb = 0.0, 0
        for i in range(0, len(ax), bs):
            idx = perm[i : i + bs]
            bx = torch.from_numpy(ax[idx]).cuda()
            if use_opt:
                bx = bx.to(memory_format=torch.channels_last)
            bhm = torch.from_numpy(ahm[idx]).cuda()
            blb = torch.from_numpy(alb[idx]).cuda()
            bpm = torch.from_numpy(apm[idx]).cuda()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_opt):
                hl, bp = m_exec(bx)
                loss = _loss(hl, bp, bhm, blb, bpm)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if not first_step_done:
                torch.cuda.synchronize()
                compile_overhead_s = round(time.perf_counter() - t_comp0, 2)
                first_step_done = True
            el += float(loss.item())
            nb += 1
        sched.step()
        curve.append(round(el / max(1, nb), 4))

    ckpt = out_dir / f"{tag}.pt"
    torch.save(m_raw.state_dict(), ckpt)

    # Evaluate on p2_val
    m_raw.eval()
    val_ids = p2_doc["splits"]["val"][: (24 if smoke else None)]
    fpreds, lats = [], []
    with torch.no_grad():
        for sid in val_ids:
            r = raw_by_id[sid]
            g = cv2.imread(str(wisard_root / r.file_path), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            oh, ow = g.shape[:2]
            t_i0 = time.perf_counter()
            x = torch.from_numpy(cv2.resize(g, (w_in, h_in)).astype(np.float32) / 255.0)[None, None].cuda()
            if use_opt:
                x = x.to(memory_format=torch.channels_last)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_opt):
                hl, bp = m_raw(x)
            torch.cuda.synchronize()
            lats.append((time.perf_counter() - t_i0) * 1000.0)
            hm = torch.sigmoid(hl[0, 0].float())
            keep = (hm == F.max_pool2d(hm[None, None], 3, stride=1, padding=1)[0, 0]) & (hm >= 0.25)
            ys, xs = torch.where(keep)
            pb, ps = [], []
            if len(xs):
                sc = hm[ys, xs].cpu().numpy()
                order = np.argsort(-sc)[:25]
                b_np = bp[0].float().cpu().numpy()
                for k in order:
                    ix, iy = int(xs[k].item()), int(ys[k].item())
                    l, t, rb, bb = b_np[:, iy, ix]
                    pb.append([max(0.0, (ix - l) * ow / w_o), max(0.0, (iy - t) * oh / h_o), min(float(ow), (ix + rb) * ow / w_o), min(float(oh), (iy + bb) * oh / h_o)])
                    ps.append(float(sc[k]))
            fpreds.append(FramePrediction(sample_id=r.sample_id, flight_id=r.flight_id, location_id=r.location_id, gt_boxes=r.boxes_xyxy, pred_boxes=pb, pred_scores=ps))

    ev = evaluate_full_frame_detection(fpreds, score_thresh=0.25, n_bootstrap=5 if smoke else 50)
    return {
        "tag": tag,
        "params": n_params,
        "conv_bn_ops": op_count,
        "out_stride": stride,
        "epochs": ep_n,
        "seed": seed,
        "bf16_nhwc_compile": use_opt,
        "compile_overhead_s": compile_overhead_s,
        "total_gpu_minutes_incl_compile": round((time.time() - t0) / 60.0, 2),
        "ssl_contrastive_loss_end": ssl_loss_end,
        "train_loss_curve": curve,
        "ckpt": str(ckpt),
        "gpu_p50_ms": round(float(np.percentile(lats, 50)), 2) if lats else None,
        "val_mAP50": ev["mAP50"],
        "val_R_at_0.10": ev["recall_at_fixed_fppf"]["recall_at_0.1_fppf"],
        "val_recall_lt_16": ev["recall_by_pixel_size"]["lt_16"],
        "val_NegFP": ev["negative_only_frames"]["fp_per_negative_frame"],
    }


# ---------------------------------------------------------------------------
# F1: Combined Scale + Contrast Cross-Domain Generalization
# ---------------------------------------------------------------------------
def _eval_birdsai_diag(best_pt: str, smoke: bool = False) -> Dict[str, Any]:
    from ultralytics import YOLO

    b_root = DATA_ROOT / "birdsai/test_real/TestReal"
    ann_dir, img_root = b_root / "annotations", b_root / "images"
    if not ann_dir.exists():
        return {"status": "missing_birdsai"}
    ym = YOLO(best_pt)
    h_gt, h_hit, a_fp, b_fp, fr_n = 0, 0, 0, 0, 0
    for cp in sorted(ann_dir.glob("*.csv"))[: (1 if smoke else 6)]:
        sdir = img_root / cp.stem
        if not sdir.exists():
            continue
        by_fr = defaultdict(list)
        for line in cp.read_text().splitlines():
            p = line.strip().split(",")
            if len(p) >= 7:
                by_fr[int(p[0])].append(([float(p[2]), float(p[3]), float(p[2]) + float(p[4]), float(p[3]) + float(p[5])], int(p[6])))
        for idx, ip in enumerate(sorted(sdir.glob("*.jpg"))[: (10 if smoke else 100)]):
            fr_n += 1
            out = ym.predict(str(ip), imgsz=640 if smoke else 1280, conf=0.15, verbose=False, device=0)[0]
            pboxes = out.boxes.xyxy.cpu().numpy().tolist() if len(out.boxes) else []
            gt_l = by_fr.get(idx, [])
            # BIRDSAI MOT CSV col 6 (class): 1 = human (species=0), 0 = animal (species in {-1,1,2,3,4})
            hb_l = [b for b, cls_id in gt_l if cls_id == 1]
            ab_l = [b for b, cls_id in gt_l if cls_id == 0]
            h_gt += len(hb_l)
            for hb in hb_l:
                if any(hb[0] <= 0.5 * (pb[0] + pb[2]) <= hb[2] and hb[1] <= 0.5 * (pb[1] + pb[3]) <= hb[3] for pb in pboxes):
                    h_hit += 1
            for pb in pboxes:
                cx, cy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
                if any(hb[0] <= cx <= hb[2] and hb[1] <= cy <= hb[3] for hb in hb_l):
                    continue
                elif any(ab[0] <= cx <= ab[2] and ab[1] <= cy <= ab[3] for ab in ab_l):
                    a_fp += 1
                else:
                    b_fp += 1
    return {
        "frames": fr_n,
        "human_gt": h_gt,
        "human_center_hit_recall": round(h_hit / max(1, h_gt), 4) if h_gt else None,
        "animal_fp": a_fp,
        "bg_fp": b_fp,
    }


def stage_f1_combined_scale_contrast(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    from ultralytics import YOLO
    from scripts.run_winter_wave4b_revised import eval_complete_with_preds

    out_f1 = OUT_ROOT / "F1_combined_scale_contrast"
    out_f1.mkdir(parents=True, exist_ok=True)
    wisard_root = DATA_ROOT / "wisard/extracted"
    p2_val = [raw_by_id[s] for s in p2_doc["splits"]["val"][: (10 if smoke else None)]]

    arms = [
        ("f1_armA_wisard_scale_contrast", R3_P2_YAML, {"scale": 0.75, "hsv_v": 0.6, "hsv_h": 0.0, "hsv_s": 0.0}),
        ("f1_armB_multisrc_scale_contrast", R3_MULTISRC_YAML, {"scale": 0.75, "hsv_v": 0.6, "hsv_h": 0.0, "hsv_s": 0.0}),
    ]
    if smoke:
        arms = arms[:1]

    res = {}
    for name, yaml_p, aug_kw in arms:
        if not yaml_p.exists():
            res[name] = {"status": "blocked_missing_yaml", "yaml": str(yaml_p)}
            continue
        t0 = time.time()
        m = YOLO(str(REPO_ROOT / "configs/yolo11s_full_p2.yaml")).load("yolo11s.pt")
        m.train(
            data=str(yaml_p),
            epochs=1 if smoke else 20,
            imgsz=640 if smoke else 1280,
            batch=24,
            seed=42,
            copy_paste=0.0,
            cache=False,
            device=0,
            workers=2 if smoke else 8,
            fraction=0.01 if smoke else 1.0,
            project=str(out_f1 / "runs"),
            name=name,
            exist_ok=True,
            verbose=False,
            **aug_kw,
        )
        best_pt = str(out_f1 / f"runs/{name}/weights/best.pt")
        vm = eval_complete_with_preds(best_pt, wisard_root, p2_val, 640 if smoke else 1280, out_f1 / f"preds/{name}_val.jsonl")
        bd = _eval_birdsai_diag(best_pt, smoke=smoke)
        res[name] = {
            "gpu_minutes": round((time.time() - t0) / 60.0, 2),
            "best_pt": best_pt,
            "val_mAP50": vm["mAP50"],
            "val_R_at_0.10": vm["recall_at_fixed_fppf"]["recall_at_0.1_fppf"],
            "birdsai_inspected_diagnostic": bd,
        }
    return {"status": "completed", "combined_arms": res}


# ---------------------------------------------------------------------------
# F2: Native 512x640 Dense CNN Arch Search (BF16 + NHWC + torch.compile)
# ---------------------------------------------------------------------------
def stage_f2_native_dense_search(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    from winter.models.hae_true_arch import (
        ShallowStride2HeatmapDetector,
        ShallowStride4HeatmapDetector,
        SmallStandardHeatmapDetector,
    )

    out_f2 = OUT_ROOT / "F2_native_dense_arch_search"
    parity = _verify_bf16_nhwc_compile_parity(ShallowStride4HeatmapDetector, 24)

    candidates = [
        ("shallow_stride4_w24", ShallowStride4HeatmapDetector, 24),
        ("shallow_stride4_w48", ShallowStride4HeatmapDetector, 48),
        ("small_std_s2d_w32", SmallStandardHeatmapDetector, 32),
        ("shallow_stride2_w24", ShallowStride2HeatmapDetector, 24),
    ]
    if smoke:
        candidates = [candidates[0], candidates[3]]

    arms = {}
    for tag, cls, ch in candidates:
        arms[tag] = _train_dense_detector(cls, ch, tag, raw_by_id, p2_doc, out_f2, epochs=20, use_opt=True, smoke=smoke)
    winner = max(arms, key=lambda k: arms[k]["val_mAP50"])
    return {"status": "completed", "bf16_nhwc_compile_parity": parity, "arms": arms, "val_winner": winner}


# ---------------------------------------------------------------------------
# F3: Dual-Teacher Distillation (YOLO11s-P2 -> Dense & DINOv2 -> Sub-ms Verifiers)
# ---------------------------------------------------------------------------
def stage_f3_dual_distillation(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], f2_winner: str, smoke: bool = False) -> Dict[str, Any]:
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from transformers import AutoImageProcessor, AutoModel
    from ultralytics import YOLO
    from winter.models.hae_true_arch import (
        ShallowStride2HeatmapDetector,
        ShallowStride4HeatmapDetector,
        SmallStandardHeatmapDetector,
        build_crop_verifier,
    )
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark

    out_f3 = OUT_ROOT / "F3_dual_distillation"
    out_f3.mkdir(parents=True, exist_ok=True)
    wisard_root = DATA_ROOT / "wisard/extracted"

    # F3a: Cache YOLO11s-P2 soft teacher boxes on p2_train -> distill into F2 winner
    t_boxes: Dict[str, List[List[float]]] = {}
    if YOLO_CEILING_CKPT.exists():
        ym = YOLO(str(YOLO_CEILING_CKPT))
        sids = p2_doc["splits"]["train"][: (32 if smoke else 4000)]
        paths = [str(wisard_root / raw_by_id[s].file_path) for s in sids]
        for i in range(0, len(paths), 32):
            preds = ym.predict(paths[i : i + 32], imgsz=640 if smoke else 1280, conf=0.15, verbose=False)
            for s, pr in zip(sids[i : i + 32], preds):
                if pr.boxes is not None and len(pr.boxes):
                    xy = pr.boxes.xyxy.cpu().numpy()
                    cf = pr.boxes.conf.cpu().numpy()
                    t_boxes[s] = [[float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c)] for b, c in zip(xy, cf)]
        del ym
        torch.cuda.empty_cache()

    cls_map = {
        "shallow_stride4_w24": (ShallowStride4HeatmapDetector, 24),
        "shallow_stride4_w48": (ShallowStride4HeatmapDetector, 48),
        "small_std_s2d_w32": (SmallStandardHeatmapDetector, 32),
        "shallow_stride2_w24": (ShallowStride2HeatmapDetector, 24),
    }
    w_cls, w_ch = cls_map.get(f2_winner, (SmallStandardHeatmapDetector, 32))
    dense_kd = _train_dense_detector(
        w_cls, w_ch, f"f3a_yolo_distilled_{f2_winner}", raw_by_id, p2_doc, out_f3,
        epochs=20, use_opt=True, teacher_boxes_by_sid=t_boxes, smoke=smoke,
    )

    # F3b: DINOv2 -> Depthwise-15K, Std-32K, ResNet-136K
    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=smoke)
    tr_p, tr_y, va_p, va_y = bench["tr_patches"], bench["tr_labels"], bench["va_patches"], bench["va_labels"]
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    dino = AutoModel.from_pretrained("facebook/dinov2-base").cuda().eval()

    @torch.no_grad()
    def _emb(patches):
        imgs = [Image.fromarray(cv2.cvtColor(p, cv2.COLOR_GRAY2RGB)) for p in patches]
        out = []
        for i in range(0, len(imgs), 64):
            b = proc(images=imgs[i : i + 64], return_tensors="pt").to("cuda")
            f = dino(**b).last_hidden_state[:, 0]
            out.append((f / (f.norm(dim=-1, keepdim=True) + 1e-6)).float().cpu().numpy())
        return np.vstack(out)

    Etr, Eva = _emb(tr_p), _emb(va_p)
    del dino
    torch.cuda.empty_cache()
    t_head = LogisticRegression(max_iter=500).fit(Etr, tr_y)
    t_probs = torch.from_numpy(t_head.predict_proba(Etr).astype(np.float32)).cuda()
    tr_x = torch.from_numpy(tr_p.astype(np.float32) / 255.0)[:, None].cuda()
    tr_yt = torch.from_numpy(tr_y).long().cuda()
    va_x = torch.from_numpy(va_p.astype(np.float32) / 255.0)[:, None].cuda()

    verifiers = {}
    v_specs = [("depthwise_15k_kd", "depthwise", 24), ("std_32k_kd", "standard", 24), ("res_136k_kd", "resnet", 32)]
    if smoke:
        v_specs = v_specs[:1]
    for vname, arch, w in v_specs:
        torch.manual_seed(42)
        vm = build_crop_verifier(arch, w, 1).cuda()
        opt = torch.optim.AdamW(vm.parameters(), lr=1.5e-3, weight_decay=1e-4)
        for _ in range(2 if smoke else 35):
            vm.train()
            perm = torch.randperm(len(tr_yt), device="cuda")
            for i in range(0, len(tr_yt), 128):
                idx = perm[i : i + 128]
                lg = vm(tr_x[idx])
                loss = 0.4 * F.cross_entropy(lg, tr_yt[idx]) + 0.6 * F.kl_div(F.log_softmax(lg / 2.5, dim=-1), t_probs[idx], reduction="batchmean") * 6.25
                opt.zero_grad(); loss.backward(); opt.step()
        vm.eval()
        with torch.no_grad():
            pr = torch.softmax(vm(va_x), dim=-1)[:, 1].cpu().numpy()
        ck = out_f3 / f"{vname}.pt"
        torch.save(vm.state_dict(), ck)
        neg_s = pr[va_y == 0]
        thr5 = float(np.quantile(neg_s, 0.95)) if len(neg_s) else 0.5
        verifiers[vname] = {
            "params": sum(p.numel() for p in vm.parameters()),
            "roc_auc": round(float(roc_auc_score(va_y, pr)), 4),
            "pr_auc": round(float(average_precision_score(va_y, pr)), 4),
            "r_at_5pct_fpr": round(float((pr[va_y == 1] >= thr5).mean()), 4) if (va_y == 1).any() else 0.0,
            "ckpt": str(ck),
        }
    return {"status": "completed", "f3a_yolo_distilled_dense": dense_kd, "f3b_dinov2_distilled_verifiers": verifiers}


# ---------------------------------------------------------------------------
# F4: Four Complete Perception Systems Head-to-Head on Complete p2_val Flights
# ---------------------------------------------------------------------------
def stage_f4_four_systems(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], f3_res: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from ultralytics import YOLO
    from winter.models.hae_true_arch import (
        ShallowStride2HeatmapDetector,
        ShallowStride4HeatmapDetector,
        SmallStandardHeatmapDetector,
        build_crop_verifier,
    )
    from winter.replay.flight_replay import ReplayConfig, replay_flight_sequence
    from scripts.run_fp3_cpu_lane import _fast_multiscale_dog

    wisard_root = DATA_ROOT / "wisard/extracted"
    by_fl = defaultdict(list)
    for sid in p2_doc["splits"]["val"]:
        by_fl[raw_by_id[sid].flight_id].append(raw_by_id[sid])
    for fl in by_fl:
        by_fl[fl] = sorted(by_fl[fl], key=lambda r: r.file_path)[: (30 if smoke else None)]

    # Load distilled lightweight verifier (ResNet-136K or fallback Depthwise-15K)
    v_info = f3_res.get("f3b_dinov2_distilled_verifiers", {})
    v_key = "res_136k_kd" if "res_136k_kd" in v_info else next(iter(v_info))
    v_arch, v_w = ("resnet", 32) if "res" in v_key else ("depthwise", 24)
    v_net = build_crop_verifier(v_arch, v_w, 1).cuda().eval()
    v_net.load_state_dict(torch.load(v_info[v_key]["ckpt"], map_location="cuda"))

    # Load distilled dense detector
    d_info = f3_res["f3a_yolo_distilled_dense"]
    d_cls = ShallowStride2HeatmapDetector if d_info["out_stride"] == 2 else (ShallowStride4HeatmapDetector if "stride4" in d_info["tag"] else SmallStandardHeatmapDetector)
    d_ch = 24 if "w24" in d_info["tag"] else (48 if "w48" in d_info["tag"] else 32)
    d_net = d_cls(1, d_ch).cuda().eval()
    d_net.load_state_dict(torch.load(d_info["ckpt"], map_location="cuda"))
    ym = YOLO(str(YOLO_CEILING_CKPT)) if YOLO_CEILING_CKPT.exists() else None

    @torch.no_grad()
    def _score_crops(g_u8, boxes):
        if not boxes:
            return []
        oh, ow = g_u8.shape[:2]
        crops = []
        for x1, y1, x2, y2 in boxes:
            cx, cy = int(0.5 * (x1 + x2)), int(0.5 * (y1 + y2))
            x0, y0 = max(0, cx - 16), max(0, cy - 16)
            patch = g_u8[y0 : min(oh, y0 + 32), x0 : min(ow, x0 + 32)]
            patch = cv2.resize(patch, (32, 32)) if patch.size else np.zeros((32, 32), np.uint8)
            crops.append(patch.astype(np.float32) / 255.0)
        tx = torch.from_numpy(np.stack(crops))[:, None].cuda()
        return torch.softmax(v_net(tx), dim=-1)[:, 1].cpu().numpy().tolist()

    systems_out: Dict[str, Any] = {}
    cfg_std = ReplayConfig(min_hits_to_alarm=2, direct_alarm_conf=0.35, verify_min_conf=0.20, cooldown_frames=0, ema_alpha=1.0)
    cfg_hyb = ReplayConfig(min_hits_to_alarm=3, direct_alarm_conf=0.55, verify_min_conf=0.20, verify_accept_conf=0.50, cooldown_frames=20, ema_alpha=0.5)

    for fl, recs in sorted(by_fl.items()):
        s1_f, s2_f, s3_f, s4_f = [], [], [], []
        l1, l2, l3, l4 = [], [], [], []
        for r in recs:
            g = cv2.imread(str(wisard_root / r.file_path), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            oh, ow = g.shape[:2]

            # System 1: Conventional YOLO11s-P2-1280
            t0 = time.perf_counter()
            pb1, ps1 = [], []
            if ym is not None:
                pr = ym.predict(str(wisard_root / r.file_path), imgsz=640 if smoke else 1280, conf=0.20, verbose=False)[0]
                if pr.boxes is not None and len(pr.boxes):
                    pb1 = pr.boxes.xyxy.cpu().numpy().tolist()
                    ps1 = pr.boxes.conf.cpu().numpy().tolist()
            l1.append((time.perf_counter() - t0) * 1000.0)
            s1_f.append({"sample_id": r.sample_id, "gt_boxes": r.boxes_xyxy, "pred_boxes": pb1, "pred_scores": ps1})

            # System 2: Optimized Math Cascade (Half-res box DoG -> Distilled Verifier)
            t0 = time.perf_counter()
            cands = _fast_multiscale_dog(g, mode="half_res_box_approx", top_k=20)
            cboxes = [[cx - 12, cy - 12, cx + 12, cy + 12] for cx, cy, _ in cands]
            cscores = _score_crops(g, cboxes)
            l2.append((time.perf_counter() - t0) * 1000.0)
            s2_f.append({"sample_id": r.sample_id, "gt_boxes": r.boxes_xyxy, "pred_boxes": cboxes, "pred_scores": cscores})

            # System 3 & 4: Fully Learned Lightweight Cascade (Distilled Dense -> Distilled Verifier)
            t0 = time.perf_counter()
            with torch.no_grad():
                x = torch.from_numpy(cv2.resize(g, (640, 512)).astype(np.float32) / 255.0)[None, None].cuda()
                hl, bp = d_net(x)
                hm = torch.sigmoid(hl[0, 0])
                keep = (hm == F.max_pool2d(hm[None, None], 3, stride=1, padding=1)[0, 0]) & (hm >= 0.20)
                ys, xs = torch.where(keep)
                pb3, ps3 = [], []
                if len(xs):
                    sc = hm[ys, xs].cpu().numpy()
                    order = np.argsort(-sc)[:20]
                    b_np = bp[0].cpu().numpy()
                    ho, wo = hm.shape
                    for k in order:
                        ix, iy = int(xs[k].item()), int(ys[k].item())
                        l, t, rb, bb = b_np[:, iy, ix]
                        pb3.append([max(0.0, (ix - l) * ow / wo), max(0.0, (iy - t) * oh / ho), min(float(ow), (ix + rb) * ow / wo), min(float(oh), (iy + bb) * oh / ho)])
                        ps3.append(float(sc[k]))
                vs3 = _score_crops(g, pb3)
                fused3 = [0.5 * a + 0.5 * b for a, b in zip(ps3, vs3)]
            dt3 = (time.perf_counter() - t0) * 1000.0
            l3.append(dt3); l4.append(dt3)
            s3_f.append({"sample_id": r.sample_id, "gt_boxes": r.boxes_xyxy, "pred_boxes": pb3, "pred_scores": fused3})
            s4_f.append({"sample_id": r.sample_id, "gt_boxes": r.boxes_xyxy, "pred_boxes": pb3, "pred_scores": ps3, "_gray": g})

        def _box_center_recall(frames_list):
            tot_g, hit_g = 0, 0
            for fr in frames_list:
                pboxes = fr["pred_boxes"]
                for x1, y1, x2, y2 in fr["gt_boxes"]:
                    tot_g += 1
                    if any(x1 <= 0.5 * (pb[0] + pb[2]) <= x2 and y1 <= 0.5 * (pb[1] + pb[3]) <= y2 for pb in pboxes):
                        hit_g += 1
            return round(hit_g / max(1, tot_g), 4)

        def _det_recall_at_thr(frames_list, thr=0.35):
            tot_g, hit_g = 0, 0
            for fr in frames_list:
                pboxes = [pb for pb, sc in zip(fr["pred_boxes"], fr["pred_scores"]) if sc >= thr]
                for x1, y1, x2, y2 in fr["gt_boxes"]:
                    tot_g += 1
                    if any(x1 <= 0.5 * (pb[0] + pb[2]) <= x2 and y1 <= 0.5 * (pb[1] + pb[3]) <= y2 for pb in pboxes):
                        hit_g += 1
            return round(hit_g / max(1, tot_g), 4)

        def _selective_v(fr, box, sc):
            return _score_crops(fr["_gray"], [box])[0]

        systems_out[fl] = {
            "sys1_conventional_yolo": {
                "e2e_p50_ms": round(float(np.percentile(l1, 50)), 2),
                "e2e_p95_ms": round(float(np.percentile(l1, 95)), 2),
                "candidate_recall": _box_center_recall(s1_f),
                "detection_recall_at_0.35": _det_recall_at_thr(s1_f, 0.35),
                **replay_flight_sequence(s1_f, cfg_std),
            },
            "sys2_optimized_math_cascade": {
                "e2e_p50_ms": round(float(np.percentile(l2, 50)), 2),
                "e2e_p95_ms": round(float(np.percentile(l2, 95)), 2),
                "candidate_recall": _box_center_recall(s2_f),
                "detection_recall_at_0.35": _det_recall_at_thr(s2_f, 0.35),
                **replay_flight_sequence(s2_f, cfg_std),
            },
            "sys3_learned_lightweight_cascade": {
                "e2e_p50_ms": round(float(np.percentile(l3, 50)), 2),
                "e2e_p95_ms": round(float(np.percentile(l3, 95)), 2),
                "candidate_recall": _box_center_recall(s3_f),
                "detection_recall_at_0.35": _det_recall_at_thr(s3_f, 0.35),
                **replay_flight_sequence(s3_f, cfg_std),
            },
            "sys4_adaptive_temporal_hybrid": {
                "e2e_p50_ms": round(float(np.percentile(l4, 50)), 2),
                "e2e_p95_ms": round(float(np.percentile(l4, 95)), 2),
                "candidate_recall": _box_center_recall(s4_f),
                "detection_recall_at_0.35": _det_recall_at_thr(s4_f, 0.35),
                **replay_flight_sequence(s4_f, cfg_hyb, verifier_fn=_selective_v),
            },
        }
    return {"status": "completed", "per_flight_systems": systems_out}


# ---------------------------------------------------------------------------
# F5: Masked + NT-Xent Contrastive SSL vs Matched Scratch
# ---------------------------------------------------------------------------
def stage_f5_masked_contrastive_ssl(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], f2_winner: str, smoke: bool = False) -> Dict[str, Any]:
    from winter.models.hae_true_arch import (
        ShallowStride2HeatmapDetector,
        ShallowStride4HeatmapDetector,
        SmallStandardHeatmapDetector,
    )

    cls_map = {
        "shallow_stride4_w24": (ShallowStride4HeatmapDetector, 24),
        "shallow_stride4_w48": (ShallowStride4HeatmapDetector, 48),
        "small_std_s2d_w32": (SmallStandardHeatmapDetector, 32),
        "shallow_stride2_w24": (ShallowStride2HeatmapDetector, 24),
    }
    w_cls, w_ch = cls_map.get(f2_winner, (SmallStandardHeatmapDetector, 32))
    out_f5 = OUT_ROOT / "F5_masked_contrastive_ssl"
    res = _train_dense_detector(
        w_cls, w_ch, f"f5_masked_contrastive_ssl_{f2_winner}", raw_by_id, p2_doc, out_f5,
        epochs=20, use_opt=True, do_contrastive_ssl=True, smoke=smoke,
    )
    return {"status": "completed", "matched_architecture": f2_winner, "contrastive_ssl_ft": res}


# ---------------------------------------------------------------------------
# F6: Paired Flight-Disjoint WiSARD RGB-Thermal Late Fusion
# ---------------------------------------------------------------------------
def stage_f6_paired_rgbt_fusion(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import average_precision_score, roc_auc_score
    from winter.models.hae_true_arch import build_crop_verifier

    wisard_root = DATA_ROOT / "wisard/extracted"
    rgb_doc = json.loads((REPO_ROOT / "splits/wisard_rgb_flight_grouped_v2.json").read_text())

    def _norm_flight(fl: str) -> str:
        return fl.replace("_IR_", "_PAIR_").replace("_VIS_", "_PAIR_").replace("_IR", "_PAIR").replace("_VIS", "_PAIR")

    def _frame_num(fp: str) -> int:
        import re
        nums = re.findall(r"(\d+)", Path(fp).stem)
        return int(nums[-1]) if nums else -1

    def _pair_split(sp: str):
        ir_idx = {}
        for s in p2_doc["splits"][sp]:
            r = raw_by_id[s]
            ir_idx[(_norm_flight(r.flight_id), _frame_num(r.file_path))] = r
        pairs = []
        for s in rgb_doc["splits"][sp]:
            if s not in raw_by_id:
                continue
            r_rgb = raw_by_id[s]
            key = (_norm_flight(r_rgb.flight_id), _frame_num(r_rgb.file_path))
            if key in ir_idx:
                pairs.append((ir_idx[key], r_rgb))
        return pairs

    tr_pairs_all = _pair_split("train")
    va_pairs_all = _pair_split("val")
    if len(tr_pairs_all) < 10 or len(va_pairs_all) < 10:
        return {
            "status": "blocked_no_exact_pairs",
            "exact_train_pairs": len(tr_pairs_all),
            "exact_val_pairs": len(va_pairs_all),
        }
    tr_pairs = tr_pairs_all[: (40 if smoke else None)]
    va_pairs = va_pairs_all[: (24 if smoke else None)]
    pairing_mode = "exact_flight_and_frame_index_paired_no_fallback"

    def _extract_crops(pairs):
        ir_x, rgb_x, ys = [], [], []
        rng = np.random.default_rng(42)
        for r_ir, r_rgb in pairs:
            gi = cv2.imread(str(wisard_root / r_ir.file_path), cv2.IMREAD_GRAYSCALE)
            gr = cv2.imread(str(wisard_root / r_rgb.file_path), cv2.IMREAD_COLOR)
            if gi is None or gr is None:
                continue
            hi, wi = gi.shape[:2]
            hr, wr = gr.shape[:2]
            # Positives from IR GT + matched normalized RGB location
            for x1, y1, x2, y2 in r_ir.boxes_xyxy[:2]:
                cx_n, cy_n = 0.5 * (x1 + x2) / wi, 0.5 * (y1 + y2) / hi
                pi = cv2.resize(gi[max(0, int(cy_n * hi) - 16) : min(hi, int(cy_n * hi) + 16), max(0, int(cx_n * wi) - 16) : min(wi, int(cx_n * wi) + 16)], (32, 32))
                pr = cv2.resize(gr[max(0, int(cy_n * hr) - 32) : min(hr, int(cy_n * hr) + 32), max(0, int(cx_n * wr) - 32) : min(wr, int(cx_n * wr) + 32)], (32, 32))
                ir_x.append(pi[None].astype(np.float32) / 255.0)
                rgb_x.append(pr.transpose(2, 0, 1).astype(np.float32) / 255.0)
                ys.append(1)
            # Negative background crop
            cx_n, cy_n = float(rng.uniform(0.15, 0.85)), float(rng.uniform(0.15, 0.85))
            pi = cv2.resize(gi[max(0, int(cy_n * hi) - 16) : min(hi, int(cy_n * hi) + 16), max(0, int(cx_n * wi) - 16) : min(wi, int(cx_n * wi) + 16)], (32, 32))
            pr = cv2.resize(gr[max(0, int(cy_n * hr) - 32) : min(hr, int(cy_n * hr) + 32), max(0, int(cx_n * wr) - 32) : min(wr, int(cx_n * wr) + 32)], (32, 32))
            ir_x.append(pi[None].astype(np.float32) / 255.0)
            rgb_x.append(pr.transpose(2, 0, 1).astype(np.float32) / 255.0)
            ys.append(0)
        return np.stack(ir_x), np.stack(rgb_x), np.array(ys, dtype=np.int64)

    tr_ir, tr_rgb, tr_y = _extract_crops(tr_pairs)
    va_ir, va_rgb, va_y = _extract_crops(va_pairs)

    def _fit_eval(x_tr, x_va, in_ch):
        torch.manual_seed(42)
        m = build_crop_verifier("standard", 24, in_ch=in_ch).cuda()
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3)
        tx, ty = torch.from_numpy(x_tr).cuda(), torch.from_numpy(tr_y).cuda()
        vx = torch.from_numpy(x_va).cuda()
        for _ in range(2 if smoke else 25):
            m.train()
            perm = torch.randperm(len(ty), device="cuda")
            for i in range(0, len(ty), 128):
                idx = perm[i : i + 128]
                loss = F.cross_entropy(m(tx[idx]), ty[idx])
                opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            return torch.softmax(m(vx), dim=-1)[:, 1].cpu().numpy()

    p_ir = _fit_eval(tr_ir, va_ir, 1)
    p_rgb = _fit_eval(tr_rgb, va_rgb, 3)
    p_fuse = 0.6 * p_ir + 0.4 * p_rgb
    return {
        "status": "completed",
        "pairing_mode": pairing_mode,
        "paired_train_frames": len(tr_pairs),
        "paired_val_frames": len(va_pairs),
        "thermal_only_auc": round(float(roc_auc_score(va_y, p_ir)), 4),
        "rgb_only_auc": round(float(roc_auc_score(va_y, p_rgb)), 4),
        "rgbt_late_fusion_auc": round(float(roc_auc_score(va_y, p_fuse)), 4),
        "rgbt_late_fusion_pr_auc": round(float(average_precision_score(va_y, p_fuse)), 4),
    }


# ---------------------------------------------------------------------------
# F7: Independent Confirmation Provenance Guard + 3-Seed Replication
# ---------------------------------------------------------------------------
def stage_f7_independent_and_replication(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], f2_winner: str, smoke: bool = False) -> Dict[str, Any]:
    import numpy as np
    from winter.models.hae_true_arch import (
        ShallowStride2HeatmapDetector,
        ShallowStride4HeatmapDetector,
        SmallStandardHeatmapDetector,
    )
    from scripts.run_winter_wave5_revised import assert_eval_eligible

    try:
        assert_eval_eligible("wisard_p2_v2", "wisard_p3_mterie_test")
        guard_ok = False
    except ValueError:
        guard_ok = True
    assert guard_ok, "P2->P3 provenance guard failed!"

    cls_map = {
        "shallow_stride4_w24": (ShallowStride4HeatmapDetector, 24),
        "shallow_stride4_w48": (ShallowStride4HeatmapDetector, 48),
        "small_std_s2d_w32": (SmallStandardHeatmapDetector, 32),
        "shallow_stride2_w24": (ShallowStride2HeatmapDetector, 24),
    }
    w_cls, w_ch = cls_map.get(f2_winner, (SmallStandardHeatmapDetector, 32))
    seeds = [42] if smoke else [42, 137, 2025]
    out_f7 = OUT_ROOT / "F7_replication"
    runs = [_train_dense_detector(w_cls, w_ch, f"f7_rep_{f2_winner}_s{sd}", raw_by_id, p2_doc, out_f7, epochs=20, seed=sd, use_opt=True, smoke=smoke) for sd in seeds]
    maps = [r["val_mAP50"] for r in runs]
    return {
        "status": "completed",
        "p2_p3_provenance_guard_verified": guard_ok,
        "replicated_arch": f2_winner,
        "seeds": seeds,
        "val_mAP50_mean": round(float(np.mean(maps)), 4),
        "val_mAP50_std": round(float(np.std(maps)), 4),
        "runs": runs,
    }


def run_all(cfg_path: Path, smoke: bool = False) -> Dict[str, Any]:
    from scripts.run_integrated_campaign import load_wisard_by_id

    cfg = yaml.safe_load(cfg_path.read_text())
    max_h = float(cfg["proposed_max_gpu_hours"])
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    p2_doc = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    raw_by_id = load_wisard_by_id()

    rep: Dict[str, Any] = {
        "campaign": cfg["campaign"],
        "mode": "smoke_test" if smoke else "live_6.16h_fp3",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "max_gpu_hours": max_h,
        "stage_statuses": {},
        "stages": {},
        "failed": {},
    }
    out_p = OUT_ROOT / ("fp3_smoke_report.json" if smoke else "fp3_campaign_report.json")

    def _save():
        eh = (time.time() - t0) / 3600.0
        rep["actual_elapsed_gpu_hours"] = round(eh, 4)
        rep["actual_est_usd"] = round(eh * float(cfg["gpu_hourly_rate_usd"]), 2)
        out_p.write_text(json.dumps(rep, indent=2))

    f2_winner = "shallow_stride4_w24"
    f3_res: Dict[str, Any] = {}
    stage_plan = [
        ("F1_combined_scale_contrast_generalization", lambda: stage_f1_combined_scale_contrast(raw_by_id, p2_doc, smoke)),
        ("F2_native_res_dense_arch_search", lambda: stage_f2_native_dense_search(raw_by_id, p2_doc, smoke)),
        ("F3_dual_teacher_distillation", lambda: stage_f3_dual_distillation(raw_by_id, p2_doc, f2_winner, smoke)),
        ("F4_four_complete_perception_systems", lambda: stage_f4_four_systems(raw_by_id, p2_doc, f3_res, smoke)),
        ("F5_masked_contrastive_ssl_vs_scratch", lambda: stage_f5_masked_contrastive_ssl(raw_by_id, p2_doc, f2_winner, smoke)),
        ("F6_paired_rgbt_late_fusion", lambda: stage_f6_paired_rgbt_fusion(raw_by_id, p2_doc, smoke)),
        ("F7_independent_eval_and_replication", lambda: stage_f7_independent_and_replication(raw_by_id, p2_doc, f2_winner, smoke)),
    ]
    for sname, fn in stage_plan:
        eh = (time.time() - t0) / 3600.0
        if (not smoke) and eh >= max_h:
            rep["stage_statuses"][sname] = "skipped_budget_cap"
            continue
        print(f"\n================ [{rep['mode'].upper()}] {sname} (elapsed={eh:.2f}h) ================", flush=True)
        try:
            r = fn()
            rep["stages"][sname] = r
            rep["stage_statuses"][sname] = r.get("status", "completed")
            if sname == "F2_native_res_dense_arch_search" and "val_winner" in r:
                f2_winner = r["val_winner"]
            if sname == "F3_dual_teacher_distillation":
                f3_res = r
        except Exception as e:
            rep["stage_statuses"][sname] = "failed"
            rep["failed"][sname] = str(e)[:500]
            print(f"  [FAILED -> CONTINUING] {sname}: {e}", flush=True)
        _save()
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="WINTER FP3.0 F1-F7 Runner")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--approved", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        rep = run_all(args.config, smoke=True)
        print("\n=== FP3.0 SMOKE TEST SUMMARY ===")
        print(json.dumps({"stage_statuses": rep["stage_statuses"], "failed": rep["failed"], "elapsed_h": rep["actual_elapsed_gpu_hours"]}, indent=2))
        sys.exit(0 if not rep["failed"] else 1)
    if not args.approved:
        print("REFUSING TO LAUNCH: Pass --approved only after explicit authorization.", file=sys.stderr)
        sys.exit(2)
    run_all(args.config, smoke=False)


if __name__ == "__main__":
    main()
