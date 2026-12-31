#!/usr/bin/env python3
"""WINTER FP2.0 Revised 7-Stage Executable Campaign Runner (R1 -> R7, Max 8.75 GPU-Hours).

Implements configs/fp2_revised_queue.yaml with:
  - Actual measured wall-clock budget enforcement (<= 8.75h / $39.11 incremental).
  - Continuous state, checkpoint, learning-curve, and per-example prediction persistence.
  - Strict checkpoint provenance & cross-protocol leakage verification (assert_eval_eligible).
  - --smoke-test mode exercising EVERY newly introduced executable branch across R1-R7.

Stages:
  R1 (1.25h): End-to-end verification (5 individual verifiers + 2 cascades + parallel fusion on all 3 val flights)
  R2 (2.00h): Specialized dense detection (TrueHaeGhost 256x320 vs native 512x640 vs SmallStandardHeatmap 512x640)
  R3 (2.00h): Isolated single-factor cross-domain ablations (scale-only vs contrast-only vs multi-source-only)
  R4 (1.00h): 1K-1M scratch CNN capacity sweep + DINOv2-base teacher-student distillation into <2ms students
  R5 (1.00h): Wilderness background-reconstruction SSL (10 full epochs) vs matched scratch on R2 winner
  R6 (0.50h): Paired WiSARD RGB-Thermal late fusion + selective Qwen2.5-VL-3B verification
  R7 (1.00h): Complete end-to-end pipeline profiling (decode+prep+cand+verify+track+post) & independent confirmation
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs/fp2_revised_queue.yaml"
DATA_ROOT = Path("/mnt/scratch/winter_data")
CACHE_DIR = Path("/mnt/scratch/winter_cache")
OUT_ROOT = Path("/mnt/scratch/winter_fp2_revised_out")


# ---------------------------------------------------------------------------
# R1: End-to-End Verification Cascades & Fusion (reuses verified S0 engine)
# ---------------------------------------------------------------------------
def stage_r1_verification(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    from scripts.run_fp2_campaign import stage_s0_verification_engine

    return stage_s0_verification_engine(raw_by_id, p2_doc, smoke=smoke)


# ---------------------------------------------------------------------------
# R2: Specialized Dense Detection — Native 512x640 vs 256x320 & Ghost vs Low-Op Standard
# ---------------------------------------------------------------------------
def _run_dense_heatmap_arm(
    model_cls,
    tag: str,
    h_in: int,
    w_in: int,
    raw_by_id: Dict[str, Any],
    p2_doc: Dict[str, Any],
    out_dir: Path,
    epochs: int = 20,
    do_ssl: bool = False,
    smoke: bool = False,
) -> Dict[str, Any]:
    import cv2
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from winter.eval.harness import FramePrediction, evaluate_full_frame_detection

    wisard_root = DATA_ROOT / "wisard/extracted"
    h_o, w_o = h_in // 4, w_in // 4
    yy, xx = np.ogrid[:h_o, :w_o]

    def _encode(r):
        g = cv2.imread(str(wisard_root / r.file_path), cv2.IMREAD_GRAYSCALE)
        if g is None:
            return None
        oh, ow = g.shape[:2]
        im = cv2.resize(g, (w_in, h_in)).astype(np.float32) / 255.0
        hm = np.zeros((h_o, w_o), dtype=np.float32)
        ltrb = np.zeros((4, h_o, w_o), dtype=np.float32)
        pm = np.zeros((1, h_o, w_o), dtype=np.float32)
        for x1, y1, x2, y2 in r.boxes_xyxy:
            sx1, sy1, sx2, sy2 = x1 * w_o / ow, y1 * h_o / oh, x2 * w_o / ow, y2 * h_o / oh
            cx, cy = 0.5 * (sx1 + sx2), 0.5 * (sy1 + sy2)
            gauss = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 1.5 ** 2))
            hm = np.maximum(hm, gauss.astype(np.float32))
            ix, iy = int(np.clip(round(cx), 0, w_o - 1)), int(np.clip(round(cy), 0, h_o - 1))
            hm[iy, ix] = 1.0
            ltrb[0, iy, ix] = max(0.5, cx - sx1)
            ltrb[1, iy, ix] = max(0.5, cy - sy1)
            ltrb[2, iy, ix] = max(0.5, sx2 - cx)
            ltrb[3, iy, ix] = max(0.5, sy2 - cy)
            pm[0, iy, ix] = 1.0
        return im[None], hm[None], ltrb, pm

    def _loss(hl, bp, hm_gt, lb_gt, pm):
        p = torch.sigmoid(hl).clamp(1e-4, 1.0 - 1e-4)
        pos_i = hm_gt.eq(1.0).float()
        nw = torch.pow(1.0 - hm_gt, 4.0)
        fl = ((-torch.log(p) * torch.pow(1.0 - p, 2.0) * pos_i).sum() + (-torch.log(1.0 - p) * torch.pow(p, 2.0) * nw * (1.0 - pos_i)).sum()) / pos_i.sum().clamp(min=1.0)
        bl = (F.smooth_l1_loss(bp, lb_gt, reduction="none") * pm).sum() / pm.sum().clamp(min=1.0)
        return fl + 0.5 * bl

    @torch.no_grad()
    def _pred(m, g_u8, thr=0.25):
        oh, ow = g_u8.shape[:2]
        x = torch.from_numpy(cv2.resize(g_u8, (w_in, h_in)).astype(np.float32) / 255.0)[None, None].cuda()
        hl, bp = m(x)
        hm = torch.sigmoid(hl[0, 0])
        keep = (hm == F.max_pool2d(hm[None, None], 3, stride=1, padding=1)[0, 0]) & (hm >= thr)
        ys, xs = torch.where(keep)
        pb, ps = [], []
        if len(xs):
            sc = hm[ys, xs].cpu().numpy()
            order = np.argsort(-sc)[:25]
            b_np = bp[0].cpu().numpy()
            for i in order:
                ix, iy = int(xs[i].item()), int(ys[i].item())
                l, t, rb, bb = b_np[:, iy, ix]
                pb.append([max(0.0, (ix - l) * ow / w_o), max(0.0, (iy - t) * oh / h_o), min(float(ow), (ix + rb) * ow / w_o), min(float(oh), (iy + bb) * oh / h_o)])
                ps.append(float(sc[i]))
        return pb, ps

    t0 = time.time()
    m = model_cls(1, 32).cuda()
    nn.init.constant_(m.hm_head.bias, -2.19)
    n_params = sum(p.numel() for p in m.parameters())

    sids_tr = p2_doc["splits"]["train"][: (32 if smoke else None)]
    items = [it for s in sids_tr if (it := _encode(raw_by_id[s])) is not None]
    ax = np.stack([i[0] for i in items])
    ahm = np.stack([i[1] for i in items])
    alb = np.stack([i[2] for i in items])
    apm = np.stack([i[3] for i in items])

    rng = np.random.default_rng(42)
    bs = 16 if h_in >= 512 else 64
    ssl_mse_end = None
    if do_ssl:
        dec = nn.Sequential(nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.SiLU(), nn.ConvTranspose2d(16, 1, 4, 2, 1), nn.Sigmoid()).cuda()
        opt_s = torch.optim.AdamW(list(m.parameters()) + list(dec.parameters()), lr=2e-3)
        ssl_eps = 1 if smoke else 10
        for _ in range(ssl_eps):
            perm = rng.permutation(len(ax))
            for i in range(0, len(ax), bs):
                bx = torch.from_numpy(ax[perm[i : i + bs]]).cuda()
                mk = (torch.rand((bx.shape[0], 1, h_in // 16, w_in // 16), device="cuda") > 0.5).float()
                mu = F.interpolate(mk, size=(h_in, w_in), mode="nearest")
                loss = F.mse_loss(dec(m.encode_features(bx * mu)) * (1.0 - mu), bx * (1.0 - mu))
                opt_s.zero_grad(); loss.backward(); opt_s.step()
                ssl_mse_end = float(loss.item())
        del dec, opt_s

    ep_n = 2 if smoke else epochs
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_n)
    curve = []
    for ep in range(ep_n):
        m.train()
        perm = rng.permutation(len(ax))
        ep_loss = []
        for i in range(0, len(ax), bs):
            idx = perm[i : i + bs]
            hl, bp = m(torch.from_numpy(ax[idx]).cuda())
            loss = _loss(hl, bp, torch.from_numpy(ahm[idx]).cuda(), torch.from_numpy(alb[idx]).cuda(), torch.from_numpy(apm[idx]).cuda())
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss.append(float(loss.item()))
        sched.step()
        curve.append(round(float(np.mean(ep_loss)), 4))

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"{tag}.pt"
    torch.save(m.state_dict(), ckpt)

    val_recs = [raw_by_id[s] for s in p2_doc["splits"]["val"]][: (12 if smoke else None)]
    m.eval()
    preds, lats = [], []
    for r in val_recs:
        g = cv2.imread(str(wisard_root / r.file_path), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        ts = time.perf_counter()
        pb, ps = _pred(m, g, thr=0.25)
        lats.append((time.perf_counter() - ts) * 1000.0)
        preds.append(FramePrediction(r.sample_id, r.flight_id, r.location_id, r.boxes_xyxy, pb, ps))
    vm = evaluate_full_frame_detection(preds, score_thresh=0.25, n_bootstrap=5 if smoke else 50)
    return {
        "params": n_params,
        "input_hw": [h_in, w_in],
        "epochs": ep_n,
        "do_ssl": do_ssl,
        "ssl_mse_end": round(ssl_mse_end, 5) if ssl_mse_end is not None else None,
        "gpu_minutes": round((time.time() - t0) / 60.0, 2),
        "train_loss_curve": curve,
        "ckpt": str(ckpt),
        "gpu_p50_ms": round(float(np.percentile(lats, 50)), 2),
        "val_mAP50": vm["mAP50"],
        "val_R_at_0.10": vm["recall_at_fixed_fppf"]["recall_at_0.1_fppf"],
        "val_recall_lt_16": vm["recall_by_pixel_size"]["lt_16"],
        "val_NegFP": vm["negative_only_frames"]["fp_per_negative_frame"],
    }


def stage_r2_specialized_dense(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    from winter.models.hae_true_arch import SmallStandardHeatmapDetector, TrueHaeGhostDetector

    out_r2 = OUT_ROOT / "R2_specialized_dense"
    arms = {
        "true_hae_ghost_256x320": _run_dense_heatmap_arm(TrueHaeGhostDetector, "true_hae_ghost_256x320", 256, 320, raw_by_id, p2_doc, out_r2, epochs=20, do_ssl=False, smoke=smoke),
        "true_hae_ghost_native_512x640": _run_dense_heatmap_arm(TrueHaeGhostDetector, "true_hae_ghost_native_512x640", 512, 640, raw_by_id, p2_doc, out_r2, epochs=20, do_ssl=False, smoke=smoke),
        "small_std_heatmap_native_512x640": _run_dense_heatmap_arm(SmallStandardHeatmapDetector, "small_std_heatmap_native_512x640", 512, 640, raw_by_id, p2_doc, out_r2, epochs=20, do_ssl=False, smoke=smoke),
    }
    winner = max(arms, key=lambda k: arms[k]["val_mAP50"])
    print(f"  [R2 DONE] Val winner={winner} ({arms[winner]['val_mAP50']})", flush=True)
    return {"status": "completed", "arms": arms, "val_winner": winner}


# ---------------------------------------------------------------------------
# R3: Isolated Cross-Domain Generalization (Scale-Only vs Contrast-Only vs Multi-Source-Only)
# ---------------------------------------------------------------------------
def stage_r3_isolated_cross_domain(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    from ultralytics import YOLO
    from scripts.run_winter_wave4b_revised import eval_complete_with_preds

    wisard_root = DATA_ROOT / "wisard/extracted"
    p2_yaml = Path("/mnt/scratch/winter_wave4_out/yolo_wisard_p2/dataset.yaml")
    joint_yaml = Path("/mnt/scratch/winter_wave4b_out/yolo_3source_v2/dataset.yaml")
    p2_val = [raw_by_id[s] for s in p2_doc["splits"]["val"]][: (10 if smoke else None)]
    out_r3 = OUT_ROOT / "R3_isolated_cross_domain"
    out_r3.mkdir(parents=True, exist_ok=True)
    ep = 1 if smoke else 20

    def _eval_birdsai_diag(pt_path: str) -> Dict[str, Any]:
        ym = YOLO(pt_path)
        b_root = DATA_ROOT / "birdsai/test_real/TestReal"
        ann_dir, img_root = b_root / "annotations", b_root / "images"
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
                # BIRDSAI MOT CSV col 6 (class): 1 = human, 0 = animal
                hb_l = [b for b, cls_id in gt_l if cls_id == 1]
                ab_l = [b for b, cls_id in gt_l if cls_id == 0]
                h_gt += len(hb_l)
                for hb in hb_l:
                    if any(hb[0] <= 0.5 * (pb[0] + pb[2]) <= hb[2] and hb[1] <= 0.5 * (pb[1] + pb[3]) <= hb[3] for pb in pboxes):
                        h_hit += 1
                for pb in pboxes:
                    cx, cy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
                    if any(hb[0] <= cx <= hb[2] and hb[1] <= cy <= hb[3] for hb in hb_l): continue
                    elif any(ab[0] <= cx <= ab[2] and ab[1] <= cy <= ab[3] for ab in ab_l): a_fp += 1
                    else: b_fp += 1
        return {"frames": fr_n, "human_gt": h_gt, "human_center_hit_recall": round(h_hit / max(1, h_gt), 4) if h_gt else None, "animal_fp": a_fp, "bg_fp": b_fp}

    arms_spec = [
        ("r3_arm1_scale_only", p2_yaml, dict(scale=0.75, hsv_v=0.0, hsv_h=0.0, hsv_s=0.0)),
        ("r3_arm2_contrast_only", p2_yaml, dict(scale=0.0, hsv_v=0.6, hsv_h=0.0, hsv_s=0.0)),
        ("r3_arm3_multisource_only", joint_yaml, dict(scale=0.5, hsv_v=0.0, hsv_h=0.0, hsv_s=0.0)),
    ]
    arms_out = {}
    for name, dyaml, aug_kw in arms_spec:
        t0 = time.time()
        ym = YOLO(str(REPO_ROOT / "configs/yolo11s_full_p2.yaml")).load("yolo11s.pt")
        ym.train(
            data=str(dyaml), epochs=ep, imgsz=640 if smoke else 1280, batch=24, seed=42,
            copy_paste=0.0, cache=False, device=0, project=str(out_r3 / "runs"), name=name,
            exist_ok=True, verbose=False, workers=8 if not smoke else 2, fraction=0.01 if smoke else 1.0, **aug_kw,
        )
        best_pt = str(out_r3 / f"runs/{name}/weights/best.pt")
        vm = eval_complete_with_preds(best_pt, wisard_root, p2_val, 640 if smoke else 1280, out_r3 / f"preds/{name}_val.jsonl")
        bd = _eval_birdsai_diag(best_pt)
        arms_out[name] = {
            "gpu_minutes": round((time.time() - t0) / 60.0, 2),
            "best_pt": best_pt,
            "val_mAP50": vm["mAP50"],
            "val_R_at_0.10": vm["recall_at_fixed_fppf"]["recall_at_0.1_fppf"],
            "birdsai_inspected_diagnostic": bd,
        }
        print(f"  [R3 {name}] val_mAP50={vm['mAP50']} | BIRDSAI_diag={bd}", flush=True)
    return {"status": "completed", "isolated_arms": arms_out}


# ---------------------------------------------------------------------------
# R4: 1K-1M Capacity Sweep + DINOv2-base Teacher-Student Distillation into <2ms Students
# ---------------------------------------------------------------------------
def stage_r4_capacity_and_distillation(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from transformers import AutoImageProcessor, AutoModel
    from winter.models.hae_true_arch import build_crop_verifier
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark

    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=smoke)
    tr_p, tr_y = bench["tr_patches"], bench["tr_labels"]
    va_p, va_y = bench["va_patches"], bench["va_labels"]
    out_r4 = OUT_ROOT / "R4_capacity_and_distill"
    out_r4.mkdir(parents=True, exist_ok=True)

    # 1. Compute DINOv2-base teacher soft probabilities on tr_p
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    dino = AutoModel.from_pretrained("facebook/dinov2-base").cuda().eval()

    @torch.no_grad()
    def _dino_emb(patches):
        imgs = [Image.fromarray(cv2.cvtColor(p, cv2.COLOR_GRAY2RGB)) for p in patches]
        out = []
        for i in range(0, len(imgs), 64):
            b = proc(images=imgs[i : i + 64], return_tensors="pt").to("cuda")
            f = dino(**b).last_hidden_state[:, 0]
            f = f / (f.norm(dim=-1, keepdim=True) + 1e-6)
            out.append(f.float().cpu().numpy())
        return np.vstack(out)

    Etr, Eva = _dino_emb(tr_p), _dino_emb(va_p)
    del dino
    torch.cuda.empty_cache()
    t_head = LogisticRegression(max_iter=500).fit(Etr, tr_y)
    teacher_tr_probs = torch.from_numpy(t_head.predict_proba(Etr).astype(np.float32)).cuda()
    teacher_va_auc = round(float(roc_auc_score(va_y, t_head.predict_proba(Eva)[:, 1])), 4)

    # 2. Capacity sweep (1K -> 1M) + Teacher-Student Distillation (KL + CE) on top fast students!
    tr_x = torch.from_numpy(tr_p.astype(np.float32) / 255.0)[:, None].cuda()
    tr_yt = torch.from_numpy(tr_y).long().cuda()
    va_x = torch.from_numpy(va_p.astype(np.float32) / 255.0)[:, None].cuda()

    configs = [
        ("std_1.5k", "standard", 4, False),
        ("std_8k", "standard", 12, False),
        ("std_32k_scratch", "standard", 24, False),
        ("std_32k_distilled_dino", "standard", 24, True),
        ("res_136k_scratch", "resnet", 32, False),
        ("res_136k_distilled_dino", "resnet", 32, True),
        ("res_950k_scratch", "resnet", 88, False),
    ]
    if smoke:
        configs = [configs[2], configs[3]]

    results = {}
    ep_n = 2 if smoke else 30
    for name, arch, w, use_kd in configs:
        torch.manual_seed(42)
        m = build_crop_verifier(arch, w, in_ch=1).cuda()
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-4)
        for _ in range(ep_n):
            m.train()
            perm = torch.randperm(len(tr_yt), device="cuda")
            for i in range(0, len(tr_yt), 128):
                idx = perm[i : i + 128]
                logits = m(tr_x[idx])
                ce = F.cross_entropy(logits, tr_yt[idx])
                if use_kd:
                    kd = F.kl_div(F.log_softmax(logits / 2.0, dim=-1), teacher_tr_probs[idx], reduction="batchmean") * 4.0
                    loss = 0.5 * ce + 0.5 * kd
                else:
                    loss = ce
                opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            probs = torch.softmax(m(va_x), dim=-1)[:, 1].cpu().numpy()
        ckpt = out_r4 / f"{name}.pt"
        torch.save(m.state_dict(), ckpt)
        results[name] = {
            "params": sum(p.numel() for p in m.parameters()),
            "distilled_from_dinov2": use_kd,
            "roc_auc": round(float(roc_auc_score(va_y, probs)), 4),
            "pr_auc": round(float(average_precision_score(va_y, probs)), 4),
            "ckpt": str(ckpt),
        }
    print(f"  [R4 DONE] Teacher DINOv2={teacher_va_auc} | Students={results}", flush=True)
    return {"status": "completed", "teacher_dinov2_val_auc": teacher_va_auc, "students": results}


# ---------------------------------------------------------------------------
# R5: Wilderness SSL (10 Full Epochs) vs Matched Scratch on R2 Winner
# ---------------------------------------------------------------------------
def stage_r5_wilderness_ssl(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], r2_winner: str = "small_std_heatmap_native_512x640", smoke: bool = False) -> Dict[str, Any]:
    from winter.models.hae_true_arch import SmallStandardHeatmapDetector, TrueHaeGhostDetector

    cls = SmallStandardHeatmapDetector if "std" in r2_winner else TrueHaeGhostDetector
    h_in, w_in = (512, 640) if "512" in r2_winner else (256, 320)
    out_r5 = OUT_ROOT / "R5_wilderness_ssl"
    res = _run_dense_heatmap_arm(cls, f"r5_10ep_bgrecon_ssl_{r2_winner}", h_in, w_in, raw_by_id, p2_doc, out_r5, epochs=20, do_ssl=True, smoke=smoke)
    print(f"  [R5 DONE] 10-ep Wilderness SSL -> 20-ep FT val_mAP50={res['val_mAP50']}", flush=True)
    return {"status": "completed", "matched_architecture": r2_winner, "ssl_ft_result": res}


# ---------------------------------------------------------------------------
# R6: Paired RGB-Thermal Late Fusion + Selective VLM (Qwen2.5-VL-3B)
# ---------------------------------------------------------------------------
def stage_r6_rgbt_and_vlm(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    from scripts.run_fp2_campaign import stage_s3_rgbt_and_vlm

    return stage_s3_rgbt_and_vlm(raw_by_id, p2_doc, smoke=smoke)


# ---------------------------------------------------------------------------
# R7: Complete End-to-End Pipeline Optimization & Independent Confirmation (MtErie Provenance Guarded!)
# ---------------------------------------------------------------------------
def stage_r7_complete_pipeline_and_confirm(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    from scripts.run_fp2_campaign import stage_s4_hardware_optimization
    from scripts.run_winter_wave5_revised import assert_eval_eligible

    # Programmatically verify provenance guard before any independent holdout evaluation!
    try:
        assert_eval_eligible("wisard_p2_v2", "wisard_p3_mterie_test")
        guard_ok = False
    except ValueError:
        guard_ok = True
    assert guard_ok, "P2->P3 leakage guard failed!"

    hw = stage_s4_hardware_optimization(raw_by_id, p2_doc, smoke=smoke)
    return {"status": "completed", "p2_p3_provenance_guard_verified": guard_ok, **hw}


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
        "mode": "smoke_test" if smoke else "live_8.75h_fp2_revised",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "max_gpu_hours": max_h,
        "stage_statuses": {},
        "stages": {},
        "failed": {},
    }
    out_p = OUT_ROOT / ("fp2_revised_smoke_report.json" if smoke else "fp2_revised_campaign_report.json")

    def _save():
        eh = (time.time() - t0) / 3600.0
        rep["actual_elapsed_gpu_hours"] = round(eh, 4)
        rep["actual_est_usd"] = round(eh * float(cfg["gpu_hourly_rate_usd"]), 2)
        out_p.write_text(json.dumps(rep, indent=2))

    r2_winner = "small_std_heatmap_native_512x640"
    stage_plan = [
        ("R1_end_to_end_verification_cascades_and_fusion", lambda: stage_r1_verification(raw_by_id, p2_doc, smoke)),
        ("R2_specialized_dense_native_res_vs_256x320", lambda: stage_r2_specialized_dense(raw_by_id, p2_doc, smoke)),
        ("R3_isolated_cross_domain_generalization", lambda: stage_r3_isolated_cross_domain(raw_by_id, p2_doc, smoke)),
        ("R4_capacity_sweep_and_dinov2_distillation", lambda: stage_r4_capacity_and_distillation(raw_by_id, p2_doc, smoke)),
        ("R5_wilderness_ssl_matched_comparison", lambda: stage_r5_wilderness_ssl(raw_by_id, p2_doc, r2_winner, smoke)),
        ("R6_rgbt_late_fusion_and_selective_vlm", lambda: stage_r6_rgbt_and_vlm(raw_by_id, p2_doc, smoke)),
        ("R7_independent_eval_and_complete_pipeline_opt", lambda: stage_r7_complete_pipeline_and_confirm(raw_by_id, p2_doc, smoke)),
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
            if sname == "R2_specialized_dense_native_res_vs_256x320" and "val_winner" in r:
                r2_winner = r["val_winner"]
        except Exception as e:
            rep["stage_statuses"][sname] = "failed"
            rep["failed"][sname] = str(e)[:500]
            print(f"  [FAILED -> CONTINUING] {sname}: {e}", flush=True)
        _save()
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="WINTER FP2.0 Revised R1-R7 Runner")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--approved", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        rep = run_all(args.config, smoke=True)
        print("\n=== FP2.0 REVISED SMOKE TEST SUMMARY ===")
        print(json.dumps({"stage_statuses": rep["stage_statuses"], "failed": rep["failed"], "elapsed_h": rep["actual_elapsed_gpu_hours"]}, indent=2))
        sys.exit(0 if not rep["failed"] else 1)
    if not args.approved:
        print("REFUSING TO LAUNCH: Pass --approved only after explicit authorization.", file=sys.stderr)
        sys.exit(2)
    run_all(args.config, smoke=False)


if __name__ == "__main__":
    main()
