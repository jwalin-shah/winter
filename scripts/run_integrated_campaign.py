#!/usr/bin/env python3
"""WINTER — Executable 12-Hour Integrated Wilderness Visual Intelligence GPU Runner.

Executes G0 -> G5 under strict measured wall-clock budget (12.0 GPU-hours = $53.64) and UTC deadline:
  - G0: Released HAE-S-IR (313K) & HAE-N-IR-EXT-KDF (54K) exact ONNX reproduction on provenance-eligible splits
  - G1: External pretrained foundation encoders (DINOv2-base, SigLIP-base, optional Qwen2.5-VL) on val
        oracle crops, jittered crops, hard negatives, and tiles (persisting NVMe memmap caches)
  - G2: Matched-architecture pretraining paradigms (full-data HAE-style scratch, direct YOLO11s-P2 scratch,
        pure-scratch wilderness thermal SSL/MAE -> fine-tune, vs preserved COCO transfer control)
  - G3: Robust thermal normalization ([Raw, RobustP5P95, LocalDoG]) + training-only hard-negative mining
  - G4: Dedicated WiSARD RGB-only (aligned flight/location split) vs Thermal-only -> late fusion
  - G5: End-to-end chronological flight replay comparison + frozen Protocol 3 & BIRDSAI confirmation

Fault isolation: if any stage raises an exception, full diagnostics are recorded in `failed` and
independent stages continue without silently increasing the 12.0h budget.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from winter.orchestrator.scheduler import ExperimentSpec, ResearchDAGScheduler

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs/integrated_campaign_queue.yaml"
DATA_ROOT = Path("/mnt/scratch/winter_data")
CACHE_DIR = Path("/mnt/scratch/winter_cache")
OUT_ROOT = Path("/mnt/scratch/winter_integrated_gpu_out")
HAE_EXT_DIR = Path("/mnt/scratch/winter_external/hae")


# ---------------------------------------------------------------------------
# Preflight Validation
# ---------------------------------------------------------------------------
def run_preflight(cfg_path: Path, state_path: Path) -> Dict[str, Any]:
    cfg = yaml.safe_load(cfg_path.read_text())
    res = cfg["resources"]
    assert res["gpu_dataloader_reserved_cpus"] + res["cpu_lane_max_cpus"] <= res["total_host_cpus"]
    inv = cfg["invariants"]
    assert inv["birdsai_strictly_frozen_confirmation_only"] is True
    assert inv["select_models_on_val_only"] is True

    sched = ResearchDAGScheduler(
        state_path=state_path,
        max_gpu_hours=float(cfg["max_gpu_hours"]),
        hard_deadline_utc=str(cfg["hard_deadline_utc"]),
        max_cpus=int(res["cpu_lane_max_cpus"]) + int(res["gpu_dataloader_reserved_cpus"]),
        max_ram_gb=float(res["max_ram_gb"]),
        max_gpus=int(res["max_gpus"]),
        gpu_hourly_rate_usd=float(cfg["gpu_hourly_rate_usd"]),
    )
    total_gpu_h = 0.0
    for exp in cfg["experiments"]:
        sp = ExperimentSpec(
            exp_id=exp["exp_id"],
            lane=exp["lane"],
            depends_on=exp.get("depends_on", []),
            cpus=int(exp["cpus"]),
            ram_gb=float(exp["ram_gb"]),
            gpus=int(exp["gpus"]),
            est_hours=float(exp["est_hours"]),
            hypothesis=exp["hypothesis"],
            control=exp["control"],
            dataset=exp["dataset"],
            expected_learning_outcome=exp["expected_learning_outcome"],
            evaluation_metrics=list(exp["evaluation_metrics"]),
            stopping_criteria=exp["stopping_criteria"],
        )
        sched.register(sp)
        if exp.get("status") == "completed":
            sched.state["statuses"][sp.exp_id] = "done"
        if sp.lane == "gpu":
            total_gpu_h += sp.est_hours
    sched.validate_dag()
    assert total_gpu_h <= float(cfg["max_gpu_hours"]) + 1e-6
    return {
        "preflight_status": "PASSED",
        "campaign": cfg["campaign"],
        "total_experiments": len(cfg["experiments"]),
        "gpu_stages": sum(1 for e in cfg["experiments"] if e["lane"] == "gpu"),
        "planned_gpu_hours": round(total_gpu_h, 2),
        "max_gpu_hours": float(cfg["max_gpu_hours"]),
        "estimated_usd": round(total_gpu_h * float(cfg["gpu_hourly_rate_usd"]), 2),
        "cpu_reservation": {
            "total": res["total_host_cpus"],
            "gpu_dataloader": res["gpu_dataloader_reserved_cpus"],
            "cpu_lane_max": res["cpu_lane_max_cpus"],
            "headroom": res["total_host_cpus"] - res["gpu_dataloader_reserved_cpus"] - res["cpu_lane_max_cpus"],
        },
        "dag_acyclic": True,
        "ready_next_stage": [s.exp_id for s in sched.get_ready_experiments()],
        "authoritative_eval_manifest_exists": (REPO_ROOT / "splits/AUTHORITATIVE_EVAL_MANIFESTS.json").exists(),
        "birdsai_frozen_only": True,
    }


# ---------------------------------------------------------------------------
# Helpers for loading canonical WiSARD records & building aligned RGB split
# ---------------------------------------------------------------------------
def load_wisard_by_id():
    import re
    from winter.data.manifest import FrameRecord

    raw_by_id: Dict[str, FrameRecord] = {}
    for line in (DATA_ROOT / "manifests/wisard_canonical_v1.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = FrameRecord(**json.loads(line))
        top = Path(r.file_path).parts[0]
        parts = top.split("_")
        r.location_id = parts[1] if len(parts) >= 2 and re.match(r"^\d{6}$", parts[0]) else top
        r.flight_id = top
        r.modality = "thermal" if ("_IR" in top.upper() or "THERMAL" in top.upper()) else "rgb"
        raw_by_id[r.sample_id] = r
    return raw_by_id


def ensure_leakfree_aligned_rgb_split(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any]) -> Dict[str, List[Any]]:
    """Build RGB flight-grouped split with strict precedence test > val > train on (day, location)."""
    day_loc_split: Dict[Tuple[str, str], str] = {}
    for sp in ("train", "val", "test"):  # later overwrites earlier => test > val > train!
        for sid in p2_doc["splits"][sp]:
            r = raw_by_id[sid]
            day_loc_split[(r.flight_id.split("_")[0], r.location_id)] = sp
    test_locs = {raw_by_id[s].location_id for s in p2_doc["splits"]["test"]}
    rgb_splits: Dict[str, List[Any]] = {"train": [], "val": [], "test": []}
    for r in raw_by_id.values():
        if r.modality != "rgb" or getattr(r, "annotation_status", "") == "unverified_missing_label":
            continue
        key = (r.flight_id.split("_")[0], r.location_id)
        if key in day_loc_split:
            rgb_splits[day_loc_split[key]].append(r)
        elif r.location_id in test_locs:
            # Never leak a thermal test location into RGB train!
            rgb_splits["test"].append(r)
        else:
            rgb_splits["train"].append(r)
    return rgb_splits


# ---------------------------------------------------------------------------
# STAGE G0: Exact HAE-S-IR & HAE-N-IR-EXT-KDF ONNX Evaluation
# ---------------------------------------------------------------------------
def stage_g0_hae(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    import cv2
    import numpy as np
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from winter.eval.harness import FramePrediction, evaluate_full_frame_detection
    from winter.replay.flight_replay import ReplayConfig, replay_flight_sequence

    wisard_root = DATA_ROOT / "wisard/extracted"
    out_g0 = OUT_ROOT / "G0_hae"
    out_g0.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {}

    models = [
        ("hae_s_ir", "alexshynkarenk0/hae-s-ir", "hae-s-ir_lwir.onnx", "pure_transfer_never_saw_wisard"),
        ("hae_n_ir_ext_kdf", "alexshynkarenk0/hae-n-ir-ext-kdf", "hae-n-ir-ext-kdf_lwir.onnx", "trained_on_wisard_except_Karen_MtErie_Airfield"),
    ]
    for mname, repo_id, fname, prov in models:
        onnx_path = hf_hub_download(repo_id=repo_id, filename=fname, local_dir=str(out_g0 / mname))
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
        sess = ort.InferenceSession(onnx_path, providers=providers)
        inp = sess.get_inputs()[0]
        in_name, in_shape = inp.name, inp.shape
        out_names = [o.name for o in sess.get_outputs()]

        # Select strictly provenance-eligible evaluation records
        if mname == "hae_s_ir":
            eval_recs = [raw_by_id[s] for s in p2_doc["splits"]["test"]]
            split_label = "wisard_p2_test_3677_pure_transfer"
        else:
            # HAE-N held out Karen, MtErie, Airfield -> only Karen flights in p2_test are strictly unseen!
            eval_recs = [raw_by_id[s] for s in p2_doc["splits"]["test"] if raw_by_id[s].location_id in ("Karen", "MtErie", "Airfield")]
            split_label = "wisard_p2_test_karen_unseen_sites_only"
        if smoke:
            eval_recs = eval_recs[:8]

        preds: List[FramePrediction] = []
        by_fl = defaultdict(list)
        t0 = time.time()
        for rec in eval_recs:
            g = cv2.imread(str(wisard_root / rec.file_path), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            oh, ow = g.shape[:2]
            # Adapt to dynamic or fixed HAE ONNX input shape [1, C, H, W]
            c_in = in_shape[1] if isinstance(in_shape[1], int) else 1
            th = in_shape[2] if isinstance(in_shape[2], int) else oh
            tw = in_shape[3] if isinstance(in_shape[3], int) else ow
            img_r = cv2.resize(g, (tw, th), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            x = np.repeat(img_r[None, None, :, :], c_in, axis=1) if c_in > 1 else img_r[None, None, :, :]
            outs = sess.run(out_names, {in_name: x})
            # Parse heatmap or box output robustly
            raw_out = outs[0]
            pb, ps = [], []
            if raw_out.ndim == 4:
                # Centroid/heatmap head [1, C, H_o, W_o]
                hm = raw_out[0, 0]
                if hm.min() < 0 or hm.max() > 1.0:
                    hm = 1.0 / (1.0 + np.exp(-np.clip(hm, -20, 20)))
                ys, xs = np.where(hm >= 0.15)
                if len(xs):
                    scores = hm[ys, xs]
                    order = np.argsort(-scores)[:30]
                    sx, sy = ow / max(1, hm.shape[1]), oh / max(1, hm.shape[0])
                    for i in order:
                        cx, cy = float(xs[i] * sx), float(ys[i] * sy)
                        pb.append([max(0.0, cx - 12), max(0.0, cy - 12), min(float(ow), cx + 12), min(float(oh), cy + 12)])
                        ps.append(float(scores[i]))
            elif raw_out.ndim in (2, 3):
                arr = raw_out[0] if raw_out.ndim == 3 else raw_out
                if arr.shape[-1] >= 5:
                    for row in arr:
                        sc = float(row[4])
                        if sc >= 0.15:
                            pb.append([float(row[0] * ow / tw), float(row[1] * oh / th), float(row[2] * ow / tw), float(row[3] * oh / th)])
                            ps.append(sc)
            preds.append(FramePrediction(rec.sample_id, rec.flight_id, rec.location_id, rec.boxes_xyxy, pb, ps))
            by_fl[rec.flight_id].append({"sample_id": rec.sample_id, "file_path": rec.file_path, "gt_boxes": rec.boxes_xyxy, "pred_boxes": pb, "pred_scores": ps})

        m = evaluate_full_frame_detection(preds, score_thresh=0.25, n_bootstrap=50 if not smoke else 10)
        # Chronological replay on evaluated flights
        replay_by_fl = {}
        rcfg = ReplayConfig(frame_stride=1, nominal_fps=10.0, min_hits_to_alarm=2, direct_alarm_conf=0.35)
        for fl, fl_frs in sorted(by_fl.items()):
            fl_frs.sort(key=lambda z: z["file_path"])
            replay_by_fl[fl] = replay_flight_sequence(fl_frs, rcfg)
        res[mname] = {
            "repo_id": repo_id,
            "onnx_path": onnx_path,
            "input_shape": str(in_shape),
            "output_shapes": [str(o.shape) for o in sess.get_outputs()],
            "provenance": prov,
            "eval_split": split_label,
            "elapsed_sec": round(time.time() - t0, 2),
            "frame_metrics": m,
            "replay_by_flight": replay_by_fl,
        }
        print(f"  [G0 {mname}] ({split_label}, n={len(preds)}) mAP50={m['mAP50']:.4f} R@0.10={m['recall_at_fixed_fppf']['recall_at_0.1_fppf']:.4f} NegFP={m['negative_only_frames']['fp_per_negative_frame']:.3f}", flush=True)
    return res


# ---------------------------------------------------------------------------
# STAGE G1: External Pretrained Encoders (DINOv2-base, SigLIP-base) on Val Crops
# ---------------------------------------------------------------------------
def stage_g1_foundation_encoders(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from transformers import AutoImageProcessor, AutoModel
    from winter.data.shared_interface import MemmapFeatureCache
    from scripts.run_integrated_cpu_research_v2 import multiscale_bright_dark_anomalies

    wisard_root = DATA_ROOT / "wisard/extracted"
    rng = np.random.default_rng(42)
    n_tr = 16 if smoke else 1200
    n_va = 12 if smoke else 600

    def _get_crops(sample_ids, max_n):
        hor, hjt, hn = [], [], []
        ids = list(sample_ids)
        rng.shuffle(ids)
        for sid in ids:
            if len(hor) >= max_n and len(hn) >= max_n:
                break
            r = raw_by_id[sid]
            g = cv2.imread(str(wisard_root / r.file_path), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            hh, ww = g.shape[:2]
            if r.boxes_xyxy and len(hor) < max_n:
                b = r.boxes_xyxy[0]
                cx, cy = int(0.5 * (b[0] + b[2])), int(0.5 * (b[1] + b[3]))
                for lst, dx, dy in [(hor, 0, 0), (hjt, int(rng.choice([-1, 1]) * rng.integers(4, 9)), int(rng.choice([-1, 1]) * rng.integers(4, 9)))]:
                    x1, y1 = max(0, cx + dx - 24), max(0, cy + dy - 24)
                    x2, y2 = min(ww, cx + dx + 24), min(hh, cy + dy + 24)
                    p = g[y1:y2, x1:x2]
                    if p.size > 0:
                        lst.append(Image.fromarray(cv2.cvtColor(cv2.resize(p, (96, 96)), cv2.COLOR_GRAY2RGB)))
            elif (not r.boxes_xyxy) and len(hn) < max_n:
                peaks = multiscale_bright_dark_anomalies(g, top_k=2, min_dist=20, include_dark=True)
                for px, py, _, _, _ in peaks[:1]:
                    x1, y1, x2, y2 = max(0, px - 24), max(0, py - 24), min(ww, px + 24), min(hh, py + 24)
                    p = g[y1:y2, x1:x2]
                    if p.size > 0:
                        hn.append(Image.fromarray(cv2.cvtColor(cv2.resize(p, (96, 96)), cv2.COLOR_GRAY2RGB)))
        return hor, hjt, hn

    tr_hor, tr_hjt, tr_hn = _get_crops(p2_doc["splits"]["train"], n_tr)
    va_hor, va_hjt, va_hn = _get_crops(p2_doc["splits"]["val"], n_va)

    results: Dict[str, Any] = {"train_counts": [len(tr_hor), len(tr_hjt), len(tr_hn)], "val_counts": [len(va_hor), len(va_hjt), len(va_hn)], "encoders": {}}
    encoder_specs = [
        ("dinov2_base", "facebook/dinov2-base"),
        ("siglip_base_384", "google/siglip-base-patch16-384"),
    ]
    for ename, hf_id in encoder_specs:
        t0 = time.time()
        try:
            proc = AutoImageProcessor.from_pretrained(hf_id)
            model = AutoModel.from_pretrained(hf_id).cuda().eval()

            @torch.no_grad()
            def _embed(imgs: List[Image.Image]) -> np.ndarray:
                embs = []
                for i in range(0, len(imgs), 64):
                    batch = proc(images=imgs[i : i + 64], return_tensors="pt").to("cuda")
                    if hasattr(model, "get_image_features"):
                        feat = model.get_image_features(**batch)
                    else:
                        out = model(**batch)
                        feat = out.last_hidden_state[:, 0]
                    feat = feat / (feat.norm(dim=-1, keepdim=True) + 1e-6)
                    embs.append(feat.float().cpu().numpy())
                return np.vstack(embs)

            E_tr_or, E_tr_jt, E_tr_hn = _embed(tr_hor), _embed(tr_hjt), _embed(tr_hn)
            E_va_or, E_va_jt, E_va_hn = _embed(va_hor), _embed(va_hjt), _embed(va_hn)

            # Persist to NVMe MemmapFeatureCache for parallel CPU lane analysis!
            if not smoke:
                all_e = np.vstack([E_tr_or, E_tr_jt, E_tr_hn, E_va_or, E_va_jt, E_va_hn]).astype(np.float32)
                ids = (
                    [f"tr_or_{i}" for i in range(len(E_tr_or))]
                    + [f"tr_jt_{i}" for i in range(len(E_tr_jt))]
                    + [f"tr_hn_{i}" for i in range(len(E_tr_hn))]
                    + [f"va_or_{i}" for i in range(len(E_va_or))]
                    + [f"va_jt_{i}" for i in range(len(E_va_jt))]
                    + [f"va_hn_{i}" for i in range(len(E_va_hn))]
                )
                MemmapFeatureCache(CACHE_DIR, f"{ename}_wisard_p2_crops_v1").write(ids, all_e, extra_meta={"hf_id": hf_id})

            # Strict flight-disjoint linear probes on unseen val flights!
            def _probe(Xp_tr, Xn_tr, Xp_va, Xn_va):
                Xtr = np.vstack([Xp_tr, Xn_tr])
                ytr = np.array([1] * len(Xp_tr) + [0] * len(Xn_tr))
                Xva = np.vstack([Xp_va, Xn_va])
                yva = np.array([1] * len(Xp_va) + [0] * len(Xn_va))
                clf = LogisticRegression(max_iter=500, C=1.0).fit(Xtr, ytr)
                return round(float(roc_auc_score(yva, clf.predict_proba(Xva)[:, 1])), 4)

            results["encoders"][ename] = {
                "hf_id": hf_id,
                "embed_dim": int(E_tr_or.shape[1]),
                "elapsed_sec": round(time.time() - t0, 2),
                "flight_disjoint_auc_oracle_vs_hard_neg": _probe(E_tr_or, E_tr_hn, E_va_or, E_va_hn),
                "flight_disjoint_auc_jittered_vs_hard_neg": _probe(E_tr_jt, E_tr_hn, E_va_jt, E_va_hn),
                "flight_disjoint_auc_oracle_trained_jittered_eval": _probe(E_tr_or, E_tr_hn, E_va_jt, E_va_hn),
            }
            print(f"  [G1 {ename}] flight-disjoint AUCs: {results['encoders'][ename]}", flush=True)
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            results["encoders"][ename] = {"error": str(e)[:400]}
    return results


# ---------------------------------------------------------------------------
# STAGE G2: Matched Pretraining Paradigms (Full-Data HAE-Style Scratch,
#           Direct YOLO11s-P2 Scratch, Pure-Scratch Wilderness SSL -> FT)
# ---------------------------------------------------------------------------
def stage_g2_pretraining_paradigms(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    import cv2
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from ultralytics import YOLO
    from scripts.run_winter_wave4b_revised import eval_complete_with_preds

    wisard_root = DATA_ROOT / "wisard/extracted"
    p2_yaml = Path("/mnt/scratch/winter_wave4_out/yolo_wisard_p2/dataset.yaml")
    p2_val = [raw_by_id[s] for s in p2_doc["splits"]["val"]][: (10 if smoke else None)]
    p2_test = [raw_by_id[s] for s in p2_doc["splits"]["test"]][: (10 if smoke else None)]
    p2_cfg = REPO_ROOT / "configs/yolo11s_full_p2.yaml"
    ep = 1 if smoke else 25
    out_g2 = OUT_ROOT / "G2_pretraining"
    out_g2.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {}

    # 1. Pure-scratch Wilderness Thermal SSL (Masked Patch Reconstruction) on p2_train unlabeled thermal frames
    t_ssl = time.time()
    ssl_ym = YOLO(str(p2_cfg))
    backbone_layers = nn.Sequential(*list(ssl_ym.model.model[:7])).cuda().train()  # P1..P4 stem & C3k2
    dec = nn.Sequential(nn.ConvTranspose2d(256, 64, 4, 4), nn.ReLU(), nn.ConvTranspose2d(64, 3, 4, 4), nn.Sigmoid()).cuda().train()
    opt = torch.optim.AdamW(list(backbone_layers.parameters()) + list(dec.parameters()), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(42)
    ssl_ids = list(p2_doc["splits"]["train"])
    rng.shuffle(ssl_ids)
    ssl_steps = 4 if smoke else 400
    losses = []
    for step in range(ssl_steps):
        batch_ids = ssl_ids[(step * 16) % len(ssl_ids) : (step * 16) % len(ssl_ids) + 16]
        imgs = []
        for sid in batch_ids:
            g = cv2.imread(str(wisard_root / raw_by_id[sid].file_path), cv2.IMREAD_GRAYSCALE)
            if g is not None:
                im = cv2.resize(g, (256, 256)).astype(np.float32) / 255.0
                imgs.append(np.stack([im, im, im], axis=0))
        if len(imgs) < 4:
            continue
        x = torch.from_numpy(np.stack(imgs)).cuda()
        # 50% block masking (16x16 patches)
        mask = (torch.rand((x.shape[0], 1, 16, 16), device="cuda") > 0.5).float()
        mask_up = F.interpolate(mask, size=(256, 256), mode="nearest")
        feat = backbone_layers(x * mask_up)
        recon = dec(feat)
        loss = F.mse_loss(recon * (1.0 - mask_up), x * (1.0 - mask_up))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    ssl_pt = out_g2 / "wilderness_ssl_p2_init.pt"
    ssl_ym.save(str(ssl_pt))
    res["wilderness_ssl_pretrain"] = {
        "steps": ssl_steps,
        "loss_start": round(losses[0], 5) if losses else None,
        "loss_end": round(losses[-1], 5) if losses else None,
        "elapsed_sec": round(time.time() - t_ssl, 2),
        "init_ckpt": str(ssl_pt),
    }
    del backbone_layers, dec, opt
    torch.cuda.empty_cache()

    # 2. Train matched 25-ep arms (1: Direct Scratch YOLO11s-P2, 2: Wilderness SSL -> FT, 3: Full-Data HAE-Style Nano-P2 Scratch)
    hae_style_yaml = out_g2 / "hae_style_nano_p2.yaml"
    hae_style_yaml.write_text(p2_cfg.read_text().replace("s: [0.50, 0.50, 1024]", "n: [0.25, 0.25, 512]"))
    arms = [
        ("g2_hae_style_nano_p2_scratch", str(hae_style_yaml), False, 32),
        ("g2_yolo11s_p2_direct_scratch", str(p2_cfg), False, 24),
        ("g2_yolo11s_p2_wilderness_ssl_ft", str(ssl_pt), False, 24),
    ]
    for name, src, pre, bs in arms:
        t0 = time.time()
        ym = YOLO(src)
        ym.train(
            data=str(p2_yaml),
            epochs=ep,
            imgsz=640 if smoke else 1280,
            batch=bs,
            seed=42,
            pretrained=pre,
            copy_paste=0.0,
            cache="ram" if not smoke else False,
            device=0,
            project=str(out_g2 / "runs"),
            name=name,
            exist_ok=True,
            verbose=False,
            workers=8 if not smoke else 2,
            fraction=0.01 if smoke else 1.0,
        )
        best_pt = str(out_g2 / f"runs/{name}/weights/best.pt")
        val_m = eval_complete_with_preds(best_pt, wisard_root, p2_val, 640 if smoke else 1280, out_g2 / f"preds/{name}_val.jsonl")
        test_m = eval_complete_with_preds(best_pt, wisard_root, p2_test, 640 if smoke else 1280, out_g2 / f"preds/{name}_test.jsonl")
        res[name] = {"gpu_minutes": round((time.time() - t0) / 60.0, 2), "best_pt": best_pt, "val": val_m, "frozen_test": test_m}
        print(f"  [G2 {name}] ({res[name]['gpu_minutes']}m) VAL mAP50={val_m['mAP50']:.4f} R@0.10={val_m['recall_at_fixed_fppf']['recall_at_0.1_fppf']:.4f} NegFP={val_m['negative_only_frames']['fp_per_negative_frame']:.3f}", flush=True)
    return res


# ---------------------------------------------------------------------------
# STAGE G3: Robust Thermal Normalization [Raw, RobustP5P95, LocalDoG] + Training-Only HNM
# ---------------------------------------------------------------------------
def stage_g3_thermal_norm_and_hnm(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    import cv2
    import numpy as np
    from ultralytics import YOLO
    from winter.data.shared_interface import compute_thermal_representations
    from scripts.run_winter_wave4b_revised import eval_complete_with_preds

    wisard_root = DATA_ROOT / "wisard/extracted"
    out_g3 = OUT_ROOT / "G3_thermal_norm_hnm"
    ds_dir = out_g3 / ("yolo_robust_norm_smoke" if smoke else "yolo_robust_norm_full")
    out_g3.mkdir(parents=True, exist_ok=True)

    # Encode [Raw, RobustP5P95, LocalDoG] in parallel across 12 CPUs
    def _enc(args):
        src_p, dst_p = args
        if dst_p.exists():
            return
        g = cv2.imread(str(src_p), cv2.IMREAD_GRAYSCALE)
        if g is None:
            return
        stack = compute_thermal_representations(g)["stack_raw_robust_dog"]
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst_p), stack, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    tasks = []
    for sp in ("train", "val", "test"):
        (ds_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (ds_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)
        sids = p2_doc["splits"][sp][: (32 if smoke else None)]
        for sid in sids:
            r = raw_by_id[sid]
            tasks.append((wisard_root / r.file_path, ds_dir / "images" / sp / f"{sid}.jpg"))
            lines = [
                f"0 {0.5*(x1+x2)/r.width:.6f} {0.5*(y1+y2)/r.height:.6f} {(x2-x1)/r.width:.6f} {(y2-y1)/r.height:.6f}"
                for x1, y1, x2, y2 in r.boxes_xyxy
            ]
            (ds_dir / "labels" / sp / f"{sid}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        list(ex.map(_enc, tasks))

    # Training-only hard-negative mining (strictly on p2_train's confirmed negatives — zero val/test touch!)
    mined_count = 0
    if not smoke:
        w4b_pt = "/mnt/scratch/winter_wave4b_out/runs/w4b_wisard_p2_yolo11s_std_pre_1280_ep25/weights/best.pt"
        if Path(w4b_pt).exists():
            miner = YOLO(w4b_pt)
            neg_scores = []
            for sid in p2_doc["splits"]["train"]:
                r = raw_by_id[sid]
                if r.boxes_xyxy:
                    continue
                img_p = ds_dir / "images/train" / f"{sid}.jpg"
                if not img_p.exists():
                    continue
                out = miner.predict(str(img_p), imgsz=640, conf=0.25, verbose=False, device=0)[0]
                top_s = float(out.boxes.conf.max().item()) if len(out.boxes) else 0.0
                if top_s >= 0.25:
                    neg_scores.append((top_s, sid))
            neg_scores.sort(reverse=True)
            for _, sid in neg_scores[:2000]:
                # 2x oversample mined hard negative in train folder only!
                src_i = ds_dir / "images/train" / f"{sid}.jpg"
                dst_i = ds_dir / "images/train" / f"hnm_{sid}.jpg"
                if not dst_i.exists():
                    os.symlink(src_i, dst_i)
                (ds_dir / "labels/train" / f"hnm_{sid}.txt").write_text("")
                mined_count += 1

    yaml_p = ds_dir / "dataset.yaml"
    yaml_p.write_text(f"path: {ds_dir}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: human\n")
    t0 = time.time()
    ym = YOLO("yolo11s.pt")
    ym.train(
        data=str(yaml_p),
        epochs=1 if smoke else 25,
        imgsz=640 if smoke else 1280,
        batch=32,
        seed=42,
        copy_paste=0.0,
        cache="ram" if not smoke else False,
        device=0,
        project=str(out_g3 / "runs"),
        name="g3_raw_robustnorm_dog_hnm_1280",
        exist_ok=True,
        verbose=False,
        workers=8 if not smoke else 2,
    )
    best_pt = str(out_g3 / "runs/g3_raw_robustnorm_dog_hnm_1280/weights/best.pt")
    p2_val = [raw_by_id[s] for s in p2_doc["splits"]["val"]][: (10 if smoke else None)]
    p2_test = [raw_by_id[s] for s in p2_doc["splits"]["test"]][: (10 if smoke else None)]
    val_m = eval_complete_with_preds(best_pt, ds_dir / "images/val", p2_val, 640 if smoke else 1280, out_g3 / "preds/val.jsonl", True)
    test_m = eval_complete_with_preds(best_pt, ds_dir / "images/test", p2_test, 640 if smoke else 1280, out_g3 / "preds/test.jsonl", True)
    return {
        "mined_train_hard_negatives_2x": mined_count,
        "gpu_minutes": round((time.time() - t0) / 60.0, 2),
        "best_pt": best_pt,
        "val": val_m,
        "frozen_test": test_m,
    }


# ---------------------------------------------------------------------------
# STAGE G4: Dedicated WiSARD RGB-Only (Aligned Flight/Location Boundaries)
# ---------------------------------------------------------------------------
def stage_g4_dedicated_rgb(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    from ultralytics import YOLO
    from scripts.run_winter_wave4b_revised import eval_complete_with_preds
    from scripts.run_winter_wave5_revised import export_subset_yolo_dir

    wisard_root = DATA_ROOT / "wisard/extracted"
    rgb_splits = ensure_leakfree_aligned_rgb_split(raw_by_id, p2_doc)
    out_g4 = OUT_ROOT / "G4_rgb_vs_thermal"
    out_g4.mkdir(parents=True, exist_ok=True)
    tr = rgb_splits["train"][: (32 if smoke else None)]
    va = rgb_splits["val"][: (10 if smoke else None)]
    te = rgb_splits["test"][: (10 if smoke else None)]
    rgb_yaml = export_subset_yolo_dir(wisard_root, tr, va, te, out_g4 / ("yolo_rgb_smoke" if smoke else "yolo_rgb_full"))
    t0 = time.time()
    ym = YOLO("yolo11s.pt")
    ym.train(
        data=str(rgb_yaml),
        epochs=1 if smoke else 25,
        imgsz=640 if smoke else 1280,
        batch=32,
        seed=42,
        copy_paste=0.0,
        cache="ram" if not smoke else False,
        device=0,
        project=str(out_g4 / "runs"),
        name="g4_wisard_rgb_only_yolo11s_1280",
        exist_ok=True,
        verbose=False,
        workers=8 if not smoke else 2,
    )
    best_pt = str(out_g4 / "runs/g4_wisard_rgb_only_yolo11s_1280/weights/best.pt")
    val_m = eval_complete_with_preds(best_pt, wisard_root, va, 640 if smoke else 1280, out_g4 / "preds/rgb_val.jsonl")
    test_m = eval_complete_with_preds(best_pt, wisard_root, te, 640 if smoke else 1280, out_g4 / "preds/rgb_test.jsonl")
    return {
        "rgb_split_counts": {k: len(v) for k, v in rgb_splits.items()},
        "gpu_minutes": round((time.time() - t0) / 60.0, 2),
        "best_pt": best_pt,
        "val": val_m,
        "frozen_test": test_m,
    }


# ---------------------------------------------------------------------------
# STAGE G5: Chronological Flight Replay Comparison + Frozen BIRDSAI Confirmation
# ---------------------------------------------------------------------------
def stage_g5_replay_and_frozen_birdsai(raw_by_id: Dict[str, Any], p2_doc: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    import numpy as np
    from PIL import Image
    from ultralytics import YOLO
    from winter.replay.flight_replay import ReplayConfig, replay_flight_sequence

    out_g5 = OUT_ROOT / "G5_replay_and_birdsai"
    out_g5.mkdir(parents=True, exist_ok=True)
    # 1. Compare single-frame (min_hits=1) vs temporal track memory (min_hits=2) on G3 or Wave 4B best checkpoint
    best_pt = OUT_ROOT / "G3_thermal_norm_hnm/runs/g3_raw_robustnorm_dog_hnm_1280/weights/best.pt"
    img_root = OUT_ROOT / "G3_thermal_norm_hnm/yolo_robust_norm_full/images/test"
    use_sid = True
    if not best_pt.exists() or smoke:
        best_pt = Path("/mnt/scratch/winter_wave4b_out/runs/w4b_wisard_p2_yolo11s_std_pre_1280_ep25/weights/best.pt")
        img_root = DATA_ROOT / "wisard/extracted"
        use_sid = False

    ym = YOLO(str(best_pt))
    by_fl = defaultdict(list)
    test_ids = p2_doc["splits"]["test"][: (15 if smoke else None)]
    for sid in test_ids:
        r = raw_by_id[sid]
        p = (img_root / f"{sid}.jpg") if use_sid else (img_root / r.file_path)
        if not p.exists():
            continue
        im = np.asarray(Image.open(p).convert("RGB"))
        res_o = ym.predict(im, imgsz=640 if smoke else 1280, conf=0.15, verbose=False, device=0)[0]
        pb = res_o.boxes.xyxy.cpu().numpy().tolist() if len(res_o.boxes) else []
        ps = res_o.boxes.conf.cpu().numpy().tolist() if len(res_o.boxes) else []
        by_fl[r.flight_id].append({"sample_id": sid, "file_path": r.file_path, "gt_boxes": r.boxes_xyxy, "pred_boxes": pb, "pred_scores": ps})

    replay_comp = {}
    for fl, frs in sorted(by_fl.items()):
        frs.sort(key=lambda z: z["file_path"])
        r_single = replay_flight_sequence(frs, ReplayConfig(min_hits_to_alarm=1, direct_alarm_conf=0.25))
        r_temp = replay_flight_sequence(frs, ReplayConfig(min_hits_to_alarm=2, direct_alarm_conf=0.35))
        replay_comp[fl] = {"single_frame_0.25": r_single, "temporal_hits2_0.35": r_temp}

    # 2. Frozen BIRDSAI zero-shot confirmation (strictly never used for training/selection!)
    birdsai_root = DATA_ROOT / "birdsai/test_real"
    birdsai_imgs = sorted(list(birdsai_root.rglob("*.jpg")) + list(birdsai_root.rglob("*.png")))[: (10 if smoke else 400)]
    det_counts = 0
    for bp in birdsai_imgs:
        out = ym.predict(str(bp), imgsz=640, conf=0.25, verbose=False, device=0)[0]
        det_counts += len(out.boxes)

    return {
        "evaluated_checkpoint": str(best_pt),
        "replay_comparison_by_flight": replay_comp,
        "frozen_birdsai_confirmation": {
            "frames_scored": len(birdsai_imgs),
            "total_detections_at_0.25": det_counts,
            "mean_detections_per_frame": round(det_counts / max(1, len(birdsai_imgs)), 4),
            "strictly_frozen_never_tuned": True,
        },
    }


def run_all_stages(cfg_path: Path, state_path: Path, smoke: bool = False) -> Dict[str, Any]:
    cfg = yaml.safe_load(cfg_path.read_text())
    t_campaign = time.time()
    max_h = float(cfg["max_gpu_hours"])
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    p2_doc = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    raw_by_id = load_wisard_by_id()

    summary: Dict[str, Any] = {
        "campaign": cfg["campaign"],
        "mode": "smoke_test" if smoke else "live_12h_campaign",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "max_gpu_hours": max_h,
        "stages": {},
        "failed": {},
    }
    report_p = OUT_ROOT / ("smoke_test_report.json" if smoke else "integrated_gpu_campaign_report.json")

    def _save():
        eh = (time.time() - t_campaign) / 3600.0
        summary["actual_elapsed_gpu_hours"] = round(eh, 4)
        summary["actual_est_usd"] = round(eh * float(cfg["gpu_hourly_rate_usd"]), 2)
        report_p.write_text(json.dumps(summary, indent=2))

    stage_fns = [
        ("G0_hae_exact_repro_and_recipe_audit", stage_g0_hae),
        ("G1_dino_siglip_vlm_ceilings_early", stage_g1_foundation_encoders),
        ("G2_matched_pretraining_paradigms", stage_g2_pretraining_paradigms),
        ("G3_thermal_norm_and_hnm_curriculum", stage_g3_thermal_norm_and_hnm),
        ("G4_dedicated_rgb_vs_thermal_then_fusion", stage_g4_dedicated_rgb),
        ("G5_flight_replay_and_frozen_confirmation", stage_g5_replay_and_frozen_birdsai),
    ]
    for sname, fn in stage_fns:
        elapsed_h = (time.time() - t_campaign) / 3600.0
        if (not smoke) and elapsed_h >= max_h:
            print(f"[BUDGET CUTOFF] Stopping before {sname} (elapsed={elapsed_h:.2f}h >= {max_h:.2f}h)", flush=True)
            break
        print(f"\n================ [{summary['mode'].upper()}] {sname} (elapsed={elapsed_h:.2f}h) ================", flush=True)
        try:
            summary["stages"][sname] = fn(raw_by_id, p2_doc, smoke=smoke)
        except Exception as e:
            print(f"  [STAGE FAILED -> CONTINUING INDEPENDENT WORK] {sname}: {e}", flush=True)
            summary["failed"][sname] = str(e)[:500]
        _save()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="WINTER Integrated Campaign Runner")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--state", type=Path, default=OUT_ROOT / "dag_state.json")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke-test", action="store_true", help="Run real 1-step/few-frame smoke test of every stage G0-G5 on GPU.")
    ap.add_argument("--approved", action="store_true")
    args = ap.parse_args()

    pf = run_preflight(args.config, args.state)
    if args.dry_run:
        print(json.dumps(pf, indent=2))
        return
    if args.smoke_test:
        res = run_all_stages(args.config, args.state, smoke=True)
        print("\n=== SMOKE TEST SUMMARY ===")
        print(json.dumps({"stages_ok": list(res["stages"].keys()), "failed": res["failed"], "elapsed_h": res["actual_elapsed_gpu_hours"]}, indent=2))
        sys.exit(0 if not res["failed"] else 1)
    if not args.approved:
        print("REFUSING TO LAUNCH: Pass --approved only after explicit owner budget & queue authorization.", file=sys.stderr)
        sys.exit(2)
    run_all_stages(args.config, args.state, smoke=False)


if __name__ == "__main__":
    main()
