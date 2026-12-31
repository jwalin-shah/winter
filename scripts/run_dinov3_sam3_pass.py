#!/usr/bin/env python3
"""WINTER Approved Targeted Pass (v2 — Fixed Benchmark + Hard Cutoff + Corrected BIRDSAI).

Fixes audited issues before running:
  1. Uses `shared_cand_bench_v2` (50% same-frame non-human DoG peaks >=24px from GT + 50% empty-frame
     peaks) instead of `v1` (which drew negatives only from empty frames and allowed scene recognition).
  2. Stores all v2 embeddings/probs under `U1_teacher_screening/bench_v2` (isolated from v1).
  3. Enforces an explicit `--max-minutes` wall-clock cutoff (default: 45 min).
  4. Re-scores top full-frame YOLO11l/x-P2 checkpoints on BIRDSAI using the verified class mapping
     (`col6 == 1` = human, `col6 == 0` = animal).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict

os.environ["HF_HOME"] = "/mnt/scratch/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = "/mnt/scratch/hf_cache/hub"

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path("/mnt/scratch/winter_data/wisard/extracted")
CACHE_DIR = Path("/mnt/scratch/winter_cache")
U1_V2_DIR = Path("/mnt/scratch/winter_fp4_overnight_out/U1_teacher_screening/bench_v2")
OUT_ROOT = Path("/mnt/scratch/winter_fp4_overnight_out/dinov3_sam3_pass_v2")


def _time_left_s(t0: float, max_minutes: float) -> float:
    return max_minutes * 60.0 - (time.time() - t0)


def _low_fpr(y_true, probs) -> Dict[str, float]:
    import numpy as np
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    neg, pos = probs[y_true == 0], probs[y_true == 1]

    def _r(fpr: float) -> float:
        if len(neg) == 0 or len(pos) == 0:
            return 0.0
        return round(float((pos >= float(np.quantile(neg, 1.0 - fpr))).mean()), 4)

    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "r_at_5pct_fpr": _r(0.05),
        "r_at_1pct_fpr": _r(0.01),
        "r_at_0_5pct_fpr": _r(0.005),
        "brier": round(float(brier_score_loss(y_true, np.clip(probs, 0.0, 1.0))), 4),
    }


def run_dinov3_suite_v2(raw_by_id, p2_doc, t0_global: float, max_minutes: float) -> Dict[str, Any]:
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from sklearn.linear_model import LogisticRegression
    from transformers import AutoImageProcessor, AutoModel
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark_v2

    bench = build_or_load_shared_candidate_benchmark_v2(raw_by_id, p2_doc, smoke=False)
    tr_p, tr_y, va_p, va_y = bench["tr_patches"], bench["tr_labels"], bench["va_patches"], bench["va_labels"]
    U1_V2_DIR.mkdir(parents=True, exist_ok=True)

    out: Dict[str, Any] = {"benchmark_meta": bench["meta"], "models": {}}
    # Include DINOv2-Giant & SigLIP2-SO400M alongside DINOv3-B/L/7B on the clean v2 benchmark
    for tag, repo, bs in [
        ("dinov2_giant", "facebook/dinov2-giant", 64),
        ("dinov3_base", "facebook/dinov3-vitb16-pretrain-lvd1689m", 64),
        ("dinov3_large", "facebook/dinov3-vitl16-pretrain-lvd1689m", 64),
        ("dinov3_7b", "facebook/dinov3-vit7b16-pretrain-lvd1689m", 16),
    ]:
        if _time_left_s(t0_global, max_minutes) < 120.0:
            out["models"][tag] = {"repo": repo, "status": "skipped_time_cutoff"}
            continue
        try:
            t0 = time.perf_counter()
            proc = AutoImageProcessor.from_pretrained(repo)
            model = AutoModel.from_pretrained(repo, torch_dtype=torch.bfloat16, device_map="cuda").eval()

            @torch.no_grad()
            def _emb(patches):
                imgs = [Image.fromarray(cv2.cvtColor(p, cv2.COLOR_GRAY2RGB)) for p in patches]
                res_l = []
                t_e = time.perf_counter()
                for i in range(0, len(imgs), bs):
                    inp = proc(images=imgs[i : i + bs], return_tensors="pt").to("cuda")
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        o = model(**inp)
                        f = o.pooler_output if (hasattr(o, "pooler_output") and o.pooler_output is not None) else o.last_hidden_state[:, 0]
                    f = f.float()
                    f = f / (f.norm(dim=-1, keepdim=True) + 1e-6)
                    res_l.append(f.cpu().numpy())
                torch.cuda.synchronize()
                return np.vstack(res_l), round(((time.perf_counter() - t_e) / max(1, len(imgs))) * 1000.0, 3)

            Etr, _ = _emb(tr_p)
            Eva, ms_va = _emb(va_p)
            np.save(U1_V2_DIR / f"{tag}_tr_emb.npy", Etr.astype(np.float16))
            np.save(U1_V2_DIR / f"{tag}_va_emb.npy", Eva.astype(np.float16))
            clf = LogisticRegression(max_iter=500).fit(Etr, tr_y)
            pr = clf.predict_proba(Eva)[:, 1]
            np.save(U1_V2_DIR / f"{tag}_tr_probs.npy", clf.predict_proba(Etr).astype(np.float32))
            np.save(U1_V2_DIR / f"{tag}_va_probs.npy", clf.predict_proba(Eva).astype(np.float32))
            out["models"][tag] = {"repo": repo, "ms_per_crop_bf16": ms_va, "wall_s": round(time.perf_counter() - t0, 1), **_low_fpr(va_y, pr)}
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            out["models"][tag] = {"repo": repo, "status": "failed", "error": str(e)[:400]}
    return out


def run_ultimate_super_kd_v2(raw_by_id, p2_doc, t0_global: float, max_minutes: float) -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from sklearn.linear_model import LogisticRegression
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark_v2
    from winter.models.hae_true_arch import build_crop_verifier

    if _time_left_s(t0_global, max_minutes) < 120.0:
        return {"status": "skipped_time_cutoff"}

    bench = build_or_load_shared_candidate_benchmark_v2(raw_by_id, p2_doc, smoke=False)
    tr_p, tr_y, va_p, va_y = bench["tr_patches"], bench["tr_labels"], bench["va_patches"], bench["va_labels"]
    hn_p = np.load(CACHE_DIR / "p2_train_hard_neg_bank_v1.npz")["patches"] if (CACHE_DIR / "p2_train_hard_neg_bank_v1.npz").exists() else None

    pfiles = sorted(U1_V2_DIR.glob("*_tr_probs.npy"))
    t_names = [p.name.replace("_tr_probs.npy", "") for p in pfiles]
    if not pfiles:
        return {"status": "no_v2_teacher_probs"}
    t_probs = np.mean([np.load(p) for p in pfiles], axis=0).astype(np.float32)

    tr_cols, va_cols, valid_t = [], [], []
    for tn in t_names:
        tp, vp = U1_V2_DIR / f"{tn}_tr_emb.npy", U1_V2_DIR / f"{tn}_va_emb.npy"
        if tp.exists() and vp.exists():
            clf = LogisticRegression(max_iter=500).fit(np.load(tp).astype(np.float32), tr_y)
            tr_cols.append(clf.predict_proba(np.load(tp).astype(np.float32))[:, 1])
            va_cols.append(clf.predict_proba(np.load(vp).astype(np.float32))[:, 1])
            valid_t.append(tn)
    meta_res = {}
    if len(valid_t) >= 2:
        Xtr_s, Xva_s = np.column_stack(tr_cols), np.column_stack(va_cols)
        meta = LogisticRegression(C=0.5).fit(Xtr_s, tr_y)
        meta_res = {
            "teachers": valid_t,
            "equal_ensemble": _low_fpr(va_y, Xva_s.mean(axis=1)),
            "meta_stack": _low_fpr(va_y, meta.predict_proba(Xva_s)[:, 1]),
            "meta_weights": {k: round(float(w), 4) for k, w in zip(valid_t, meta.coef_[0])},
        }

    rng = np.random.default_rng(42)
    if hn_p is not None and len(hn_p) > 0:
        sub = hn_p[rng.choice(len(hn_p), min(3000, len(hn_p)), replace=False)]
        x_all = np.concatenate([tr_p, sub], axis=0)
        y_all = np.concatenate([tr_y, np.zeros(len(sub), dtype=np.int64)], axis=0)
        tp_all = np.concatenate([t_probs, np.tile(np.array([[0.95, 0.05]], np.float32), (len(sub), 1))], axis=0)
    else:
        x_all, y_all, tp_all = tr_p, tr_y, t_probs

    tx = torch.from_numpy(x_all.astype(np.float32) / 255.0)[:, None].cuda()
    vx = torch.from_numpy(va_p.astype(np.float32) / 255.0)[:, None].cuda()
    ty = torch.from_numpy(y_all).long().cuda()
    tp_t = torch.from_numpy(tp_all).cuda()

    students = {}
    for arch, w in [("depthwise", 24), ("resnet", 24), ("resnet", 32)]:
        torch.manual_seed(42)
        m = build_crop_verifier(arch, w, 1).cuda()
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)
        for _ in range(35):
            m.train()
            perm = torch.randperm(len(ty), device="cuda")
            for i in range(0, len(ty), 128):
                idx = perm[i : i + 128]
                bx = tx[idx]
                dy, dx = int(torch.randint(-4, 5, (1,)).item()), int(torch.randint(-4, 5, (1,)).item())
                bx = torch.roll(bx, shifts=(dy, dx), dims=(-2, -1))
                lg = m(bx)
                loss = 0.5 * F.cross_entropy(lg, ty[idx]) + 0.5 * F.kl_div(F.log_softmax(lg / 2.0, dim=-1), tp_t[idx], reduction="batchmean") * 4.0
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
        m.eval()
        with torch.no_grad():
            pr = torch.softmax(m(vx), dim=-1)[:, 1].cpu().numpy()
        ck = OUT_ROOT / f"ultimate_dinov3_v2_kd_{arch}_w{w}.pt"
        torch.save(m.state_dict(), ck)
        students[f"{arch}_w{w}"] = {"params": sum(p.numel() for p in m.parameters()), "ckpt": str(ck), **_low_fpr(va_y, pr)}
    return {"all_teacher_stack": meta_res, "students": students}


def run_sam3_benchmark(raw_by_id, p2_doc, t0_global: float, max_minutes: float) -> Dict[str, Any]:
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    val_ids = p2_doc["splits"]["val"][::26][:150]
    out = {}
    for tag, repo in [("sam3", "facebook/sam3"), ("sam3_1", "facebook/sam3.1")]:
        if _time_left_s(t0_global, max_minutes) < 90.0:
            out[tag] = {"repo": repo, "status": "skipped_time_cutoff"}
            continue
        try:
            proc = AutoProcessor.from_pretrained(repo)
            mod = AutoModel.from_pretrained(repo, torch_dtype=torch.bfloat16).cuda().eval()
            lats, tot_gt, hit_gt, neg_fp, mask_areas = [], 0, 0, 0, []
            for sid in val_ids:
                r = raw_by_id[sid]
                im = Image.open(DATA_ROOT / r.file_path).convert("RGB")
                t0 = time.perf_counter()
                inp = proc(images=im, text="person", return_tensors="pt").to("cuda")
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    res = mod(**inp)
                torch.cuda.synchronize()
                lats.append((time.perf_counter() - t0) * 1000.0)
                post = proc.post_process_instance_segmentation(res, threshold=0.35, mask_threshold=0.5, target_sizes=[im.size[::-1]])[0]
                pboxes = post.get("boxes", torch.empty((0, 4))).cpu().numpy().tolist()
                pmasks = post.get("masks", [])
                for mk in pmasks:
                    mask_areas.append(int(mk.sum().item()))
                if not r.boxes_xyxy:
                    neg_fp += len(pboxes)
                for x1, y1, x2, y2 in r.boxes_xyxy:
                    tot_gt += 1
                    if any(x1 <= 0.5 * (b[0] + b[2]) <= x2 and y1 <= 0.5 * (b[1] + b[3]) <= y2 for b in pboxes):
                        hit_gt += 1
            out[tag] = {
                "repo": repo,
                "status": "completed",
                "n_frames": len(val_ids),
                "p50_ms": round(float(np.percentile(lats, 50)), 2),
                "zero_shot_text_person_recall": round(hit_gt / max(1, tot_gt), 4),
                "neg_frame_total_fp": neg_fp,
                "median_mask_area_px": round(float(np.median(mask_areas)), 1) if mask_areas else None,
            }
            del mod
            torch.cuda.empty_cache()
        except Exception as e:
            out[tag] = {"repo": repo, "status": "failed", "error": str(e)[:400]}
    return out


def run_corrected_birdsai_reeval(t0_global: float, max_minutes: float) -> Dict[str, Any]:
    """Re-score our top full-frame YOLO11l/x-P2 checkpoints on BIRDSAI with verified class==1=human."""
    from scripts.run_fp3_campaign import _eval_birdsai_diag

    if _time_left_s(t0_global, max_minutes) < 60.0:
        return {"status": "skipped_time_cutoff"}

    ckpts = {
        "yolo11l_p2_1280_p2": "/mnt/scratch/winter_fp4_overnight_out/meta_ext/yolo11l_p2_1280_p2/weights/best.pt",
        "yolo11x_p2_1280_p2": "/mnt/scratch/winter_fp4_overnight_out/meta_ext/yolo11x_p2_1280_p2/weights/best.pt",
        "yolo11l_p2_1280_p3": "/mnt/scratch/winter_fp4_overnight_out/meta_ext/yolo11l_p2_1280_p3/weights/best.pt",
    }
    res: Dict[str, Any] = {"label_mapping_verified": "col6_class==1 is human (species=0), col6_class==0 is animal"}
    for name, pt in ckpts.items():
        if Path(pt).exists():
            res[name] = _eval_birdsai_diag(pt, smoke=False)
        else:
            res[name] = {"status": "missing_ckpt", "path": pt}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-minutes", type=float, default=45.0, help="Hard wall-clock cutoff in minutes.")
    args = ap.parse_args()

    from scripts.run_integrated_campaign import load_wisard_by_id

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    p2_doc = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    raw_by_id = load_wisard_by_id()
    t0 = time.time()
    out_p = OUT_ROOT / "dinov3_sam3_pass_v2_report.json"
    rep: Dict[str, Any] = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "max_minutes": args.max_minutes,
        "benchmark_version": "shared_cand_bench_v2_no_scene_shortcut",
        "stages": {},
        "failed": {},
    }

    for sname, fn in [
        ("corrected_birdsai_reeval", lambda: run_corrected_birdsai_reeval(t0, args.max_minutes)),
        ("dinov3_b_l_7b_crop_bench_v2", lambda: run_dinov3_suite_v2(raw_by_id, p2_doc, t0, args.max_minutes)),
        ("ultimate_dinov3_super_kd_v2", lambda: run_ultimate_super_kd_v2(raw_by_id, p2_doc, t0, args.max_minutes)),
        ("sam3_and_sam31_text_seg_bench", lambda: run_sam3_benchmark(raw_by_id, p2_doc, t0, args.max_minutes)),
    ]:
        if _time_left_s(t0, args.max_minutes) <= 30.0:
            rep["stages"][sname] = {"status": "skipped_time_cutoff"}
            break
        print(f"\n=== [DINOV3+SAM3 PASS v2] {sname} (left={_time_left_s(t0, args.max_minutes)/60:.1f}m) ===", flush=True)
        try:
            rep["stages"][sname] = fn()
        except Exception as e:
            rep["failed"][sname] = str(e)[:500]
            print(f"  [FAILED] {sname}: {e}", flush=True)
        rep["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)
        out_p.write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
