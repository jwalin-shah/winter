#!/usr/bin/env python3
"""WINTER Overnight Extension: Meta-Unlocked DINOv3 (B/L/7B) + SAM 3/3.1 + Fixed SigLIP2 & YOLO11l/x-P2.

Runs cleanly after PID 224258 (initial U0-U10 pass) finishes, strictly inside the remaining
authorized 12.0h / $53.64 overnight budget.
"""
from __future__ import annotations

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
OUT_ROOT = Path("/mnt/scratch/winter_fp4_overnight_out/meta_unlocked_ext")
U1_DIR = Path("/mnt/scratch/winter_fp4_overnight_out/U1_teacher_screening")
P3_YOLO_YAML = Path("/mnt/scratch/winter_wave4_out/yolo_wisard_p3/dataset.yaml")
MULTISRC_YOLO_YAML = Path("/mnt/scratch/winter_wave4b_out/yolo_3source_v2/dataset.yaml")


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


def run_dinov3_and_siglip2(raw_by_id, p2_doc) -> Dict[str, Any]:
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from sklearn.linear_model import LogisticRegression
    from transformers import AutoImageProcessor, AutoModel, AutoProcessor
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark

    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=False)
    tr_p, tr_y = bench["tr_patches"], bench["tr_labels"]
    va_p, va_y = bench["va_patches"], bench["va_labels"]
    U1_DIR.mkdir(parents=True, exist_ok=True)

    teachers = [
        ("siglip2_so400m_fixed", "google/siglip2-so400m-patch14-384", "siglip"),
        ("dinov3_base", "facebook/dinov3-vitb16-pretrain-lvd1689m", "vit"),
        ("dinov3_large", "facebook/dinov3-vitl16-pretrain-lvd1689m", "vit"),
        ("dinov3_7b", "facebook/dinov3-vit7b16-pretrain-lvd1689m", "vit"),
    ]
    out = {}
    for tag, repo, kind in teachers:
        try:
            t0 = time.perf_counter()
            proc = AutoImageProcessor.from_pretrained(repo) if kind == "vit" else AutoProcessor.from_pretrained(repo)
            model = AutoModel.from_pretrained(repo, torch_dtype=torch.bfloat16, device_map="cuda").eval()
            bs = 16 if "7b" in tag else 64

            @torch.no_grad()
            def _emb(patches):
                imgs = [Image.fromarray(cv2.cvtColor(p, cv2.COLOR_GRAY2RGB)) for p in patches]
                res_l = []
                t_e0 = time.perf_counter()
                for i in range(0, len(imgs), bs):
                    inp = proc(images=imgs[i : i + bs], return_tensors="pt").to("cuda")
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        if kind == "siglip":
                            f = model.get_image_features(**inp)
                            if hasattr(f, "pooler_output"):
                                f = f.pooler_output
                        else:
                            o = model(**inp)
                            f = o.pooler_output if (hasattr(o, "pooler_output") and o.pooler_output is not None) else o.last_hidden_state[:, 0]
                    f = f.float()
                    f = f / (f.norm(dim=-1, keepdim=True) + 1e-6)
                    res_l.append(f.cpu().numpy())
                torch.cuda.synchronize()
                return np.vstack(res_l), round(((time.perf_counter() - t_e0) / max(1, len(imgs))) * 1000.0, 3)

            Etr, _ = _emb(tr_p)
            Eva, ms_va = _emb(va_p)
            np.save(U1_DIR / f"{tag}_tr_emb.npy", Etr.astype(np.float16))
            np.save(U1_DIR / f"{tag}_va_emb.npy", Eva.astype(np.float16))
            clf = LogisticRegression(max_iter=500).fit(Etr, tr_y)
            pr = clf.predict_proba(Eva)[:, 1]
            np.save(U1_DIR / f"{tag}_tr_probs.npy", clf.predict_proba(Etr).astype(np.float32))
            out[tag] = {"repo": repo, "ms_per_crop_bf16": ms_va, "wall_s": round(time.perf_counter() - t0, 1), **_low_fpr(va_y, pr)}
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            out[tag] = {"repo": repo, "status": "failed", "error": str(e)[:400]}
    return out


def run_super_ensemble_kd(raw_by_id, p2_doc) -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark
    from winter.models.hae_true_arch import build_crop_verifier

    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=False)
    tr_x = torch.from_numpy(bench["tr_patches"].astype(np.float32) / 255.0)[:, None].cuda()
    va_x = torch.from_numpy(bench["va_patches"].astype(np.float32) / 255.0)[:, None].cuda()
    tr_y = torch.from_numpy(bench["tr_labels"]).long().cuda()
    va_y = bench["va_labels"]

    prob_files = sorted(U1_DIR.glob("*_tr_probs.npy"))
    ens = torch.from_numpy(np.mean([np.load(p) for p in prob_files], axis=0).astype(np.float32)).cuda()
    out = {"teachers_in_super_ensemble": [p.name.replace("_tr_probs.npy", "") for p in prob_files]}
    for arch, w in [("depthwise", 24), ("standard", 24), ("resnet", 32)]:
        torch.manual_seed(42)
        m = build_crop_verifier(arch, w, 1).cuda()
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)
        for _ in range(35):
            m.train()
            perm = torch.randperm(len(tr_y), device="cuda")
            for i in range(0, len(tr_y), 128):
                idx = perm[i : i + 128]
                bx = tr_x[idx]
                dy, dx = int(torch.randint(-4, 5, (1,)).item()), int(torch.randint(-4, 5, (1,)).item())
                bx = torch.roll(bx, shifts=(dy, dx), dims=(-2, -1))
                lg = m(bx)
                ce = F.cross_entropy(lg, tr_y[idx])
                kd = F.kl_div(F.log_softmax(lg / 2.0, dim=-1), ens[idx], reduction="batchmean") * 4.0
                loss = 0.5 * ce + 0.5 * kd
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
        m.eval()
        with torch.no_grad():
            pr = torch.softmax(m(va_x), dim=-1)[:, 1].cpu().numpy()
        ck = OUT_ROOT / f"super_ens_kd_{arch}.pt"
        torch.save(m.state_dict(), ck)
        out[f"super_ens_kd_{arch}"] = {"params": sum(p.numel() for p in m.parameters()), "ckpt": str(ck), **_low_fpr(va_y, pr)}
    return out


def run_sam3_or_sam21_benchmark(raw_by_id, p2_doc) -> Dict[str, Any]:
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    wisard_root = DATA_ROOT / "wisard/extracted"
    val_ids = [s for s in p2_doc["splits"]["val"] if raw_by_id[s].boxes_xyxy][::20][:100]
    out = {}
    for tag, repo in [("sam3_1", "facebook/sam3.1"), ("sam3", "facebook/sam3"), ("sam2_1_large", "facebook/sam2.1-hiera-large")]:
        try:
            proc = AutoProcessor.from_pretrained(repo)
            mod = AutoModel.from_pretrained(repo, torch_dtype=torch.bfloat16).cuda().eval()
            lats, n_masks = [], 0
            for sid in val_ids:
                r = raw_by_id[sid]
                im = Image.open(wisard_root / r.file_path).convert("RGB")
                t0 = time.perf_counter()
                inp = proc(images=im, input_boxes=[r.boxes_xyxy[:4]], return_tensors="pt").to("cuda")
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = mod(**inp)
                torch.cuda.synchronize()
                lats.append((time.perf_counter() - t0) * 1000.0)
                n_masks += len(r.boxes_xyxy[:4])
            out[tag] = {"repo": repo, "status": "completed", "n_frames": len(val_ids), "n_masks": n_masks, "p50_ms": round(float(np.percentile(lats, 50)), 2)}
            del mod
            torch.cuda.empty_cache()
            break
        except Exception as e:
            out[tag] = {"repo": repo, "status": "fallback_next", "error": str(e)[:250]}
    return out


def run_fixed_yolo11l_and_yolo11x_p2(raw_by_id, p2_doc) -> Dict[str, Any]:
    from ultralytics import YOLO
    from scripts.run_fp3_campaign import _eval_birdsai_diag
    from scripts.run_winter_wave4b_revised import eval_complete_with_preds

    wisard_root = DATA_ROOT / "wisard/extracted"
    p2_val = [raw_by_id[s] for s in p2_doc["splits"]["val"]]
    p3_doc = json.loads((REPO_ROOT / "splits/wisard_p3_held_out_loc_v2.json").read_text())
    p3_val = [raw_by_id[s] for s in p3_doc["splits"]["val"]]
    p3_test = [raw_by_id[s] for s in p3_doc["splits"]["test"]]

    base_yaml = (REPO_ROOT / "configs/yolo11s_full_p2.yaml").read_text()
    l_yaml = OUT_ROOT / "yolo11l_full_p2.yaml"
    x_yaml = OUT_ROOT / "yolo11x_full_p2.yaml"
    l_yaml.write_text(re.sub(r"^\s*s:\s*\[.*\]", "  l: [1.00, 1.00, 512]", base_yaml, flags=re.M))
    x_yaml.write_text(re.sub(r"^\s*s:\s*\[.*\]", "  x: [1.00, 1.50, 512]", base_yaml, flags=re.M))

    res = {}
    for name, cfg_p, weights, dyaml, ep, bs, ev_recs, is_p3 in [
        ("u2_fixed_yolo11l_p2_multisrc_sc", l_yaml, "yolo11l.pt", MULTISRC_YOLO_YAML, 25, 32, p2_val, False),
        ("u2_fixed_yolo11l_p3_heldout_loc", l_yaml, "yolo11l.pt", P3_YOLO_YAML, 25, 32, p3_val, True),
        ("u7_fixed_yolo11x_p2_multisrc_sc_ep35", x_yaml, "yolo11x.pt", MULTISRC_YOLO_YAML, 35, 24, p2_val, False),
    ]:
        t0 = time.time()
        ym = YOLO(str(cfg_p)).load(weights)
        ym.train(
            data=str(dyaml), epochs=ep, imgsz=1280, batch=bs, seed=42, copy_paste=0.0,
            cache="ram", device=0, workers=8, scale=0.75, hsv_v=0.6, hsv_h=0.0, hsv_s=0.0,
            project=str(OUT_ROOT / "runs"), name=name, exist_ok=True, verbose=False,
        )
        best_pt = str(OUT_ROOT / f"runs/{name}/weights/best.pt")
        vm = eval_complete_with_preds(best_pt, wisard_root, ev_recs, 1280, OUT_ROOT / f"preds/{name}_val.jsonl")
        entry = {
            "gpu_minutes": round((time.time() - t0) / 60.0, 2),
            "best_pt": best_pt,
            "val_mAP50": vm["mAP50"],
            "val_R_at_0.10": vm["recall_at_fixed_fppf"]["recall_at_0.1_fppf"],
            "val_recall_lt_16": vm["recall_by_pixel_size"]["lt_16"],
            "val_NegFP": vm["negative_only_frames"]["fp_per_negative_frame"],
        }
        if is_p3:
            tm = eval_complete_with_preds(best_pt, wisard_root, p3_test, 1280, OUT_ROOT / f"preds/{name}_p3_mterie_test.jsonl")
            entry["p3_mterie_locked_test_mAP50"] = tm["mAP50"]
            entry["p3_mterie_locked_test_R_at_0.10"] = tm["recall_at_fixed_fppf"]["recall_at_0.1_fppf"]
        else:
            entry["birdsai_inspected_diagnostic"] = _eval_birdsai_diag(best_pt, smoke=False)
        res[name] = entry
    return res


def main() -> None:
    from scripts.run_integrated_campaign import load_wisard_by_id

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    p2_doc = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    raw_by_id = load_wisard_by_id()
    t0 = time.time()
    out_p = OUT_ROOT / "meta_unlocked_ext_report.json"
    rep: Dict[str, Any] = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "stages": {}, "failed": {}}

    for sname, fn in [
        ("dinov3_b_l_7b_and_siglip2", lambda: run_dinov3_and_siglip2(raw_by_id, p2_doc)),
        ("super_ensemble_kd", lambda: run_super_ensemble_kd(raw_by_id, p2_doc)),
        ("sam3_and_sam31_bench", lambda: run_sam3_or_sam21_benchmark(raw_by_id, p2_doc)),
        ("fixed_yolo11l_p2_p3_and_yolo11x_p2", lambda: run_fixed_yolo11l_and_yolo11x_p2(raw_by_id, p2_doc)),
    ]:
        if (time.time() - t0) / 3600.0 >= 9.0:
            rep["stages"][sname] = {"status": "skipped_budget_cap"}
            continue
        print(f"\n=== [META-UNLOCKED EXT] {sname} ===", flush=True)
        try:
            rep["stages"][sname] = fn()
        except Exception as e:
            rep["failed"][sname] = str(e)[:500]
            print(f"  [FAILED] {sname}: {e}", flush=True)
        rep["elapsed_hours"] = round((time.time() - t0) / 3600.0, 4)
        out_p.write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
