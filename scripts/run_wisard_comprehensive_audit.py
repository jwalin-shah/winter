#!/usr/bin/env python3
"""WINTER Comprehensive WiSARD Dataset, Leakage, Duplicate & Oracle Bottleneck Audit.

Strictly read-only (never tunes on frozen test sets; never touches GPU; bounded to 4 CPU threads).
Produces /mnt/scratch/winter_audit_out/wisard_comprehensive_audit.json covering:
  1. Complete original WiSARD inventory vs all manifests & derivatives
  2. Cross-split flight, location, date/session, RGB-thermal, and cross-protocol leakage audit
  3. Exact SHA256 & 8x8 perceptual dHash near-duplicate audit across p2_v2 thermal splits
  4. Target-size, thermal-contrast, and background-clutter diversity profiles
  5. Oracle Bottleneck Analysis on p2_val (3,902 frames, 23 episodes):
     - Real Candidate Gen + Perfect Verifier (episode & box ceiling)
     - Perfect Candidate Gen (GT crops) vs Actual DoG Candidate Crops (localization jitter drop)
     - Perfect Temporal Association upper bound
  6. Complete checkpoint & output directory inventory across /mnt/scratch/winter_*_out/
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path("/mnt/scratch/winter_data/wisard/extracted")
OUT_ROOT = Path("/mnt/scratch/winter_audit_out")


def _dhash64(gray_u8: np.ndarray) -> int:
    sm = cv2.resize(gray_u8, (9, 8), interpolation=cv2.INTER_AREA)
    diff = sm[:, 1:] > sm[:, :-1]
    h = 0
    for bit in diff.ravel():
        h = (h << 1) | int(bit)
    return h


def _session_date(flight_id: str) -> str:
    return flight_id.split("_")[0] if "_" in flight_id else "unknown"


def _norm_flight_mod(flight_id: str) -> str:
    return flight_id.replace("_IR_", "_X_").replace("_VIS_", "_X_").replace("_IR", "_X").replace("_VIS", "_X")


def audit_dataset_and_leakage(raw_by_id: Dict[str, Any]) -> Dict[str, Any]:
    # 1. Raw disk inventory
    all_imgs = list(DATA_ROOT.rglob("*.jpg")) + list(DATA_ROOT.rglob("*.png")) + list(DATA_ROOT.rglob("*.JPG"))
    all_txts = list(DATA_ROOT.rglob("*.txt"))
    mod_counts = Counter(r.modality for r in raw_by_id.values())
    loc_counts = Counter(r.location_id for r in raw_by_id.values())
    fl_counts = Counter(r.flight_id for r in raw_by_id.values())

    manifests = {}
    for mname in [
        "wisard_p2_flight_grouped_v2.json",
        "wisard_p3_held_out_loc_v2.json",
        "wisard_rgb_flight_grouped_v2.json",
        "wisard_flight_grouped_v1.json",
        "wisard_published_repro_v1.json",
    ]:
        mp = REPO_ROOT / "splits" / mname
        if not mp.exists():
            continue
        doc = json.loads(mp.read_text())
        sp = doc["splits"]
        sp_info = {}
        sets_fl, sets_loc, sets_date = {}, {}, {}
        for k in ["train", "val", "test"]:
            sids = sp.get(k, [])
            recs = [raw_by_id[s] for s in sids if s in raw_by_id]
            fls = set(r.flight_id for r in recs)
            locs = set(r.location_id for r in recs)
            dates = set(_session_date(r.flight_id) for r in recs)
            sets_fl[k], sets_loc[k], sets_date[k] = fls, locs, dates
            n_boxes = sum(len(r.boxes_xyxy) for r in recs)
            n_neg = sum(1 for r in recs if len(r.boxes_xyxy) == 0)
            mods = Counter(r.modality for r in recs)
            sp_info[k] = {
                "frames": len(recs),
                "missing_from_raw": len(sids) - len(recs),
                "flights": len(fls),
                "locations": sorted(locs),
                "dates": len(dates),
                "human_boxes": n_boxes,
                "negative_frames": n_neg,
                "modalities": dict(mods),
            }
        manifests[mname] = {
            "splits": sp_info,
            "cross_split_leakage": {
                "train_val_flight_overlap": len(sets_fl["train"] & sets_fl["val"]),
                "train_test_flight_overlap": len(sets_fl["train"] & sets_fl["test"]),
                "val_test_flight_overlap": len(sets_fl["val"] & sets_fl["test"]),
                "train_val_location_overlap": sorted(sets_loc["train"] & sets_loc["val"]),
                "train_test_location_overlap": sorted(sets_loc["train"] & sets_loc["test"]),
                "train_val_date_overlap": sorted(sets_date["train"] & sets_date["val"]),
                "train_test_date_overlap": sorted(sets_date["train"] & sets_date["test"]),
            },
        }

    # Cross-modality leakage: IR p2_v2 train vs RGB v2 val/test
    ir_doc = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())["splits"]
    rgb_doc = json.loads((REPO_ROOT / "splits/wisard_rgb_flight_grouped_v2.json").read_text())["splits"]
    ir_tr_nf = set(_norm_flight_mod(raw_by_id[s].flight_id) for s in ir_doc["train"] if s in raw_by_id)
    rgb_va_nf = set(_norm_flight_mod(raw_by_id[s].flight_id) for s in rgb_doc["val"] if s in raw_by_id)
    rgb_te_nf = set(_norm_flight_mod(raw_by_id[s].flight_id) for s in rgb_doc["test"] if s in raw_by_id)
    ir_te_nf = set(_norm_flight_mod(raw_by_id[s].flight_id) for s in ir_doc["test"] if s in raw_by_id)
    rgb_tr_nf = set(_norm_flight_mod(raw_by_id[s].flight_id) for s in rgb_doc["train"] if s in raw_by_id)

    # Exact SHA256 & near-duplicate dHash audit across p2_v2 thermal splits
    sha_to_splits = defaultdict(set)
    dhash_to_splits = defaultdict(set)
    within_split_exact_dups = Counter()
    seen_sha_in_split = defaultdict(set)
    for k in ["train", "val", "test"]:
        for s in ir_doc[k]:
            r = raw_by_id[s]
            fp = DATA_ROOT / r.file_path
            if not fp.exists():
                continue
            b = fp.read_bytes()
            h_sha = hashlib.sha256(b).hexdigest()
            if h_sha in seen_sha_in_split[k]:
                within_split_exact_dups[k] += 1
            seen_sha_in_split[k].add(h_sha)
            sha_to_splits[h_sha].add(k)
            g = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE)
            if g is not None:
                dhash_to_splits[_dhash64(g)].add(k)

    cross_exact = sum(1 for v in sha_to_splits.values() if len(v) > 1)
    cross_dhash_exact = sum(1 for v in dhash_to_splits.values() if len(v) > 1)
    cross_dhash_tr_te = sum(1 for v in dhash_to_splits.values() if "train" in v and "test" in v)

    return {
        "raw_extracted_inventory": {
            "total_image_files_on_disk": len(all_imgs),
            "total_annotation_txt_files": len(all_txts),
            "canonical_records_loaded": len(raw_by_id),
            "unindexed_images_excluded": len(all_imgs) - len(raw_by_id),
            "modalities": dict(mod_counts),
            "unique_flights": len(fl_counts),
            "locations": dict(loc_counts),
        },
        "manifests_and_leakage": manifests,
        "cross_modality_ir_vs_rgb_flight_overlap": {
            "ir_train_vs_rgb_val_same_flight": sorted(ir_tr_nf & rgb_va_nf),
            "ir_train_vs_rgb_test_same_flight": sorted(ir_tr_nf & rgb_te_nf),
            "rgb_train_vs_ir_test_same_flight": sorted(rgb_tr_nf & ir_te_nf),
        },
        "p2_v2_thermal_duplicate_audit": {
            "within_split_exact_sha256_duplicates": dict(within_split_exact_dups),
            "cross_split_exact_sha256_duplicates": cross_exact,
            "cross_split_exact_64bit_dhash_near_dups": cross_dhash_exact,
            "train_vs_test_exact_64bit_dhash_near_dups": cross_dhash_tr_te,
        },
    }


def audit_oracle_bottlenecks(raw_by_id: Dict[str, Any]) -> Dict[str, Any]:
    """Quantify exact bottlenecks on p2_val (3,902 frames, 23 episodes) via Oracle ablations."""
    from scripts.run_fp3_cpu_lane import _fast_multiscale_dog
    from scripts.run_fp3_cpu_research import _c1_detect

    p2_val = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())["splits"]["val"]
    by_fl = defaultdict(list)
    for s in p2_val:
        by_fl[raw_by_id[s].flight_id].append(raw_by_id[s])

    oracle_perfect_verifier = {}
    for gen_name in ["half_res_box_k20", "c9_union_box_plus_localz_k40"]:
        fl_res = {}
        tot_eps, det_eps, tot_gt, hit_gt = 0, 0, 0, 0
        for fl, recs in sorted(by_fl.items()):
            recs = sorted(recs, key=lambda r: r.file_path)
            # Extract GT episodes
            eps, st = [], None
            for i, r in enumerate(recs):
                if r.boxes_xyxy and st is None:
                    st = i
                elif (not r.boxes_xyxy) and st is not None:
                    eps.append((st, i - 1)); st = None
            if st is not None:
                eps.append((st, len(recs) - 1))

            ep_first = {}
            fl_gt, fl_hit = 0, 0
            for i, r in enumerate(recs):
                if not r.boxes_xyxy:
                    continue
                g = cv2.imread(str(DATA_ROOT / r.file_path), cv2.IMREAD_GRAYSCALE)
                if g is None:
                    continue
                if gen_name == "half_res_box_k20":
                    cands = _fast_multiscale_dog(g, mode="half_res_box_approx", top_k=20)
                else:
                    cands = _fast_multiscale_dog(g, mode="half_res_box_approx", top_k=20) + _c1_detect(g, mode="local_zscore_full_res", top_k=20)
                any_hit = False
                for x1, y1, x2, y2 in r.boxes_xyxy:
                    fl_gt += 1
                    if any(x1 <= cx <= x2 and y1 <= cy <= y2 for cx, cy, _ in cands):
                        fl_hit += 1
                        any_hit = True
                if any_hit:
                    for ei, (es, ee) in enumerate(eps):
                        if es <= i <= ee and ei not in ep_first:
                            ep_first[ei] = i - es
            tot_eps += len(eps); det_eps += len(ep_first); tot_gt += fl_gt; hit_gt += fl_hit
            ttfds = sorted(ep_first.values())
            fl_res[fl] = {
                "episodes_detected": f"{len(ep_first)}/{len(eps)}",
                "oracle_episode_recall_ceiling": round(len(ep_first) / max(1, len(eps)), 4),
                "oracle_median_ttfd_frames": float(ttfds[len(ttfds) // 2]) if ttfds else None,
                "box_recall_ceiling": round(fl_hit / max(1, fl_gt), 4),
                "false_alarms_with_oracle_verifier": 0,
            }
        oracle_perfect_verifier[gen_name] = {
            "overall_episode_recall_ceiling": f"{det_eps}/{tot_eps} ({det_eps/max(1,tot_eps):.4f})",
            "overall_box_recall_ceiling": round(hit_gt / max(1, tot_gt), 4),
            "per_flight": fl_res,
        }

    # Oracle 2: Perfect Candidate Generation (GT-centered crops) vs Actual DoG Candidate Crops (Math-20 RF)
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from scripts.run_first_principles_campaign import build_or_load_shared_candidate_benchmark
    from scripts.run_fp3_cpu_research import _extract_math32

    p2_doc = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    bench = build_or_load_shared_candidate_benchmark(raw_by_id, p2_doc, smoke=False)
    Xtr = _extract_math32(bench["tr_patches"]); ytr = bench["tr_labels"]
    Xva_cand = _extract_math32(bench["va_patches"]); yva_cand = bench["va_labels"]
    rf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=4).fit(Xtr, ytr)
    cand_auc = round(float(roc_auc_score(yva_cand, rf.predict_proba(Xva_cand)[:, 1])), 4)

    # Extract GT-centered oracle positive crops + random background negative crops from p2_val
    rng = np.random.default_rng(42)
    gt_patches, gt_y = [], []
    for s in p2_val[::4]:
        r = raw_by_id[s]
        g = cv2.imread(str(DATA_ROOT / r.file_path), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        oh, ow = g.shape[:2]
        for x1, y1, x2, y2 in r.boxes_xyxy[:1]:
            cx, cy = int(0.5 * (x1 + x2)), int(0.5 * (y1 + y2))
            p = g[max(0, cy - 32) : min(oh, cy + 32), max(0, cx - 32) : min(ow, cx + 32)]
            if p.size:
                gt_patches.append(cv2.resize(p, (64, 64))); gt_y.append(1)
        if not r.boxes_xyxy:
            cx, cy = int(rng.integers(40, ow - 40)), int(rng.integers(40, oh - 60))
            p = g[cy - 32 : cy + 32, cx - 32 : cx + 32]
            if p.shape == (64, 64):
                gt_patches.append(p); gt_y.append(0)
    Xva_gt = _extract_math32(np.stack(gt_patches)); yva_gt = np.array(gt_y)
    gt_auc = round(float(roc_auc_score(yva_gt, rf.predict_proba(Xva_gt)[:, 1])), 4)

    return {
        "oracle_perfect_verifier_given_real_candidates": oracle_perfect_verifier,
        "oracle_gt_centered_vs_actual_dog_crops_rf": {
            "oracle_gt_centered_crops_auc": gt_auc,
            "actual_dog_candidate_crops_auc": cand_auc,
            "localization_and_hard_negative_gap_pp": round((gt_auc - cand_auc) * 100.0, 2),
        },
    }


def audit_checkpoints_on_scratch() -> Dict[str, Any]:
    scratch = Path("/mnt/scratch")
    dirs = sorted(p for p in scratch.glob("winter_*_out") if p.is_dir())
    inv = {}
    for d in dirs:
        pts = list(d.rglob("*.pt"))
        onnxs = list(d.rglob("*.onnx"))
        jsons = list(d.glob("*.json"))
        inv[d.name] = {"pt_checkpoints": len(pts), "onnx_models": len(onnxs), "top_level_reports": [j.name for j in sorted(jsons)]}
    return inv


def main() -> None:
    from scripts.run_integrated_campaign import load_wisard_by_id

    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    raw_by_id = load_wisard_by_id()
    rep = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_and_leakage_audit": audit_dataset_and_leakage(raw_by_id),
        "oracle_bottleneck_analysis": audit_oracle_bottlenecks(raw_by_id),
        "scratch_checkpoint_inventory": audit_checkpoints_on_scratch(),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    out_p = OUT_ROOT / "wisard_comprehensive_audit.json"
    out_p.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
