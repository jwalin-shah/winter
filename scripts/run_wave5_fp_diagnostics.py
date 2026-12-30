#!/usr/bin/env python3
"""CPU-only False-Positive, Confidence-Sweep, Thermal-Shift, and RT-DETR Failure Audit.

Strictly read-only diagnostic analysis: frozen test statistics are NEVER used for training,
augmentation sourcing, or hyperparameter tuning.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np

DATA_ROOT = Path("/mnt/scratch/winter_data")
REPO_ROOT = Path("/mnt/nvme/winter")


def main() -> None:
    report: Dict[str, Any] = {}

    # 1. RT-DETR failure diagnosis
    w5_p = Path("/mnt/scratch/winter_wave5_out/winter_wave5_state.json")
    w5 = json.loads(w5_p.read_text())
    report["wave5_failed"] = w5.get("failed", {})
    print("=== 1. RT-DETR FAILURE DIAGNOSIS ===")
    print(json.dumps(report["wave5_failed"], indent=2))

    # 2. Per-flight & confidence-threshold sweep on saved per-example JSONLs
    w4b = json.loads(Path("/mnt/scratch/winter_wave4b_out/final_winter_wave4b_report.json").read_text())
    report["per_model_fp_audit"] = {}
    print("\n=== 2. PER-FLIGHT & CONFIDENCE-THRESHOLD AUDIT ===")
    for job in [
        "w4b_wisard_p2_yolo11s_std_pre_1280_ep25",
        "w4b_wisard_p2_yolo11s_full_p2_coco_1280_ep25",
        "w4b_wisard_p2_3ch_contrast_yolo11s_1280_ep25",
        "w4b_universal3_yolo11s_1280_ep25_nocp",
    ]:
        j = w4b["jobs"][job]
        job_audit: Dict[str, Any] = {}
        print(f"\n--- {job} ---")
        for sp_key in ("val_3902", "frozen_test_3677", "wisard_val_3902", "wisard_frozen_test_3677"):
            if sp_key not in j:
                continue
            m = j[sp_key]
            nf = m["negative_only_frames"]
            neg_fp = nf["fp_per_negative_frame"]
            neg_n = nf["count"]
            print(f"  [{sp_key}] mAP50={m['mAP50']} | NegFP/f={neg_fp} (n_neg={neg_n}) | R@0.10={m['recall_at_fixed_fppf']['recall_at_0.1_fppf']}")
            print(f"    recall_by_px: {m['recall_by_pixel_size']}")
            print(f"    per_flight_mAP50: {m['per_flight_mAP50']}")
            entry: Dict[str, Any] = {
                "mAP50": m["mAP50"],
                "R_at_0.10": m["recall_at_fixed_fppf"]["recall_at_0.1_fppf"],
                "NegFP_per_frame": neg_fp,
                "neg_count": neg_n,
                "recall_by_pixel_size": m["recall_by_pixel_size"],
                "per_flight_mAP50": m["per_flight_mAP50"],
            }
            jp = Path(m["per_example_jsonl"])
            if jp.exists():
                neg_scores, pos_scores = [], []
                by_fl_neg = defaultdict(list)
                for line in jp.read_text().splitlines():
                    r = json.loads(line)
                    if r["gt_count"] == 0:
                        neg_scores.append(r["top_score"])
                        by_fl_neg[r["flight_id"]].append(r["top_score"])
                    else:
                        pos_scores.append(r["top_score"])
                ns = np.array(neg_scores) if neg_scores else np.array([0.0])
                ps = np.array(pos_scores) if pos_scores else np.array([0.0])
                entry["neg_FA_rate_by_thresh"] = {str(t): round(float((ns >= t).mean()), 3) for t in [0.10, 0.25, 0.40, 0.55, 0.70]}
                entry["pos_hit_rate_by_thresh"] = {str(t): round(float((ps >= t).mean()), 3) for t in [0.10, 0.25, 0.40, 0.55, 0.70]}
                entry["neg_FA_at_0.25_by_flight"] = {
                    fl: {"n": len(sc), "fa_rate_0.25": round(float((np.array(sc) >= 0.25).mean()), 3), "p90_score": round(float(np.percentile(sc, 90)), 3)}
                    for fl, sc in sorted(by_fl_neg.items())
                }
                print(f"    neg_FA_by_thresh: {entry['neg_FA_rate_by_thresh']}")
                print(f"    pos_hit_by_thresh: {entry['pos_hit_rate_by_thresh']}")
                print(f"    neg_FA@0.25_by_flight: {entry['neg_FA_at_0.25_by_flight']}")
            job_audit[sp_key] = entry
        report["per_model_fp_audit"][job] = job_audit

    # 3. Thermal background intensity, local DoG contrast, and box-size distributions
    print("\n=== 3. TRAIN vs VAL vs TEST THERMAL INTENSITY & CONTRAST DISTRIBUTIONS ===")
    p2 = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    raw = {}
    for l in (DATA_ROOT / "manifests/wisard_canonical_v1.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            raw[r["sample_id"]] = r

    root = DATA_ROOT / "wisard/extracted"
    rng = np.random.default_rng(42)
    dist_report: Dict[str, Any] = {}
    for part in ("train", "val", "test"):
        ids = p2["splits"][part]
        sample_ids = rng.choice(ids, size=min(300, len(ids)), replace=False)
        means, stds, p95s, dog_stds, box_szs = [], [], [], [], []
        by_fl = defaultdict(list)
        for sid in sample_ids:
            r = raw[sid]
            img = cv2.imread(str(root / r["file_path"]), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            m_val, s_val, p95_val = float(img.mean()), float(img.std()), float(np.percentile(img, 95))
            g1 = cv2.GaussianBlur(img.astype(np.float32), (3, 3), 0)
            g2 = cv2.GaussianBlur(img.astype(np.float32), (15, 15), 0)
            dog_s = float((g1 - g2).std())
            means.append(m_val)
            stds.append(s_val)
            p95s.append(p95_val)
            dog_stds.append(dog_s)
            by_fl[r["flight_id"]].append((m_val, s_val, dog_s, len(r["boxes_xyxy"])))
            for b in r["boxes_xyxy"]:
                box_szs.append(((b[2] - b[0]) * (b[3] - b[1])) ** 0.5)
        summary = {
            "mean_intensity": round(float(np.mean(means)), 1),
            "mean_intensity_std_across_frames": round(float(np.std(means)), 1),
            "within_frame_std": round(float(np.mean(stds)), 1),
            "p95_intensity": round(float(np.mean(p95s)), 1),
            "dog_std": round(float(np.mean(dog_stds)), 2),
            "median_box_px": round(float(np.median(box_szs)), 1) if box_szs else None,
        }
        print(f"  [{part:5s}] {summary}")
        fl_stats = {}
        if part in ("val", "test"):
            for fl, vals in sorted(by_fl.items()):
                arr = np.array(vals)
                fl_stats[fl] = {
                    "n": len(vals),
                    "mean": round(float(arr[:, 0].mean()), 1),
                    "std": round(float(arr[:, 1].mean()), 1),
                    "dog_std": round(float(arr[:, 2].mean()), 2),
                    "neg_frac": round(float((arr[:, 3] == 0).mean()), 2),
                }
                print(f"    {fl:34s}: {fl_stats[fl]}")
        dist_report[part] = {"summary": summary, "per_flight": fl_stats}
    report["thermal_distributions"] = dist_report

    out_p = Path("/mnt/scratch/winter_wave5_cpu_out/wave5_fp_diagnostics.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n[SAVED] {out_p}")


if __name__ == "__main__":
    main()
