#!/usr/bin/env python3
"""WINTER Wave 4B — Revised High-Signal Continuation Queue (Matches v2 Thermal Manifest).

Runs strictly on the verified authoritative WiSARD P2 v2 thermal-only split
(16,505 train / 3,902 val / 3,677 test, SHA256 1ae8f1db9085...) with:
  - Matched 25-epoch schedule, seed=42, imgsz=1280, cache=ram, copy_paste=0.0 across all 5 jobs
    (Job 5 avoids confounding multi-source data with copy-paste augmentation).
  - Programmatic 100% backbone weight transfer assertion for Job 2 (configs/yolo11s_full_p2.yaml).
  - Per-checkpoint training_provenance.json enforcing strict P2 vs P3 cross-split eligibility
    (P2-trained models are NEVER evaluated on P3 MtErie; P3-trained models NEVER on P2 test).
  - Complete validation learning curves (results.csv), complete val (3,902) + complete frozen test
    (3,677) evaluation, per-example prediction JSONLs, and validation-only winner selection.

Queue:
  1. w4b_wisard_p2_yolo11s_std_pre_1280_ep25        (Standard pretrained YOLO11s-1280)
  2. w4b_wisard_p2_yolo11s_full_p2_coco_1280_ep25   (Full-backbone pretrained YOLO11s-P2-1280)
  3. w4b_wisard_p2_3ch_contrast_yolo11s_1280_ep25   (3-ch thermal contrast [Raw, CLAHE, DoG])
  4. w4b_wisard_p2_3frame_temporal_yolo11s_1280_ep25(3-frame temporal [T-2, T-1, T], flight-isolated)
  5. w4b_universal3_yolo11s_1280_ep25_nocp          (3-source WiSARD+FPIR+HIT-UAV, copy_paste=0.0)
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image
from ultralytics import YOLO

from winter.data.manifest import FrameRecord
from winter.data.splits import assign_groups_to_splits
from winter.eval.harness import FramePrediction, evaluate_full_frame_detection
from scripts.run_winter_campaign import build_forestpersons_ir_manifest
from scripts.run_winter_wave3_and_wisard import export_joint_multisource_yolo
from scripts.run_winter_wave4_breakthrough import build_encoded_yolo_dataset
from scripts.run_winter_wave5_revised import (
    REPO_ROOT,
    select_b2_winner_val_only,
    verify_p2_backbone_transfer,
)

DATA_ROOT = Path("/mnt/scratch/winter_data")
W4_ROOT = Path("/mnt/scratch/winter_wave4_out")
OUT_ROOT = Path("/mnt/scratch/winter_wave4b_out")
AUTH_P2_SHA256 = "1ae8f1db908542a2e7ac849c217b5761bff60548496c871ca8388852dc2e886d"


def eval_complete_with_preds(
    pt_path: str,
    img_root: Path,
    records: List[FrameRecord],
    imgsz: int,
    per_example_jsonl: Path,
    use_sample_id_jpg: bool = False,
) -> Dict[str, Any]:
    ym = YOLO(pt_path)
    preds: List[FramePrediction] = []
    lats: List[float] = []
    per_example_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with per_example_jsonl.open("w") as jf:
        for rec in records:
            p = (img_root / f"{rec.sample_id}.jpg") if use_sample_id_jpg else (img_root / rec.file_path)
            img = np.asarray(Image.open(p).convert("RGB"))
            t0 = time.perf_counter()
            res = ym.predict(img, imgsz=imgsz, conf=0.001, verbose=False, device=0)[0]
            lats.append((time.perf_counter() - t0) * 1000.0)
            pb = res.boxes.xyxy.cpu().numpy().tolist() if len(res.boxes) else []
            ps = res.boxes.conf.cpu().numpy().tolist() if len(res.boxes) else []
            preds.append(FramePrediction(rec.sample_id, rec.flight_id, rec.location_id, rec.boxes_xyxy, pb, ps))
            jf.write(json.dumps({
                "sample_id": rec.sample_id,
                "flight_id": rec.flight_id,
                "location_id": rec.location_id,
                "gt_count": len(rec.boxes_xyxy),
                "pred_count": len(pb),
                "top_score": round(max(ps), 5) if ps else 0.0,
            }) + "\n")
    m = evaluate_full_frame_detection(preds, score_thresh=0.25, n_bootstrap=200)
    m["gpu_p50_ms"] = round(float(np.percentile(lats, 50)), 2) if lats else None
    m["gpu_p95_ms"] = round(float(np.percentile(lats, 95)), 2) if lats else None
    m["per_example_jsonl"] = str(per_example_jsonl)
    return m


def write_provenance(run_dir: Path, payload: Dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "training_provenance.json").write_text(json.dumps(payload, indent=2))


def main() -> None:
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    state_p = OUT_ROOT / "winter_wave4b_state.json"

    # 1. Load & verify authoritative v2 WiSARD P2 manifest (strict thermal-only)
    p2_doc = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    assert p2_doc["manifest_sha256"] == AUTH_P2_SHA256, "Authoritative P2 v2 SHA mismatch!"
    assert p2_doc["stats"]["partitions"]["test"]["frames"] == 3677

    wisard_root = DATA_ROOT / "wisard/extracted"
    raw_by_id: Dict[str, FrameRecord] = {}
    for line in (DATA_ROOT / "manifests/wisard_canonical_v1.jsonl").read_text().splitlines():
        if line.strip():
            r = FrameRecord(**json.loads(line))
            raw_by_id[r.sample_id] = r

    p2_splits = {
        part: [raw_by_id[s] for s in p2_doc["splits"][part] if s in raw_by_id]
        for part in ("train", "val", "test")
    }
    p2_val = p2_splits["val"]
    p2_test = p2_splits["test"]

    # Reuse the verified Wave 4 YOLO export on disk
    p2_yaml = W4_ROOT / "yolo_wisard_p2/dataset.yaml"
    assert p2_yaml.exists(), f"Expected verified Wave 4 P2 dataset.yaml at {p2_yaml}"

    state: Dict[str, Any] = {
        "campaign": "winter_wave4b_revised",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "authoritative_p2_sha256": AUTH_P2_SHA256,
        "matched_hyperparams": {"epochs": 25, "imgsz": 1280, "seed": 42, "copy_paste": 0.0, "cache": "ram"},
        "jobs": {},
        "failed": {},
    }

    def _save() -> None:
        state["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)
        state["est_gpu_usd"] = round(((time.time() - t0) / 3600.0) * 4.47, 2)
        state_p.write_text(json.dumps(state, indent=2))

    # Verify full-backbone P2 weight transfer BEFORE training begins
    p2_cfg_path = REPO_ROOT / "configs/yolo11s_full_p2.yaml"
    p2_transfer = verify_p2_backbone_transfer(p2_cfg_path, "yolo11s.pt", min_backbone_pct=100.0)
    state["p2_transfer_verification"] = p2_transfer
    print(f"[P2 TRANSFER VERIFIED] {p2_transfer}", flush=True)
    _save()

    val_results_for_selection: Dict[str, Dict[str, Any]] = {}

    def _run_wisard_job(
        name: str,
        model_loader,
        data_yaml: Path,
        batch: int,
        val_img_root: Path,
        test_img_root: Path,
        use_sample_id_jpg: bool,
        variant_tag: str,
    ) -> None:
        print(f"\n>>> [Wave 4B] Starting {name} (batch={batch}, ep=25, imgsz=1280, copy_paste=0.0)...", flush=True)
        try:
            ts = time.time()
            ym = model_loader()
            ym.train(
                data=str(data_yaml),
                epochs=25,
                imgsz=1280,
                batch=batch,
                seed=42,
                copy_paste=0.0,
                cache="ram",
                device=0,
                project=str(OUT_ROOT / "runs"),
                name=name,
                exist_ok=True,
                verbose=False,
                workers=8,
            )
            gpu_min = (time.time() - ts) / 60.0
            run_dir = OUT_ROOT / f"runs/{name}"
            best_pt = str(run_dir / "weights/best.pt")
            last_pt = str(run_dir / "weights/last.pt")
            write_provenance(run_dir, {
                "job_name": name,
                "variant": variant_tag,
                "train_protocol": "wisard_p2_flight_grouped_v2",
                "train_split_sha256": AUTH_P2_SHA256,
                "eligible_test_sets": ["wisard_p2_complete_test", "wisard_p2_v1_v2_leakfree_intersection"],
                "forbidden_test_sets": ["wisard_p3_mterie_test"],
                "epochs": 25,
                "imgsz": 1280,
                "batch": batch,
                "seed": 42,
                "copy_paste": 0.0,
                "best_pt": best_pt,
                "last_pt": last_pt,
                "gpu_minutes": round(gpu_min, 2),
            })
            val_m = eval_complete_with_preds(
                best_pt, val_img_root, p2_val, 1280, OUT_ROOT / f"preds/{name}_val3902.jsonl", use_sample_id_jpg
            )
            test_m = eval_complete_with_preds(
                best_pt, test_img_root, p2_test, 1280, OUT_ROOT / f"preds/{name}_test3677.jsonl", use_sample_id_jpg
            )
            val_results_for_selection[name] = val_m
            state["jobs"][name] = {
                "variant": variant_tag,
                "best_pt": best_pt,
                "last_pt": last_pt,
                "gpu_minutes": round(gpu_min, 2),
                "val_3902": val_m,
                "frozen_test_3677": test_m,
            }
            print(
                f"  [{name}] ({gpu_min:.1f}m) VAL mAP50={val_m['mAP50']:.4f} R@0.10={val_m['recall_at_fixed_fppf']['recall_at_0.1_fppf']:.4f} "
                f"| FROZEN TEST mAP50={test_m['mAP50']:.4f} R@0.10={test_m['recall_at_fixed_fppf']['recall_at_0.1_fppf']:.4f} "
                f"NegFP={test_m['negative_only_frames']['fp_per_negative_frame']:.3f}",
                flush=True,
            )
        except Exception as e:
            print(f"  [ERROR] {name}: {e}", flush=True)
            state["failed"][name] = str(e)[:400]
        _save()

    # JOB 1: Standard pretrained YOLO11s-1280
    _run_wisard_job(
        "w4b_wisard_p2_yolo11s_std_pre_1280_ep25",
        lambda: YOLO("yolo11s.pt"),
        p2_yaml,
        batch=32,
        val_img_root=wisard_root,
        test_img_root=wisard_root,
        use_sample_id_jpg=False,
        variant_tag="std_pretrained_p3",
    )

    # JOB 2: Full-backbone pretrained YOLO11s-P2-1280
    _run_wisard_job(
        "w4b_wisard_p2_yolo11s_full_p2_coco_1280_ep25",
        lambda: YOLO(str(p2_cfg_path)).load("yolo11s.pt"),
        p2_yaml,
        batch=24,
        val_img_root=wisard_root,
        test_img_root=wisard_root,
        use_sample_id_jpg=False,
        variant_tag="full_backbone_coco_p2",
    )

    # JOB 3: 3-channel thermal contrast [Raw, CLAHE, Local-DoG]
    c3_dir = OUT_ROOT / "yolo_wisard_p2_3ch_contrast"
    c3_yaml = build_encoded_yolo_dataset(wisard_root, p2_splits, c3_dir, mode="3ch_contrast", workers=16)
    _run_wisard_job(
        "w4b_wisard_p2_3ch_contrast_yolo11s_1280_ep25",
        lambda: YOLO("yolo11s.pt"),
        c3_yaml,
        batch=32,
        val_img_root=c3_dir / "images/val",
        test_img_root=c3_dir / "images/test",
        use_sample_id_jpg=True,
        variant_tag="3ch_contrast",
    )

    # JOB 4: 3-frame temporal stacking [T-2, T-1, T] (flight-isolated)
    t3_dir = OUT_ROOT / "yolo_wisard_p2_3frame_temporal"
    t3_yaml = build_encoded_yolo_dataset(wisard_root, p2_splits, t3_dir, mode="3frame_temporal", workers=16)
    _run_wisard_job(
        "w4b_wisard_p2_3frame_temporal_yolo11s_1280_ep25",
        lambda: YOLO("yolo11s.pt"),
        t3_yaml,
        batch=32,
        val_img_root=t3_dir / "images/val",
        test_img_root=t3_dir / "images/test",
        use_sample_id_jpg=True,
        variant_tag="3frame_temporal",
    )

    # JOB 5: 3-Source Universal Thermal Foundation (WiSARD P2 + FPIR + HIT-UAV, copy_paste=0.0!)
    print("\n>>> [Wave 4B] Preparing & starting Job 5: 3-Source YOLO11s-1280 (copy_paste=0.0)...", flush=True)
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

        joint3_yaml = export_joint_multisource_yolo(
            [(wisard_root, p2_splits), (fpir_root, fpir_splits), (hit_root, hit_splits)],
            OUT_ROOT / "yolo_3source_v2",
        )
        jname = "w4b_universal3_yolo11s_1280_ep25_nocp"
        ts = time.time()
        ym = YOLO("yolo11s.pt")
        ym.train(
            data=str(joint3_yaml),
            epochs=25,
            imgsz=1280,
            batch=32,
            seed=42,
            copy_paste=0.0,
            device=0,
            project=str(OUT_ROOT / "runs"),
            name=jname,
            exist_ok=True,
            verbose=False,
            workers=8,
        )
        gpu_min = (time.time() - ts) / 60.0
        run_dir = OUT_ROOT / f"runs/{jname}"
        best_pt = str(run_dir / "weights/best.pt")
        last_pt = str(run_dir / "weights/last.pt")
        write_provenance(run_dir, {
            "job_name": jname,
            "variant": "3source_universal_nocp",
            "train_protocol": "wisard_p2_v2+fpir_v1+hit_uav",
            "train_split_sha256": AUTH_P2_SHA256,
            "eligible_test_sets": ["wisard_p2_complete_test", "forestpersons_ir_complete_test", "hit_uav_external_test"],
            "forbidden_test_sets": ["wisard_p3_mterie_test"],
            "epochs": 25,
            "imgsz": 1280,
            "batch": 32,
            "seed": 42,
            "copy_paste": 0.0,
            "best_pt": best_pt,
            "last_pt": last_pt,
            "gpu_minutes": round(gpu_min, 2),
        })
        w_val = eval_complete_with_preds(best_pt, wisard_root, p2_val, 1280, OUT_ROOT / f"preds/{jname}_wisard_val3902.jsonl")
        w_test = eval_complete_with_preds(best_pt, wisard_root, p2_test, 1280, OUT_ROOT / f"preds/{jname}_wisard_test3677.jsonl")
        f_test = eval_complete_with_preds(best_pt, fpir_root, fpir_splits["test"], 1280, OUT_ROOT / f"preds/{jname}_fpir_test2499.jsonl")
        h_test = eval_complete_with_preds(best_pt, hit_root, hit_splits["test"], 1280, OUT_ROOT / f"preds/{jname}_hituav_test571.jsonl")
        val_results_for_selection[jname] = w_val
        state["jobs"][jname] = {
            "variant": "3source_universal_nocp",
            "best_pt": best_pt,
            "last_pt": last_pt,
            "gpu_minutes": round(gpu_min, 2),
            "wisard_val_3902": w_val,
            "wisard_frozen_test_3677": w_test,
            "fpir_frozen_test_2499": f_test,
            "hituav_frozen_test_571": h_test,
        }
    except Exception as e:
        print(f"  [ERROR] Job 5 3-source: {e}", flush=True)
        state["failed"]["w4b_universal3_yolo11s_1280_ep25_nocp"] = str(e)[:400]
    _save()

    # Validation-only winner summary
    if val_results_for_selection:
        winner, gate = select_b2_winner_val_only(val_results_for_selection)
        state["val_only_selection"] = gate
        print(f"\n[WAVE 4B COMPLETE] Val-only winner: {winner}", flush=True)

    _save()
    (OUT_ROOT / "final_winter_wave4b_report.json").write_text(json.dumps(state, indent=2))
    print(f"[WAVE 4B DONE] Saved -> {OUT_ROOT / 'final_winter_wave4b_report.json'}", flush=True)


if __name__ == "__main__":
    main()
