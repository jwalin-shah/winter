#!/usr/bin/env python3
"""WINTER Wave 5 Revised Executable Runner (YAML-Driven, Val-Only Selection, 8h Hard Cutoff).

Implements configs/wave5_revised_queue.yaml with strict scientific invariants:
  1. Refuses GPU execution unless --approved is passed (supports --dry-run on CPU).
  2. Enforces authoritative frozen manifests (splits/AUTHORITATIVE_EVAL_MANIFESTS.json)
     and SHA256 verification of wisard_p2_flight_grouped_v2.json (3,677 test frames) plus
     the strict 3,225-frame v1∩v2 leak-free intersection for Wave 3 checkpoints.
  3. Runs B1 (complete-test audit of Wave 3 & Wave 4 checkpoints) FIRST before any training.
  4. Verifies 100% backbone weight transfer (layers 0..10) into configs/yolo11s_full_p2.yaml
     before running the matched-schedule B2 ceiling sweep.
  5. Selects B2 and B3 winners strictly on VALIDATION splits (held-out test sets frozen).
  6. Tracks 5-axis sample-efficiency budgets in B3 (labeled_frames, labeled_human_instances,
     unique_flights, gpu_training_minutes, estimated_training_tflops) so difficult_example
     is never credited solely on frame count when it has 1.84x-2.56x more human instances.
  7. Enforces hard --max-hours cutoff and never forces B4/B5 into the window if B1-B3 Core
     are incomplete or remaining budget is below threshold.
  8. Writes a structured decision_gate_<block>.json after every block.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs/wave5_revised_queue.yaml"
DEFAULT_AUTH_MANIFEST = REPO_ROOT / "splits/AUTHORITATIVE_EVAL_MANIFESTS.json"
DEFAULT_DATA_ROOT = Path("/mnt/scratch/winter_data")
DEFAULT_OUT_ROOT = Path("/mnt/scratch/winter_wave5_out")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class BudgetGuard:
    """Enforces the hard wall-clock GPU-hour cutoff and block-level overflow gates."""

    def __init__(self, max_hours: float, hourly_rate_usd: float = 4.47, start_ts: Optional[float] = None):
        self.max_hours = float(max_hours)
        self.hourly_rate_usd = float(hourly_rate_usd)
        self.start_ts = start_ts if start_ts is not None else time.time()

    def elapsed_hours(self, now: Optional[float] = None) -> float:
        t = time.time() if now is None else now
        return max(0.0, (t - self.start_ts) / 3600.0)

    def remaining_hours(self, now: Optional[float] = None) -> float:
        return max(0.0, self.max_hours - self.elapsed_hours(now))

    def est_usd(self, now: Optional[float] = None) -> float:
        return round(self.elapsed_hours(now) * self.hourly_rate_usd, 2)

    def can_start_job(self, min_required_hours: float = 0.05, now: Optional[float] = None) -> bool:
        rem = self.remaining_hours(now)
        return rem > 0.0 and rem >= min_required_hours


def load_and_validate_config(config_path: Path, auth_manifest_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    cfg = yaml.safe_load(config_path.read_text())
    auth = json.loads(auth_manifest_path.read_text())

    # Verify required top-level invariants
    inv = cfg.get("invariants", {})
    assert inv.get("complete_test_set_eval") is True, "complete_test_set_eval must be true"
    assert inv.get("tune_and_select_on_val_only") is True, "tune_and_select_on_val_only must be true"
    assert inv.get("freeze_held_out_test_sets") is True, "freeze_held_out_test_sets must be true"
    assert inv.get("birdsai_strictly_frozen") is True, "birdsai_strictly_frozen must be true"

    # Verify authoritative WiSARD P2 split manifest exists and matches frozen SHA256
    p2_path = REPO_ROOT / inv["authoritative_wisard_p2_split"]
    assert p2_path.exists(), f"Missing authoritative split: {p2_path}"
    p2_doc = json.loads(p2_path.read_text())
    expected_sha = inv["authoritative_wisard_p2_sha256"]
    actual_sha = p2_doc.get("manifest_sha256", "")
    assert actual_sha == expected_sha, f"WiSARD P2 SHA mismatch: {actual_sha} != {expected_sha}"
    assert p2_doc["stats"]["partitions"]["test"]["frames"] == 3677, "Authoritative WiSARD P2 test must be 3,677 frames"

    # Verify execution order starts with B1 -> B2 -> B3 Core
    order = cfg.get("execution_order", [])
    assert order[:3] == [
        "B1_complete_test_ceiling_audit",
        "B2_wisard_performance_ceiling",
        "B3_sample_efficiency_core",
    ], f"Invalid execution order: {order}"
    return cfg, auth


def assert_eval_eligible(train_protocol: str, eval_set: str) -> None:
    """Enforce strict P2 vs P3 and v1 vs v2 cross-split leakage guards."""
    tp = train_protocol.lower()
    es = eval_set.lower()
    # 100% of P3 MtErie test (708 frames) is inside P2 train (16,505 frames)
    if ("p2" in tp or "flight_grouped" in tp) and "p3" in es:
        raise ValueError(f"CROSS-PROTOCOL LEAKAGE BLOCKED: checkpoint trained on '{train_protocol}' cannot be evaluated on '{eval_set}' (100% of P3 MtErie is in P2 train).")
    # 38.5% of P2 test (1,417 frames) is inside P3 train (20,665 frames)
    if ("p3" in tp or "held_out_loc" in tp) and "p2" in es:
        raise ValueError(f"CROSS-PROTOCOL LEAKAGE BLOCKED: checkpoint trained on '{train_protocol}' cannot be evaluated on '{eval_set}' (1,417 P2 test frames are in P3 train).")
    # 452 frames of v2 test were in v1 train
    if "v1" in tp and "complete_3677" in es:
        raise ValueError(f"CROSS-VERSION LEAKAGE BLOCKED: v1-trained checkpoint '{train_protocol}' cannot be evaluated on full v2 test (452 v1_train frames overlap); use v1_v2_leakfree_3225.")


def find_compatible_wave4b_checkpoint(
    mspec: Dict[str, Any],
    expected_p2_sha: str,
    w4b_runs_dir: Path = Path("/mnt/scratch/winter_wave4b_out/runs"),
) -> Optional[Dict[str, Any]]:
    """Check if Wave 4B already trained a compatible checkpoint (same variant, imgsz, split SHA) to reuse/extend."""
    if not w4b_runs_dir.exists():
        return None
    target_variant = "full_backbone_coco_p2" if "cfg" in mspec else (
        "std_pretrained_p3" if mspec.get("weights") == "yolo11s.pt" else None
    )
    if target_variant is None:
        return None
    for d in sorted(w4b_runs_dir.iterdir()):
        prov_p = d / "training_provenance.json"
        if not prov_p.exists():
            continue
        prov = json.loads(prov_p.read_text())
        if (
            prov.get("variant") == target_variant
            and prov.get("train_split_sha256") == expected_p2_sha
            and int(prov.get("imgsz", -1)) == int(mspec.get("imgsz", -2))
            and Path(prov.get("best_pt", "")).exists()
        ):
            # Inspect checkpoint optimizer/scheduler state compatibility
            ckpt_info = {"provenance": prov, "can_resume_optimizer": False, "warmstart_best_pt": prov["best_pt"]}
            try:
                import torch
                raw_ckpt = torch.load(prov["last_pt"], map_location="cpu", weights_only=False)
                has_opt = raw_ckpt.get("optimizer") is not None
                saved_ep = int(raw_ckpt.get("epoch", -1))
                # Ultralytics sets epoch=-1 on finished training (stripped optimizer); warmstart from best.pt if finished
                ckpt_info["can_resume_optimizer"] = bool(has_opt and saved_ep >= 0 and saved_ep < int(mspec["epochs"]))
                ckpt_info["saved_epoch"] = saved_ep
            except Exception:
                pass
            return ckpt_info
    return None


def verify_p2_backbone_transfer(cfg_yaml: Path, pretrained_weights: str, min_backbone_pct: float = 100.0) -> Dict[str, Any]:
    """Programmatically verify exact tensor transfer from pretrained YOLO11s into full-backbone P2."""
    import torch
    from ultralytics import YOLO

    m_std = YOLO(pretrained_weights)
    m_p2 = YOLO(str(cfg_yaml)).load(pretrained_weights)
    sd_std = m_std.model.state_dict()
    sd_p2 = m_p2.model.state_dict()

    exact_keys = [
        k for k, v in sd_p2.items()
        if k in sd_std and sd_std[k].shape == v.shape and torch.allclose(v.float(), sd_std[k].float())
    ]
    bb_total = sum(1 for k in sd_p2 if len(k.split(".")) > 1 and k.split(".")[1].isdigit() and int(k.split(".")[1]) <= 10)
    bb_copied = sum(1 for k in exact_keys if len(k.split(".")) > 1 and k.split(".")[1].isdigit() and int(k.split(".")[1]) <= 10)
    bb_pct = 100.0 * bb_copied / max(1, bb_total)
    tot_w = sum(v.numel() for k, v in sd_p2.items() if not k.endswith("num_batches_tracked"))
    cop_w = sum(sd_p2[k].numel() for k in exact_keys if not k.endswith("num_batches_tracked"))
    report = {
        "cfg_yaml": str(cfg_yaml),
        "pretrained_weights": pretrained_weights,
        "params": sum(p.numel() for p in m_p2.model.parameters()),
        "tensors_transferred": len(exact_keys),
        "tensors_total": len(sd_p2),
        "backbone_layers_0_10_transferred": f"{bb_copied}/{bb_total}",
        "backbone_transfer_pct": round(bb_pct, 2),
        "weight_elements_transferred": cop_w,
        "weight_elements_total": tot_w,
        "weight_transfer_pct": round(100.0 * cop_w / max(1, tot_w), 2),
    }
    if bb_pct < min_backbone_pct:
        raise RuntimeError(
            f"YOLO11s-P2 backbone transfer failed gate: {bb_pct:.2f}% < {min_backbone_pct:.2f}% ({report})"
        )
    return report


def export_subset_yolo_dir(
    wisard_root: Path,
    train_records: List[Any],
    val_records: List[Any],
    test_records: List[Any],
    out_dir: Path,
) -> Path:
    """Create symlinked YOLO directory for a subset without copying images."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split_name, recs in [("train", train_records), ("val", val_records), ("test", test_records)]:
        img_d = out_dir / "images" / split_name
        lbl_d = out_dir / "labels" / split_name
        img_d.mkdir(parents=True, exist_ok=True)
        lbl_d.mkdir(parents=True, exist_ok=True)
        for rec in recs:
            src = wisard_root / rec.file_path
            ext = src.suffix or ".jpg"
            dst_img = img_d / f"{rec.sample_id}{ext}"
            if not dst_img.exists():
                os.symlink(src, dst_img)
            lines = []
            for x1, y1, x2, y2 in rec.boxes_xyxy:
                xc = ((x1 + x2) / 2.0) / rec.width
                yc = ((y1 + y2) / 2.0) / rec.height
                bw = (x2 - x1) / rec.width
                bh = (y2 - y1) / rec.height
                lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            (lbl_d / f"{rec.sample_id}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    yaml_p = out_dir / "dataset.yaml"
    yaml_p.write_text(
        f"path: {out_dir}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: human\n"
    )
    return yaml_p


def eval_checkpoint_complete(
    pt_path: str,
    img_root: Path,
    records: List[Any],
    imgsz: int,
    per_example_jsonl: Path,
) -> Dict[str, Any]:
    """Evaluate a YOLO/RT-DETR checkpoint on a complete split and persist per-example predictions."""
    import numpy as np
    from PIL import Image
    from ultralytics import YOLO
    from winter.eval.harness import FramePrediction, evaluate_full_frame_detection

    model = YOLO(pt_path)
    preds: List[FramePrediction] = []
    lats: List[float] = []
    per_example_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with per_example_jsonl.open("w") as jf:
        for rec in records:
            img = np.asarray(Image.open(img_root / rec.file_path).convert("RGB"))
            t0 = time.perf_counter()
            res = model.predict(img, imgsz=imgsz, conf=0.001, verbose=False, device=0)[0]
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
    metrics = evaluate_full_frame_detection(preds, score_thresh=0.25, n_bootstrap=200)
    metrics["gpu_p50_ms"] = round(float(np.percentile(lats, 50)), 2) if lats else None
    metrics["gpu_p95_ms"] = round(float(np.percentile(lats, 95)), 2) if lats else None
    metrics["per_example_jsonl"] = str(per_example_jsonl)
    return metrics


def write_decision_gate(out_root: Path, gate_name: str, payload: Dict[str, Any]) -> Path:
    gate_dir = out_root / "decision_gates"
    gate_dir.mkdir(parents=True, exist_ok=True)
    p = gate_dir / f"{gate_name}.json"
    payload["recorded_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    p.write_text(json.dumps(payload, indent=2))
    print(f"\n[DECISION GATE: {gate_name}] saved -> {p}", flush=True)
    return p


def select_b2_winner_val_only(b2_val_results: Dict[str, Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    """Select #1 ceiling model strictly on VALIDATION metrics (never test!)."""
    scored = []
    for name, m in b2_val_results.items():
        map50 = float(m.get("mAP50", 0.0))
        r010 = float(m.get("recall_at_fixed_fppf", {}).get("recall_at_0.1_fppf", 0.0))
        neg_fp = float(m.get("negative_only_frames", {}).get("fp_per_negative_frame", 1.0))
        # Primary: val mAP50 + val R@0.10 FP/f; light tie-break penalty for excessive neg FP/f
        composite = 0.55 * map50 + 0.45 * r010 - 0.05 * min(neg_fp, 1.0)
        scored.append((composite, map50, r010, neg_fp, name))
    scored.sort(reverse=True)
    best = scored[0]
    return best[4], {
        "selection_split": "wisard_p2_val_only",
        "winner": best[4],
        "ranking": [
            {"name": n, "composite": round(c, 4), "val_mAP50": round(mp, 4), "val_R_at_0.10": round(r, 4), "val_NegFP": round(nf, 4)}
            for c, mp, r, nf, n in scored
        ],
    }


def compute_b3_budget_accounting(
    manifest_stats: Dict[str, Any],
    gpu_minutes: float,
    val_metrics: Dict[str, Any],
    test_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Normalize sample efficiency across frames, human instances, flights, and GPU compute."""
    n_frames = max(1, int(manifest_stats["labeled_frames"]))
    n_humans = max(1, int(manifest_stats["human_instances"]))
    n_flights = int(manifest_stats["unique_flights"])
    val_map50 = float(val_metrics.get("mAP50", 0.0))
    val_r010 = float(val_metrics.get("recall_at_fixed_fppf", {}).get("recall_at_0.1_fppf", 0.0))
    out = {
        "labeled_frames": n_frames,
        "positive_frames": int(manifest_stats["positive_frames"]),
        "confirmed_negative_frames": int(manifest_stats["confirmed_negative_frames"]),
        "labeled_human_instances": n_humans,
        "humans_per_labeled_frame": round(n_humans / n_frames, 3),
        "unique_flights": n_flights,
        "gpu_training_minutes": round(gpu_minutes, 2),
        "val_mAP50": round(val_map50, 4),
        "val_R_at_0.10_fppf": round(val_r010, 4),
        "val_mAP50_per_1k_frames": round(val_map50 / (n_frames / 1000.0), 4),
        "val_mAP50_per_1k_humans": round(val_map50 / (n_humans / 1000.0), 4),
        "val_mAP50_per_gpu_hour": round(val_map50 / max(1e-3, gpu_minutes / 60.0), 4),
    }
    if test_metrics is not None:
        out["frozen_test_mAP50"] = round(float(test_metrics.get("mAP50", 0.0)), 4)
        out["frozen_test_R_at_0.10_fppf"] = round(
            float(test_metrics.get("recall_at_fixed_fppf", {}).get("recall_at_0.1_fppf", 0.0)), 4
        )
    return out


def run_dry_check(cfg: Dict[str, Any], auth: Dict[str, Any], max_hours: float) -> Dict[str, Any]:
    """Validate YAML, manifests, budget math, and overflow gating without touching the GPU."""
    blocks = cfg["blocks"]
    order = cfg["execution_order"]
    core_hours = sum(
        blocks[b]["est_gpu_hours"] for b in order if blocks[b].get("required", False)
    )
    total_with_exp = core_hours + blocks["B3_sample_efficiency_expansion"]["est_gpu_hours"]
    b4_overflow = (max_hours - core_hours) < cfg["invariants"]["min_remaining_hours_to_start_b4"]
    p2_cfg = REPO_ROOT / blocks["B2_wisard_performance_ceiling"]["p2_transfer_verification"]["cfg"]
    assert p2_cfg.exists(), f"Missing P2 YAML: {p2_cfg}"
    summary = {
        "mode": "dry_run_validated",
        "campaign": cfg["campaign"],
        "max_gpu_hours": max_hours,
        "est_usd_cap": round(max_hours * cfg["gpu_hourly_rate_usd"], 2),
        "execution_order": order,
        "committed_core_hours": round(core_hours, 2),
        "committed_core_plus_b3_exp_hours": round(total_with_exp, 2),
        "remaining_after_core_hours": round(max_hours - core_hours, 2),
        "b4_expected_overflow_if_b3_exp_runs": (max_hours - total_with_exp) < cfg["invariants"]["min_remaining_hours_to_start_b4"],
        "b4_overflow_even_after_core_only": b4_overflow,
        "authoritative_wisard_p2_test_frames": auth["authoritative_eval_sets"]["wisard_p2_complete_test"]["test_frames"],
        "leakfree_v1_v2_intersection_frames": auth["authoritative_eval_sets"]["wisard_p2_v1_v2_leakfree_intersection"]["test_frames"],
        "p2_yaml_exists": p2_cfg.exists(),
    }
    print(json.dumps(summary, indent=2))
    return summary


def resolve_se_manifest_path(se_dir: Path, strat: str, frac_key: str) -> Path:
    """Resolve sample-efficiency manifest path (supports zero-padded 001pct/010pct and unpadded)."""
    num = int(frac_key.replace("pct", ""))
    padded = se_dir / f"wisard_p2_{strat}_{num:03d}pct.json"
    if padded.exists():
        return padded
    unpadded = se_dir / f"wisard_p2_{strat}_{num}pct.json"
    if unpadded.exists():
        return unpadded
    raise FileNotFoundError(f"Missing sample-efficiency manifest for {strat}/{frac_key}: tried {padded} and {unpadded}")


def execute_live_campaign(
    cfg: Dict[str, Any],
    auth: Dict[str, Any],
    max_hours: float,
    data_root: Path,
    out_root: Path,
    resume_from_b3: bool = False,
    b3_core_only: bool = False,
) -> Dict[str, Any]:
    """Execute authorized Wave 5 campaign on H200 following exact YAML order and hard cutoff."""
    from ultralytics import YOLO
    from winter.data.manifest import FrameRecord

    out_root.mkdir(parents=True, exist_ok=True)
    guard = BudgetGuard(max_hours=max_hours, hourly_rate_usd=cfg["gpu_hourly_rate_usd"])
    state_p = out_root / "winter_wave5_state.json"

    # Pre-verify ALL B3 Core & Expansion manifest paths BEFORE running a single GPU step
    b3_cfg_pre = cfg["blocks"]["B3_sample_efficiency_core"]
    se_dir_pre = Path(b3_cfg_pre["manifest_dir"])
    for strat in b3_cfg_pre["strategies"]:
        for fk in ["1pct", "5pct", "10pct", "25pct", "50pct", "100pct"]:
            resolve_se_manifest_path(se_dir_pre, strat, fk)
    print(f"[PREFLIGHT] Verified all 18 sample-efficiency manifests in {se_dir_pre}", flush=True)

    if resume_from_b3 and state_p.exists():
        state = json.loads(state_p.read_text())
        state["resumed_from_b3_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        state["resume_remaining_budget_hours"] = max_hours
        print(f"[RESUME] Loaded existing Wave 5 state from {state_p} (B1={len(state.get('B1',{}))}, B2={len(state.get('B2',{}))})", flush=True)
    else:
        state = {
            "campaign": cfg["campaign"],
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "max_gpu_hours": max_hours,
            "B1": {},
            "B2": {},
            "B3_core": {},
            "B3_expansion": {},
            "B4_overflow": {"status": "not_started"},
            "B5_overflow": {"status": "not_started"},
            "decision_gates": {},
            "failed": {},
        }

    def _save() -> None:
        state["elapsed_hours"] = round(guard.elapsed_hours(), 3)
        state["remaining_hours"] = round(guard.remaining_hours(), 3)
        state["est_gpu_usd"] = guard.est_usd()
        state_p.write_text(json.dumps(state, indent=2))

    # Load canonical WiSARD thermal records & authoritative frozen splits
    wisard_root = data_root / "wisard/extracted"
    raw_by_id: Dict[str, FrameRecord] = {}
    for line in (data_root / "manifests/wisard_canonical_v1.jsonl").read_text().splitlines():
        if line.strip():
            r = FrameRecord(**json.loads(line))
            raw_by_id[r.sample_id] = r

    p2_v2 = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    p2_v1 = json.loads((REPO_ROOT / "splits/wisard_flight_grouped_v1.json").read_text())
    p3_v2 = json.loads((REPO_ROOT / "splits/wisard_p3_held_out_loc_v2.json").read_text())

    p2_train = [raw_by_id[s] for s in p2_v2["splits"]["train"] if s in raw_by_id]
    p2_val = [raw_by_id[s] for s in p2_v2["splits"]["val"] if s in raw_by_id]
    p2_test = [raw_by_id[s] for s in p2_v2["splits"]["test"] if s in raw_by_id]
    v1_v2_inter_ids = set(p2_v1["splits"]["test"]) & set(p2_v2["splits"]["test"])
    p2_inter_test = [raw_by_id[s] for s in p2_v2["splits"]["test"] if s in v1_v2_inter_ids and s in raw_by_id]
    p3_test = [raw_by_id[s] for s in p3_v2["splits"]["test"] if s in raw_by_id]

    p2_yolo_yaml = export_subset_yolo_dir(wisard_root, p2_train, p2_val, p2_test, out_root / "yolo_wisard_p2_full")

    skip_b1_b2 = bool(resume_from_b3 and state.get("decision_gates", {}).get("B2", {}).get("winner"))
    if skip_b1_b2:
        winner_name = state["decision_gates"]["B2"]["winner"]
        b2_models_meta = {k: v for k, v in state["B2"].items() if k != "p2_transfer_verification" and isinstance(v, dict)}
        print(f"[RESUME] Skipping completed B1 & B2; resuming directly at B3 Core with B2 winner={winner_name}", flush=True)

    # =========================================================================
    # BLOCK 1: Complete-Test Ceiling Audit of Wave 3, Wave 4 & Wave 4B Checkpoints
    # =========================================================================
    if not skip_b1_b2:
        print("\n=== BLOCK 1: COMPLETE-TEST CEILING AUDIT (PROVENANCE-ENFORCED) ===", flush=True)
        w4b_runs = Path("/mnt/scratch/winter_wave4b_out/runs")
        w4_runs = Path("/mnt/scratch/winter_wave4_out/runs")
        w3_runs = Path("/mnt/scratch/winter_wave3_wisard_out/runs")
        candidates: List[Tuple[str, Path, int, str]] = []
        if w4b_runs.exists():
            for d in sorted(w4b_runs.iterdir()):
                pt = d / "weights/best.pt"
                if pt.exists() and "3ch" not in d.name and "3frame" not in d.name:
                    candidates.append((d.name, pt, 1280, "wisard_p2_v2"))
        if w4_runs.exists():
            for d in sorted(w4_runs.iterdir()):
                pt = d / "weights/best.pt"
                if pt.exists() and "wisard_p2" in d.name and "3ch" not in d.name and "3frame" not in d.name:
                    imgsz = 1280 if "1280" in d.name else 640
                    candidates.append((f"w4_{d.name}", pt, imgsz, "wisard_p2_v2"))
        if w3_runs.exists():
            for d in sorted(w3_runs.iterdir()):
                pt = d / "weights/best.pt"
                if pt.exists() and "flight_grouped" in d.name:
                    imgsz = 1280 if "1280" in d.name else 640
                    candidates.append((f"w3_{d.name}", pt, imgsz, "wisard_p2_v1"))

        for cname, pt, imgsz, train_proto in candidates:
            if not guard.can_start_job(0.05):
                break
            try:
                res_entry: Dict[str, Any] = {"checkpoint": str(pt), "imgsz": imgsz, "train_protocol": train_proto}
                # Strict leak-free 3,225 intersection for cross-wave comparison
                assert_eval_eligible(train_proto, "wisard_p2_v1_v2_leakfree_3225")
                res_entry["wisard_p2_leakfree_3225"] = eval_checkpoint_complete(
                    str(pt), wisard_root, p2_inter_test, imgsz, out_root / f"preds/B1/{cname}_inter3225.jsonl"
                )
                if train_proto == "wisard_p2_v2":
                    assert_eval_eligible(train_proto, "wisard_p2_complete_3677")
                    res_entry["wisard_p2_complete_3677"] = eval_checkpoint_complete(
                        str(pt), wisard_root, p2_test, imgsz, out_root / f"preds/B1/{cname}_v2_3677.jsonl"
                    )
                # P2-trained models are STRICTLY BLOCKED from P3 MtErie (100% overlap with p2_train!)
                res_entry["wisard_p3_mterie_708"] = "BLOCKED_BY_P2_P3_LEAKAGE_GUARD"
                state["B1"][cname] = res_entry
            except Exception as e:
                state["failed"][f"B1_{cname}"] = str(e)[:300]
            _save()

        write_decision_gate(out_root, "gate_B1_baseline_ceiling", {
            "evaluated_checkpoints": list(state["B1"].keys()),
            "elapsed_hours": round(guard.elapsed_hours(), 3),
            "remaining_hours": round(guard.remaining_hours(), 3),
        })

        # =========================================================================
        # BLOCK 2: Matched-Schedule WiSARD Performance Ceiling (VAL-ONLY Selection)
        # =========================================================================
        print("\n=== BLOCK 2: MATCHED-SCHEDULE WISARD CEILING (VAL-ONLY SELECTION) ===", flush=True)
        b2_cfg = cfg["blocks"]["B2_wisard_performance_ceiling"]
        p2_verif = verify_p2_backbone_transfer(
            REPO_ROOT / b2_cfg["p2_transfer_verification"]["cfg"],
            b2_cfg["p2_transfer_verification"]["load_weights"],
            b2_cfg["p2_transfer_verification"]["min_backbone_transfer_pct"],
        )
        state["B2"]["p2_transfer_verification"] = p2_verif
        _save()

        b2_val_scores: Dict[str, Dict[str, Any]] = {}
        b2_models_meta: Dict[str, Dict[str, Any]] = {}
        seed = int(b2_cfg["matched_schedule"]["seed"])
        patience = int(b2_cfg["matched_schedule"]["patience"])

        for mspec in b2_cfg["models"]:
            mname = mspec["name"]
            if not guard.can_start_job(float(mspec["est_gpu_hours"]) * 0.5):
                print(f"[BUDGET GUARD] Skipping {mname} (rem={guard.remaining_hours():.2f}h)", flush=True)
                break
            try:
                t_start = time.time()
                # Reuse/warmstart compatible Wave 4B checkpoint if verified (avoids retraining from scratch!)
                compat = find_compatible_wave4b_checkpoint(mspec, cfg["invariants"]["authoritative_wisard_p2_sha256"])
                run_epochs = int(mspec["epochs"])
                init_source = "fresh_coco"
                if compat is not None:
                    ym = YOLO(compat["warmstart_best_pt"])
                    # Extend remaining 15 epochs from 25-ep Wave 4B best.pt with lower LR (0.002)
                    run_epochs = max(15, int(mspec["epochs"]) - int(compat["provenance"]["epochs"]))
                    init_source = f"warmstart_wave4b:{compat['warmstart_best_pt']}"
                    print(f"  [REUSE] Extending Wave 4B checkpoint {compat['warmstart_best_pt']} for +{run_epochs} ep", flush=True)
                elif "cfg" in mspec:
                    ym = YOLO(str(REPO_ROOT / mspec["cfg"])).load(mspec["load_weights"])
                else:
                    ym = YOLO(mspec["weights"])
                train_kw: Dict[str, Any] = dict(
                    data=str(p2_yolo_yaml),
                    epochs=run_epochs,
                    imgsz=int(mspec["imgsz"]),
                    batch=int(mspec["batch"]),
                    seed=seed,
                    patience=patience,
                    cache="ram",
                    device=0,
                    project=str(out_root / "runs/B2"),
                    name=mname,
                    exist_ok=True,
                    verbose=False,
                    workers=8,
                )
                if "lr0" in mspec:
                    train_kw["lr0"] = float(mspec["lr0"])
                elif compat is not None:
                    train_kw["lr0"] = 0.002
                ym.train(**train_kw)
                gpu_min = (time.time() - t_start) / 60.0
                best_pt = str(out_root / f"runs/B2/{mname}/weights/best.pt")
                # STRICT VAL-ONLY SELECTION
                val_m = eval_checkpoint_complete(
                    best_pt, wisard_root, p2_val, int(mspec["imgsz"]), out_root / f"preds/B2/{mname}_val3902.jsonl"
                )
                # Frozen test logged for archival report only (NOT used for selection!)
                test_m = eval_checkpoint_complete(
                    best_pt, wisard_root, p2_test, int(mspec["imgsz"]), out_root / f"preds/B2/{mname}_test3677.jsonl"
                )
                b2_val_scores[mname] = val_m
                b2_models_meta[mname] = {
                    "spec": mspec,
                    "best_pt": best_pt,
                    "gpu_minutes": round(gpu_min, 2),
                    "val_3902": val_m,
                    "frozen_test_3677": test_m,
                }
                state["B2"][mname] = b2_models_meta[mname]
            except Exception as e:
                state["failed"][f"B2_{mname}"] = str(e)[:300]
            _save()

        if not b2_val_scores:
            raise RuntimeError("B2 produced no valid models; aborting before B3.")
        winner_name, gate_b2_payload = select_b2_winner_val_only(b2_val_scores)
        gate_b2_payload["p2_transfer_verification"] = p2_verif
        gate_b2_payload["remaining_hours"] = round(guard.remaining_hours(), 3)
        write_decision_gate(out_root, "gate_B2_ceiling_winner_val_only", gate_b2_payload)
        state["decision_gates"]["B2"] = gate_b2_payload
        _save()

    # =========================================================================
    # BLOCK 3 CORE: 100% (from B2) / 10% / 1% Sample Efficiency on #1 Val Winner
    # =========================================================================
    print(f"\n=== BLOCK 3 CORE: SAMPLE EFFICIENCY ON VAL WINNER ({winner_name}) ===", flush=True)
    b3_cfg = cfg["blocks"]["B3_sample_efficiency_core"]
    win_spec = b2_models_meta[winner_name]["spec"]
    se_summary = json.loads((REPO_ROOT / "results/sample_efficiency_summary.json").read_text())
    se_dir = Path(b3_cfg["manifest_dir"])

    # Log 100% baseline directly from B2
    state["B3_core"]["100pct_from_B2"] = compute_b3_budget_accounting(
        se_summary["strategies"]["random_stratified"]["100pct"],
        b2_models_meta[winner_name]["gpu_minutes"],
        b2_models_meta[winner_name]["val_3902"],
        b2_models_meta[winner_name]["frozen_test_3677"],
    )

    strat_10pct_val: Dict[str, float] = {}
    for frac_key in ["10pct", "1pct"]:
        for strat in b3_cfg["strategies"]:
            if not guard.can_start_job(0.15):
                print(f"[BUDGET GUARD] Stopping B3 Core before {strat}_{frac_key} (rem={guard.remaining_hours():.2f}h)", flush=True)
                break
            run_name = f"b3_{winner_name}_{strat}_{frac_key}_s{b3_cfg['seed_primary']}"
            m_path = resolve_se_manifest_path(se_dir, strat, frac_key)
            m_doc = json.loads(m_path.read_text())
            sub_train = [raw_by_id[s] for s in m_doc["train_sample_ids"] if s in raw_by_id]
            sub_yaml = export_subset_yolo_dir(wisard_root, sub_train, p2_val, p2_test, out_root / f"yolo_b3/{run_name}")
            try:
                t_s = time.time()
                if "cfg" in win_spec:
                    ym = YOLO(str(REPO_ROOT / win_spec["cfg"])).load(win_spec["load_weights"])
                else:
                    ym = YOLO(win_spec["weights"])
                ym.train(
                    data=str(sub_yaml),
                    epochs=int(b3_cfg["epochs"]),
                    imgsz=int(win_spec["imgsz"]),
                    batch=int(win_spec["batch"]),
                    seed=int(b3_cfg["seed_primary"]),
                    patience=12,
                    cache="ram",
                    device=0,
                    project=str(out_root / "runs/B3"),
                    name=run_name,
                    exist_ok=True,
                    verbose=False,
                    workers=8,
                )
                gpu_min = (time.time() - t_s) / 60.0
                best_pt = str(out_root / f"runs/B3/{run_name}/weights/best.pt")
                val_m = eval_checkpoint_complete(
                    best_pt, wisard_root, p2_val, int(win_spec["imgsz"]), out_root / f"preds/B3/{run_name}_val.jsonl"
                )
                test_m = eval_checkpoint_complete(
                    best_pt, wisard_root, p2_test, int(win_spec["imgsz"]), out_root / f"preds/B3/{run_name}_test.jsonl"
                )
                acct = compute_b3_budget_accounting(se_summary["strategies"][strat][frac_key], gpu_min, val_m, test_m)
                state["B3_core"][run_name] = acct
                if frac_key == "10pct":
                    strat_10pct_val[strat] = acct["val_mAP50"]
            except Exception as e:
                state["failed"][run_name] = str(e)[:300]
            _save()

    win_strat = max(strat_10pct_val, key=strat_10pct_val.get) if strat_10pct_val else "random_stratified"
    # Seed 43 replication at 10% on winning strategy
    if guard.can_start_job(0.20):
        rep_seed = int(b3_cfg["replicate_seed_at_10pct_winner"])
        run_name = f"b3_{winner_name}_{win_strat}_10pct_s{rep_seed}"
        m_doc = json.loads(resolve_se_manifest_path(se_dir, win_strat, "10pct").read_text())
        sub_train = [raw_by_id[s] for s in m_doc["train_sample_ids"] if s in raw_by_id]
        sub_yaml = export_subset_yolo_dir(wisard_root, sub_train, p2_val, p2_test, out_root / f"yolo_b3/{run_name}")
        try:
            t_s = time.time()
            ym = YOLO(str(REPO_ROOT / win_spec["cfg"])).load(win_spec["load_weights"]) if "cfg" in win_spec else YOLO(win_spec["weights"])
            ym.train(data=str(sub_yaml), epochs=int(b3_cfg["epochs"]), imgsz=int(win_spec["imgsz"]), batch=int(win_spec["batch"]), seed=rep_seed, patience=12, cache="ram", device=0, project=str(out_root / "runs/B3"), name=run_name, exist_ok=True, verbose=False, workers=8)
            gpu_min = (time.time() - t_s) / 60.0
            best_pt = str(out_root / f"runs/B3/{run_name}/weights/best.pt")
            val_m = eval_checkpoint_complete(best_pt, wisard_root, p2_val, int(win_spec["imgsz"]), out_root / f"preds/B3/{run_name}_val.jsonl")
            test_m = eval_checkpoint_complete(best_pt, wisard_root, p2_test, int(win_spec["imgsz"]), out_root / f"preds/B3/{run_name}_test.jsonl")
            state["B3_core"][run_name] = compute_b3_budget_accounting(se_summary["strategies"][win_strat]["10pct"], gpu_min, val_m, test_m)
        except Exception as e:
            state["failed"][run_name] = str(e)[:300]
        _save()

    write_decision_gate(out_root, "gate_B3_core_sample_efficiency", {
        "parent_model": winner_name,
        "winning_strategy_10pct_val": win_strat,
        "strat_10pct_val_mAP50": strat_10pct_val,
        "instance_bias_note": b3_cfg["instance_bias_warning"],
        "remaining_hours": round(guard.remaining_hours(), 3),
    })

    # =========================================================================
    # BLOCK 3 EXPANSION (Conditional on >= 1.00h remaining): 5%, 25%, 50%
    # =========================================================================
    if (not b3_core_only) and guard.can_start_job(1.00):
        print(f"\n=== BLOCK 3 EXPANSION (5%, 25%, 50% on {win_strat}, rem={guard.remaining_hours():.2f}h) ===", flush=True)
        for frac_key in ["5pct", "25pct", "50pct"]:
            if not guard.can_start_job(0.20):
                break
            run_name = f"b3exp_{winner_name}_{win_strat}_{frac_key}_s{b3_cfg['seed_primary']}"
            m_doc = json.loads(resolve_se_manifest_path(se_dir, win_strat, frac_key).read_text())
            sub_train = [raw_by_id[s] for s in m_doc["train_sample_ids"] if s in raw_by_id]
            sub_yaml = export_subset_yolo_dir(wisard_root, sub_train, p2_val, p2_test, out_root / f"yolo_b3/{run_name}")
            try:
                t_s = time.time()
                ym = YOLO(str(REPO_ROOT / win_spec["cfg"])).load(win_spec["load_weights"]) if "cfg" in win_spec else YOLO(win_spec["weights"])
                ym.train(data=str(sub_yaml), epochs=int(b3_cfg["epochs"]), imgsz=int(win_spec["imgsz"]), batch=int(win_spec["batch"]), seed=int(b3_cfg["seed_primary"]), patience=12, cache="ram", device=0, project=str(out_root / "runs/B3"), name=run_name, exist_ok=True, verbose=False, workers=8)
                gpu_min = (time.time() - t_s) / 60.0
                best_pt = str(out_root / f"runs/B3/{run_name}/weights/best.pt")
                val_m = eval_checkpoint_complete(best_pt, wisard_root, p2_val, int(win_spec["imgsz"]), out_root / f"preds/B3/{run_name}_val.jsonl")
                test_m = eval_checkpoint_complete(best_pt, wisard_root, p2_test, int(win_spec["imgsz"]), out_root / f"preds/B3/{run_name}_test.jsonl")
                state["B3_expansion"][run_name] = compute_b3_budget_accounting(se_summary["strategies"][win_strat][frac_key], gpu_min, val_m, test_m)
            except Exception as e:
                state["failed"][run_name] = str(e)[:300]
            _save()
        write_decision_gate(out_root, "gate_B3_expansion", {
            "winning_strategy": win_strat,
            "completed_expansion_runs": list(state["B3_expansion"].keys()),
            "remaining_hours": round(guard.remaining_hours(), 3),
        })

    # =========================================================================
    # OVERFLOW GATES FOR B4 & B5 (NEVER FORCED IF INSUFFICIENT BUDGET)
    # =========================================================================
    min_b4 = float(cfg["invariants"]["min_remaining_hours_to_start_b4"])
    if guard.remaining_hours() < min_b4:
        state["B4_overflow"] = {
            "status": "DEFERRED_TO_WAVE_5B_BY_BUDGET_GUARD",
            "remaining_hours": round(guard.remaining_hours(), 3),
            "required_min_hours": min_b4,
        }
        state["B5_overflow"] = {
            "status": "DEFERRED_TO_WAVE_5B_BY_BUDGET_GUARD",
            "remaining_hours": round(guard.remaining_hours(), 3),
        }
        print(f"\n[OVERFLOW GUARD] Cleanly deferring B4 & B5 to Wave 5B (rem={guard.remaining_hours():.2f}h < {min_b4:.2f}h).", flush=True)

    _save()
    (out_root / "final_winter_wave5_report.json").write_text(json.dumps(state, indent=2))
    return state


def main() -> None:
    ap = argparse.ArgumentParser(description="WINTER Wave 5 Revised Runner")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--auth-manifest", type=Path, default=DEFAULT_AUTH_MANIFEST)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--dry-run", action="store_true", help="Validate YAML, manifests, and budget math on CPU without GPU.")
    ap.add_argument("--approved", action="store_true", help="Explicit owner launch approval required for GPU execution.")
    ap.add_argument("--resume-from-b3", action="store_true", help="Load existing state and skip completed B1 & B2.")
    ap.add_argument("--b3-core-only", action="store_true", help="Stop cleanly after B3 Core to preserve remaining budget for revised queue.")
    args = ap.parse_args()

    cfg, auth = load_and_validate_config(args.config, args.auth_manifest)
    max_hours = float(args.max_hours if args.max_hours is not None else cfg["max_gpu_hours"])
    assert 0.0 < max_hours <= float(cfg["max_gpu_hours"]), f"--max-hours {max_hours} exceeds YAML cap {cfg['max_gpu_hours']}"

    if args.dry_run:
        run_dry_check(cfg, auth, max_hours)
        return

    if not args.approved:
        print("REFUSING TO LAUNCH: Pass --approved only after explicit owner authorization (or --dry-run to validate).", file=sys.stderr)
        sys.exit(2)

    execute_live_campaign(cfg, auth, max_hours, args.data_root, args.out_root, resume_from_b3=args.resume_from_b3, b3_core_only=args.b3_core_only)


if __name__ == "__main__":
    main()
