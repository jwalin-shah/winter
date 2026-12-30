"""Acceptance tests for WINTER Wave 5 Revised Runner & Authoritative Manifests."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from scripts.run_winter_wave5_revised import (
    BudgetGuard,
    assert_eval_eligible,
    compute_b3_budget_accounting,
    load_and_validate_config,
    select_b2_winner_val_only,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_yaml_and_authoritative_manifest_reconciliation():
    cfg, auth = load_and_validate_config(
        REPO_ROOT / "configs/wave5_revised_queue.yaml",
        REPO_ROOT / "splits/AUTHORITATIVE_EVAL_MANIFESTS.json",
    )
    assert cfg["max_gpu_hours"] == 8.0
    assert auth["authoritative_eval_sets"]["wisard_p2_complete_test"]["test_frames"] == 3677
    assert auth["wisard_p2_reconciliation"]["cross_version_leakage_guard"]["v1_test_intersect_v2_test_frames"] == 3225
    assert auth["wisard_p2_reconciliation"]["cross_version_leakage_guard"]["v2_test_in_v1_train_frames"] == 452


def test_runner_refuses_launch_without_approved_flag():
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/run_winter_wave5_revised.py")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "REFUSING TO LAUNCH" in proc.stderr


def test_runner_dry_run_passes_and_enforces_order():
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/run_winter_wave5_revised.py"), "--dry-run"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["mode"] == "dry_run_validated"
    assert out["committed_core_hours"] <= 8.0
    assert out["authoritative_wisard_p2_test_frames"] == 3677
    assert out["p2_yaml_exists"] is True


def test_budget_guard_enforces_8h_cutoff():
    g = BudgetGuard(max_hours=8.0, start_ts=1000.0)
    assert g.can_start_job(min_required_hours=1.5, now=1000.0 + 6.0 * 3600.0) is True
    assert g.can_start_job(min_required_hours=1.5, now=1000.0 + 7.0 * 3600.0) is False
    assert g.can_start_job(min_required_hours=0.01, now=1000.0 + 8.01 * 3600.0) is False


def test_val_only_selection_ignores_test_and_ranks_correctly():
    winner, gate = select_b2_winner_val_only({
        "model_a": {"mAP50": 0.70, "recall_at_fixed_fppf": {"recall_at_0.1_fppf": 0.60}, "negative_only_frames": {"fp_per_negative_frame": 0.05}},
        "model_b": {"mAP50": 0.78, "recall_at_fixed_fppf": {"recall_at_0.1_fppf": 0.72}, "negative_only_frames": {"fp_per_negative_frame": 0.02}},
    })
    assert winner == "model_b"
    assert gate["selection_split"] == "wisard_p2_val_only"


def test_b3_budget_accounting_exposes_instance_bias():
    rand_1pct = {"labeled_frames": 165, "positive_frames": 87, "confirmed_negative_frames": 78, "human_instances": 144, "unique_flights": 26}
    diff_1pct = {"labeled_frames": 165, "positive_frames": 83, "confirmed_negative_frames": 82, "human_instances": 369, "unique_flights": 23}
    same_val = {"mAP50": 0.50, "recall_at_fixed_fppf": {"recall_at_0.1_fppf": 0.40}}
    r_acc = compute_b3_budget_accounting(rand_1pct, 10.0, same_val)
    d_acc = compute_b3_budget_accounting(diff_1pct, 10.0, same_val)
    # Same frame count & same mAP50 -> identical per-frame score, but difficult_example has MUCH LOWER per-human-instance efficiency!
    assert r_acc["val_mAP50_per_1k_frames"] == d_acc["val_mAP50_per_1k_frames"]
    assert d_acc["val_mAP50_per_1k_humans"] < r_acc["val_mAP50_per_1k_humans"]
    assert d_acc["humans_per_labeled_frame"] > 2.0 * r_acc["humans_per_labeled_frame"]


def test_p2_p3_and_v1_v2_cross_protocol_leakage_guards():
    # P2-trained checkpoints MUST be blocked from P3 MtErie
    with pytest.raises(ValueError, match="CROSS-PROTOCOL LEAKAGE BLOCKED"):
        assert_eval_eligible("wisard_p2_v2", "wisard_p3_mterie_test")
    # P3-trained checkpoints MUST be blocked from P2 test
    with pytest.raises(ValueError, match="CROSS-PROTOCOL LEAKAGE BLOCKED"):
        assert_eval_eligible("wisard_p3_held_out_loc_v2", "wisard_p2_complete_3677")
    # v1-trained checkpoints MUST be blocked from full v2 test (452 overlapping frames)
    with pytest.raises(ValueError, match="CROSS-VERSION LEAKAGE BLOCKED"):
        assert_eval_eligible("wisard_p2_v1", "wisard_p2_complete_3677")
    # Valid evaluations pass
    assert_eval_eligible("wisard_p2_v2", "wisard_p2_complete_3677")
    assert_eval_eligible("wisard_p2_v1", "wisard_p2_v1_v2_leakfree_3225")
    assert_eval_eligible("wisard_p3_held_out_loc_v2", "wisard_p3_mterie_test")
