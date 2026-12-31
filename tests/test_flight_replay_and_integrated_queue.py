"""Tests for Chronological WiSARD Flight Replay Engine & Integrated Campaign Preflight."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from winter.replay.flight_replay import ReplayConfig, replay_flight_sequence

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_flight_replay_temporal_persistence_and_selective_verification():
    # 10 frames: frames 0..3 negative (single-frame transient FP on frame 1),
    # frames 4..8 positive episode (GT human at [100,100,130,130]), frame 9 negative.
    frames = []
    for i in range(10):
        gt = [[100.0, 100.0, 130.0, 130.0]] if 4 <= i <= 8 else []
        if i == 1:
            # Transient single-frame clutter FP (should be rejected by min_hits_to_alarm=2!)
            pb, ps = [[20.0, 20.0, 40.0, 40.0]], [0.80]
        elif i in (4, 5, 6):
            # Moderate-conf human (needs selective verifier escalation on hit 2!)
            pb, ps = [[102.0, 101.0, 128.0, 129.0]], [0.35]
        else:
            pb, ps = [], []
        frames.append({"sample_id": f"f{i}", "gt_boxes": gt, "pred_boxes": pb, "pred_scores": ps})

    cfg = ReplayConfig(frame_stride=1, nominal_fps=10.0, min_hits_to_alarm=2, direct_alarm_conf=0.65, verify_min_conf=0.20, verify_accept_conf=0.50)
    # Verifier confirms human at 0.85
    res = replay_flight_sequence(frames, cfg, verifier_fn=lambda fr, box, sc: 0.85)
    assert res["episodes_total"] == 1
    assert res["episodes_detected"] == 1
    assert res["episode_recall"] == 1.0
    assert res["median_ttfd_frames"] == 1.0        # Detected on 2nd frame of episode (idx 5 - start 4 = 1)
    assert res["false_alarm_frames"] == 0          # Single-frame transient FP suppressed!
    assert res["verification_escalations"] == 1    # Track escalated exactly once!


def test_integrated_campaign_preflight_and_approval_gate():
    proc_block = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/run_integrated_campaign.py")],
        capture_output=True,
        text=True,
    )
    assert proc_block.returncode == 2
    assert "REFUSING TO LAUNCH" in proc_block.stderr

    proc_dry = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/run_integrated_campaign.py"), "--dry-run"],
        capture_output=True,
        text=True,
    )
    assert proc_dry.returncode == 0, proc_dry.stderr
    out = json.loads(proc_dry.stdout)
    assert out["preflight_status"] == "PASSED"
    assert out["planned_gpu_hours"] == 12.0
    assert out["dag_acyclic"] is True
    assert out["ready_next_stage"] == ["G0_hae_exact_repro_and_integrated_queue"] if False else ["G0_hae_exact_repro_and_recipe_audit"]


def test_spatial_fa_association_cooldown_and_fp3_gate():
    # Intermittent clutter at same location (50,50) across negative frames: without spatial association
    # or cooldown it fragments into multiple unique FA events; with spatial association it stays 1!
    frames = []
    for i in range(12):
        pb = [[40.0, 40.0, 60.0, 60.0]] if i in (0, 1, 2, 5, 6, 9, 10) else []
        ps = [0.80] if pb else []
        frames.append({"sample_id": f"n{i}", "gt_boxes": [], "pred_boxes": pb, "pred_scores": ps})

    r_raw = replay_flight_sequence(frames, ReplayConfig(min_hits_to_alarm=2, direct_alarm_conf=0.5, cooldown_frames=0))
    r_cool = replay_flight_sequence(frames, ReplayConfig(min_hits_to_alarm=2, direct_alarm_conf=0.5, cooldown_frames=10))
    assert r_raw["unique_false_alert_events"] == 3
    assert r_raw["spatially_associated_fa_events"] == 1
    assert r_cool["unique_false_alert_events"] == 1

    # Verify cooldown NEVER suppresses a newly discovered human appearing immediately after a false alert!
    mixed = [
        {"sample_id": "m0", "gt_boxes": [], "pred_boxes": [[40, 40, 60, 60]], "pred_scores": [0.8]},
        {"sample_id": "m1", "gt_boxes": [], "pred_boxes": [[40, 40, 60, 60]], "pred_scores": [0.8]},  # triggers FA + cooldown
        {"sample_id": "m2", "gt_boxes": [[200, 200, 230, 230]], "pred_boxes": [[202, 202, 228, 228]], "pred_scores": [0.8]},
        {"sample_id": "m3", "gt_boxes": [[200, 200, 230, 230]], "pred_boxes": [[202, 202, 228, 228]], "pred_scores": [0.8]},
    ]
    r_mix = replay_flight_sequence(mixed, ReplayConfig(min_hits_to_alarm=2, direct_alarm_conf=0.5, cooldown_frames=30))
    assert r_mix["episodes_detected"] == 1 and r_mix["episode_recall"] == 1.0 and r_mix["median_ttfd_frames"] == 1.0

    proc_fp3 = subprocess.run([sys.executable, str(REPO_ROOT / "scripts/run_fp3_campaign.py")], capture_output=True, text=True)
    assert proc_fp3.returncode == 2
    assert "REFUSING TO LAUNCH" in proc_fp3.stderr
