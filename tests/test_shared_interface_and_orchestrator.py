"""Tests for Phase 1 Shared Data Interface & Phase 5 DAG Research Orchestrator."""
from __future__ import annotations

import numpy as np
import pytest

from winter.data.shared_interface import (
    MemmapFeatureCache,
    compute_thermal_representations,
    extract_patch_math_features,
)
from winter.orchestrator.scheduler import ExperimentSpec, ResearchDAGScheduler


def test_thermal_representations_and_math_features():
    img = np.full((64, 64), 60, dtype=np.uint8)
    img[24:40, 24:40] = 220  # synthetic warm human blob
    reps = compute_thermal_representations(img)
    assert set(reps.keys()) >= {"raw", "clahe", "robust_p5_p95", "local_dog", "stack_raw_robust_dog"}
    assert reps["stack_raw_robust_dog"].shape == (64, 64, 3)

    feats_pos = extract_patch_math_features(img[16:48, 16:48])
    feats_bg = extract_patch_math_features(np.full((32, 32), 60, dtype=np.uint8))
    assert feats_pos["center_border_snr"] > 2.0
    assert feats_bg["center_border_snr"] == 0.0


def test_memmap_feature_cache_roundtrip(tmp_path):
    cache = MemmapFeatureCache(tmp_path, "test_feats")
    arr = np.arange(20, dtype=np.float32).reshape(4, 5)
    ids = ["s0", "s1", "s2", "s3"]
    cache.write(ids, arr, extra_meta={"source": "unit_test"})
    assert cache.exists()
    out_ids, mm, meta = cache.open_readonly()
    assert out_ids == ids
    assert np.allclose(np.asarray(mm), arr)
    assert meta["extra"]["source"] == "unit_test"


def test_dag_scheduler_enforces_deps_budget_deadline_and_scientific_fields(tmp_path):
    sched = ResearchDAGScheduler(
        state_path=tmp_path / "sched_state.json",
        max_gpu_hours=2.0,
        hard_deadline_utc="2030-01-01T00:00:00Z",
        max_cpus=8,
        max_ram_gb=64.0,
        max_gpus=1,
    )
    # Missing scientific field must fail validation
    with pytest.raises(ValueError, match="missing required scientific field"):
        sched.register(ExperimentSpec(exp_id="bad", lane="cpu"))

    e1 = ExperimentSpec(
        exp_id="cpu_prep", lane="cpu", cpus=4, ram_gb=8.0, est_hours=0.1,
        hypothesis="H1", control="C1", dataset="D1",
        expected_learning_outcome="O1", evaluation_metrics=["auc"], stopping_criteria="done",
    )
    e2 = ExperimentSpec(
        exp_id="gpu_train", lane="gpu", depends_on=["cpu_prep"], cpus=4, ram_gb=16.0, gpus=1, est_hours=1.5,
        hypothesis="H2", control="C2", dataset="D1",
        expected_learning_outcome="O2", evaluation_metrics=["mAP50"], stopping_criteria="ep=25",
    )
    e3 = ExperimentSpec(
        exp_id="gpu_too_big", lane="gpu", depends_on=["cpu_prep"], cpus=4, ram_gb=16.0, gpus=1, est_hours=3.0,
        hypothesis="H3", control="C3", dataset="D1",
        expected_learning_outcome="O3", evaluation_metrics=["mAP50"], stopping_criteria="ep=50",
    )
    sched.register(e1)
    sched.register(e2)
    sched.register(e3)
    sched.validate_dag()

    # Initially only cpu_prep is ready
    assert [s.exp_id for s in sched.get_ready_experiments()] == ["cpu_prep"]
    sched.mark_done("cpu_prep", elapsed_hours=0.05, metrics={"ok": True})
    # Now gpu_train fits 2.0h cap, gpu_too_big (3.0h) is blocked by budget guard
    assert [s.exp_id for s in sched.get_ready_experiments()] == ["gpu_train"]
    # Past deadline -> nothing ready
    assert sched.get_ready_experiments(now_ts=sched.hard_deadline_ts + 10.0) == []
