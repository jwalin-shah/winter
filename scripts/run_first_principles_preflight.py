#!/usr/bin/env python3
"""Preflight Validator for WINTER First-Principles Wilderness Perception Engine Queue."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import yaml

from winter.orchestrator.scheduler import ExperimentSpec, ResearchDAGScheduler

REPO_ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = REPO_ROOT / "configs/first_principles_queue.yaml"


def main() -> None:
    cfg = yaml.safe_load(CFG_PATH.read_text())
    res = cfg["resources"]
    assert res["gpu_dataloader_reserved_cpus"] + res["cpu_lane_max_cpus"] <= res["total_host_cpus"]
    sched = ResearchDAGScheduler(
        state_path=Path("/tmp/winter_fp_preflight_state.json"),
        max_gpu_hours=float(cfg["proposed_max_gpu_hours"]),
        hard_deadline_utc=str(cfg["hard_deadline_utc"]),
        max_cpus=int(res["cpu_lane_max_cpus"]) + int(res["gpu_dataloader_reserved_cpus"]),
        max_ram_gb=float(res["max_ram_gb"]),
        max_gpus=int(res["max_gpus"]),
        gpu_hourly_rate_usd=float(cfg["gpu_hourly_rate_usd"]),
    )
    total_h = 0.0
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
            dataset=exp["data_provenance"],
            expected_learning_outcome=exp["evaluation_protocol"],
            evaluation_metrics=[exp["evaluation_protocol"]],
            stopping_criteria=exp["stopping_criteria"],
        )
        sched.register(sp)
        total_h += sp.est_hours
    sched.validate_dag()
    assert total_h <= float(cfg["proposed_max_gpu_hours"]) + 1e-6
    print(json.dumps({
        "preflight_status": "PASSED",
        "campaign": cfg["campaign"],
        "stages": len(cfg["experiments"]),
        "planned_gpu_hours": round(total_h, 2),
        "proposed_usd": round(total_h * float(cfg["gpu_hourly_rate_usd"]), 2),
        "dag_acyclic": True,
        "ready_first": [s.exp_id for s in sched.get_ready_experiments()],
        "approval_required": True,
    }, indent=2))


if __name__ == "__main__":
    main()
