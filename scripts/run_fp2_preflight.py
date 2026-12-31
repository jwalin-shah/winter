#!/usr/bin/env python3
"""Preflight Validator & Resource Auditor for WINTER FP2.0 Revised 7-Stage Queue."""
from __future__ import annotations

import json
from pathlib import Path
import yaml

from winter.orchestrator.scheduler import ExperimentSpec, ResearchDAGScheduler

REPO_ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = REPO_ROOT / "configs/fp2_revised_queue.yaml"


def main() -> None:
    cfg = yaml.safe_load(CFG_PATH.read_text())
    res = cfg["resources"]
    assert res["gpu_dataloader_reserved_cpus"] + res["cpu_lane_max_cpus"] <= res["total_host_cpus"]

    sched = ResearchDAGScheduler(
        state_path=Path("/tmp/winter_fp2_revised_preflight.json"),
        max_gpu_hours=float(cfg["proposed_max_gpu_hours"]),
        hard_deadline_utc=str(cfg["hard_deadline_utc"]),
        max_cpus=int(res["gpu_dataloader_reserved_cpus"]) + int(res["cpu_lane_max_cpus"]),
        max_ram_gb=float(res["max_ram_gb"]),
        max_gpus=int(res["max_gpus"]),
        gpu_hourly_rate_usd=float(cfg["gpu_hourly_rate_usd"]),
    )
    total_h = 0.0
    for exp in cfg["gpu_stages"]:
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
            dataset=exp["dataset"],
            expected_learning_outcome=exp["expected_learning_outcome"],
            evaluation_metrics=list(exp["evaluation_metrics"]),
            stopping_criteria=exp["stopping_criteria"],
        )
        sched.register(sp)
        total_h += sp.est_hours
    sched.validate_dag()
    assert abs(total_h - float(cfg["proposed_max_gpu_hours"])) < 1e-6, f"Sum {total_h} != {cfg['proposed_max_gpu_hours']}"
    print(json.dumps({
        "preflight_status": "PASSED",
        "campaign": cfg["campaign"],
        "gpu_stages": len(cfg["gpu_stages"]),
        "planned_gpu_hours": round(total_h, 2),
        "proposed_usd": round(total_h * float(cfg["gpu_hourly_rate_usd"]), 2),
        "cpu_reservation": {
            "total": res["total_host_cpus"],
            "gpu_dataloader": res["gpu_dataloader_reserved_cpus"],
            "cpu_lane_max": res["cpu_lane_max_cpus"],
            "headroom": res["headroom_cpus"],
        },
        "concurrent_cpu_workloads": len(cfg["concurrent_cpu_lane"]["workloads"]),
        "dag_acyclic": True,
        "ready_first": [s.exp_id for s in sched.get_ready_experiments()],
        "approval_required": True,
    }, indent=2))


if __name__ == "__main__":
    main()
