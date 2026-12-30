"""Phase 5 — Dependency-Aware Research Orchestrator (CPU, RAM & GPU DAG Scheduler).

Coordinates heterogeneous CPU and GPU research experiments with:
  - Explicit DAG dependencies (`depends_on`)
  - Resource slot enforcement (`max_gpus`, `max_cpus`, `max_ram_gb`)
  - Mandatory scientific specification per experiment (hypothesis, control, dataset,
    expected_learning_outcome, evaluation_metrics, stopping_criteria)
  - Persistent state checkpointing, safe crash recovery, hard GPU-hour budget enforcement,
    and hard wall-clock UTC deadline enforcement.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


REQUIRED_SCIENTIFIC_FIELDS = (
    "hypothesis",
    "control",
    "dataset",
    "expected_learning_outcome",
    "evaluation_metrics",
    "stopping_criteria",
)


@dataclass
class ExperimentSpec:
    exp_id: str
    lane: str                           # "cpu" | "gpu"
    depends_on: List[str] = field(default_factory=list)
    cpus: int = 2
    ram_gb: float = 8.0
    gpus: int = 0
    est_hours: float = 0.25
    hypothesis: str = ""
    control: str = ""
    dataset: str = ""
    expected_learning_outcome: str = ""
    evaluation_metrics: List[str] = field(default_factory=list)
    stopping_criteria: str = ""
    command: str = ""

    def validate(self) -> None:
        if self.lane not in ("cpu", "gpu"):
            raise ValueError(f"{self.exp_id}: invalid lane '{self.lane}'")
        if self.lane == "gpu" and self.gpus < 1:
            raise ValueError(f"{self.exp_id}: GPU lane requires gpus >= 1")
        for f in REQUIRED_SCIENTIFIC_FIELDS:
            val = getattr(self, f)
            if not val:
                raise ValueError(f"{self.exp_id}: missing required scientific field '{f}'")


class ResearchDAGScheduler:
    """Dependency-aware, budget- and deadline-enforced experiment scheduler with persistent state."""

    def __init__(
        self,
        state_path: Path,
        max_gpu_hours: float,
        hard_deadline_utc: str,
        max_cpus: int = 20,
        max_ram_gb: float = 180.0,
        max_gpus: int = 1,
        gpu_hourly_rate_usd: float = 4.47,
    ):
        self.state_path = Path(state_path)
        self.max_gpu_hours = float(max_gpu_hours)
        self.hard_deadline_ts = datetime.fromisoformat(hard_deadline_utc.replace("Z", "+00:00")).timestamp()
        self.max_cpus = int(max_cpus)
        self.max_ram_gb = float(max_ram_gb)
        self.max_gpus = int(max_gpus)
        self.gpu_hourly_rate_usd = float(gpu_hourly_rate_usd)
        self.specs: Dict[str, ExperimentSpec] = {}
        self.state: Dict[str, Any] = self._load_or_init_state()

    def _load_or_init_state(self) -> Dict[str, Any]:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text())
        return {
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "gpu_hours_used": 0.0,
            "gpu_usd_used": 0.0,
            "statuses": {},
            "results": {},
        }

    def save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.state["gpu_usd_used"] = round(self.state["gpu_hours_used"] * self.gpu_hourly_rate_usd, 2)
        self.state_path.write_text(json.dumps(self.state, indent=2))

    def register(self, spec: ExperimentSpec) -> None:
        spec.validate()
        if spec.exp_id in self.specs:
            raise ValueError(f"Duplicate exp_id: {spec.exp_id}")
        self.specs[spec.exp_id] = spec
        self.state["statuses"].setdefault(spec.exp_id, "pending")

    def validate_dag(self) -> None:
        """Verify all dependencies exist and the graph is acyclic (Kahn's algorithm)."""
        for eid, sp in self.specs.items():
            for dep in sp.depends_on:
                if dep not in self.specs:
                    raise ValueError(f"{eid} depends on unknown experiment '{dep}'")
        visited: Dict[str, int] = {}

        def _dfs(node: str) -> None:
            visited[node] = 1
            for dep in self.specs[node].depends_on:
                if visited.get(dep) == 1:
                    raise ValueError(f"Cycle detected involving '{node}' -> '{dep}'")
                if visited.get(dep, 0) == 0:
                    _dfs(dep)
            visited[node] = 2

        for eid in self.specs:
            if visited.get(eid, 0) == 0:
                _dfs(eid)

    def remaining_gpu_hours(self) -> float:
        return max(0.0, self.max_gpu_hours - float(self.state["gpu_hours_used"]))

    def deadline_exceeded(self, now_ts: Optional[float] = None) -> bool:
        t = time.time() if now_ts is None else now_ts
        return t >= self.hard_deadline_ts

    def get_ready_experiments(self, now_ts: Optional[float] = None) -> List[ExperimentSpec]:
        """Return pending experiments whose dependencies are done and fit budget/deadline/resources."""
        if self.deadline_exceeded(now_ts):
            return []
        ready: List[ExperimentSpec] = []
        used_cpus = sum(self.specs[e].cpus for e, st in self.state["statuses"].items() if st == "running" and e in self.specs)
        used_ram = sum(self.specs[e].ram_gb for e, st in self.state["statuses"].items() if st == "running" and e in self.specs)
        used_gpus = sum(self.specs[e].gpus for e, st in self.state["statuses"].items() if st == "running" and e in self.specs)

        for eid, sp in self.specs.items():
            if self.state["statuses"].get(eid) != "pending":
                continue
            if not all(self.state["statuses"].get(dep) == "done" for dep in sp.depends_on):
                continue
            if sp.lane == "gpu" and sp.est_hours > self.remaining_gpu_hours():
                continue
            if used_cpus + sp.cpus > self.max_cpus:
                continue
            if used_ram + sp.ram_gb > self.max_ram_gb:
                continue
            if used_gpus + sp.gpus > self.max_gpus:
                continue
            ready.append(sp)
        return ready

    def mark_done(self, exp_id: str, elapsed_hours: float, metrics: Dict[str, Any]) -> None:
        self.state["statuses"][exp_id] = "done"
        self.state["results"][exp_id] = metrics
        if self.specs[exp_id].lane == "gpu":
            self.state["gpu_hours_used"] = round(float(self.state["gpu_hours_used"]) + float(elapsed_hours), 4)
        self.save()

    def mark_failed(self, exp_id: str, error: str) -> None:
        self.state["statuses"][exp_id] = "failed"
        self.state["results"][exp_id] = {"error": error[:400]}
        self.save()
