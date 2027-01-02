# WINTER — thermal person detection on WiSARD

**Current results:** [docs/CLEAN_ERA_RESULTS.md](docs/CLEAN_ERA_RESULTS.md). The project restarted on 2026-12-31 with leave-one-site-out
evaluation on a clean WiSARD build. Clean-era evidence files are in [results/clean/](results/clean/).

Everything below describes the earlier work, which is now superseded. Those documents are in
[docs/archive/pre-clean/](docs/archive/pre-clean/).

---

# WINTER — Computer Vision Research Campaign 01

**LifeOps Project:** `48324c8a-13a0-4b64-b477-5d4d2591ecd9`  
**Focus:** Wilderness RGB-thermal human detection — investigating the Pareto frontier of visual intelligence, sensor modality, architecture capacity (`5K–500K` scratch vs pretrained YOLO/RT-DETR), generalization, and computational efficiency.

## Deliverables
- [RESEARCH_OBJECTIVE.md](docs/archive/pre-clean/RESEARCH_OBJECTIVE.md) — Core questions, non-assumptions, and E00–E08 scope
- [LITERATURE_AUDIT.md](docs/archive/pre-clean/LITERATURE_AUDIT.md) — Primary audit of WiSARD, MicroSlicer (`66.1%` recall audit), TinyissimoYOLO, FOMO, MCUNet, AOS
- [BASELINE_LEADERBOARD.md](docs/archive/pre-clean/BASELINE_LEADERBOARD.md) — Source-backed leaderboard with explicit comparability flags
- [DATASET_REGISTRY.md](docs/archive/pre-clean/DATASET_REGISTRY.md) — WiSARD + 11 external SAR/aerial datasets (licenses, alignment, frozen test protocols)
- [DATASET_CARD.md](docs/archive/pre-clean/DATASET_CARD.md) — WiSARD canonical manifest schema & spatial registration audit
- [SPLIT_PROTOCOL.md](docs/archive/pre-clean/SPLIT_PROTOCOL.md) — Protocols 1, 2, 3 & 7 automated leakage invariants
- [H200_CAMPAIGN_PLAN.md](docs/archive/pre-clean/H200_CAMPAIGN_PLAN.md) — Provisional 12-hour H200 compute allocation (pending approval gate)
- [configs/campaign_01_experiments.yaml](configs/campaign_01_experiments.yaml) — Formal experiment specs (E00–E08)

## Quick Test
```bash
PYTHONPATH=. uv run --with pytest --with torch --with numpy --with pillow pytest -v tests/
```
