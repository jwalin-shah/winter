# WINTER — Computer Vision Research Campaign 01

**LifeOps Project:** `48324c8a-13a0-4b64-b477-5d4d2591ecd9`  
**Focus:** Wilderness RGB-thermal human detection — investigating the Pareto frontier of visual intelligence, sensor modality, architecture capacity (`5K–500K` scratch vs pretrained YOLO/RT-DETR), generalization, and computational efficiency.

## Deliverables
- [RESEARCH_OBJECTIVE.md](RESEARCH_OBJECTIVE.md) — Core questions, non-assumptions, and E00–E08 scope
- [LITERATURE_AUDIT.md](LITERATURE_AUDIT.md) — Primary audit of WiSARD, MicroSlicer (`66.1%` recall audit), TinyissimoYOLO, FOMO, MCUNet, AOS
- [BASELINE_LEADERBOARD.md](BASELINE_LEADERBOARD.md) — Source-backed leaderboard with explicit comparability flags
- [DATASET_REGISTRY.md](DATASET_REGISTRY.md) — WiSARD + 11 external SAR/aerial datasets (licenses, alignment, frozen test protocols)
- [DATASET_CARD.md](DATASET_CARD.md) — WiSARD canonical manifest schema & spatial registration audit
- [SPLIT_PROTOCOL.md](SPLIT_PROTOCOL.md) — Protocols 1, 2, 3 & 7 automated leakage invariants
- [H200_CAMPAIGN_PLAN.md](H200_CAMPAIGN_PLAN.md) — Provisional 12-hour H200 compute allocation (pending approval gate)
- [configs/campaign_01_experiments.yaml](configs/campaign_01_experiments.yaml) — Formal experiment specs (E00–E08)

## Quick Test
```bash
PYTHONPATH=. uv run --with pytest --with torch --with numpy --with pillow pytest -v tests/
```
