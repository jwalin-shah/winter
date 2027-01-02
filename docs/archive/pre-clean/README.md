# SUPERSEDED: pre-clean WINTER work (2026-12-30 to 2026-12-31)

On 2026-12-31 the owner restarted WINTER as if there were no prior experiments, using WiSARD only. The reason was that
the earlier runs had flawed crops, splits and RGB–thermal pairs, so their scores cannot be defended.
The current results and method are in [../../CLEAN_ERA_RESULTS.md](../../CLEAN_ERA_RESULTS.md).

This folder keeps the earlier plans, audits and campaign reports for provenance only:
- They used different splits (p2/p3 flight-grouped, the contaminated v1 split) and different tasks (crop classification, candidate generation).
- None of their numbers compare with the leave-one-site-out results.
- Known problems recorded in these files: the Wave 3 v1 split contained RGB frames and v2-test frames in training; Wave 4's P2 weight transfer was truncated; RT-DETR-L diverged (NaN) twice; the DINOv3+SAM3 pass never ran.

Moved here from the repository root and `results/` on 2027-01-02 with `git mv`. Still at their old paths:
- `results/sample_efficiency_summary.json`: `scripts/run_winter_wave5_revised.py` reads it by that path.
- `results/galleries/` and `results/wave5_decision_gates/`: not part of this move.
- the three `final_winter_*_report.json` files at the repository root: not part of this move.
