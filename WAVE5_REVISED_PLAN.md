# WINTER — Wave 5 Revised GPU Campaign Plan (Awaiting Owner Approval)

**LifeOps Project:** `48324c8a-13a0-4b64-b477-5d4d2591ecd9`  
**Status:** **PREPARED — NOT LAUNCHED.** Awaiting explicit owner approval of queue, estimated cost, and watchdog limits.  
**Hardware:** 1× NVIDIA H200 (`gpu-h200x1-141gb`, `atl1`, `\$4.47/hr`).  
**Current Account & Watchdog State (verified `2026-12-30 08:14 UTC`):**
- Spent so far: `\$128.32` (`28.71h`) out of `\$896.22` DO promotional credits (`~\$768` remaining)
- Active watchdog (`task-649`, droplet `634966512`): `\$429.12` cap, **`81.52h` remaining** to `2027-01-02T18:00:00Z`
- Wave 4 (`PID 133705`) is currently finishing uninterrupted (~`\$18–\$22` total for Wave 4).

---

## 1. Revised Wave 5 GPU Queue (8.0 GPU-Hours = \$35.76 Incremental Cap)

Refocused strictly on **WiSARD performance ceiling → sample efficiency (`1%–100%`) → generalization (unseen flights, unseen locations, LODO, frozen `BIRDSAI`)**. No arbitrary parameter caps!

| Priority Block | Experiments | Seeds | Est. GPU-Hrs | Est. Cost | Stopping Criteria & Decision Gate |
|---|---|---:|---:|---:|---|
| **B1 — Complete-Test Ceiling Audit of Wave 3 & Wave 4** | Evaluate all top Wave 3 & Wave 4 checkpoints on the **COMPLETE** held-out WiSARD P2 (`3,677–3,965` frames), P3 (`MtErie`), `HIT-UAV`, `FPIR`, and frozen `BIRDSAI` test sets (save per-example JSONLs & flight CIs) | — | 0.50h | \$2.24 | Establishes verified baseline ceiling before any new training. |
| **B2 — Establishing the True WiSARD Ceiling** | Strong modern detectors with proper schedules (`60` ep, `val` early stop, `cache=ram`): `YOLO11m-pre-640/1280`, `YOLO11l-pre-1280`, `YOLO11s-P2` (**COCO backbone loaded** — fixes Wave 4 scratch confounder!), `RT-DETR-L` (low LR `1e-4`), + scale-aware augmentation & hard-negative mining from `9,306` confirmed negatives | 1 seed screen → 3 seeds on top 2 | 2.50h | \$11.18 | Revise `>90% mAP50` / `>85% R@0.10` stretch targets if ceiling plateaus; abort any arm with `val` mAP50 flat for 10 ep. |
| **B3 — Sample-Efficiency Campaign (`1% → 100%`)** | Top 2 ceiling models across nested `1%, 5%, 10%, 25%, 50%, 100%` WiSARD P2 manifests comparing `random_stratified` vs `diversity_based` vs `difficult_example` (starting with `1%, 10%, 25%, 100%` across all 3 strategies, then filling `5%, 50%` on winning strategy) | 2 seeds on `10%` | 2.00h | \$8.94 | Tests `≥95%` recall retention at `10%` labeled data; logs labeled frames, instances, flights & GPU-min separately. |
| **B4 — Generalization & LODO + Frozen `BIRDSAI`** | (a) Held-out location rotation (`MtErie` + negative-rich `Baker`/`Airfield` fold); (b) 3-fold LODO across `{WiSARD, ForestPersonsIR, HIT-UAV}` with scale-jitter + per-frame thermal contrast normalization; (c) Zero-shot eval on frozen `BIRDSAI` (`22,155` files) | 1 seed × 3 LODO folds | 2.00h | \$8.94 | Measures true out-of-site degradation (`<10 pp` target) and cross-dataset transfer lift over `0.006–0.056`. |
| **B5 — Targeted Interventions (Conditional on B2/B4 Failure Audit)** | Single-factor ablations only: (1) `InfMAE` thermal-pretrained backbone (`liufangcen/InfMAE`, ECCV 2024, `305K` IR pretraining) if weights load cleanly; (2) Controlled synthetic positive/negative copy-paste on confirmed negative frames; (3) Late RGB-T fusion (respecting `median_iou=0.000` spatial misalignment!) | 2–3 seeds on winner | 1.00h | \$4.47 | Change one factor at a time; promote only if `val` improves without negative-frame FP regression. |
| **Total Wave 5** | **Ceiling + Sample Efficiency + Generalization + Targeted Interventions** | **Multi-seed** | **8.00h** | **\$35.76** | Hard `--max-hours 8.0` cap; total droplet spend stays ~`\$185 / \$429.12` watchdog. |

---

## 2. Reproducible Commands (Ready to Execute Only Upon Explicit Approval)
```bash
# 1. Verify sample-efficiency nested manifests (already generated on CPU):
ls -lh /mnt/scratch/winter_wave5_cpu_out/sample_efficiency_manifests/

# 2. Launch Wave 5 Revised GPU Campaign (ONLY after explicit owner approval & Wave 4 completion):
cd /mnt/nvme/winter && PYTHONPATH=. uv run python3 scripts/run_winter_wave5_revised.py \
  --config configs/wave5_revised_queue.yaml --max-hours 8.0 --approved
```
