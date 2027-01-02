# WINTER Wave 5 — Generalization-First GPU Campaign Proposal (Awaiting Approval)

**LifeOps Project:** `48324c8a-13a0-4b64-b477-5d4d2591ecd9`  
**Status:** **DESIGN & CONFIG ONLY — NOT LAUNCHED.** Awaits explicit owner approval after reviewing this queue, estimated cost, and watchdog limits.  
**Hardware:** 1× NVIDIA H200 (`gpu-h200x1-141gb`, `atl1`, `\$4.47/hr`).  
**Current Watchdog State:** Droplet `634966512`, `\$126.23 / \$429.12` spent (`28.2h`), `82.0h` remaining to `2027-01-02T18:00:00Z`, ~`\$770` DO credits remaining.

---

## 1. Proposed Wave 5 GPU Queue (6.5 GPU-Hours = \$29.06 Incremental Cap)

Every experiment is evaluated strictly on **COMPLETE held-out test sets** (all 3,965 WiSARD Protocol 2 test frames including all 1,278 confirmed negatives; complete Protocol 3 held-out `MtErie` location; and frozen `HIT-UAV`, `ForestPersonsIR`, and `BIRDSAI` external test sets). Hyperparameters & thresholds are tuned strictly on `val` — never `test`.

| Block | Experiments | Seeds | Est. GPU-Hrs | Est. Cost | Scientific Question Answered |
|---|---|---:|---:|---:|---|
| **W5.1 — Matched `P2/P3` Detection-Head Ablation** | Matched `YOLO11s` (`P3/P4/P5` standard) vs `YOLO11s-P2` (`P2/P3/P4` stride-4) vs `YOLO11n-P2` (both scratch & COCO-init) at `640px` & `1280px` on WiSARD P2 | 3 seeds on top 2 | 1.25h | \$5.59 | Isolates the exact causal gain of stride-4 `P2` on `<16²` px humans & negative-frame FP/f at matched params/FLOPs. |
| **W5.2 — Scale-Balanced Training & Hard-Negative Mining** | Target-size-stratified oversampling (`<16²` px upweighted 2×) + online hard-negative mining from WiSARD's `9,306` confirmed negative frames (`conf > 0.10` background crops) | 2 seeds | 1.00h | \$4.47 | Tests whether explicit hard-negative mining cuts negative-frame FP/f by `>3×` without sacrificing `<16²` px recall. |
| **W5.3 — Modality & Sensor Fusion (`E05`) on Paired WiSARD** | Matched `RGB-only`, `Thermal-only`, `Early Fusion` (4-ch), `Intermediate Fusion`, and `Late Fusion` + `drop_rgb` / `drop_thermal` robustness on WiSARD paired VIS+IR cohort (informed by CPU spatial registration audit!) | 3 seeds | 1.25h | \$5.59 | Quantifies true RGB-T fusion gain over thermal-only under real gimbal alignment and sensor dropout. |
| **W5.4 — Leave-One-Dataset-Out (LODO) Generalization** | Train on `{WiSARD + FPIR} → frozen HIT-UAV`, `{WiSARD + HIT-UAV} → frozen FPIR`, `{FPIR + HIT-UAV} → frozen WiSARD`, + zero-shot all 3 onto frozen `BIRDSAI` (nighttime wildlife distractors!) with per-frame thermal polarity/contrast normalization | 1 seed × 3 folds | 1.50h | \$6.71 | Tests whether source-diverse training + polarity-invariant normalization solves the cross-dataset collapse (`0.0005` → ?). |
| **W5.5 — Sub-100K Full-Frame & Hybrid Detectors** | `P2+P3` `<100K` anchor-free student distilled from `YOLO11s-P2-1280` teacher + two-stage cascade (`YOLO11n-P2` @ `conf=0.05` → `25K` CNN vs `LightGBM` verifier) | 2 seeds | 1.00h | \$4.47 | Establishes the true sub-100K-parameter full-frame Pareto frontier vs. `2.6M–9.4M` YOLO. |
| **W5.6 — Complete Test-Set Eval, Per-Example Predictions & Profiling** | Complete held-out test-set evaluation (no 500-frame subsampling!), per-flight CIs, per-example prediction JSONLs, ONNX/INT8 export | — | 0.50h | \$2.24 | Preserves every prediction, curve, and checkpoint for reproducible downstream analysis. |
| **Total Proposed Wave 5** | **~22–26 controlled runs + 3-seed replications** | **Multi-seed** | **6.50h** | **\$29.06** | Hard 6.5h cap; well inside existing `\$429.12` watchdog (`\$126 + \$22 Wave4 + \$29 Wave5 ≈ \$177 / \$429.12`). |

## 2. Stopping Criteria & Watchdog Safeguards
- **Hard incremental cap:** `--max-hours 6.5` (`\$29.06`), automatically halting before `W5.6` reserve (`30 min`) so final complete-test evaluation & export always finish.
- **Early stopping:** Patience = 8 epochs on `val` `mAP50` (never `test`).
- **Existing global watchdog (`task-649`):** Remains armed at `\$429.12` total cap and `2027-01-02T18:00:00Z` hard teardown.
- **No Wave 5 GPU jobs will start until you explicitly approve this queue.**
