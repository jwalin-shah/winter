# WINTER Wave 5C — Proposed Remaining GPU Queue (Within Original 8.0h Wave 5 Cap)

**Status:** **PROPOSED — AWAITING APPROVAL** while authorized **B3 Core (`B3_PID=141968`)** runs on the H200.  
**Budget Accounting (No Budget Reset):**
- Original authorized Wave 5 cap: **`8.00h` (`\$35.76`)**
- Completed B1 + B2: **`2.68h` (`\$11.96`)**
- Currently running B3 Core (`10%/1%` × 3 strategies + seed 43): **`~1.51h` (`\$6.75`)**
- Remaining available inside Wave 5 cap: **`~3.81h` (`\$17.03`)**
- **Proposed Wave 5C queue:** **`3.70h` (`\$16.54`)** → **`7.89h / 8.00h` cumulative**

---

## 1. Root-Cause Evidence Behind This Queue (`results/wave5_fp_diagnostics.json`)

1. **Single-Flight Clutter Explosion (`210924_FHL_Enterprise_IR_0404`):** Accounts for `1,201 / 1,385` (`86.7%`) of all test negative frames. Raw/P2/3-source models trigger false alarms on **`85.1%–89.3%`** of its negative frames at `p90 = 0.80` confidence, whereas `Karen` negative flights have only `0%–19%` FA!
2. **Thermal Clutter Shift (`DoG_std` 2×–2.7× Higher):** Normal flights have `DoG_std = 2.15–5.91`. Clutter-heavy flights (`FHL_0404` in test: `DoG_std = 9.65`, `std = 54.6`; `Carnation_0024` in val: `DoG_std = 13.56`, `std = 61.0`) have 2×–2.7× higher local thermal clutter — causing raw models to fail on `Carnation_0024` (`val mAP50 = 0.087`) and `FHL_0404` (`test mAP50 = 0.245`).
3. **Why `3ch_contrast` (`[Raw, CLAHE, DoG]`) Cut `FHL_0404` FA in Half (`85.9% → 46.0%`) & Tripled `R@0.10` (`0.056 → 0.186`):** Local DoG normalization suppresses background-mean shifts, but CLAHE amplified noise on `<16px` targets (dropping overall mAP50 from `0.38` to `0.28`). Replacing CLAHE with percentile-clipped robust normalization (`p5–p95`) + training-only hard-negative mining targets both FP suppression and tiny-target recall simultaneously.
4. **RT-DETR Failure Diagnosis:** `"Training failed: NaN persisted for 4 epochs"` even at `lr0=1e-4` due to AMP FP16 overflow on empty-label confirmed-negative thermal frames. Deprioritized in favor of high-leverage FP suppression.

---

## 2. Proposed Wave 5C Execution Queue (`3.70h` Total, Val-Only Selection)

| Block | Experiments | Est. Time | Est. Cost | Scientific Question Answered |
| :--- | :--- | ---: | ---: | :--- |
| **C1 — Thermal Contrast Ablation** | Compare against already-completed `Raw` & `[Raw, CLAHE, DoG]` (no repeats!):<br>1. `CLAHE-only` (`1280`, 25 ep)<br>2. `Local-DoG-only` (`1280`, 25 ep)<br>3. `[Raw, RobustP5P95Norm, LocalDoG]` (`1280`, 25 ep) | **1.30h** | \$5.81 | Isolates CLAHE vs DoG vs robust local normalization on `val_3902` (`Carnation_0024` clutter + `Baker`/`FHL` NegFP). |
| **C2 — Training-Only Hard-Negative Mining** | Mine top-2,000 highest-FP-score negatives **strictly from `p2_train`'s `8,399` confirmed negatives** (zero val/test touch) and oversample 2× on (a) `Raw` and (b) `C1 val winner` | **0.85h** | \$3.80 | Tests whether exposing the detector to high-`DoG_std` training clutter suppresses `0.80`-conf false alarms without hurting recall. |
| **C3 — Instance-Matched Sample Efficiency** | Train `b2_yolo11s_full_p2_coco_1280` on `random_stratified` subsets matched to `difficult_example`'s exact human counts (`369` humans ≈ `2.5%` frames; `2,753` humans ≈ `17.3%` frames) | **0.55h** | \$2.46 | Cleanly separates "fewer frames" from "more annotated humans" in B3. |
| **C4 — Independent Held-Out-Location Confirmation** | Train `Raw` baseline vs `C1+C2 val winner` on **Protocol 3** (`train: Airfield/Baker/Carnation/FHL`, `val: Karen`, **frozen test: `MtErie` + zero-shot frozen `BIRDSAI`**) | **1.00h** | \$4.47 | Confirms on **completely independent held-out terrain and external sensor** that FP-suppression gains are real and not overfit to P2. |
| **Total Wave 5C** | **9 targeted runs (0 repeated)** | **3.70h** | **\$16.54** | **Cumulative Wave 5 = `7.89h / 8.00h` cap.** |
