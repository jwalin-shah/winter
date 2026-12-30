# WINTER — Wave 5 Revised GPU Campaign Plan (Adjusted v2 — Awaiting Launch Approval)

**LifeOps Project:** `48324c8a-13a0-4b64-b477-5d4d2591ecd9`  
**Status:** **PREPARED & VALIDATED — NOT LAUNCHED.** Wave 4 (`PID 133705`) continues uninterrupted. Wave 5 launches only after Wave 4 finishes + produces its full failure audit AND the owner explicitly authorizes launch.  
**Hardware:** 1× NVIDIA H200 (`gpu-h200x1-141gb`, `atl1`, `\$4.47/hr`).  
**Executable Runner:** `scripts/run_winter_wave5_revised.py` (reads `configs/wave5_revised_queue.yaml` directly, enforces hard `--max-hours 8.0` cutoff, requires `--approved`).

---

## 1. Authoritative Evaluation Manifest Reconciliation (`3,677` vs `3,965`)

Auditing `splits/wisard_flight_grouped_v1.json` (Wave 3) against `splits/wisard_p2_flight_grouped_v2.json` (Wave 4/5) resolved the 288-frame test discrepancy and uncovered a critical cross-version leakage guard:

- **Root Cause (`1,983` frames removed in `v2`):** `v1` (`26,067` frames, `3,965` test) accidentally included `1,983` visible-light RGB frames from 5 `FLIR_VIS` flights (`210327_Airfield_FLIR_VIS_1..4`, `200717_Mission_FLIR_VIS`) whose folder names contained `"FLIR"`. `v2` (`24,084` frames, `3,677` test) properly isolates verified annotated Thermal IR (`FLIR_IR`) frames across the 6 annotated Washington sites.
- **Cross-Version Leakage Guard:** Re-partitioning after removing those 5 RGB flights placed `452` frames from `v1 train` into `v2 test` (`v1_test ∩ v2_test = 3,225` frames).
- **Frozen Policy (`splits/AUTHORITATIVE_EVAL_MANIFESTS.json`):**
  1. **`wisard_p2_flight_grouped_v2.json`** (`16,505` train / `3,902` val / `3,677` test, SHA256 `1ae8f1db9085...`) is the sole authoritative WiSARD P2 manifest for Wave 4 & Wave 5.
  2. In **B1**, Wave 3 (`v1`-trained) checkpoints are scored on `v1_test` (`3,965`) and on the strict zero-leakage intersection **`v1_test ∩ v2_test` (`3,225`)** — never on the `452` leaked frames.
  3. **All held-out test sets remain frozen**; every model selection, schedule choice, and threshold calibration in Wave 5 uses **validation data only**.

---

## 2. Verified `YOLO11s-P2` Pretrained Weight Transfer & Measured H200 Epoch Speeds

### Pretrained Weight Transfer Verification (Tested on H200 CPU)
- Wave 4's truncated `yolo11s_p2.yaml` (`4.27M` params) only transferred **`128/439` tensors (`28.9%` of weights)** from `yolo11s.pt` and missed backbone layers 7–10 completely.
- Wave 5's **`configs/yolo11s_full_p2.yaml`** (`9.57M` params — matched to standard `YOLO11s`'s `9.46M`) transfers **`240/240` (100.0%) of backbone layers 0..10** and **`297/593` tensors (`6,032,288 / 9,605,556 = 62.8%` of all weights)** verbatim from `yolo11s.pt`. The runner asserts `100%` backbone transfer programmatically before launching training.

### Measured H200 Throughput on WiSARD P2 (`16,505` Train Frames, `cache=ram`)
| Model & Resolution | Batch | Measured/Scaled Sec/Epoch | 40-Epoch Est. | Basis |
|---|---:|---:|---:|---|
| `YOLO11s-std` @ `640` | 96 | `21.8 s/ep` | `14.5 min` | Measured Wave 3 `23.8 s/ep` on `18,028` frames × `0.916` |
| `YOLO11s-std` @ `1280` | 32 | `58.7 s/ep` | `39.1 min` (`0.65h`) | Measured Wave 3 `64.1 s/ep` on `18,028` frames × `0.916` |
| `YOLO11s-full-P2` @ `1280` | 24 | `140.0 s/ep` | `93.3 min` (`1.55h`) | Measured Wave 4 `136.4 s/ep` on `v2` (`16,505` frames) |
| `YOLO11m-pre` @ `640` | 64 | `30.0 s/ep` | `20.0 min` (`0.33h`) | Scaled from `11s-640` (`1.38×` compute) |
| `YOLO11m-pre` @ `1280` | 24 | `85.0 s/ep` | `56.7 min` (`0.95h`) | Scaled from `11s-1280` (`1.45×` compute) |
| `RT-DETR-L` (`lr0=1e-4`) @ `640` | 32 | `100.0 s/ep` | `50.0 min` (`0.83h`, 30 ep) | Measured Wave 2 `75.4 s/ep` on `11.2K` FPIR × `1.33` |

---

## 3. Corrected Wave 5 Execution Order (Strict 8.0-Hour / \$35.76 Cutoff)

| Order | Block | Exact Jobs & Controls | Est. GPU-Hrs | Est. Cost | Decision Gate & Overflow Rule |
|---:|---|---|---:|---:|---|
| **1** | **B1 — Complete-Test Ceiling Audit** | Evaluate top Wave 3 & Wave 4 checkpoints on complete frozen test sets (`v2` `3,677`, `v1∩v2` `3,225`, `P3 MtErie` `708`, `HIT-UAV` `571`, `FPIR` `2,499`, frozen `BIRDSAI`). Save per-example JSONLs. | **0.65h** | \$2.91 | **Gate B1:** Establishes true verified baseline ceiling before any new training. |
| **2** | **B2 — Matched-Schedule Ceiling (`val`-Only Selection)** | 5 controlled runs (seed `42`, `val` patience `12`, matched `40 ep` for YOLO / `30 ep` for RT-DETR):<br>1. `YOLO11s-std-1280` (`9.46M`, 100% COCO — P2 control)<br>2. `YOLO11s-full-P2-1280` (`9.57M`, 100% COCO backbone)<br>3. `YOLO11m-pre-640`<br>4. `YOLO11m-pre-1280`<br>5. `RT-DETR-L-640` (`lr0=1e-4`) | **4.31h** | \$19.27 | **Gate B2:** Selects #1 ceiling winner on **val only** (`mAP50` + `R@0.10 FP/f` + `NegFP/f`). Measures true P2 vs P3 delta without scratch confounder. |
| **3** | **B3 Core — `100% / 10% / 1%` Sample Efficiency** | Using **only the #1 val-selected B2 winner**: reuse `100%` from B2, train `10%` and `1%` across `random_stratified`, `diversity_based`, and `difficult_example` (`6` runs) + seed `43` at `10%` on winning strategy (`1` run). **Mandatory 4-axis accounting:** frames, human instances, unique flights, GPU-min. | **1.51h** | \$6.75 | **Gate B3 Core:** Answers whether `10%` retains `≥95%` recall and whether `difficult_example` gains survive instance-count normalization (`2.56×` boxes at `1%`, `1.84×` at `10%`). |
| **4** | **B3 Expansion (Conditional)** | `5%, 25%, 50%` on the winning B3 strategy **only if** B3 Core completes with `≥1.00h` left and curve justifies filling intermediate points. | **1.20h** | \$5.36 | **Gate B3 Exp:** Completes 6-point learning curve within `8.0h` (`7.67h` cumulative). |
| **5** | **B4 — Generalization & LODO (Overflow)** | Held-out location rotations (`MtErie`, `Baker`, `Airfield`) + 3-fold LODO + frozen `BIRDSAI`. **Deferred to Wave 5B unless `≥1.50h` remains after B1–B3.** | *(2.00h)* | *(\$8.94)* | **Strict Policy:** Never truncate B2/B3 to force B4 into 8.0h. |
| **6** | **B5 — Targeted Interventions (Overflow)** | `InfMAE`, copy-paste on confirmed negatives, late RGB-T fusion. **Deferred to Wave 5B unless `≥1.00h` remains after B4.** | *(1.00h)* | *(\$4.47)* | **Strict Policy:** Single-factor ablations only, conditioned on B2/B4 failure modes. |
| | **Committed Core (`B1 + B2 + B3 Core`)** | **Fits cleanly inside 8.0h with `1.53h` buffer** | **6.47h** | **\$28.92** | **Hard `--max-hours 8.0` (`\$35.76`) cutoff enforced in runner.** |
