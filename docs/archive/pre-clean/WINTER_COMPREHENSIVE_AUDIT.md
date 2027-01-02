# WINTER — Comprehensive WiSARD & Existing Research Audit

**Generated:** 2026-12-31T07:15Z | **Repo:** `jwalin-shah/winter` | **Primary Objective:** Reliable human identification in aerial imagery  
**Source Data:** `results/wisard_comprehensive_audit.json`, `results/fp3_cpu_phase2_report.json`, `results/fp3_cpu_research_report.json`, `results/fp2_revised_campaign_report.json`, `results/final_winter_wave4b_report.json`, `results/winter_wave5_b1_b2_b3_state.json`, `splits/AUTHORITATIVE_EVAL_MANIFESTS.json`.

---

## 1. Dataset Manifest & Leakage Audit

### Raw Extracted WiSARD Inventory
- **On-disk files:** `51,035` images, `44,664` YOLO `.txt` annotation files (`80` unique flights across `12` Washington sites: `FHL 17,527`, `Airfield 8,494`, `Carnation 7,502`, `Baker 7,479`, `Karen 4,937`, `SkookumCreek 2,803`, `Hannegan 2,274`, `Everson 1,473`, `MtErie 1,416`, `SuddenValley 1,105`, `Bellingham 757`, `Mission 363`).
- **Canonical records loaded:** `56,130` (`29,878` thermal, `26,252` RGB; delta of `5,095` reflects multi-directory/unannotated raw copies indexed in canonical manifest; `0` missing files across all authoritative splits).

### Authoritative Split & Cross-Split Leakage Matrix

| Manifest | Train / Val / Test Frames | Flights (Tr/Va/Te) | Flight Overlap | Location Overlap (Tr∩Va / Tr∩Te) | Date Overlap (Tr∩Va / Tr∩Te) | Cross-Split SHA256 / dHash Dups |
|---|---:|---:|---:|---|---|---:|
| **`wisard_p2_flight_grouped_v2.json`** (Thermal, SHA `1ae8f1db...`) | `16,505` / `3,902` / `3,677` (`24,084`) | `26` / `3` / `6` | **0 / 0 / 0** | `Baker, Carnation, FHL` / `FHL, Karen` | `210924, 220109` / `200929, 210924` | **0 / 0** (`6` in-train, `5` in-test) |
| **`wisard_p3_held_out_loc_v2.json`** (Thermal, SHA `7d75e7ba...`) | `20,665` / `2,711` (`Karen`) / `708` (`MtErie`) | `26` / `6` / `3` | **0 / 0 / 0** | **None / None** | **None / None** | **0 / 0** |
| **`wisard_rgb_flight_grouped_v2.json`** (RGB) | `13,253` / `4,234` / `8,765` (`26,252`) | `27` / `3` / `9` | **0 / 0 / 0** | `Baker, Carnation` / **None** | **None / None** | — |
| `wisard_flight_grouped_v1.json` (Legacy Wave 3) | `18,028` / `4,074` / `3,965` (`26,067`) | `31` / `3` / `6` | 0 / 0 / 0 | Contaminated w/ `1,983` `FLIR_VIS` RGB frames in train; `452` `v2_test` frames in `v1_train` | — | Deprecated |
| `wisard_published_repro_v1.json` (Positive-only) | `9,314` / `2,411` / `3,221` | `30` / `3` / `6` | 0 / 0 / 0 | `0` negative frames (not comparable to full-frame protocols) | — | Positive-only |

- **Cross-Modality Leakage (`IR p2_v2` vs `RGB v2`):** `0` overlapping flights between `ir_train` & `rgb_val/test`, and `0` between `rgb_train` & `ir_test`. Exact synchronized pairs: `1,620` train (`Airfield` 4 flights) / `2,180` val (`Baker_1`) / `0` test.
- **Cross-Protocol Leakage Guard:** `100%` of `p3_test` (`708` `MtErie`) is inside `p2_train`; `38.5%` of `p2_test` (`1,417`) is inside `p3_train`. Programmatically blocked by `assert_eval_eligible()`.
- **Frozen `p2_test` (`3,677` frames) Historical Access Audit:** Evaluated read-only in Wave 4B (`5` checkpoints) and Wave 5 B1/B2/B3 (`19` checkpoints) — **never** used for training, augmentation, threshold tuning, or FP1/FP2/FP3 architecture selection. Treated as previously inspected for Wave 4B/5; all FP2/FP3/FP4 selection uses `p2_val` + 3-fold flight-disjoint dev CV inside `p2_train + p2_val`.

---

## 2. Complete Experiment & Checkpoint Registry (`142` `.pt`, `20` `.onnx` on `/mnt/scratch`)

| Campaign / Dir | Status | `.pt` / `.onnx` | Key Outcome / Classification |
|---|---|---:|---|
| `winter_e00_fpir_out`, `winter_wave2_out` | Completed | `30` / `0` | External `FPIR` (`0.9421`) & `HIT-UAV` (`0.9020`) baselines |
| `winter_wave3_wisard_out` | Completed (Legacy `v1`) | `24` / `0` | Unmatched `v1` split (`1,983` RGB in train); compared only on leak-free `3,225` intersection |
| `winter_wave4_out` | Partial (Replaced by 4B) | `6` / `0` | Truncated P2 transfer (`28.9%`) caught & fixed in Wave 4B |
| `winter_wave4b_out` | Completed (`5/5`) | `10` / `0` | Ceiling `YOLO11s-full-P2-1280` (`0.6292` val / `0.3837` test); `3ch_contrast` 3× lower NegFP |
| `winter_wave5_out` + `wave5_cpu_out` | Completed (`B1–B3`) | `24` / `4` | `RT-DETR-L` failed (FP16 AMP NaN); B3 `10%` diversity retained `88.4%` test; `FHL_0404` FP audit |
| `winter_integrated_gpu_out` + `cpu_out` | Completed (`G0–G5`) | `11` / `2` | HAE cloned; flight-disjoint `7-feat` drop (`0.9167 → 0.6812`); clutter gallery |
| `winter_first_principles_out` | Completed (`FP0–FP5`) | `6` / `0` | HAE `HIT-UAV` repro (`0.6935`); `shared_cand_bench_v1` (`DINOv2 0.9383`, `SigLIP 0.9055`); `BIRDSAI 0%` |
| `winter_fp2_revised_out` | Completed (`R1–R7`, `R6` partial) | `18` / `11` | Native `512×640` doubled `256×320`; `R3` contrast `4.56%` BIRDSAI; `R4` DINOv2 KD `+6.0pp`; `R5` MSE SSL negative (`-7.0pp`); `BF16+NHWC+compile` `3.55×` |
| `winter_fp3_cpu_research_out` | Completed (`C1–C8`, `5.36m`) | `2` / `0` | `local_zscore` `7.6×` `Carnation <16px`; `DualBranch-13K 0.8326`; `Depthwise-4.8K KD 0.8323`; Kalman+GRU `0.8196` on Baker |
| `winter_fp3_cpu_phase2_out` | Completed (`C9–C16`, `4.79m`) | `1` / `0` | `C9` routed `2.12ms / 35.8% <16px`; `C11` reg DualBranch `0.8506`; `C13` `11×` lower FHL spatial FA (`331→30`); `C14` causal physical limits; `C15` BIRDSAI crop AUC `0.9339` |
| `winter_fp3_out` (`F1–F7`) | **Running (`PID 205556`)** | `10` / `3` | `F1` finishing → `F2–F7` queued (`BF16+NHWC+compile`, `6.16h` cap) |

---

## 3. Unified Model Leaderboard (Strictly Separated by Task!)

### Task 1 — Full-Image Human Detection (`WiSARD p2_val`, `3,902` frames, `8,141` GT humans)
| Model | Params | Input | Val mAP50 | R@0.10 FPPF | R `<16px` | R `16–32px` | Val NegFP | Latency |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **YOLO11s-full-P2-1280** (COCO) | 9.4M | `1280` | **0.6292** | **0.4625** | **0.1716** | **0.7448** | 0.7649 | `7.87 ms` GPU |
| **R3 Arm 3 Multi-source YOLO11s-P2** | 9.4M | `1280` | 0.5869 | 0.4703 | — | — | — | ~`8 ms` GPU |
| **YOLO11s-std-P3-1280** (COCO) | 9.4M | `1280` | 0.5774 | 0.4355 | 0.1517 | 0.7024 | 0.5637 | `6.98 ms` GPU |
| **YOLO11s-3ch-contrast-1280** | 9.4M | `1280` | 0.5081 | 0.3651 | 0.0813 | 0.5915 | **0.3446** | ~`7 ms` GPU |
| **TrueHaeGhost (native `512×640`)** | 87.8K | `512×640` | 0.1951 | 0.1230 | 0.0775 | — | 0.4104 | `2.42 ms` GPU / `5.16 ms` CPU |
| **SmallStdHeatmap (native `512×640`)** | 86.8K | `512×640` | 0.1578 | 0.0910 | 0.1148 | — | 0.4841 | `1.26 ms` GPU / `3.42 ms` CPU |

### Task 2 — Candidate Generation (`WiSARD p2_val`, `3,902` frames, `8,141` GT humans)
| Generator | Overall Box Recall | `Carnation <16px` | `FHL_0565` | `Baker_1` | CPU `t8` p50 |
|---|---:|---:|---:|---:|---:|
| **`C9` Union (`box_k20 + local_z_k20`)** | **82.61%** | 22.43% | 92.11% | **97.80%** | `5.26 ms` |
| **`C9` Adaptive Router (`bg_std > 45`)** | 82.29% | **35.83%** | 85.93% | 97.72% | **`2.12 ms`** |
| `fine_dog_full_res_k40` | 79.82% | 6.37% | **94.08%** | 97.70% | `6.58 ms` |
| `half_res_box_approx_k20` | 78.68% | 4.71% | 88.16% | 97.72% | **`0.81 ms`** |

### Task 3 — Candidate Classification (`shared_cand_bench_v1`, Flight-Disjoint Actual DoG Crops)
| Verifier | Params | ROC-AUC | PR-AUC | R@5%FPR | R@1%FPR | Latency (`b=20`) |
|---|---:|---:|---:|---:|---:|---|
| **Parallel Fusion (RF14+HistGB+CNN+DINOv2)** | ~86M | 0.9375 | — | **69.4%** | — | `82 ms` hybrid |
| **DINOv2-base** (frozen linear probe) | 86M | **0.9383** | — | 64.8% | **30.1%** | `~44 ms` GPU+PIL |
| **SigLIP-base-384** (frozen `pooler_output`) | 86M | 0.9055 | — | 53.4% | — | GPU |
| **Math-20 ExtraTrees** | Trees | 0.8551 | **0.8482** | 36.9% | 26.6% | `<1 ms` CPU |
| **Reg-DualBranchMathCNN (`C11`)** | **13.0K** | **0.8506** | 0.8266 | 35.4% | 10.5% | `0.65 ms` PyTorch CPU |
| **ResNet-136K (DINOv2-distilled)** | 136.2K | 0.8434 | 0.8187 | — | — | `0.47 ms` GPU |
| **Depthwise-4.8K (GT+KL `T=2` KD)** | **4.8K** | 0.8323 | 0.7825 | — | — | **`0.24 ms`** ONNX CPU |
| **Qwen2.5-VL-3B-Instruct** (`120` crops) | 3.0B | 0.7853 | — | — | — | `63.1 ms/crop` GPU |

### Task 4 — Flight-Level Human Discovery (`p2_val`, `23` GT Episodes)
| System | `Carnation` EpRec / SpFA | `FHL_0565` EpRec / SpFA | `Baker_1` EpRec / SpFA | E2E p50 |
|---|---|---|---|---:|
| **Oracle Verifier + `C9` Union (`0` FP ceiling)** | `3/3 (100%)` / `0` (`23`fr TTFD) | `16/17 (94.1%)` / `0` (`0`fr TTFD) | `3/3 (100%)` / `0` (`0`fr TTFD) | — |
| **`C13` Appearance-Tracked (`RegDualBranch` + `hits>=3, cd=20`)** | `2/3 (66.7%)` / **`1`** | `12/17 (70.6%)` / **`30`** *(11× cut!)* | `3/3 (100%)` / **`36`** | `10.02 ms` CPU |
| **`R1` `RF14→DINOv2` Cascade (`hits>=2`)** | `3/3 (100%)` / `2` unq | `13/17 (76.5%)` / `35` unq (`89` FA fr) | `3/3 (100%)` / `3` unq (`111` FA fr) | `82.2 ms` GPU |

---

## 4. Oracle Bottleneck Analysis & Causal Failure Taxonomy (`C14`)

1. **Bottleneck #1 — Candidate Verification & Low-FPR Discrimination (NOT Candidate Recall):**
   - With a perfect verifier, `C9` union already achieves **`22/23` (`95.65%`) episode recall** (`100%` on `Carnation` & `Baker`, `94.1%` on `FHL_0565`, `0` FAs).
2. **Bottleneck #2 — Localization Jitter & Hard-Negative Shift (`-15.60 pp`):**
   - Identical `RF` drops from **`0.9691` AUC** on oracle GT-centered crops to **`0.8131` AUC** on actual DoG candidate crops.
3. **Causal Physical Detection Limits (`C14`, `60` real negative backgrounds):**
   - `local_zscore` (`15×15` window): **`98–100%`** on `6–10px` targets, **causally collapses to `0–3%` for `>=16px`** (target fills window) and `0%` at `noise >= 8`.
   - `box_dog`: **`100%`** across `10–36px` and `noise <= 8`, drops to `40%` at `ΔT = 15` and **`0%` physical floor at `ΔT = 8`**.
4. **Cross-Domain Normalization Insight (`C15`):**
   - Raw-intensity WiSARD-trained CNN hits **`0.9339` AUC (`75.2% R@1%FPR`)** on `438` BIRDSAI human-vs-animal crops, whereas `robust_z` collapses to `0.3271` (absolute thermal polarity/intensity separates warm humans from animals).

---

## 5. Evidence-Backed Research Gap Matrix & Prioritized FP4.0 Queue (`6.75h / $30.17`)

| Priority | Gap Identified by Audit | FP4.0 Stage | Est. GPU-h (`$`) |
|---:|---|---|---:|
| **1** | Only 3 of 10 foundation teachers evaluated on WiSARD (`DINOv2-L`, `CLIP-L`, `Grounding DINO`, `SAM2`, `RT-DETR-L FP32`, `Molmo-7B` missing; no dense/tiled/RGB-T teacher cache) | **`T0`: Comprehensive Teacher Benchmark & Strict Train/Dev/Test Evidence Cache** | `1.50h` (`$6.71`) |
| **2** | Dense full-frame capacity scaling (`50K → 10M`) & neural causal sensitivity curves (`size × ΔT × noise`) unmeasured | **`Q1–Q3`: VRAM-Resident Parallel Capacity & Causal Physical Limits** | `1.25h` (`$5.59`) |
| **3** | Single-teacher `DINOv2` KD gave `+6.0pp`; multi-teacher (`DINOv2-L + SigLIP + CLIP + YOLO + SAM2` masks) into low-FPR verifiers & dense detectors untested | **`Q4–Q5`: Multi-Teacher & Progressive Distillation (Low-FPR Priority)** | `1.25h` (`$5.59`) |
| **4** | Controlled data quantity × flight-diversity × label-quality factorial & multi-seed non-MSE thermal SSL on 3-fold dev CV missing | **`Q6–Q7`: Data Scaling, Diversity & Thermal SSL** | `1.25h` (`$5.59`) |
| **5** | Matched-FLOPs multi-frame (`1/3/5/10` fr) tiny-CNN vs single-frame YOLO + early/mid/late exact paired RGB-T (`1,620/2,180`) fusion missing | **`Q8–Q10`: Temporal Substitution, Paired RGB-T & Adaptive Mission Pipeline** | `1.50h` (`$6.71`) |
