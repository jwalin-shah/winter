# WINTER — Integrated Wilderness Visual Intelligence Research Plan

**LifeOps Project:** `48324c8a-13a0-4b64-b477-5d4d2591ecd9`  
**Status:** **PREPARED — NO NEW EXTENDED GPU CAMPAIGN LAUNCHED.** Awaiting explicit approval of the proposed resource budget and execution queue below. *(Previously authorized Wave 5 B3 Core `B3_PID=141968` continues finishing cleanly under the existing cap.)*

---

## Phase 0 — Verified Inventory, Resource Audit & HAE Recovery

### 1. Live H200 Hardware & Credit Envelope (`2026-12-30 19:07 UTC`)
- **GPU:** `1× NVIDIA H200` (`143,771 MiB` VRAM, `\$4.47/hr`)
- **Host CPU & RAM:** `24` vCPUs, `235 GiB` RAM (`173 GiB` currently available)
- **NVMe Storage:** `/mnt/scratch` `5.0 TB` (`4.3 TB` free), `/` `676 GB` free
- **Budget & Watchdog (`task-649`):** `\$173.69 / \$429.12` spent (`38.86h` elapsed, **`71.37h` remaining** to `2027-01-02T18:00:00Z`, `~\$722` DO promotional credits left)

### 2. Recovered Assets & Experimental Controls (Preserved Intact)
- **Datasets on NVMe (`/mnt/scratch/winter_data/`):**
  - `WiSARDv1` (`82 GB` extracted): `56,130` frames (`29,878` Thermal IR + `26,252` RGB across 12 WA sites; `24,084` verified annotated IR frames in authoritative `v2` splits)
  - `ForestPersonsIR` (`693 MB`): `16,259` wilderness IR frames (`2,499` flight-grouped test)
  - `HIT-UAV` (`236 MB`): `2,898` thermal UAV frames (`571` external test)
  - `BIRDSAI` (`3.4 GB`, `CDLA-Permissive`, **strictly frozen**): `22,155` real nighttime thermal wildlife (animals) + human frames
- **Preserved Checkpoints (`44` `best.pt` models across Waves 1–5):** Every Wave 1–5 checkpoint is preserved with strict `training_provenance.json` and cross-protocol leakage guards (`assert_eval_eligible`).
- **Recovered `HAE-S-IR` & `HAE-N-IR-EXT-KDF` (`/mnt/scratch/winter_external/hae/`, MIT License):**
  - Repos cloned: `sashapiscivca-svg/hae` (`configs/hae-s-ir.yaml`, `data/annotations/`, `DATA_CARD.md`) & `sashapiscivca-svg/hae-n-ir-ext-kdf` (`configs/hae-n-ir-ext-kdf.yaml`, `MODEL_CARD.md`)
  - Immutable HF Weights verified: `alexshynkarenk0/hae-s-ir` (`sha=6997a567ad74`, `~313K` params, `.safetensors` + `.onnx` + `int8.onnx`) & `alexshynkarenk0/hae-n-ir-ext-kdf` (`sha=fe90c50eebb6`, `~54K` params, `123 KB` INT8 ONNX)
  - **Provenance Caveat:** `hae-s-ir` never saw WiSARD (pure transfer: `0.087–0.107` on WiSARD-IR val, `0.757` on HIT-UAV); `hae-n-ir-ext-kdf` trained on WiSARD holding out `Karen, MtErie, Airfield` (`0.170–0.202` raw; `0.743` episode recall at `0.93` FA/min inside a tracker + verification + zoom system).

---

## Phase 1 & 2 — Shared Infrastructure & Parallel CPU Empirical Findings

- **Shared Multimodal & Memmap Cache (`winter/data/shared_interface.py`):** Unified interface for RGB, Thermal IR, human/animal/background/hard-negative crops, temporal triplets, and NVMe `np.memmap` caches (`/mnt/scratch/winter_cache/wisard_p2_train_math_features_v1.memmap`).
- **Dependency-Aware DAG Orchestrator (`winter/orchestrator/scheduler.py`):** Enforces DAG dependencies, CPU/RAM/GPU slots, mandatory scientific schema (`hypothesis`, `control`, `dataset`, `expected_learning_outcome`, `evaluation_metrics`, `stopping_criteria`), GPU-hour cap, and UTC deadline (`10/10` unit tests passing).
- **Phase 2 CPU Research Findings (`results/integrated_cpu_research_report.json` & `results/galleries/winter_cpu_diagnostic_gallery.png`):**
  1. **Brightness/variance alone cannot separate humans from wilderness clutter:** `std` (`AUC=0.523`) and `p95-p50` (`AUC=0.542`) fail completely on hard-negative clutter peaks, even though they separate humans from random background (`AUC=0.915–0.929`).
  2. **Compact spatial structure separates humans from clutter:** `center_border_snr` alone achieves **`AUC = 0.8711`** (`2.51` human vs `0.29` hard-neg), `laplacian_var` is **1.8× higher on jagged terrain clutter (`1,887` vs `1,059`)**, and a 7-feature linear model hits **`AUC = 0.9167`** separating humans from hard-negative clutter!
  3. **Four distinct wilderness clutter modes discovered (`k=4`):** jagged canopy/terrain edges (`lap=7,148`), compact warm rocks/stumps (`snr=0.70`), textured forest floor (`snr=0.05`), and smooth horizon gradients (`lap=49`).
  4. **Anomalies ≠ Humans:** Pure DoG candidate recall on `val` (`400` frames, `810` humans) saturates at `0.4321` (`IoU≥0.30`) / `0.0988` (`IoU≥0.50`) at `80` candidates/frame.

---

## Phase 3, 4 & 5 — Proposed Integrated GPU Execution Queue (`12.0 GPU-Hours = \$53.64` Cap — Awaiting Approval)

Every experiment below is encoded in `configs/integrated_campaign_queue.yaml` with explicit `hypothesis`, `control`, `dataset`, `expected_learning_outcome`, `evaluation_metrics` (recognition, localization, candidate recall, false alarms, investigation burden, calibration, generalization), and `stopping_criteria`:

| Stage | Exp ID | Lane | Est. Hrs | Est. Cost | Core Scientific Question |
| :--- | :--- | :---: | ---: | ---: | :--- |
| **G0 — HAE Reproduction** | `G0_hae_exact_repro_and_audit` | GPU | `1.00h` | \$4.47 | Reproduce `HAE-S-IR` & `HAE-N-IR-EXT-KDF` verbatim (inference + training recipe) on eligible held-out sites (`Karen`, `MtErie`, `Airfield`, `HIT-UAV`, frozen `BIRDSAI`) before any modification. |
| **G1 — Wilderness SSL & Pretraining** | `G1_scratch_vs_ssl_vs_bgrecon_vs_coco` | GPU | `3.50h` | \$15.65 | Matched-architecture comparison of (a) direct scratch, (b) masked wilderness SSL (`InfMAE` / thermal MAE on unlabeled `WiSARD+FPIR` backgrounds), (c) background-reconstruction anomaly pretraining, and (d) COCO transfer. |
| **G2 — Thermal Clutter & Hard-Neg Curriculum** | `G2_thermal_norm_and_hnm_curriculum` | GPU | `2.50h` | \$11.18 | Test `[Raw, RobustP5P95, LocalDoG]` + `center_border_snr`-guided training-only hard-negative mining + human-vs-animal/clutter recognition curriculum. |
| **G3 — Encoders & VLMs Benchmark** | `G3_encoders_and_vlms_investigation` | GPU | `2.00h` | \$8.94 | Benchmark `DINOv2` / `SigLIP` / `Qwen2.5-VL` (or `Qwen3-VL`) as second-stage uncertain-observation investigators across full frames, tiles, oracle crops, hard negatives, and `BIRDSAI` animals vs humans. |
| **G4 — Separate RGB vs Thermal → Fusion** | `G4_rgb_only_vs_thermal_only_vs_late_fusion` | GPU | `2.00h` | \$8.94 | Train dedicated WiSARD **RGB-only** detector (`26,252` RGB frames) and dedicated **Thermal-only** detector separately before testing late cross-modal association (respecting `median_iou=0.000` misalignment). |
| **G5 — Independent Generalization Confirmation** | `G5_hierarchical_and_birdsai_confirmation` | GPU | `1.00h` | \$4.47 | Confirm top `val`-selected systems on unseen flights, unseen locations (Protocol 3 `MtErie` + `Baker` rotation), and frozen `BIRDSAI` (human vs wildlife false-alarm separation). |
| **Total Proposed** | **6 Dependent GPU Stages + Continuous CPU Lane** | **CPU+GPU** | **12.00h** | **\$53.64** | **Total droplet spend stays `~\$235 / \$429.12` watchdog (`~59h` margin).** |
