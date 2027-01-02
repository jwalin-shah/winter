# WINTER — Generalization & Cross-Dataset Protocol (Phase 5)

## 1. Four-Tier Generalization Hierarchy

| Tier | Evaluation Protocol | What It Tests | Test Set Size | Frozen? |
|---|---|---|---:|---|
| **Tier 1** | WiSARD Protocol 2 (Flight-Grouped) | Unseen flights in seen WA sites (with confirmed negatives) | **3,677–3,965 frames** (complete!) | YES |
| **Tier 2** | WiSARD Protocol 3 (Held-Out Locations) | Completely unseen WA wilderness sites (`MtErie` + negative-rich rotation holding out `Baker` or `Airfield`) | **708–4,782 frames** | YES |
| **Tier 3** | Leave-One-Dataset-Out (LODO) | Train on 2 of `{WiSARD, ForestPersonsIR, HIT-UAV}` → zero-shot test on the 3rd | Complete test split of held-out dataset | YES |
| **Tier 4** | Independent Frozen External (`BIRDSAI`) | Real nighttime thermal UAV humans + African wildlife hard-negative distractors (`CDLA-Permissive`, staged at `/mnt/scratch/winter_data/birdsai/test_real/`, 22,155 files) | Complete real test set | **100% FROZEN** |

## 2. Hard Anti-Contamination Rules
- **NEVER** use `BIRDSAI` (or any held-out LODO/Protocol 3 test imagery) for augmentation sourcing, copy-paste donors, self-supervised pretraining, threshold selection, or hyperparameter tuning.
- **Scale & Polarity Normalization Control:** Because our Phase 2 CPU forensics proved a **4× target-scale shift** (`14.5 px` HIT-UAV vs `19.4 px` WiSARD vs `57.4 px` FPIR) and **80% background-intensity shift** (`82` vs `126` vs `148`), every LODO fold compares:
  1. Raw 8-bit thermal baseline
  2. Per-frame contrast normalization (`[Raw, CLAHE, Local-DoG]` + multi-scale training `[0.5×–1.5×]` + polarity-jitter augmentation)
- **Complete Test-Set Evaluation Only:** No 500-frame subsampling in Wave 5 — every reported score covers 100% of the held-out test manifest, preserving per-example predictions (`JSONL`) and flight-level 95% bootstrap CIs.
