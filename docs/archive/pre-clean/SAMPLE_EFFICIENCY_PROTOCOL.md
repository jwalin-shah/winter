# WINTER — Sample-Efficiency Protocol (Phase 4)

**Generator:** `scripts/build_sample_efficiency_manifests.py`  
**Output Manifests:** `/mnt/scratch/winter_wave5_cpu_out/sample_efficiency_manifests/` (18 immutable SHA256-versioned JSON manifests: `3` strategies × `6` fractions) + `results/sample_efficiency_summary.json`

## 1. Nested Training Fractions (Strictly Within Frozen Protocol 2 Train Split)
All subsets are drawn strictly from `wisard_p2_flight_grouped_v2.json` (`train`, 0% overlap with `val` or `test`) and satisfy the **strict nesting invariant** (`1% ⊂ 5% ⊂ 10% ⊂ 25% ⊂ 50% ⊂ 100%`):

| Fraction | Labeled Train Frames | Purpose |
|---:|---:|---|
| **1%** | ~165 | Extreme low-data regime (tests pretraining & augmentation floor) |
| **5%** | ~825 | Few-flight label-budget regime |
| **10%** | ~1,651 | **Primary stretch-target checkpoint** (aspiration: `≥95%` of full-data recall) |
| **25%** | ~4,126 | Mid-budget scaling knee |
| **50%** | ~8,253 | Diminishing-returns check |
| **100%** | 16,505 | Full labeled Protocol 2 train ceiling |

## 2. Three Controlled Sampling Strategies
1. **`random_stratified`:** Round-robin across `(flight_id, positive vs confirmed_negative)` strata so even `1%` preserves multi-flight diversity and confirmed negative coverage.
2. **`diversity_based`:** Recursive midpoint (Van der Corput) temporal ordering within every flight — maximizes viewpoint, altitude, and temporal coverage at every prefix (`1% → 100%`).
3. **`difficult_example`:** Prioritizes smallest human targets (`min_box_side_px`) and multi-human frames, interleaved 50/50 with diverse confirmed negatives across flights.

## 3. Separate Accounting & Baselines
- **Initial Sweep Models:** Top 2 verified ceiling architectures from Wave 4/Wave 5 Phase 3 (e.g., `YOLO11m-pre-1280` and `YOLO11s-P2-COCO-640/1280`, plus `InfMAE` thermal-pretrained backbone if accessible).
- **Mandatory Separate Logging:** Every run logs `labeled_frames`, `human_instances`, `unique_flights`, `positive_frames`, `confirmed_negative_frames`, `unlabeled_pretraining_frames`, `synthetic_frames`, and `total_gpu_minutes`, plotting learning curves against **both** labeled data volume and GPU compute.
