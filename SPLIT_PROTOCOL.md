# WINTER — Leakage-Resistant Splitting Protocol

**Implementation:** `winter/data/splits.py`  
**Automated Verification:** `tests/test_splits_and_leakage.py`

## 1. Three Evaluation Protocols

| Protocol | Name | Grouping Unit | Target Ratio | Negatives Included? | Purpose |
|---|---|---|---|---|---|
| **Protocol 1** | Published Benchmark Reproduction (MicroSlicer 2026) | Sequence / Geolocation | `63.0 / 15.6 / 21.4` (`7,816 / 1,933 / 2,654` on WiSARD pos thermal) | **NO** (positive thermal only) | Strict apples-to-apples verification against `YOLO26s + MicroSlicer` (~66.1% recall) |
| **Protocol 2** | Flight-Grouped Benchmark (**Primary WINTER Protocol**) | `(flight_id, pair_id, phash_cluster)` | **~70 / 15 / 15** (greedy bin-packing by group size + positive count stratification) | **YES** (all `confirmed_negative` frames preserved!) | Realistic unseen-flight deployment including negative-only false alarm accounting |
| **Protocol 3** | Held-Out Location Generalization | `location_id` | Whole locations held out for val & test | **YES** | Measures out-of-distribution terrain, vegetation, and background thermal shift |

## 2. Hard Leakage Invariants (Enforced Automatically)

Every generated split manifest (`splits/<protocol>_v1.json`) MUST pass all 7 automated assertions in `winter/data/splits.py:verify_split_integrity()` before any training or evaluation can read it:

1. **Zero exact-file overlap:** Disjoint `sha256` checksums across `train`, `val`, `test`.
2. **Zero near-duplicate overlap:** Disjoint perceptual-hash (`dHash`) clusters across partitions (catches identical/adjacent frames across folders).
3. **Zero flight/sequence leakage:** Every `flight_id` (Protocol 2) and `location_id` (Protocol 3) appears in strictly one partition.
4. **Cross-modal pair integrity:** Synchronized RGB and thermal frames sharing a `pair_id` are assigned to the **same** partition.
5. **Pre-augmentation & pre-crop boundary:** All crops, tiles, and augmentations inherit their parent `sample_id` partition — splitting ALWAYS precedes crop/tile generation.
6. **Train-only preprocessing fit:** Mean/std normalization, thermal percentile clipping, and HOG/SVM scalers are fit strictly on `train` statistics.
7. **Immutable manifest hash & frozen test guard:** Each split writes a canonical SHA256 `manifest_hash`. Test set evaluation is blocked during architecture/hyperparameter search (validation-only selection).
