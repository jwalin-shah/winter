# WINTER — Unified Hierarchical Split Design (Zero-Leakage Unseen-Flight + Unseen-Location)

**Status:** Proposed design for post-Wave 5B / v3 benchmark generation (does NOT alter frozen Wave 4B/Wave 5 `v2` manifests).

## Motivation
Our cross-protocol audit of `wisard_p2_flight_grouped_v2.json` vs `wisard_p3_held_out_loc_v2.json` revealed:
- `100%` of `p3_test` (`708` MtErie frames) lies inside `p2_train` (`16,505` frames).
- `38.5%` of `p2_test` (`1,417 / 3,677` frames) lies inside `p3_train` (`20,665` frames).

As a result, no single checkpoint trained on `v2` can be evaluated on both unseen flights and unseen geographic locations without cross-protocol leakage.

## Unified Hierarchical Partitioning (`wisard_hierarchical_v3.json`)

Partition all `24,084` verified annotated Thermal IR frames across the 6 annotated Washington sites (`Airfield`, `Baker`, `Carnation`, `FHL`, `Karen`, `MtErie`) into **five mutually exclusive partitions** with **zero flight overlap** and **strict location isolation for the OOD location splits**:

| Partition | Location Membership | Flight Membership | Purpose |
| :--- | :--- | :--- | :--- |
| **`train`** (~65%) | 4 core locations (`Airfield`, `Baker`, `Carnation`, `FHL`) | ~75% of flights within those 4 locations | Single training set for every model |
| **`val_unseen_flight`** (~10%) | Same 4 core locations | ~10% held-out flights from those 4 locations | Model selection & threshold tuning (in-site flight generalization) |
| **`val_unseen_loc`** (~10%) | 1 held-out location (`Karen`: `2,711` frames, `6` flights, `184` confirmed negatives) | 100% of `Karen` flights | Model selection for cross-location generalization |
| **`test_unseen_flight`** (~10%) | Same 4 core locations | ~15% frozen held-out flights from those 4 locations (positive + confirmed negative) | Frozen unseen-flight test set |
| **`test_unseen_loc`** (~5%) | 1 held-out location (`MtErie` + optional rotation folds swapping `Baker` or `Airfield` as negative-rich unseen-loc test) | 100% of held-out location flights | Frozen unseen-location test set |

## Key Properties & Automated Invariants
1. **Single Checkpoint, Dual Generalization Readout:** Every trained checkpoint yields both `test_unseen_flight` and `test_unseen_loc` metrics with **zero train/val/test frame or flight overlap**.
2. **Negative-Rich Location Coverage:** Because `MtErie` has only `3` confirmed negative frames (`705` pos / `3` neg), rotating `Baker` or `Airfield` into `test_unseen_loc` in a 3-fold location rotation ensures false-alarm rates (`NegFP/f`) are measured on unseen terrain as well.
3. **Strict Leakage Assertions:** Automated unit tests assert `set(train) ∩ set(val_*) == ∅`, `set(train) ∩ set(test_*) == ∅`, `flights(train) ∩ flights(test_*) == ∅`, and `locations(train) ∩ locations(test_unseen_loc) == ∅`.
