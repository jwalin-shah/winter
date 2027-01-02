# WINTER — Complete Data Integrity & Registration Report

**Audit Date:** 2026-12-30  
**Audit Script:** `scripts/run_wave5_cpu_audit.py` (CPU-only, `<= 14` vCPUs, zero interference with Wave 4)

---

## 1. Complete WiSARD Archive Audit (`56,130` Frames Across 12 Washington Locations)

| Location | Total Frames | Thermal IR | IR Positive | IR Confirmed Neg | IR Missing Label *(Excluded)* | RGB Frames | Protocol 3 Assignment |
|---|---:|---:|---:|---:|---:|---:|---|
| **Airfield** | 8,494 | 6,874 | 1,387 | 5,487 | 0 | 1,620 | `train` |
| **Baker** | 7,479 | 4,782 | 3,885 | 897 | 0 | 2,697 | `train` |
| **Carnation** | 7,502 | 4,904 | 1,950 | 1,639 | **1,315** | 2,598 | `train` |
| **FHL** | 17,527 | 8,762 | 3,344 | 2,076 | **3,342** | 8,765 | `train` |
| **Karen** | 4,937 | 2,711 | 2,527 | 184 | 0 | 2,226 | `val` |
| **MtErie** | 1,416 | 708 | 705 | 3 | 0 | 708 | **`test` (held-out site)** |
| **Hannegan** | 2,274 | 1,137 | 0 | 0 | **1,137** | 1,137 | **Excluded (100% unannotated IR)** |
| **Bellingham** | 757 | 0 | 0 | 0 | 0 | 757 | RGB-only site |
| **Everson** | 1,473 | 0 | 0 | 0 | 0 | 1,473 | RGB-only site |
| **Mission** | 363 | 0 | 0 | 0 | 0 | 363 | RGB-only site |
| **SkookumCreek** | 2,803 | 0 | 0 | 0 | 0 | 2,803 | RGB-only site |
| **SuddenValley** | 1,105 | 0 | 0 | 0 | 0 | 1,105 | RGB-only site |
| **TOTAL** | **56,130** | **29,878** | **13,798** | **10,286** | **5,794** | **26,252** | **6 annotated IR sites** |

### Reconciliation of 7 vs. 6 Thermal Locations
- **Why 7 thermal locations became 6 in Protocol 3:** `Hannegan` (`1,137` IR frames) has **zero** `.txt` annotation files (`unverified_missing_label = 1,137`). Our integrity guard properly excluded `Hannegan` (and `4,657` additional unannotated IR frames in `Carnation` and `FHL`, totaling **5,794 excluded frames**) so unannotated frames are **never** falsely treated as confirmed negatives.
- **Note on Protocol 3 `MtErie` test balance:** `MtErie` has `705` positive IR frames and only `3` confirmed negative IR frames. Therefore, in Wave 5 we will ALSO report **cross-location rotation** (holding out `Airfield` [5,487 confirmed negatives!] or `Baker` [897 confirmed negatives!] as an additional negative-rich held-out location fold!).

---

## 2. RGB-Thermal Spatial Registration Audit (`3,149` Paired VIS+IR Frames with Boxes)
- **Normalized box-center offset (median):** **`0.0953`** (~9.5% of image diagonal ≈ ~78 px!)
- **Normalized box-center offset (p90):** **`0.4586`** (45.9% of image diagonal)
- **Median cross-modal IoU:** **`0.0000`**
- **Verdict (`spatially_aligned_for_early_fusion`):** **`FALSE`**
- **Experimental consequence:** Do NOT assume pixel-aligned RGB-T early fusion on raw WiSARD pairs. Any multimodal fusion experiment MUST either (a) use **Late Fusion / Cross-Modal Box Association**, or (b) estimate per-flight **homography registration** strictly from camera geometry/calibration before intermediate/early fusion.

---

## 3. Immutable Split Manifest Audit (`0 / 0 / 0` Overlaps Verified)

| Split Manifest | Protocol | SHA256 Prefix | Train / Val / Test Frames | Unique Flights (tr/va/te) | Overlaps (tr∩va / tr∩te / va∩te) |
|---|---|---|---:|---|---|
| `splits/wisard_published_repro_v1.json` | Protocol 1 (pos-only) | `21e54726fc22` | `9,314 / 2,411 / 3,221` | `30 / 3 / 6` | **`0 / 0 / 0`** |
| `splits/wisard_flight_grouped_v1.json` | Protocol 2 (flight-grouped) | `1679e655f1b4` | `18,028 / 4,074 / 3,965` | `31 / 3 / 6` | **`0 / 0 / 0`** |
| `splits/wisard_p2_flight_grouped_v2.json` | Protocol 2 (enriched loc) | *(Wave 4)* | `16,505 / 3,537 / 3,965` | Disjoint flights | **`0 / 0 / 0`** |
| `splits/wisard_p3_held_out_loc_v2.json` | Protocol 3 (held-out site) | *(Wave 4)* | `4 sites / Karen / MtErie` | Disjoint sites & flights | **`0 / 0 / 0`** |
| `splits/forestpersons_ir_flight_grouped_v1.json` | External Flight-Grouped | `d466ca283487` | `11,253 / 2,499 / 2,507` | `27 / 3 / 6` | **`0 / 0 / 0`** |

---

## 4. Cross-Dataset Domain Shift Forensics (`WiSARD` vs. `HIT-UAV` vs. `ForestPersonsIR`)
- **4× Target Scale Shift:** Median human box side = **`14.5 px`** (`HIT-UAV`, `62.3% < 16 px`) vs **`19.4 px`** (`WiSARD`, `0.5% < 16 px`) vs **`57.4 px`** (`ForestPersonsIR`, `p90 = 117.1 px`).
- **80% Background Intensity Shift:** Median image mean = `82.3` (`WiSARD`) vs `126.5` (`HIT-UAV`) vs `148.0` (`ForestPersonsIR`).
- **Polarity & Aspect Shift:** `98.3%` white-hot (`WiSARD`, aspect `0.84`) vs `83.6%` white-hot (`HIT-UAV`, aspect `0.60`) vs `93.1%` white-hot (`ForestPersonsIR`, aspect `1.30`).
- **Frozen External Set #4 (`BIRDSAI`):** Verified `CDLA-Permissive`, `1.7 GB`, **`22,155` files** staged at `/mnt/scratch/winter_data/birdsai/test_real/` — strictly frozen (zero training/tuning access).
