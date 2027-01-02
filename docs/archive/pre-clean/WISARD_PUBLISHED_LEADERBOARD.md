# WINTER — WiSARD Published & Internal Leaderboards

> [!IMPORTANT]
> **Protocol Isolation Rule:** Published literature results and internal WINTER protocols use different negative-frame policies, splits, and resolutions. **Never rank results across incompatible protocols as one leaderboard.**

---

## 1. Published WiSARD Literature Leaderboard (External Sources Only)

| Study / Source | Model & Init | Modality | Labeled Train / Val / Test | Negatives Included? | Resolution & Inference | Reported Metric(s) | Hardware / Latency | Code / Splits Public? |
|---|---|---|---|---|---|---|---|---|
| **WiSARD Original** (Broyles, Hayner & Leung, IROS 2022 / `arXiv:2309.04453`) | YOLO-family (COCO init) | RGB, Thermal IR, Multi-Modal | ~56,130 total across 12 WA sites (exact split manifest not bundled in `WiSARDv1.zip`) | Partial / subset-dependent | Full-frame standard YOLO | Baseline detection mAP/Recall in paper | GPU | Dataset via UW Drive (`sites.google.com/uw.edu/wisard`); split manifest not included in zip |
| **MicroSlicer** (Manta, Vasile & Bîră, MDPI *J. Imaging* **12**(11):544, Nov 2026, `10.3390/jimaging12110544`) | `YOLO26s` (COCO pretrained) | Thermal IR only | **12,403 positive-only** (`7,816 / 1,933 / 2,654` seq/geo split; **excludes ~17.6K neg/unlabeled frames**) | **NO** | Full-image train + overlapping MicroSlicer tiles + C++ NMS | **~66.1% Recall** (`+11.7 to +18.9 pp` over full-frame; `+22.7 pp` ultra-small) | GPU (faster NMS than SAHI) | Repo referenced in MDPI data availability statement (v1.0.0) |
| **MicroSlicer** (Manta et al., 2026) | `YOLO26n` / `RT-DETR-L` (COCO pretrained) | Thermal IR only | Same 12,403 positive-only thermal split | **NO** | Full-image train + MicroSlicer tiles | Full-image train `+21.0 pp` over patch-trained models | GPU | Same as above |

---

## 2. Internal WINTER Leaderboard — Protocol 1 (Positive-Only Thermal Reproduction, 30/3/6 Flights)
*Split manifest: `splits/wisard_published_repro_v1.json` (`sha256: 21e54726fc22`, 9,314 train / 2,411 val / 3,221 test, 0% overlap, positive-only).*

| Run ID | Model & Init | Res / Mode | mAP50 | R@0.05 FP/f | R `<16²` px | Eval Note |
|---|---|---|---:|---:|---:|---|
| `wisard_p1_yolo11s_pre_640` | `YOLO11s` (COCO) | `640` Full | **0.5066** | 0.2515 | **0.6875** | 500-frame test subset (Wave 3); full 3,221-frame eval scheduled in Wave 5 |
| `wisard_p1_yolo11s_pre_640` | `YOLO11s` (COCO) | `640` Tiled | 0.4187 | 0.2515 | 0.6250 | Tiling did not beat full-frame at 25 epochs |
| `wisard_p1_yolo11s_pre_1280` | `YOLO11s` (COCO) | `1280` Full | 0.3826 | **0.3533** | 0.0000 | Undertrained at 25 ep / high-res lr |
| `wisard_p1_yolo11n_pre_640` | `YOLO11n` (COCO) | `640` Full | 0.2207 | 0.0220 | 0.1250 | Severe over-prediction without negative training frames |
| `wisard_p1_yolo11n_scratch_640` | `YOLO11n` (Scratch) | `640` Full / Tile | 0.1954 / 0.2780 | 0.0499 | 0.4375 | Tiling helped scratch nano (`+8.3 pts` mAP50) |

---

## 3. Internal WINTER Leaderboard — Protocol 2 (Flight-Grouped Thermal WITH Confirmed Negatives, 31/3/6 Flights)
*Split manifest: `splits/wisard_flight_grouped_v1.json` (`sha256: 1679e655f1b4`, 18,028 train [8,722 pos + 9,306 confirmed neg] / 4,074 val / 3,965 test [2,687 pos + 1,278 confirmed neg]).*

| Run ID | Model & Init | Res / Mode | mAP50 | R@0.05 FP/f | R `<16²` px | Neg-Frame FP/f | Notes |
|---|---|---|---:|---:|---:|---:|---|
| **`wisard_p2_yolo11s_pre_640`** | `YOLO11s` (COCO) | `640` Full | **0.6041** | **0.4732** | 0.3750 | 0.151 | **`+9.8 pts` mAP50 & `+22.2 pts` R@0.05 vs positive-only P1!** |
| `wisard_p2_yolo11s_pre_640` | `YOLO11s` (COCO) | `640` Tiled | 0.5937 | 0.4152 | 0.2500 | 0.283 | Tiling nearly doubles negative-frame FP (`0.151 → 0.283`) |
| `wisard_p2_yolo11s_pre_1280` | `YOLO11s` (COCO) | `1280` Full | 0.4976 | 0.3906 | 0.0625 | **0.057** | Lowest FP among `YOLO11s`; needs longer schedule / pretrained P2 |
| `wisard_p2_yolo11n_scratch_640` | `YOLO11n` (Scratch) | `640` Full | 0.4411 | 0.3460 | **0.4375** | **0.038** | Crushes COCO-pre `YOLO11n` (`0.1776`, `NegFP=0.547`) by `+26.4 pts` |
| `wisard_p2_yolo11s_p2_640` *(Wave 4)* | `YOLO11s-P2` (**Scratch!**) | `640` Full | 0.3110 | 0.2009 | 0.3125 | **0.019** | **Confounder caught:** custom YAML initialized from scratch — must load COCO backbone in Wave 5! |

---

## 4. Internal WINTER Leaderboard — Protocol 3 (Held-Out Washington Location: `MtErie`) & External Benchmarks
*Split manifest: `splits/wisard_p3_held_out_loc_v2.json` (`train=['Airfield','Baker','Carnation','FHL']`, `val=['Karen']`, `test=['MtErie']`).*
- Protocol 3 & 3-source universal models are currently running inside Wave 4 (`PID 133705`) and will be evaluated on the **complete** held-out test sets (`3,965` P2 frames, `708` P3 `MtErie` frames, `2,898` `HIT-UAV`, `16,259` `ForestPersonsIR`, `22,155` `BIRDSAI`) once Wave 4 completes.
