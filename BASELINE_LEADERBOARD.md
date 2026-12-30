# WINTER — Source-Backed Literature Baseline Leaderboard

> [!IMPORTANT]
> Results below come from different splits, negative-frame policies, image resolutions, and tasks. **Entries marked `INCOMPARABLE` MUST NOT be directly ranked against each other.** WINTER's internal leaderboard (`E00–E08`) will populate matched columns only after authorized execution on immutable versioned splits.

## 1. Published Literature Reference Table

| Method / Paper | Dataset & Split | Task Type | Negatives Included? | Resolution / Tiling | Params | Reported Metric(s) | Hardware / Latency | Comparability Flag |
|---|---|---|---|---|---:|---|---|---|
| **YOLO26s + MicroSlicer** (Manta et al., MDPI *J. Imaging* 2026, `10.3390/jimaging12110544`) | WiSARD Thermal filtered (`12,403` pos: `7,816 / 1,933 / 2,654` seq/geo split) | Full-frame detection (tiled) | **NO** (~17.6K frames excluded) | Full-image train + overlapping MicroSlicer tiles + C++ NMS | ~9–11M (COCO pretrained) | **~66.1% Recall** (+11.7 to +18.9 pp over full-frame; +22.7 pp ultra-small) | GPU (faster NMS than SAHI) | **PROVISIONAL BASELINE (Protocol 1 only; excludes negatives)** |
| **YOLO26n / RT-DETR-L + MicroSlicer** (Manta et al., 2026) | Same WiSARD `12,403` positive thermal split | Full-frame detection (tiled) | **NO** | Full-image train + MicroSlicer tiles | ~2.5M (`26n`) / ~32M (`RT-DETR-L`) | +11.7–18.9 pp over full-frame; full-image train +21.0 pp over patch train | GPU | **PROVISIONAL BASELINE (Protocol 1)** |
| **WiSARD Original Baselines** (Broyles et al., IROS 2022 / `arXiv:2309.04453`) | WiSARD RGB / Thermal / Multi-Modal (~56K total) | Full-frame detection | Partial (archive-dependent) | Full-frame YOLO baselines | YOLO-family | Baseline mAP/Recall reported in paper (exact split manifest to be verified against raw archive) | GPU | **INCOMPARABLE until raw archive split verified** |
| **TinyissimoYOLO** (Moosmann et al., 2023) | General / MCU object detection | Full-frame detection | Yes | `88×88`–`128×128` | ~400K (`<0.5 MB` INT8) | Sub-mJ MCU real-time inference | MAX78000 / MCU | **INCOMPARABLE (different dataset & resolution)** |
| **FOMO** (Edge Impulse, 2022) | Edge small-object benchmarks | Centroid heatmap detection | Yes | `96×96`–`160×160` | `<200 KB` RAM | Real-time MCU centroid F1 | Cortex-M / MCU | **INCOMPARABLE (centroid F1 ≠ bbox mAP)** |
| **AOS Multi-View** (Schedl et al., *Sci. Robotics* 2020) | Forest canopy multi-view thermal | Multi-view thermal classification/detection | Yes | Multi-frame integral thermal | Lightweight CNN | Major recall gain under dense forest occlusion | Onboard UAV | **INCOMPARABLE (multi-view input ≠ single-frame)** |

---

## 2. WINTER Controlled Evaluation Leaderboard (To Be Populated After Approval Gate)

| Exp ID | Architecture | Modality | Init | Params | Size (KB) | MACs (M) | Protocol 1 Recall (Pos-Only) | Protocol 2 mAP50 | Protocol 2 Recall@0.05 FP/f | Protocol 2 Neg-Frame FP/f | Protocol 3 Held-Out Loc Recall | p95 Latency (ms) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E00-yolo-n` | YOLOv8n / YOLO11n | Thermal | COCO | TBD | TBD | TBD | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| `E00-yolo-s-tile` | YOLOv8s / YOLO11s + Tiling | Thermal | COCO | TBD | TBD | TBD | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| `E01-classical` | Thermal Contrast + CC + HOG/SVM | Thermal | None | 0 | 0 | TBD | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| `E02-cnn-25k` | TinyCNN-25K | Thermal / RGB-T | Scratch | ~25K | ~100 | TBD | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| `E03-dw-25k` | DepthwiseCNN-25K | Thermal / RGB-T | Scratch | ~25K | ~100 | TBD | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| `E04-fomo-50k` | FOMO Centroid Heatmap | Thermal | Scratch | ~50K | ~200 | TBD | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| `E05-fusion` | Early / Interm / Late Fusion | RGB-T | Scratch | ~100K | ~400 | TBD | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| `E06-hybrid` | Classical Proposer + 25K Verifier | Thermal | Scratch | ~25K | ~100 | TBD | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| `E08-int8` | INT8 Quantized Winner | Thermal | Distilled | TBD | TBD | TBD | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
