# WINTER — Research Objective (Campaign 01)

**LifeOps Project ID:** `48324c8a-13a0-4b64-b477-5d4d2591ecd9`  
**Repository:** `/Users/jwalinshah/projects/winter`  
**Status:** Pre-Execution Design & Infrastructure Ready (Awaiting Owner Approval Gate)

## 1. Core Research Question

> **What is the storage, compute, and recall frontier for tiny RGB-thermal human detection models on held-out wilderness flights — including negative-only frames — and can specialized models trained from scratch match or outperform pretrained general-purpose detectors (YOLO, RT-DETR) at substantially lower computational cost?**

Secondary research question (recovered from LifeOps `48324c8a-13a0-4b64-b477-5d4d2591ecd9`):
> **Does multi-view optical integration or source-diverse training improve held-out wilderness recall at matched false-alarm rates and deployment cost compared with single-frame tiny detectors?**

## 2. Scientific Principles & Non-Assumptions

1. **No assumed novelty or superiority:** Fusion, tiny MCU detectors (TinyissimoYOLO, FOMO, MCUNet, DSORT-MCU), and inference-time tiling (SAHI, MicroSlicer) are established prior art. Every proposed architecture in `E01–E08` is treated as a **hypothesis** until empirically validated against matched `E00` baselines on identical leakage-free splits.
2. **Task separation:** Crop classification (pre-localized patches) and full-frame detection (locating 5–30 px targets across 640×512 to 4K frames with high negative-only frame rates) are fundamentally different tasks. Their metrics are **never** compared as equivalent.
3. **Matched operational operating points:** Wilderness Search and Rescue (WiSAR) is asymmetric — missing a person (false negative) is life-critical, while excessive false alarms overwhelm human operators. We therefore evaluate **Recall at fixed False Positives per Frame (FP/frame ∈ {0.01, 0.05, 0.10, 0.50})**, **negative-only frame false-alarm rate**, and **recall stratified by target pixel area (`<16²`, `16²–32²`, `32²–64²`, `>64²`)**, alongside standard `mAP50` and `mAP50–95`.
4. **Strict leakage prevention:** Synchronized RGB-thermal pairs, sequential video frames, crops, tiles, and augmentations from the same flight/site must never cross train/val/test boundaries. Spatial registration between RGB and thermal is audited explicitly rather than assumed from temporal synchronization.
5. **Real deployment accounting:** Every model reports exact parameter count, serialized disk bytes (FP32/FP16/INT8), FLOPs/MACs, peak RAM/VRAM, end-to-end p50/p95 latency (including tiling/NMS/classical pre-stages), and training GPU-hours.

## 3. Experimental Scope (E00–E08)

| Family | Hypothesis Tested | Primary Control |
|---|---|---|
| **E00** Reference Detectors | Establish reproducible full-frame & MicroSlicer-tiled YOLO / RT-DETR ceilings | Published WiSARD & MicroSlicer (2026) splits |
| **E01** Classical Vision | Can zero-parameter thermal contrast / connected components / HOG+SVM achieve high candidate recall? | `E00` full-frame recall & FP/frame |
| **E02** Tiny Standard CNNs | How does detection/classification scale from 5K → 25K → 100K → 500K random-init params across RGB, Thermal, RGB-T? | `E01` classical & `E00` nano |
| **E03** Efficient CNNs | Do depthwise-separable MobileNet blocks beat standard CNNs at matched params/MACs on tiny thermal targets? | `E02` matched param/MAC controls |
| **E04** Spatial Detection | Do FOMO-style centroid heatmaps or tiny anchor-free heads preserve small-target recall without heavy FPNs? | `E00` nano & `E02` |
| **E05** Sensor Fusion | Does early, intermediate, or late RGB-T fusion beat thermal-only, and how does it degrade under missing/misaligned modalities? | Thermal-only & RGB-only controls on paired cohort |
| **E06** Hybrid Perception | Does classical candidate generation + tiny neural verifier + full-frame fallback improve recall/watt over single-stage models? | `E00` tiled & `E04` |
| **E07** Learning Efficiency | Scratch vs. pretrained initialization, data-fraction scaling (5%→100%), and resolution vs. parameter count | Matched compute budget |
| **E08** Compression | Actual INT8 quantization, structured pruning, and distillation trade-offs on real serialized size and latency | Uncompressed FP32/BF16 parents |
