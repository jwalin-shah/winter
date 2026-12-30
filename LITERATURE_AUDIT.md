# WINTER — Published Literature & Baseline Audit

**Date:** 2026-12-29  
**Scope:** Primary methods, datasets, tiny edge detectors, and tiling frameworks relevant to wilderness RGB-thermal human detection.  
**Provenance rule:** Verified numbers cite exact papers/DOIs; unverified/unavailable details are explicitly marked `UNVERIFIED` or `NOT REPORTED`.

---

## 1. Primary Benchmark: WiSARD (Broyles, Hayner & Leung, IROS 2022 / arXiv:2309.04453)

- **Citation:** Daniel Broyles, Christopher R. Hayner, Karen Leung. *WiSARD: A Labeled Visual and Thermal Image Dataset for Wilderness Search and Rescue*. IEEE/RSJ IROS / `arXiv:2309.04453`. Official site: `https://sites.google.com/uw.edu/wisard/`.
- **Dataset structure (verified from official UW portal):**
  - Full archive (`WiSARDv1`, ~40.54 GB on Google Drive) + Multi-Modal Sample (~971.6 MB).
  - ~56,000 total labeled visual (RGB) and long-wave infrared (LWIR thermal) UAV images across diverse wilderness terrains, seasons, weather, and lighting.
  - Three subsets: Visual Only, Thermal Only, and Multi-Modal (synchronized pairs — note: the paired subset overlaps the unimodal sets and MUST be deduplicated by frame/flight identity before splitting).
- **Critical spatial registration caveat:** RGB and thermal cameras on UAV gimbals are **temporally synchronized**, NOT pixel-exact spatially registered across all altitudes/gimbals. Direct channel-stacking (early fusion) without explicit homography/registration verification introduces systematic cross-modal misalignment!
- **Negative frames:** WiSARD contains both human-present frames and background/negative frames; annotation completeness must be audited on the raw archive before treating unannotated frames as confirmed negatives.
- **Official code/checkpoints:** Dataset hosted via UW Google Drive links (`1PKjGCqUszHH1nMbXUBTwPSDqRabAt_ht`, `1uSgMXuZGVCrWM_151UcykyHejxxaVHOo`). Direct anonymous `gdown` currently returns Google Drive's public download-quota rate limit ("Too many users have viewed or downloaded this file recently"), requiring authenticated Drive download.

---

## 2. Provisional High-Water Mark: MicroSlicer (Manta, Vasile & Bîră, MDPI *Journal of Imaging*, Nov 2026)

- **Citation:** Andrei-Gabriel Manta, Costin-Emanuel Vasile, Călin Bîră. *MicroSlicer: Efficient Inference-Time Slicing for Small-Target Detection in Thermal UAV Search-and-Rescue Imagery*. MDPI *Journal of Imaging* **12**(11):544, Nov 2026 (`DOI: 10.3390/jimaging12110544`).
- **CRITICAL AUDIT OF THE REPORTED `66.1%` RECALL (YOLO26s + MicroSlicer):**
  - **Dataset subset used:** Filtered **positive-only thermal subset** of WiSARD — **12,403 positive thermal frames** extracted from 29,989 thermal images (**excluding ~17,586 negative/unannotated frames!**).
  - **Exact split:** Sequence/geolocation-grouped split of **7,816 train (63.0%) / 1,933 val (15.6%) / 2,654 test (21.4%)**.
  - **Architectures tested:** `YOLO26n`, `YOLO26s`, `RT-DETR-L` (pretrained COCO weights fine-tuned on full thermal images, then evaluated with overlapping tile slicing + compiled TorchVision C++ NMS).
  - **Reported gains:** MicroSlicer improves recall by **+11.7 to +18.9 percentage points** overall (up to **+22.7 pp** on ultra-small targets) over standard full-frame inference; `YOLO26s + MicroSlicer` reaches **~66.1% recall** on the 2,654-frame positive thermal test split.
  - **Why this is NOT directly comparable to full-deployment WiSARD evaluation:**
    1. **Negative-only frames excluded:** Excluding ~17.6K background frames hides false-positive rates on empty wilderness terrain (where tiled inference multiplies background windows by 4×–16×!).
    2. **Pretrained weights & GPU inference:** Uses COCO-pretrained `YOLO26s` (~9–11M params) rather than scratch tiny models.
    3. **Protocol alignment for WINTER:** We reproduce MicroSlicer's **Protocol 1** (`7,816/1,933/2,654` positive thermal split) strictly for apples-to-apples baseline verification, while using **Protocol 2** (flight-grouped including confirmed negatives) and **Protocol 3** (held-out location) for scientific conclusions.

---

## 3. Ultra-Lightweight Edge & MCU Detectors

| Method | Paper / Source | Core Mechanism | Params / Footprint | Key Relevance & Limitations for WINTER |
|---|---|---|---|---|
| **TinyissimoYOLO** | Moosmann et al. (arXiv:2306.00001 / 2023) | Quantized ultra-tiny YOLO for MCUs (e.g., MAX78000) | `< 0.5 MB` INT8 weights (~400K params) | Proves sub-0.5MB real-time detection is feasible on MCU; typically evaluated at `88×88`–`128×128` where 10 px aerial humans vanish without tiling. |
| **FOMO** (Faster Objects, More Objects) | Edge Impulse (2022) | Drops bounding-box regression; predicts class centroid heatmaps on a stride-8 spatial grid | `< 200 KB` peak RAM (MobileNetV2-0.35 truncated) | Ideal inductive bias for **E04** tiny thermal targets (humans are point-like blobs at high altitude!), but loses exact box scale and suffers from stride-8 resolution loss on ultra-small targets. |
| **DSORT-MCU** | Spatial tiling for MCU small-object detection | Combines FOMO/tiny detector with spatial slicing on MCU | MCU SRAM-bounded | Directly relevant prior art for **E04 + E06** tiled tiny spatial detection. |
| **MCUNet / MCUNetV2** | Lin et al. (NeurIPS 2020 / 2021) | NAS (`TinyNAS`) + patch-based inference (`TinyEngine`) to bound peak activation SRAM | `< 256 KB`–`512 KB` SRAM | Patch-based inference avoids peak activation blowup at high input resolution — critical insight for **E03/E04**. |
| **Cifaraki / Tiny Custom CNNs** | Compact custom CNN baselines for aerial SAR / thermal crops | 3–5 conv layers, 5K–500K params trained from scratch | `5K–500K` params | Prior art for **E02**; often reported on **crop classification** rather than full-frame detection — must NOT be conflated with full-frame mAP/recall. |
| **Multi-view AOS** (Airborne Optical Sectioning) | Schedl et al. (*Science Robotics* 2020, *Nature Machine Intelligence* 2021) | Synthetic aperture integration across multiple UAV viewpoints to see through forest canopy | Multi-frame homography + lightweight thermal classifier | Demonstrates multi-view integration drastically improves under-canopy recall; informs **E06** temporal consistency & future multi-view extensions. |

---

## 4. Key Gaps & Unresolved Questions Targeted by WINTER

1. **Full-frame negative-only false alarm accounting:** Most SAR papers (including MicroSlicer's 12,403-frame protocol) filter out negative frames, masking false-alarm inflation under tiling.
2. **Matched-capacity scratch vs. pretrained frontier:** No controlled study compares classical vision (`E01`), 5K–500K scratch CNNs (`E02–E04`), hybrid verifiers (`E06`), and pretrained YOLO/RT-DETR (`E00`) on **identical flight-grouped splits** with flight-level bootstrap uncertainty.
3. **True cross-modal value under imperfect registration:** Does RGB-thermal fusion (`E05`) actually outperform thermal-only when evaluated on **held-out sites** and under **missing-modality dropout**?
4. **Cross-dataset zero-shot generalization:** How severely do WiSARD-trained detectors degrade on unseen sensors/altitudes (`HIT-UAV`, `AIResQ`, `ForestPersonsIR`, `HERIDAL`, `BIRDSAI`)?
