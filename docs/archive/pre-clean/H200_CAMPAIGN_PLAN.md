# WINTER — 12-Hour H200 Campaign Plan (Provisional, Pending Approval Gate)

**Target Hardware:** DigitalOcean 1× NVIDIA H200 (`gpu-h200x1-141gb`, `atl1`, `143.8 GB` VRAM, `24` vCPUs, `235 GiB` RAM, `4.4 TB` free `/mnt/scratch`)  
**Hourly Rate:** `\$4.47/hr` · **Provisional 12-Hour Compute Budget:** **`\$53.64`**  
**Current Remaining DO Promotional Credits:** ~`\$815+` (under existing `\$429.12` / `2027-01-02T18:00:00Z` watchdog; TWL Wave E currently running independently on H200).  
**Status:** **NOT LAUNCHED — Requires Explicit Owner Approval Gate + Authenticated WiSARD Archive Ingestion.**

---

## 1. Provisional 12-Hour GPU Allocation (Revised After Hour-1 Throughput Qualification)

| Block | Hours | Est. Cost | Experiments | Hypotheses & Stopping Criteria |
|---|---:|---:|---|---|
| **H01 — Throughput Qualification & Data Pipeline** | 1.0h | \$4.47 | GPU-resident tensor caching vs disk decode, BF16/FP16 AMP, `torch.compile`, batched eval throughput, CPU-parallel `E01` classical vision | Measure exact img/s for `640×512` & tiled `256×256`; revise H02–H06 epoch budgets from measured throughput. Stop if data-loading stalls >15% of step time. |
| **H02 — Reference Baselines (`E00`)** | 2.0h | \$8.94 | `YOLOv8n/11n`, `YOLOv8s/11s` (full-frame & MicroSlicer-tiled), `RT-DETR` on Protocols 1 & 2 | Reproduce Protocol 1 positive-only thermal baseline vs Protocol 2 (with confirmed negatives). Stop early if val mAP50 plateaus for 10 epochs. |
| **H03 — Tiny CNNs, Efficient CNNs & Sensor Fusion (`E02`, `E03`, `E05`)** | 3.0h | \$13.41 | Random-init standard CNNs (`5K/25K/100K/500K`), matched-budget Depthwise CNNs, RGB vs Thermal vs Early/Interm/Late Fusion + missing-modality dropout (3 seeds on winners) | Quantify exact param/MAC vs recall frontier; test whether depthwise blocks beat standard CNNs at `<100K` params and whether fusion beats thermal-only on held-out flights. |
| **H04 — Full-Frame Spatial Detection & Hybrid Perception (`E04`, `E06`)** | 3.0h | \$13.41 | FOMO centroid heatmaps, tiny anchor-free high-res bbox detectors (`50K–250K`), classical candidate proposer + `25K` neural verifier + full-frame fallback + temporal tracker | Test whether FOMO/hybrid pipelines beat full-frame YOLO on Recall@0.05 FP/frame per FLOP & per KB RAM, especially on `<16²` px targets and negative-only frames. |
| **H05 — Learning Efficiency, Compression & External Zero-Shot (`E07`, `E08`, Phase 6)** | 2.0h | \$8.94 | Scratch vs COCO-pretrained, data-fraction curves (`10%/25%/50%/100%`), INT8 quantization + structured pruning + distillation, frozen zero-shot eval on `HIT-UAV`, `AIResQ`, `ForestPersonsIR`, `BIRDSAI` | Measure real INT8 serialized size, latency, and cross-dataset degradation without touching frozen external test sets during training. |
| **H06 — Profiling, Flight-Level Bootstrap CIs & Contingency** | 1.0h | \$4.47 | End-to-end p50/p95 latency (GPU + CPU edge proxy), peak RAM/VRAM, flight-level 1,000× bootstrap CIs, failure-mode visual audit, LifeOps & GitHub export | Ensure every leaderboard row has verified latency, memory, and uncertainty bounds. |
| **Total** | **12.0h** | **\$53.64** | **All 9 Experiment Families (`E00–E08`)** | Hard 12h scheduler cutoff; zero automatic extension. |

## 2. Storage & Parallel CPU Plan
- **WiSARD raw + unpacked:** ~85 GB on `/mnt/scratch/winter_data/wisard/` (out of `4.4 TB` free).
- **External frozen test sets (`HIT-UAV`, `AIResQ`, `ForestPersonsIR`, `BIRDSAI`):** ~25–40 GB on `/mnt/scratch/winter_data/`.
- **Host CPUs (`24` vCPUs, `235 GiB` RAM):** Run `E01` classical vision sweeps (thermal thresholding, local contrast, connected components, HOG+SVM), manifest SHA256 hashing, and flight-level bootstrap CIs concurrently on CPUs with zero GPU contention.
