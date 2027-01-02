# WINTER — First-Principles Phase 0 Audit, Implementation Gaps & Preflight

**Repository:** `jwalin-shah/winter` (`a8e3549` audited) · **LifeOps Project:** `48324c8a-13a0-4b64-b477-5d4d2591ecd9` *(local LifeOps Postgres `127.0.0.1:15432` was stopped during this turn; last verified checkpoint `5cefbde2-83ca-40f7-a035-6c7b48275f60`)*  
**Status:** **AUDIT & PREFLIGHT COMPLETE — NO NEW GPU JOBS LAUNCHED.** Awaiting explicit approval of the `9.00 GPU-hour (\$40.23)` follow-up queue (`configs/first_principles_queue.yaml`).

---

## 1. Comparability Audit of Previously Reported Numbers (Forensic Corrections)

| Reported Result | Original Audit Finding | Verified Status & Correction |
| :--- | :--- | :--- |
| **`HistGB` AUC `0.954` & `RF` AUC `0.937`** | **NOT flight-disjoint!** `run_integrated_cpu_lane.py` accidentally split `p2_train` (`1,800/700`) across the same 26 flights. | **Corrected strict flight-disjoint AUCs (`p2_train` → unseen `p2_val`):** `oracle_vs_hard_neg` `RF=0.7295`, `HistGB=0.7232`, `LogReg=0.6468`; **`jittered_vs_hard_neg` `RF=0.7164`, `HistGB=0.6697`, `LogReg=0.4593`**. |
| **`TinyCNN-25K` AUC `0.9104` vs `DINOv2` AUC `0.8267`** | Both **were** flight-disjoint (`p2_train` → `p2_val`), **but NOT on identical crops!** `TinyCNN` used `32×32`, `±5px` jitter, `800/350` crops; `DINOv2` used `96×96`, `±4..8px` jitter, `1,200/600` crops. | **Gap:** Must evaluate all 6 verifier families on one frozen flight-disjoint **candidate-centered** crop manifest (`FP1`). |
| **`HAE-S-IR` `0.0004` & `HAE-N-IR-EXT-KDF` `0.0032`** | **Root cause found:** Both HAE ONNX models fired `0.50–0.69` conf on the **FLIR HUD/watermark at `y=489..507`** (`[4,489,16,507]` & `[41,493,53,503]`) on every `Karen` frame while missing the `10×25px` human at `conf >= 0.45` (`sensitive` preset). | **Fix (`FP0`):** Verify against authors' preprocessing/polarity/HUD-crop & sweep conf down to `0.05`. |
| **`HAE-style Nano-P2` scratch test `mAP50 = 0.3965`** | Valid flight-disjoint full-data scratch run, **but** it was a scaled `yolo11n-p2` architecture, NOT an exact HAE Space-to-Depth + Ghost implementation. | **Clarification:** Label strictly as `YOLO11n-P2-scratch`; build true HAE Space-to-Depth + Ghost in `FP3`. |
| **Multiscale math center-hit `80.26%` @ 20 cands/f** | Verified on `437` positive val frames; complete-flight val audit (incl. `502` negs) showed `99.75%` on `Baker_1`, `92.02%` on `FHL_0565`, **`21.65%` on high-clutter `Carnation_0024`**, with `20.0` neg cands/frame. | **Complete-flight burden confirmed**; needs 2nd-stage verifier + HUD/clutter rejection (`FP1`/`FP4`). |

---

## 2. Implementation Gaps Across Phases 1–10 (Honest Status)
- **Phase 1 (Corpus):** `WiSARD`, `FPIR`, `HIT-UAV`, and frozen `BIRDSAI` (`16` MOT CSVs with human vs animal class IDs) are staged; `AIResQ` & `AOS` are not yet downloaded.
- **Phase 2 (Math Vision):** 7 features + multiscale bright/dark DoG done; **missing** LoG, connected components/morphology, radial profiles, spatial moments, HOG, Fourier/Gabor/wavelets, background reconstruction, motion-compensated temporal diff.
- **Phase 3 (Scratch CNN Sweep):** Only `25K` Standard & Depthwise tested; **missing** `1K–1M` sweep, Residual/Ghost/Multiscale blocks, `16/32/64/128px` & RGB/math-channel ablations.
- **Phase 4 (HAE):** Official `hae` runtime cloned & HUD-false-alarm root cause diagnosed; **missing** HUD-free/low-threshold exact reproduction & true Ghost + Space-to-Depth training.
- **Phase 5 & 7 (4 Perception Architectures & Replay):** Replay engine built (`flight_replay.py`), **but** `G5` compared `min_hits=1 @ 0.25` vs `min_hits=2 @ 0.35` (confounded threshold!) and did not yet include motion compensation, change-driven inference, selective VLM/DINOv2 escalation, or offline future-frame upper bound.
- **Phase 6 (Representations):** `DINOv2` done; **`SigLIP` failed** (`BaseModelOutputWithPooling.pooler_output`), **`Qwen2.5-VL` not yet run**, `G4` trained RGB-only without late cross-modal fusion, and `G2` SSL only ran 400 steps.
- **Phase 8 (Hardware Pareto):** PyTorch & 1-core ONNX tiny-CNN latencies exist; **missing** end-to-end FP32/FP16/INT8/TensorRT pipeline latency (incl. preprocessing + candidate gen + batched verification + power).

---

## 3. Live Resource & Authorization Audit
- **H200:** Idle (`0%` GPU, `75 MiB / 143.8 GiB` VRAM, `230 GiB / 235 GiB` RAM free, `4.3 TB / 5.0 TB` NVMe free).
- **Watchdog (`task-649`):** `\$201.48 / \$429.12` spent (`45.07h` elapsed, **`65.15h` remaining** to `2027-01-02T18:00:00Z`).
- **Previous 12.0h Integrated Authorization:** `2.96h` (`\$13.23`) used, **`9.04h` (`\$40.41`) unused** — **not** treated as automatic authorization for the revised First-Principles queue without explicit approval.
