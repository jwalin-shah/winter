# WINTER — Wave 4 Audit & Ceiling Analysis (Live Status)

**Date:** 2026-12-30 08:15 UTC  
**Wave 4 Process:** `PID 133705` on H200 (`129.212.176.155`) — **running uninterrupted (`94%` SM, `82.5 GB` VRAM, `664 W`, `33m` elapsed)**.

---

## 1. What Wave 4 Is Executing (Not Interrupted)
1. **Unlocker #1 (`YOLO11s-P2` stride-4 vs standard `YOLO11s`)** on WiSARD Protocol 2 (flight-grouped) and Protocol 3 (held-out `MtErie` location).
   - *Completed so far:* `wisard_p2_flight_yolo11s_p2_640` (`Full mAP50 = 0.3110`, `NegFP = 0.019`; `BatchedTile` latency cut `6.2×` to `8.96 ms/frame`).
   - *Running now:* `wisard_p2_flight_yolo11s_p2_1280` (`imgsz=1280, bs=24, cache=ram`).
2. **Unlocker #2:** 3-Channel Thermal-Contrast `[Raw, CLAHE, Local-DoG]` (`YOLO11s` `640` & `1280` on WiSARD P2).
3. **Unlocker #3:** 3-Frame Temporal Stacking `[T-2, T-1, T]` (`YOLO11s` `640` & `1280` on WiSARD P2).
4. **Unlocker #4:** 3-Source Universal Thermal Foundation (`WiSARD + ForestPersonsIR + HIT-UAV`, `copy_paste=0.3`, `YOLO11s-1280` & `YOLO11m-1280`).
5. **Unlocker #5:** WiSARD Tiny CNNs (`5K–500K`) + Two-Stage High-Recall Cascade (`YOLO11m-1280` @ `conf=0.05` → `25K` verifier).

---

## 2. Critical Methodological Findings & Confounders Identified During Audit

1. **`P2` Scratch-Initialization Confounder Caught:**
   - Passing a custom `yolo11s_p2.yaml` directly to `YOLO(yaml)` initializes all weights randomly (`pretrained=False`), yielding `0.3110` mAP50 at 25 epochs vs `0.6041` for COCO-pretrained standard `YOLO11s`.
   - **Wave 5 Fix:** Explicitly transfer matching COCO backbone weights into `YOLO11s-P2` (`YOLO("yolo11s_p2.yaml").load("yolo11s.pt")`) AND run longer schedules (`50–80` epochs with `val` early stopping) so architecture (`P2`) is cleanly separated from initialization!
2. **Evaluation Completeness Upgrade Required:**
   - Wave 3 & Wave 4 inline evals subsampled `test[:500]` for speed. **Wave 5 Phase 3** will re-evaluate every top Wave 3 & Wave 4 checkpoint on the **COMPLETE** held-out test sets (`3,965` WiSARD P2 frames, `708` WiSARD P3 `MtErie` frames, all `HIT-UAV` / `ForestPersonsIR` test frames, and frozen `BIRDSAI`), saving per-example prediction JSONLs and flight-level bootstrap CIs.
3. **Why Current Ceiling Is `0.6041` mAP50 (Diagnostic Hypotheses to Test in Wave 5):**
   - Only **25 epochs** trained so far on `18K` frames (undertrained for `1280px` & `P2`).
   - `YOLO11s` (`9.4M`) may be capacity-limited vs `YOLO11m/l/x` (`20M–56M`) or `RT-DETR-L` (`32M`) on diverse 7-site wilderness backgrounds.
   - `5,794` unannotated frames were properly excluded, and duplicate labels (up to 3 per box) were observed in raw WiSARD annotations by Ultralytics (`duplicate labels removed`) — requiring annotation-quality inspection.
   - Thermal-specific pretraining (**`InfMAE`**, ECCV 2024, `arXiv:2402.00407`, pretrained on 305K IR images `Inf30`) has not yet been tested against COCO RGB pretraining.
