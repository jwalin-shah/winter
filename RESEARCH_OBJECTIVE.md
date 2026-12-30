# WINTER — Revised Research Objective (Wave 5 Reset)

**LifeOps Project ID:** `48324c8a-13a0-4b64-b477-5d4d2591ecd9`  
**Repository:** https://github.com/jwalin-shah/winter (`/Users/jwalinshah/projects/winter`)  
**Revision Date:** 2026-12-30 (Wave 5 Research Objective Reset)

---

## 1. Primary Research Objective

> **Achieve exceptional human detection performance on WiSARD, using as little labeled training data as possible, while generalizing reliably to genuinely unseen flights, unseen geographic locations, and independent external thermal/RGB datasets.**

## 2. Strategic Refocus

1. **Performance, Sample Efficiency, and Generalization First:** Model size, mathematical vision, synthetic data, thermal pretraining (`InfMAE`), multimodal fusion, and efficient inference are **methods** — not the primary objective.
2. **No Premature Parameter Caps:** Do **not** impose arbitrary `<100K` or `<500K` parameter constraints before establishing the true WiSARD performance ceiling with strong modern detectors (`YOLO11s/m/l`, `RT-DETR-L`, `P2`-pretrained heads, high-res `1280px`).
3. **Strict Evidence Discipline:** Every claim must be backed by **complete held-out test-set evaluations** (all 3,965 WiSARD Protocol 2 test frames including all 1,278 confirmed negatives; complete Protocol 3 held-out `MtErie` site; frozen `HIT-UAV`, `ForestPersonsIR`, and `BIRDSAI` external sets). Test sets are **never** used for architecture selection, hyperparameter search, or threshold tuning.
4. **Separate What Contributes to Efficiency:** Report labeled frame count, human instance count, unique flight count, unlabeled pretraining data, synthetic data, and total GPU training compute separately.

## 3. Proposed Stretch Targets (Research Aspirations — Subject to Revision After Ceiling Audit)

| Metric | Stretch Target | Current Verified Baseline (WiSARD P2) | Gap to Close |
|---|---:|---:|---:|
| **WiSARD Full-Frame `mAP50`** | `> 90.0%` | `60.41%` (`YOLO11s-pre-640`, 25 ep) | `+29.6 pts` |
| **Recall @ `0.10` FP/frame** | `> 85.0%` | `47.32%` @ `0.05` FP/f (`YOLO11s-pre-640`) | Evaluate full ceiling + `@0.10` FP/f |
| **10% Labeled Data Retention** | `≥ 95%` of 100%-data recall | *To be measured in Wave 5 Phase 4* | Nested `1%→100%` sweep |
| **Held-Out Location Degradation** | `< 10 pp` recall drop (`MtErie`) | *Wave 4 Protocol 3 running now* | Establish baseline first |
| **Independent-Dataset Transfer** | Substantial gain over `0.006–0.056` | `0.0564` (`WiSARD→HIT-UAV`), `0.0056` (`WiSARD→FPIR`) | Scale + polarity normalization + LODO |
