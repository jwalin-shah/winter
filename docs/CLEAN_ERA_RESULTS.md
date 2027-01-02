# WINTER clean-era results (2026-12-31 onward)

Thermal person detection on WiSARD, judged by how well a model does on sites it has never seen.
On 2026-12-31 the owner restarted the project as if there were no prior experiments. Everything before that is archived
in [archive/pre-clean/](archive/pre-clean/) and is not comparable with the numbers here.

Evidence paths:
- `results/clean/...` means a copy in this repo of the file with the same name under `/mnt/scratch/` on the H200 (copied 2027-01-02).
- `H200:` means a file that was not copied, usually because it is large.
- Code is at `winter/clean/` and `winter/review/`. It is byte-identical (md5) to `/mnt/scratch/winter_review_v1/code` on the H200.
- Times are UTC.

## 1. What was run, in order

### C0. Clean WiSARD build (2026-12-31 19:39–19:55)

Code: `winter/clean/build.py`. Output: `H200:/mnt/scratch/winter_clean_v1`.

- **Images.** 56,130 images, 27 exact duplicates. IR frames: 13,798 with a person, 10,286 empty, 5,794 unlabelled. Source: `results/clean/winter_clean_v1/run.log`.
- **Label problems.** 163 duplicate boxes, 1,102 out of frame, 671 under 4 px, 819 of zero size. Source: same file.
- **Locked final test.** Hannegan (2,274 images, list sha256 `7e86488f…`) is never used to fit, propose or mine anything. Source: `results/clean/winter_clean_v1/splits.json`.
- **RGB↔thermal pairs.** 17 flight pairs: 16 accepted, 1 rejected (Baker VIS_1→IR_1). 11 accepted pairs have a non-zero frame lag. Source: `results/clean/winter_clean_v1/pairs_report.json`.
- **RGB→thermal mapping.** An affine map fitted on 6 flights. Its error on held-out flights is about 5–10 px at p50. Sources: `results/clean/winter_clean_v1/projection_report.json`, `proposals_report.json`.
- **Tracks.** 73,222 boxes form 2,602 tracks. **275 IR tracks are 5+ frames long**, and these are the "people" in the alert metric. Source: `run.log`.
- **Empty labels that are wrong.** These were marked by hand (`FALSE_EMPTY` in `winter/clean/build.py`):
  - FHL IR_0404 from frame 216
  - FHL IR_0135 (all frames)
  - FHL VIS_0407 from frame 869
  - FHL VIS_0134 (all frames)
- **Folds.** Leave one site out; both cameras of a site stay in the same fold. Source: `splits.json`.

### R0. Baseline and Round 0 rescoring (training 2026-12-31 19:53–20:25)

- **Setup.** YOLO11s at 960 px, 60 frames sampled per track, early stopping on the validation site. Carnation was the validation site for five folds and Baker for the Carnation fold. Code: `winter/clean/baseline.py`. Output: `H200:/mnt/scratch/winter_baseline_v1`.
- **Why it was rescored.** The built-in alert threshold ("1% of validation empty frames alert") broke. Baker, Carnation's validation site, alerts heavily, and MtErie has only 3 empty frames. `winter/review/score.py` rescored the saved predictions.
- **Result.** AP50 mean **0.524**, worst Karen 0.377 (Karen's AP30 is 0.632). With decisions applied: **0.530**. Sources: `results/clean/winter_review_v1/round0_winter_baseline_v1.json`, `round0_winter_baseline_v1_decisions.json`.

### Label review, stage A

A suspect is a confident detection with no matching label, made by the model that never trained on that site. Suspects are linked into tracks and checked against the RGB labels.

- **Baker.** 71 suspect tracks; 808 suspect detections fall on "empty" frames.
- **RGB support.** Only 4 Baker suspects and 2 MtErie suspects have an RGB label to back them.
- Source: `results/clean/winter_review_v1/suspects_report.json`.
- **Decision** (`winter/review/decisions.json`). Baker Enterprise IR_2 was released as 609 empty frames. The held-out model finds a steady person in 605 of them. The owner could not confirm from the contact sheet, so the flight is left out of training and scoring.

### R1. Round 1 (2026-12-31 20:42–21:48; YOLO11s, 960 px)

| Variant | What changed | AP50 mean | Evidence |
|---|---|---|---|
| 1a | decisions + rotated validation site | **0.571** (Airfield 0.526 → 0.416) | `results/clean/winter_review_v1/round1a_decisions.json` |
| 1b | 1a + leave out unsure frames + hard negatives + hot/cold inversion on ⅓ of images | **0.558** | `results/clean/winter_review_v1/round1b_decisions.json` |

### R2. Round 2: input resolution (2026-12-31 21:49–23:14; Carnation fold redone 2027-01-01 02:21)

- **Setup.** 30 fixed epochs; the final weights were scored.
- **Result.** AP50 **0.531** at 960 px and **0.546** at 1280 px.
- **Thresholds collapsed.** The deployable threshold fell close to 0 on several folds: Baker 0.006, FHL 0.005, Carnation 0.07.
- Sources: `results/clean/winter_review_v1/round2_s960_seed0_decisions.json`, `round2_s1280_seed0_decisions.json`.

### Q. Experiment queue (2027-01-01 02:30 onward)

Runner: `scripts/queue.sh`. Defaults: 12 epochs, final weights scored, `ROTATE_VAL=1`, variant a, 1280 px, batch 16, seed 0.
Evidence:
- `results/clean/winter_queue/leaderboard.tsv` and `runner.log`;
- `results/clean/winter_q/<run>/alerts.json` and `<run>/<site>/{score,prep,train}.json`;
- `results/clean/winter_review_v1/q_<run>_decisions.json`.

The deployable column shows people found out of 275 / false alerts per hour, seed 0 then seed 1. Source: `results/clean/winter_q/<run>/alerts.json`.

| Setting | AP50 mean, seed 0 / seed 1 | 2-seed mean | Worst site, seed 0 / seed 1 | Deployable, seed 0 ; seed 1 |
|---|---|---|---|---|
| YOLO11s 1280 (q01/q02) | 0.578 / 0.601 | 0.590 | 0.526 / 0.521 | 105 / 26.5 ; 107 / 15.5 |
| + HIT-UAV (q03/q03b) | 0.602 / 0.573 | 0.588 | 0.567 / 0.493 | 123 / 12.5 ; 108 / 20.3 |
| + inversion (q04/q04b) | 0.587 / 0.591 | 0.589 | 0.506 / 0.510 | 99 / 15.6 ; 109 / 20.1 |
| YOLO11m (q05/q05b) | 0.592 / 0.593 | 0.593 | 0.463 / 0.531 | 130 / 25.5 ; 127 / 15.6 |
| RF-DETR-M 1280 (q09/q09b) | 0.684 / 0.684 | 0.684 | 0.607 / 0.585 | 127 / 2.96 ; 115 / 7.13 (q09b: Karen has no validation budget) |
| RF-DETR-L 1280 (q10/q10b) | 0.694 / 0.693 | 0.694 | 0.587 / 0.531 | 90 / 2.96 ; 136 / 22.4 |
| RF-DETR-M + HIT-UAV (q11/q11b) | 0.701 / 0.704 | 0.703 | 0.582 / 0.552 | 150 / 6.57 ; 129 / 8.94 |
| RF-DETR-M 1600 (q12/q12b) | 0.711 / 0.706 | 0.709 | 0.591 / 0.641 | 133 / 5.87 ; 124 / 10.36 |
| RF-DETR-M + HIT-UAV + ForestPersonsIR (q14 / **q14b pending**) | 0.715 / pending | pending | 0.627 (Karen) / pending | 151 / 6.06 ; pending |

- **Seed noise.** Two runs of the same setting differ by about 2 points on the mean and by up to 12 points on one site (Karen: 0.587 vs 0.707 in q01/q02). Compare settings only on 2-seed means. Source: `results/clean/winter_queue/queue.txt`, header comment.
- **Time per run.** About 25 min for YOLO11s, 2 h for RF-DETR-M, 2.2 h for RF-DETR-L, 3.5 h for M at 1600 px and 3.1 h for q14. Source: `runner.log`.
- **q14b** (RF-DETR-M + HIT-UAV + ForestPersonsIR, seed 1) was still training when these files were copied. It is not in `results/clean/`.
- **Not run.** These lines were commented out on 2027-01-02 with the note "stopped for LM pretraining" (`results/clean/winter_queue/queue.txt`):
  - q15: tiles in training
  - q16/q16x: RGB vs thermal, and RGB plus the five colour-only sites
  - q13: 20 epochs
- **Cut earlier.** The YOLO variants q06–q08 were cut on 2027-01-01 09:10, after RF-DETR-M scored 0.684 (`queue.bak2` → `queue.bak3`).

### T. Tiling at inference time only (about 2027-01-01 18:00)

- **Setup.** q09 RF-DETR-M on the Karen fold with GRID=2, ZOOM=3, no retraining.
- **Result.** AP50 went **0.607 → 0.510**. A model trained at one scale does not handle the enlarged tiles.
- Source: docstring of `winter/review/tile_eval.py`; `H200:/mnt/scratch/winter_tile/`.

### H. Test sets from other datasets (2027-01-01 23:09–23:32; q14 at 2027-01-02 07:31)

Each row is the mean over the six fold models. Sources: `results/clean/winter_heldout/<run>.json`; code `winter/review/heldout.py`.

| Run | HIT-UAV test AP30 / AP50 | ForestPersonsIR test AP30 / AP50 | Unseen? |
|---|---|---|---|
| q09 RF-DETR-M | 0.569 / 0.276 | 0.618 / 0.520 | both unseen |
| q09b | 0.577 / 0.286 | 0.628 / 0.514 | both unseen |
| q11 + HIT-UAV | 0.979 / 0.960 | 0.629 / 0.522 | HIT-UAV same domain |
| q11b | 0.979 / 0.958 | 0.631 / 0.515 | HIT-UAV same domain |
| q14 + HIT-UAV + ForestPersonsIR | 0.979 / 0.958 | 0.974 / 0.939 | both same domain |

- **Training data from these sets.** Runs add only HIT-UAV train+valid and ForestPersonsIR train+val, never their test splits (`winter/review/round1.py`).
- **ForestPersonsIR split check.** The official splits have 60, 12 and 14 sequences (train, val, test) with no sequence shared. This was checked on the H200 annotation files on 2027-01-02. So q14's 0.939 is an in-domain result, not an unseen one.

### E. Error analysis of q11 (2027-01-02 00:36–00:40)

Sources: `results/clean/winter_errors/`; code `winter/review/errors.py`.

- **Precision and recall.** All frames pooled, match at IoU 0.5, 27,514 person boxes:
  - threshold 0.5: precision 0.813, recall 0.631
  - threshold 0.7: precision 0.862, recall 0.567
  - threshold 0.9: precision 0.986, recall 0.099
  - Source: `q11_rfdetrM1280_e12_hituav_pr.json`.
- **Per-site recall.** At the per-site deployable threshold, recall is 0.008 on Airfield and 0.031 on Karen. Source: same file.
- **False alarms.** 294 at the deployable threshold: 225 on Baker, 49 on MtErie. The top-scoring ones are on MtErie IR_0006 and Baker IR_1. Missed boxes have a median size of 25 px. Source: `q11_rfdetrM1280_e12_hituav_gallery.json`.
- **Animals (BIRDSAI).** The Airfield fold model, at confidence 0.5, puts 2,794 detections on animals (2,513 of them elephants) and 1,279 on people. Source: `q11_rfdetrM1280_e12_hituav_birdsai.json`.
- **Latency on the H200.** 1280 px input, 640×512 frames: 52.4 ms per frame at batch 1 and 16.0 ms at batch 32. The model ran without inference optimisation, so these are upper bounds. Source: `q11_rfdetrM1280_e12_hituav_latency.json`.
- **First attempt failed.** `pr` and `gallery` crashed with a KeyError on the excluded Baker IR_2 frames (`results/clean/winter_errors/run.log`). They were rerun after the fix in commit 04bbbdc.

### A. Alert metric after q14 (2027-01-02 07:31)

Source: `results/clean/winter_post_q14_alerts.log`.

| Run | People found at the deployable threshold | False alerts per hour | Median seconds to alert | People found on test at ≤1 / ≤5 / ≤20 false alerts per hour |
|---|---|---|---|---|
| q14 | 151/275 | 6.06 | 1.6 | 84 / 152 / 203 |
| q12b | 124/275 | 10.36 | 0.9 | 70 / 85 / 216 |

## 2. How runs are evaluated

- **Leave one site out (LOSO).** Six labelled IR sites: Airfield, Baker, Carnation, FHL, Karen, MtErie. Hannegan is locked and has no IR labels. Both cameras of a site are in the same fold (`winter/clean/build.py`, `winter/review/folds.py`).
- **`ROTATE_VAL=1`** (`winter/review/folds.py`). Each test site is validated on the next site in alphabetical order, wrapping around. Without it, Carnation validated five of six folds, so early stopping and thresholds leaned on one site. R1, R2 and every queue run use it; R0 does not.
- **`USE_DECISIONS=1`.** The Baker IR_2 frames listed in `winter/review/decisions.json` count as unlabelled, not empty.
- **AP50 and AP30.**
  - The baseline scorer matches a detection to a person at IoU 0.3, because people are about 23 px and a 3 px offset already costs a third of the overlap.
  - `winter/review/score.py` reports AP at IoU 0.5 and 0.3, on all frames and on frames with people, each with a 95% interval from resampling whole flights.
  - **The leaderboard ranks by AP50 on all frames.**
- **Operating points** (`winter/review/score.py`):
  - *capability*: the threshold that finds 50% of the test site's person boxes. It is chosen on the test site itself, so it describes the model, not a setting you could deploy.
  - *deployable*: the threshold that finds 50% of the validation site's person boxes, applied unchanged to the test site. The leaderboard columns `deploy_recall` and `deploy_empty_alert` come from this.
  - *legacy*: 1% or 5% of empty frames alerting.
  - Sites with fewer than 100 empty frames are left out of the empty-alert mean, so MtErie is dropped.
- **Alert metric** (`winter/review/alerts.py`):
  - Detections above the threshold are linked frame to frame with the label tracker, with camera motion removed.
  - A track becomes an alert once it has 3 detections (`CONFIRM=3`).
  - An alert is true if most of its detections hit a labelled person at IoU ≥ 0.3.
  - A person (one IR track of 5+ frames; 275 in total) counts as found if a true alert covers any of their boxes.
  - Reported: people found, false alerts per flight-hour, and median seconds to alert. Flights without a clock assume 2.73 fps.
  - The deployable threshold is the lowest one that keeps the validation site at ≤5 false alerts per hour (`MAX_FALSE_PER_HOUR`).
  - Unlabelled people count as false alerts, so false alerts are an upper bound.
- **Test sets from other datasets** (`winter/review/heldout.py`):
  - HIT-UAV test: people only; frames with only vehicles count as empty.
  - ForestPersonsIR test: every 2nd frame.
  - Each is unseen only if the run's `EXTRA` did not include that dataset.

## 3. Cautions and contradictions

1. **The held-out docstring overstates.** `heldout.py` says both test sets "give an honest number". That holds only for runs that never trained on that dataset. For out-of-domain claims, use q09/q09b: HIT-UAV AP50 0.28, ForestPersonsIR AP50 0.52.
2. **HIT-UAV may leak between splits.** An earlier run logged exact-dHash duplicates between HIT-UAV's official train and val splits (`archive/pre-clean/results/final_winter_campaign01_report.json`, `datasets.primary.split_stats.leakage_audit_warning`). Train vs test has not been checked, so q11's 0.96 on HIT-UAV test may partly reflect near-duplicates.
3. **The deployable threshold does not transfer.** It is chosen for ≤5 false alerts per hour on the validation site, but test sites see 3–26 per hour. Seeds of the same setting also differ widely: q10 finds 90 people at 2.96 per hour, q10b 136 at 22.4.
4. **`deploy_recall` misleads on its own.** Recall is pinned at 50% on the validation site, so RF-DETR's `deploy_recall` (0.49–0.54) is no better than YOLO's (0.51–0.56). RF-DETR's gain shows up as `deploy_empty_alert` roughly halving, from about 0.15 to about 0.08 (`leaderboard.tsv`).
5. **Box-level and alert-level thresholds disagree.** The per-site deployable thresholds in `winter_errors/..._pr.json` leave Airfield and Karen with 1–3% box recall. The alert-level ones in `alerts.json` are different.
6. **Two checkpoint policies are untested against each other.** Round 2 (30 epochs, final weights) scored below Round 1a, and its thresholds collapsed. The queue also scores final weights, at 12 epochs. No run compares this with early stopping under the same settings.
7. **Some alert summaries used older code.** Those for q03–q05b lack the `folds_missing_validation_budget` field that commit 35db499 added. They were most likely computed with the older `alerts.py`, so rerun them before comparing alert numbers across all runs.
8. **q14 has one seed.** Its 0.715 vs 0.703 for q11/q11b is within seed noise until q14b finishes.
9. **Pre-clean claims clash with the clean build.**
   - Pre-clean docs said the RGB and thermal cameras are not aligned (median IoU 0). The clean build found frame lags of 0–2 and a mapping with about 5 px error on the same flight.
   - The clean build rejected the Baker VIS_1→IR_1 pair, which the pre-clean audit had counted as synchronised.
10. **Human vs animal.** A pre-clean crop classifier separated humans from animals on BIRDSAI at 0.93 AUC. The detector here puts twice as many detections on animals as on people. These are different tasks, so the crop result does not show the detector can tell animals apart.

## 4. Open questions

- Does adding ForestPersonsIR beat HIT-UAV alone once both seeds are in (q14 and q14b vs 0.703)?
- Does 1600 px combine with HIT-UAV? That run was never queued.
- Is HIT-UAV's official train/test split free of near-duplicates?
- How does RGB compare with thermal on the same folds (q16/q16x)? Does training on tiles help (q15)? Neither has run.
- Baker IR_2 needs boxes drawn and confirmed by the owner. The top false alarms on Baker and MtErie may be people nobody labelled.
- Why is Karen the worst and least stable site (0.53–0.71)? Why does recall collapse on Airfield and Karen at the deployable thresholds? Per-flight features and recall are in `results/clean/winter_review_v1/variety.csv`.
- The detector needs a way to reject animals, such as hard negatives or a thermal-polarity cue, before any deployment claim.
- Hannegan, the locked final test, has no IR labels, so it cannot be scored until someone labels it.
- Latency was measured only on the H200 without optimisation. Shrinking the model, the project's second goal, has not started.
