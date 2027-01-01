"""Alert-level evaluation: stitch detections across frames into tracks, count people found and false alerts per hour.

  python -m winter.review.alerts RUN_DIR [RUN_DIR ...]      (CPU only; one process per run and site, all cores)

For each held-out site and each confidence threshold:
  detections >= threshold are linked frame to frame with the same tracker used for the labels (camera motion removed);
  a track becomes an ALERT once it has CONFIRM detections; the alert time is the frame of that detection;
  an alert is TRUE if most of its detections hit a labelled person (IoU >= 0.3), otherwise FALSE;
  a PERSON (one labelled track: one continuous appearance) is FOUND if a true alert covers any of its boxes.
Reported: share of people found, false alerts per flight-hour, median seconds from a person's first frame to the alert.
Two operating points: the capability curve on the test site, and a deployable one where the threshold is the lowest
that keeps the VALIDATION site at or under MAX_FALSE_PER_HOUR, then applied unchanged to the test site.
False alerts include people nobody labelled (Baker), so they are an upper bound.
"""
from __future__ import annotations

import collections as C
import json
import os
import statistics as st
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from winter.review import folds  # applies decisions and rotated validation
from winter.clean import baseline as BL
from winter.clean import build as B

CONFIRM = int(os.environ.get("CONFIRM", 3))
MAX_FALSE_PER_HOUR = float(os.environ.get("MAX_FALSE_PER_HOUR", 5))
THRESHOLDS = [round(.05 * i, 2) for i in range(1, 20)]
FALLBACK_FPS = 2.73  # Baker 2020 and MtErie have no clock; the other WiSARD thermal flights run at ~2.7 fps


def evaluate(rows, preds, tracks, motion, thr):
    by_flight = C.defaultdict(list)
    for r in rows:
        by_flight[r["flight"]].append(r)
    found, people, false, seconds, frames_total, hours = set(), set(), 0, [], 0, 0.0
    for flight, q in by_flight.items():
        fps = BL.fps(flight) or FALLBACK_FPS
        hours += len(q) / fps / 3600
        frames_total += len(q)
        first_seen, size = {}, C.Counter()
        for r in q:
            for t in tracks.get(r["path"], []):
                size[t] += 1
                first_seen[t] = min(first_seen.get(t, r["frame"]), r["frame"])
        people |= {t for t, n in size.items() if n >= 5}  # same rule as baseline.at: shorter label tracks are fragments
        det_rows, hit = [], {}
        for r in q:
            det = sorted((d for d in preds.get(r["path"], []) if d[4] >= thr), key=lambda d: -d[4])
            m = BL.match(det, r["boxes"]) if r["boxes"] else [-1] * len(det)
            gt_t = tracks.get(r["path"], [])
            hit[r["path"]] = [gt_t[g] if 0 <= g < len(gt_t) else None for g in m]
            det_rows.append({**r, "boxes": [d[:4] for d in det]})
        shift = {n: (dx, dy) for n, _, dx, dy, rr in motion.get(flight, []) if rr > .1}
        frame_of = {r["path"]: r["frame"] for r in q}
        T = C.defaultdict(list)
        for path, j, t in B.link_tracks(det_rows, shift):
            T[t].append((frame_of[path], hit[path][j]))
        for items in T.values():
            if len(items) < CONFIRM:
                continue
            items.sort()
            alert_frame = items[CONFIRM - 1][0]
            gts = [g for _, g in items if g is not None]
            if len(gts) * 2 < len(items):
                false += 1
                continue
            for g in set(gts):
                if g not in found:
                    found.add(g)
                    if g in people:  # same >=5-frame rule as the people count
                        seconds.append(max(0, alert_frame - first_seen[g]) / fps)
    return {"threshold": thr, "people": len(people), "found": len(found & people),
            "found_share": round(len(found & people) / len(people), 3) if people else None,
            "false_alerts": false, "hours": round(hours, 3), "false_per_hour": round(false / hours, 2) if hours else None,
            "median_seconds_to_alert": round(st.median(seconds), 1) if seconds else None}


def site_job(args):
    run, site = args
    os.environ["BASELINE_OUT"] = str(run)
    BL.RUNS = Path(run)
    parts, tracks = BL.fold(site), BL.tracks()
    motion = json.load(open(B.OUT / "motion.json"))
    out = {}
    for part in ("val", "test"):
        p = Path(run) / site / f"preds_{part}.json"
        if not p.exists():
            return run, site, None
        preds = json.loads(p.read_text())
        rows = parts[part]
        if part == "test":
            missing = [r["path"] for r in rows if r["path"] not in preds]
            assert not missing, f"{run} {site}: {len(missing)} test frames have no predictions"
        else:  # a variant may leave unsure frames out of validation, as in score.py
            rows = [r for r in rows if r["path"] in preds]
        out[part] = [evaluate(rows, preds, tracks, motion, t) for t in THRESHOLDS]
    ok = [c for c in out["val"] if c["false_per_hour"] is not None and c["false_per_hour"] <= MAX_FALSE_PER_HOUR]
    thr = min((c["threshold"] for c in ok), default=THRESHOLDS[-1])
    out["deployable"] = {"rule": f"lowest threshold with <= {MAX_FALSE_PER_HOUR} false alerts/hour on validation",
                         "budget_met_on_validation": bool(ok),
                         **next(c for c in out["test"] if c["threshold"] == thr)}
    return run, site, out


def main(runs):
    jobs = [(r, s) for r in runs for s in folds.SITES if (Path(r) / s / "preds_test.json").exists()]
    res = C.defaultdict(dict)
    with ProcessPoolExecutor(min(len(jobs), os.cpu_count())) as ex:
        for run, site, out in ex.map(site_job, jobs):
            if out:
                res[run][site] = out
    for run, S in res.items():
        d = [v["deployable"] for v in S.values()]
        summary = {"sites": len(S), "confirm_detections": CONFIRM,
                   "folds_missing_validation_budget": [s for s, v in S.items() if not v["deployable"]["budget_met_on_validation"]],
                   "deployable_people_found": f"{sum(x['found'] for x in d)}/{sum(x['people'] for x in d)}",
                   "deployable_false_per_hour_mean": round(st.mean(x["false_per_hour"] for x in d), 2),
                   "deployable_median_seconds_to_alert": round(st.median([x["median_seconds_to_alert"] for x in d if x["median_seconds_to_alert"] is not None]), 1)}
        for cap in (1, 5, 20):  # capability: best people-found on the test site within a false-alert budget
            best = [max((c for c in v["test"] if c["false_per_hour"] is not None and c["false_per_hour"] <= cap),
                        key=lambda c: c["found"], default={"found": 0, "people": v["test"][0]["people"]}) for v in S.values()]
            summary[f"test_people_found_at_<={cap}_false_per_hour"] = f"{sum(b['found'] for b in best)}/{sum(b['people'] for b in best)}"
        (Path(run) / "alerts.json").write_text(json.dumps({"summary": summary, "sites": S}, indent=1))
        print(Path(run).name, json.dumps(summary))


if __name__ == "__main__":
    main(sys.argv[1:])
