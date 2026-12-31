"""Round 0: rescore the leave-one-site-out runs from their saved predictions. CPU only; writes one JSON.

  python -m winter.review.score            all folds found under BASELINE_OUT

Why a second scorer: the baseline sets its alert threshold so that 1% of the validation site's
empty frames alert. That broke twice: Carnation's fold validates on Baker, whose "empty" frames
alert heavily, so the threshold landed above every Carnation detection; MtErie has 3 empty frames.

Here each fold reports
  * AP at 0.5 and 0.3 box overlap, on all frames and on frames with people, with a 95% interval
    from resampling whole flights (frames within a flight are near copies, so frames are not independent);
  * "capability": the threshold at which half the test site's person boxes are found, and the false
    alarms that costs. Chosen on the test site itself, so it measures the model, not a deployable setting;
  * "deployable": the threshold at which half the validation site's person boxes are found, applied
    unchanged to the test site. A recall target transfers between sites better than an empty-frame quota;
  * the baseline's own 1%-of-empty rule, for continuity;
  * warnings when a site has too few empty frames or tracks to measure.
"""
from __future__ import annotations

import collections as C
import json
import os
import sys
from pathlib import Path

import numpy as np

from winter.clean import baseline as BL
from winter.clean import build as B

DECISIONS = Path(__file__).with_name("decisions.json")
if os.environ.get("USE_DECISIONS", "1") == "1" and DECISIONS.exists():
    # Review decisions turn more released "empty" frames into unlabelled ones; the original files stay untouched.
    B.FALSE_EMPTY.update({f: v["from_frame"] for f, v in json.load(open(DECISIONS))["false_empty"].items()})

OUT = Path(os.environ.get("REVIEW_OUT", "/mnt/scratch/winter_review_v1"))
MIN_EMPTY, MIN_TRACKS, RECALL, BOOT = 100, 20, .5, 500


def tables(rows, preds, tr, iou):
    BL.MATCH_IOU = iou
    return BL.table(rows, preds, tr)


def ap(t):
    return round(BL.average_precision(t), 3)


def merge(ts):
    """One table from several per-flight tables (a flight drawn twice counts twice)."""
    size = C.Counter()
    for t in ts:
        size.update(t["size"])
    return {"det": sorted((d for t in ts for d in t["det"]), key=lambda d: -d[0]), "size": size}


def interval(rows, preds, tr, iou, seed=0):
    F = C.defaultdict(list)
    for r in rows:
        F[r["flight"]].append(r)
    per = [tables(v, preds, tr, iou) for v in F.values()]
    if len(per) < 2:
        return None
    rng = np.random.default_rng(seed)
    a = []
    for _ in range(BOOT):
        m = merge([per[i] for i in rng.integers(0, len(per), len(per))])
        if sum(m["size"].values()):  # a draw of only empty flights has no AP; skip it rather than count it as 0
            a.append(BL.average_precision(m))
    if len(a) < BOOT / 2:
        return None
    return [round(float(np.percentile(a, 2.5)), 3), round(float(np.percentile(a, 97.5)), 3)]


def at_recall(t, target):
    """Highest confidence at which at least `target` of person boxes are found."""
    total, hit = sum(t["size"].values()), 0
    for d in t["det"]:
        hit += d[1]
        if total and hit / total >= target:
            return d[0]
    return 0.001


def cost(t, thr, rows):
    """What a threshold costs on a site: people found, alerts on empty frames, false boxes per frame and per hour."""
    r = BL.at(t, thr)
    false = sum(1 for d in t["det"] if d[0] >= thr and not d[1])
    sec = sum(1 / f for f in (BL.fps(x["flight"]) for x in rows) if f)
    covered = sum(1 for x in rows if BL.fps(x["flight"]))
    r.update(false_boxes_per_frame=round(false / max(1, len(rows)), 3),
             empty_alert_share=round(r["empty_frames_alerting"] / r["empty_frames"], 3) if r["empty_frames"] else None,
             false_boxes_per_hour=round(false * covered / len(rows) / sec * 3600) if sec else None)
    return r


def fold(site):
    run = BL.RUNS / site
    parts, tr = BL.fold(site), BL.tracks()
    P = {k: json.loads((run / f"preds_{k}.json").read_text()) for k in ("val", "test")}
    test, val = parts["test"], parts["val"]
    people = [r for r in test if r["status"] != "empty"]
    T = {iou: tables(test, P["test"], tr, iou) for iou in (.5, .3)}
    V = tables(val, P["val"], tr, .3)
    res = {"test_site": sorted({r["site"] for r in test}), "val_site": sorted({r["site"] for r in val}),
           "frames": len(test), "empty_frames": sum(r["status"] == "empty" for r in test), "flights": len({r["flight"] for r in test}),
           "ap50": ap(T[.5]), "ap50_95ci_flights": interval(test, P["test"], tr, .5), "ap50_people_frames": ap(tables(people, P["test"], tr, .5)),
           "ap30": ap(T[.3]), "ap30_people_frames": ap(tables(people, P["test"], tr, .3))}
    res["capability_half_found"] = cost(T[.3], at_recall(T[.3], RECALL), test)
    res["deployable_half_found_on_val"] = cost(T[.3], at_recall(V, RECALL), test)
    res["baseline_rule_1pct_val_empty"] = cost(T[.3], BL.threshold(V, .01), test)
    warn = []
    if res["empty_frames"] < MIN_EMPTY:
        warn.append(f"only {res['empty_frames']} empty frames: false-alarm shares are not measurable")
    if res["capability_half_found"]["tracks"] < MIN_TRACKS:
        warn.append(f"only {res['capability_half_found']['tracks']} person tracks: scores swing on one or two people")
    if res["deployable_half_found_on_val"]["box_recall"] < RECALL / 2:
        warn.append("the validation site's threshold does not transfer: under half the intended recall")
    res["warnings"] = warn
    return res


def summary(R):
    keys = {"ap50": lambda r: r["ap50"], "ap50_people_frames": lambda r: r["ap50_people_frames"],
            "capability_empty_alert_share": lambda r: r["capability_half_found"]["empty_alert_share"],
            "deployable_box_recall": lambda r: r["deployable_half_found_on_val"]["box_recall"],
            "deployable_empty_alert_share": lambda r: r["deployable_half_found_on_val"]["empty_alert_share"]}
    out = {}
    for k, f in keys.items():
        v = {s: f(r) for s, r in R.items() if f(r) is not None and not (k.endswith("alert_share") and r["empty_frames"] < MIN_EMPTY)}
        if v:
            worst = (max if "alert" in k else min)(v, key=v.get)
            out[k] = {"mean": round(float(np.mean(list(v.values()))), 3), "worst": [worst, v[worst]], "sites": len(v)}
    return out


def main(sites=None):
    sites = sites or sorted(p.parent.name for p in BL.RUNS.glob("*/preds_test.json"))
    R = {s: fold(s) for s in sites}
    OUT.mkdir(parents=True, exist_ok=True)
    name = os.environ.get("ROUND", "round0_" + BL.RUNS.name) + ("_decisions" if os.environ.get("USE_DECISIONS", "1") == "1" else "_released")
    rep = {"run_dir": str(BL.RUNS), "folds": R, "summary": summary(R)}
    (OUT / f"{name}.json").write_text(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1:] or None)["summary"], indent=1))
