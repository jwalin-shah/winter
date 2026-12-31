"""What kinds of scenes WiSARD's thermal flights contain, and how the detector does on each. CPU, all cores.

  BASELINE_OUT=/mnt/scratch/winter_round1a ROTATE_VAL=1 python -m winter.review.variety

Per thermal flight: camera, frames, share empty, person size (a stand-in for altitude: no flight logs exist),
tracks, brightness and contrast, how much the top of the frame differs from the bottom (a level, horizon-facing
view has a sky or distant tree line at the top), camera speed, and recall at the fold's deployable threshold.
"""
from __future__ import annotations

import collections as C
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from winter.review import folds
from winter.clean import baseline as BL
from winter.clean import build as B
from winter.review.score import at_recall
from winter.review.suspects import OUT

cv2.setNumThreads(1)


def frame_stats(path):
    g = cv2.imread(str(B.SRC / path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    g = g.astype(np.float32)
    h = g.shape[0]
    top, bottom = g[: h // 4], g[-h // 4:]
    lo, hi = np.percentile(g, [1, 99])
    return {"mean": float(g.mean()), "contrast": float(hi - lo), "top_vs_bottom": float(abs(top.mean() - bottom.mean()) / (hi - lo + 1)),
            "top_flatness": float(top.std() / (g.std() + 1))}


def recall_by_flight():
    tr, out = BL.tracks(), {}
    for site in folds.SITES:
        run = BL.RUNS / site
        if not (run / "preds_test.json").exists():
            continue
        P = BL.fold(site)
        pv, pt = (json.loads((run / f"preds_{k}.json").read_text()) for k in ("val", "test"))
        BL.MATCH_IOU = .3
        thr = at_recall(BL.table(P["val"], pv, tr), .5)
        c = C.defaultdict(lambda: [0, 0, 0, 0])
        for r in P["test"]:
            det = sorted((d for d in pt.get(r["path"], []) if d[4] >= thr), key=lambda d: -d[4])
            m = BL.match(det, r["boxes"])
            c[r["flight"]][0] += len(r["boxes"])
            c[r["flight"]][1] += len({g for g in m if g >= 0})
            c[r["flight"]][2] += r["status"] == "empty"
            c[r["flight"]][3] += r["status"] == "empty" and any(g < 0 for g in m)
        for f, (n, hit, e, ea) in c.items():
            out[f] = {"recall": round(hit / n, 3) if n else None, "empty_alert_share": round(ea / e, 3) if e else None}
    return out


def main(step=10):
    rows = [r for r in B.load() if r["sensor"] == "IR" and not r["locked"] and not r["duplicate_of"]]
    F = B.by_flight(rows)
    sample = [r["path"] for q in F.values() for r in q[::step]]
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        S = dict(zip(sample, ex.map(frame_stats, sample, chunksize=64)))
    motion = json.load(open(B.OUT / "motion.json"))
    tracks = C.Counter(t.split("#")[0] for v in BL.tracks().values() for t in v)
    rec = recall_by_flight()
    table = []
    for f, q in F.items():
        st = [S[r["path"]] for r in q[::step] if S.get(r["path"])]
        sizes = [max(b[2] - b[0], b[3] - b[1]) for r in q for b in r["boxes"]]
        sp = [np.hypot(dx, dy) for _, _, dx, dy, rr in motion.get(f, []) if rr > .1]
        lab = [r for r in q if r["status"] != "unlabelled"]
        table.append({"flight": f, "site": q[0]["site"], "camera": q[0]["camera"], "frames": len(q), "labelled": len(lab),
                      "empty_share": round(sum(r["status"] == "empty" for r in lab) / max(1, len(lab)), 2),
                      "person_px_p10": round(float(np.percentile(sizes, 10)), 1) if sizes else None,
                      "person_px_median": round(float(np.median(sizes)), 1) if sizes else None,
                      "person_boxes": tracks.get(f, 0),
                      "brightness": round(float(np.mean([s["mean"] for s in st])), 1) if st else None,
                      "contrast": round(float(np.mean([s["contrast"] for s in st])), 1) if st else None,
                      "level_view_score": round(float(np.mean([s["top_vs_bottom"] for s in st])), 3) if st else None,
                      "camera_speed_pct_per_frame": round(float(np.median(sp)) * 100, 2) if sp else None,
                      **rec.get(f, {})})
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "variety.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]) + [k for k in ("recall", "empty_alert_share") if k not in table[0]])
        w.writeheader()
        w.writerows(table)
    return table


if __name__ == "__main__":
    t = main()
    keys = ["flight", "camera", "labelled", "empty_share", "person_px_median", "person_boxes", "contrast", "level_view_score", "camera_speed_pct_per_frame", "recall"]
    print("\t".join(keys))
    for r in sorted(t, key=lambda r: (r["site"], r["flight"])):
        print("\t".join(str(r.get(k)) for k in keys))
