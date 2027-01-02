"""Leave-one-site-out thermal baseline on the clean WiSARD build.

  python -m winter.clean.baseline prep  FHL     CPU: pick frames, write a YOLO folder of links + labels
  python -m winter.clean.baseline train FHL     GPU: small detector, early stopping on the validation site
  python -m winter.clean.baseline score FHL     GPU then CPU: every frame of the validation and test sites

The alert threshold is chosen on the validation site only, then applied unchanged to the test site.
"""
from __future__ import annotations

import collections as C
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from winter.clean import build as B

RUNS = Path(os.environ.get("BASELINE_OUT", "/mnt/scratch/winter_baseline_v1"))
PER_TRACK, MODEL, SIZE = 60, "yolo11s.pt", 960
MATCH_IOU = .3  # people are ~23 px: a 3 px offset already costs a third of the overlap


# Frames per second of the released images. DJI: read from the clock burned into the paired RGB clip (first to last frame).
# FLIR: frames divided by the gap to the next clip's start time in the file name, so approximate.
FPS = {"210529_Carnation": 2.73, "210924_FHL": 2.91, "210924_FHL_Enterprise_IR_0135": 2.72, "210924_FHL_Enterprise_IR_0567": 2.73,
       "220109_Baker": 4.84, "210327_Airfield": 5.0, "200929_Karen": 7.5, "200910_Carnation": 7.3}


def fps(flight):
    """None where neither a clock nor clip start times exist (Baker 2020, MtErie)."""
    return FPS.get(flight, FPS.get("_".join(flight.split("_")[:2])))


def spread(items, n):
    return [items[int(i)] for i in np.linspace(0, len(items) - 1, n)] if len(items) > n else list(items)


def choose(rows, track_of, skip=()):
    """Up to PER_TRACK evenly spaced frames per track, plus at most as many empty frames, every fifth, shared across flights."""
    rows = [r for r in rows if r["path"] not in skip]
    T = C.defaultdict(list)
    for r in sorted(rows, key=lambda r: (r["flight"], r["frame"])):
        for t in track_of.get(r["path"], []):
            T[t].append(r["path"])
    person = {p for v in T.values() for p in spread(v, PER_TRACK)}
    E = C.defaultdict(list)
    for r in sorted(rows, key=lambda r: r["frame"]):
        if r["status"] == "empty" and r["frame"] % 5 == 0:
            E[r["flight"]].append(r["path"])
    empty, left = [], len(person)
    for k, f in enumerate(sorted(E, key=lambda f: len(E[f]))):
        got = spread(E[f], left // (len(E) - k))
        empty += got
        left -= len(got)
    return sorted(person), sorted(empty)


def fold(site):
    f = json.load(open(B.OUT / "splits.json"))["folds"][site]["sites"]
    rows = [r for r in B.load() if r["sensor"] == "IR" and r["status"] != "unlabelled" and not r["locked"] and not r["duplicate_of"]]
    parts = {k: [r for r in rows if r["site"] in v] for k, v in f.items()}
    s = {k: {r["site"] for r in v} for k, v in parts.items()}
    assert not (s["train"] & s["val"] or s["train"] & s["test"] or s["val"] & s["test"])
    return parts


def tracks():
    d = C.defaultdict(list)
    for l in map(json.loads, open(B.OUT / "tracks.jsonl")):
        d[l["path"]].append(l["track"])  # written in box order
    return d


def prep(site):
    out, parts, tr = RUNS / site, fold(site), tracks()
    P = {r["path"]: r for v in parts.values() for r in v}
    gaps = {x["path"] for x in map(json.loads, open(B.OUT / "review_queue.jsonl")) if x["kind"] == "track_gap"}
    info = {}
    for part in ("train", "val"):
        person, empty = choose(parts[part], tr, gaps)
        names = []
        for p in person + empty:
            r = P[p]
            im = out / "data" / "images" / p
            lb = (out / "data" / "labels" / p).with_suffix(".txt")
            im.parent.mkdir(parents=True, exist_ok=True)
            lb.parent.mkdir(parents=True, exist_ok=True)
            if not im.is_symlink():
                im.symlink_to(B.SRC / p)
            lb.write_text("".join(f"0 {(b[0] + b[2]) / 2 / r['w']:.6f} {(b[1] + b[3]) / 2 / r['h']:.6f} {(b[2] - b[0]) / r['w']:.6f} {(b[3] - b[1]) / r['h']:.6f}\n" for b in r["boxes"]))
            names.append(str(im))
        (out / "data" / f"{part}.txt").write_text("\n".join(names) + "\n")
        info[part] = {"sites": sorted({r["site"] for r in parts[part]}), "available": len(parts[part]), "person": len(person), "empty": len(empty),
                      "tracks": len({t for p in person for t in tr[p]})}
    (out / "data.yaml").write_text(f"path: {out / 'data'}\ntrain: train.txt\nval: val.txt\nnames: {{0: human}}\n")
    (out / "prep.json").write_text(json.dumps(info, indent=1))
    return info


def train(site, epochs=60):
    from ultralytics import YOLO
    t = time.time()
    m = YOLO(MODEL)
    m.train(data=str(RUNS / site / "data.yaml"), epochs=epochs, patience=15, imgsz=SIZE, batch=32, workers=int(os.environ.get("LOADERS", 16)),
            cache="ram", device=0, seed=0, hsv_h=0, hsv_s=0, project=str(RUNS / site), name="train", exist_ok=True, plots=False)
    n = sum(1 for _ in open(RUNS / site / "train" / "results.csv")) - 1
    r = {"minutes": round((time.time() - t) / 60, 1), "epochs_run": n}
    (RUNS / site / "train.json").write_text(json.dumps(r))
    return r


def match(det, gt):
    """Greedy by confidence. Returns the ground-truth index each detection hits, or -1."""
    used, out = set(), []
    for d in det:
        best = max(((B.iou(d, g), j) for j, g in enumerate(gt) if j not in used), default=(0, -1))
        out.append(best[1] if best[0] >= MATCH_IOU else -1)
        used.add(out[-1])
    return out


def table(rows, preds, track_of):
    """Flat detection list plus the totals needed to score any threshold."""
    D, size, start = [], C.Counter(), {}
    for r in sorted(rows, key=lambda r: (r["flight"], r["frame"])):
        for t in track_of.get(r["path"], []):
            size[t] += 1
            start.setdefault(t, r["frame"])
        det = sorted(preds[r["path"]], key=lambda d: -d[4])
        for d, g in zip(det, match(det, r["boxes"])):
            D.append((d[4], g >= 0, track_of[r["path"]][g] if g >= 0 else None, r["frame"], r["path"], r["status"] == "empty"))
    return {"det": sorted(D, key=lambda d: -d[0]), "size": size, "start": start,
            "empty": sum(r["status"] == "empty" for r in rows), "frames": len(rows)}


def average_precision(t):
    hit = np.array([d[1] for d in t["det"]], float)
    if not len(hit):
        return 0.0
    rec, pre = np.cumsum(hit) / sum(t["size"].values()), np.cumsum(hit) / np.arange(1, len(hit) + 1)
    pre = np.maximum.accumulate(pre[::-1])[::-1]
    return float(np.sum(np.diff(np.r_[0, rec]) * pre))


def threshold(t, share):
    """Lowest confidence at which at most this share of empty frames raises an alert."""
    top = {}
    for c, _, _, _, p, e in t["det"]:
        if e:
            top[p] = max(top.get(p, 0), c)
    v = sorted(top.values(), reverse=True)
    k = int(share * t["empty"])
    return v[k] + 1e-6 if k < len(v) else 0.001


def at(t, thr):
    det = [d for d in t["det"] if d[0] >= thr]
    real = {k for k, n in t["size"].items() if n >= 5}
    hits = C.defaultdict(list)
    for d in det:
        if d[1]:
            hits[d[2]].append(d[3])
    n_hit = sum(map(len, hits.values()))
    wait = [(min(hits[k]) - t["start"][k]) / fps(k.split("#")[0]) for k in real if hits.get(k) and fps(k.split("#")[0])]
    return {"threshold": round(thr, 4), "box_recall": round(n_hit / max(1, sum(t["size"].values())), 3), "precision": round(n_hit / max(1, len(det)), 3),
            "tracks": len(real), "found_once": sum(bool(hits.get(k)) for k in real), "found_3plus_frames": sum(len(hits.get(k, [])) >= 3 for k in real),
            "median_seconds_to_first": round(float(np.median(wait)), 1) if wait else None,
            "empty_frames": t["empty"], "empty_frames_alerting": len({d[4] for d in det if d[5]})}


def score(site):
    parts, tr, out = fold(site), tracks(), RUNS / site
    best = out / "train" / "weights" / "best.pt"
    m, T = None, {}
    for part in ("val", "test"):
        saved = out / f"preds_{part}.json"
        fresh = saved.exists() and saved.stat().st_mtime > best.stat().st_mtime
        preds = json.loads(saved.read_text()) if fresh else {}
        fresh = fresh and all(r["path"] in preds for r in parts[part])
        if not fresh and m is None:
            from ultralytics import YOLO
            m = YOLO(str(best))
        for i in [] if fresh else range(0, len(parts[part]), 64):
            q = parts[part][i:i + 64]
            for r, o in zip(q, m.predict([str(B.SRC / r["path"]) for r in q], imgsz=SIZE, conf=.001, iou=.6, max_det=100, device=0, half=True, verbose=False)):
                preds[r["path"]] = np.c_[o.boxes.xyxy.cpu().numpy(), o.boxes.conf.cpu().numpy()].round(4).tolist()
        saved.write_text(json.dumps(preds))
        T[part] = table(parts[part], preds, tr)
    res = {"ap_iou30": {k: round(average_precision(v), 3) for k, v in T.items()}}
    for s in (.01, .05):
        thr = threshold(T["val"], s)
        res[f"val_alerts_{s:.0%}_of_empty"] = {k: at(v, thr) for k, v in T.items()}
    (out / "score.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    print(json.dumps({"prep": prep, "train": train, "score": score}[sys.argv[1]](sys.argv[2])), flush=True)
