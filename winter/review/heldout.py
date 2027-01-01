"""Score finished RF-DETR fold models on test splits never used to pick settings: HIT-UAV test and ForestPersonsIR test.

  RFDETR_SIZE=medium IMGSZ=1280 python -m winter.review.heldout RUN_NAME [RUN_NAME...]

Every setting so far was chosen on the six WiSARD sites it is scored on. These two splits were never trained on
(round1 only adds HIT-UAV train+valid and ForestPersonsIR train+val) and never looked at while choosing, so they
give an honest number. Each of the six fold models is scored; the report gives each and their mean.
Output: /mnt/scratch/winter_heldout/<run>.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from winter.review import round1 as R
from winter.review import rfdetr_fold as F

Q = Path(os.environ.get("QRUNS", "/mnt/scratch/winter_q"))
OUT = Path(os.environ.get("HELDOUT_OUT", "/mnt/scratch/winter_heldout"))
SITES = ["Airfield", "Baker", "Carnation", "FHL", "Karen", "MtErie"]
FPIR_TEST_STEP = int(os.environ.get("FPIR_TEST_STEP", 2))


def hituav_test():
    """People only; frames with only cars or bikes stay in as empty frames (false alarms there count)."""
    rows = []
    for im in sorted((R.HITUAV / "images" / "test").glob("*.jpg")):
        lab = R.HITUAV / "labels" / "test" / (im.stem + ".txt")
        boxes = []
        for l in lab.read_text().splitlines() if lab.exists() else []:
            p = l.split()
            if p and p[0] == "0":
                boxes.append([float(v) for v in p[1:5]])  # normalised cx cy w h
        rows.append((str(im), boxes, "yolo"))
    return rows


def fpir_test():
    d = json.load(open(R.FPIR / "annotations" / "annotations" / "test.json"))
    by = {}
    for a in d["annotations"]:
        by.setdefault(a["image_id"], []).append(a["bbox"])
    rows = []
    for im in sorted(d["images"], key=lambda i: i["file_name"]):
        p = R.FPIR / "images" / im["file_name"]
        if p.exists():
            W, H = im["width"], im["height"]
            rows.append((str(p), [[(x + w / 2) / W, (y + h / 2) / H, w / W, h / H] for x, y, w, h in by.get(im["id"], [])], "yolo"))
    return rows[::FPIR_TEST_STEP]


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-12)


def ap(dets, n_gt):
    """VOC-style all-point AP from (confidence, hit) pairs."""
    if not dets or not n_gt:
        return 0.0
    dets.sort(key=lambda d: -d[0])
    hit = np.array([h for _, h in dets], float)
    rec, pre = np.cumsum(hit) / n_gt, np.cumsum(hit) / np.arange(1, len(hit) + 1)
    pre = np.maximum.accumulate(pre[::-1])[::-1]
    return float(np.sum(np.diff(np.r_[0, rec]) * pre))


def evaluate(m, rows, ious=(.3, .5)):
    from PIL import Image
    dets = {t: [] for t in ious}
    n_gt, empty, empty_alert = 0, 0, {}
    for i in range(0, len(rows), 32):
        q = rows[i:i + 32]
        out = m.predict([r[0] for r in q], threshold=.001)
        out = out if isinstance(out, list) else [out]
        for (path, boxes, _), d in zip(q, out):
            W, H = Image.open(path).size
            gt = [[(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H] for cx, cy, w, h in boxes]
            n_gt += len(gt)
            order = d.confidence.argsort()[::-1][:100]
            pr = [(float(d.confidence[j]), d.xyxy[j].tolist()) for j in order]
            if not gt:
                empty += 1
                empty_alert[path] = max([c for c, _ in pr], default=0)
            for t in ious:
                used = set()
                for c, b in pr:
                    best = max(((iou(b, g), k) for k, g in enumerate(gt) if k not in used), default=(0, -1))
                    ok = best[0] >= t
                    if ok:
                        used.add(best[1])
                    dets[t].append((c, ok))
    r = {f"ap{int(t * 100)}": round(ap(dets[t], n_gt), 4) for t in ious}
    r.update(frames=len(rows), people_boxes=n_gt, empty_frames=empty)
    if empty:
        r["empty_frames_with_det_over_0.5"] = sum(v > .5 for v in empty_alert.values())
    return r


def run(name):
    sets = {"hituav_test": hituav_test(), "fpir_test": fpir_test()}
    res = {"run": name, "note": "HIT-UAV test is same-domain for runs trained with EXTRA=hituav; ForestPersonsIR test is unseen unless EXTRA has fpir",
           "folds": {}}
    for site in SITES:
        w = Q / name / site / "train" / "weights" / "best.pt"
        if not w.exists():
            res["folds"][site] = "missing weights"
            continue
        m = F.model(w)
        res["folds"][site] = {k: evaluate(m, v) for k, v in sets.items()}
        print(site, json.dumps(res["folds"][site]), flush=True)
    done = [v for v in res["folds"].values() if isinstance(v, dict)]
    res["mean"] = {k: {m: round(float(np.mean([f[k][m] for f in done])), 4) for m in ("ap30", "ap50")} for k in sets} if done else {}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["mean"]))


if __name__ == "__main__":
    for n in sys.argv[1:]:
        run(n)
