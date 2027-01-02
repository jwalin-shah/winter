"""What the detector gets wrong, in plain numbers and pictures.

  python -m winter.review.errors pr RUN        precision/recall table on the WiSARD test sites (each site by its own fold model)
  python -m winter.review.errors gallery RUN   crops of the most confident false alarms and of missed people
  python -m winter.review.errors birdsai RUN   does it call animals people? BIRDSAI thermal drone video (elephants, lions,
                                               giraffes, dogs, and people), never used in training or choosing
Output: /mnt/scratch/winter_errors/<run>_*.json|png
"""
from __future__ import annotations

import csv
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

from winter.review import round1 as R  # noqa: F401  applies the owner's decisions (e.g. Baker IR_2 held out) to the folds
from winter.clean import baseline as BL
from winter.clean import build as B

Q = Path(os.environ.get("QRUNS", "/mnt/scratch/winter_q"))
OUT = Path(os.environ.get("ERR_OUT", "/mnt/scratch/winter_errors"))
BIRDS = Path(os.environ.get("BIRDSAI", "/mnt/scratch/winter_data/birdsai/test_real/TestReal"))
SITES = ["Airfield", "Baker", "Carnation", "FHL", "Karen", "MtErie"]
THRS = [.1, .3, .5, .7, .8, .9, .95]
SPECIES = {-1: "unknown", 0: "human", 1: "elephant", 2: "lion", 3: "giraffe", 4: "dog", 5: "crocodile", 6: "hippo", 7: "zebra", 8: "rhino"}


def deployable(run):
    a = json.load(open(Q / run / "alerts.json"))["sites"]
    return {s: a[s]["deployable"]["threshold"] for s in SITES}


def test_items(run):
    """(site, row, predictions) for every test frame, each site scored by the model that never saw it."""
    for s in SITES:
        preds = json.load(open(Q / run / s / "preds_test.json"))
        for r in BL.fold(s)["test"]:
            yield s, r, preds[r["path"]]


def pr(run):
    BL.MATCH_IOU = .5
    dep = deployable(run)
    rows = list(test_items(run))
    n_people = sum(len(r["boxes"]) for _, r, _ in rows)
    n_empty = sum(not r["boxes"] for _, r, _ in rows)
    flat = []  # (site, conf, hit, empty_frame, path)
    for s, r, p in rows:
        det = sorted(p, key=lambda d: -d[4])
        for d, g in zip(det, BL.match(det, r["boxes"])):
            flat.append((s, d[4], g >= 0, not r["boxes"], r["path"]))

    def at(items, thr, people, empties):
        k = [x for x in items if x[1] >= thr]
        tp = sum(x[2] for x in k)
        return {"threshold": thr, "precision": round(tp / max(1, len(k)), 3), "recall": round(tp / max(1, people), 3),
                "true_boxes": tp, "false_boxes": len(k) - tp, "missed_people_boxes": people - tp,
                "empty_frames_with_a_false_alarm": len({x[4] for x in k if x[3]}), "empty_frames": empties}

    res = {"run": run, "match_iou": .5, "people_boxes": n_people, "frames": len(rows), "empty_frames": n_empty,
           "pooled": [at(flat, t, n_people, n_empty) for t in THRS], "per_site_at_deployable": {}}
    for s in SITES:
        items = [x for x in flat if x[0] == s]
        ppl = sum(len(r["boxes"]) for ss, r, _ in rows if ss == s)
        emp = sum(not r["boxes"] for ss, r, _ in rows if ss == s)
        res["per_site_at_deployable"][s] = at(items, dep[s], ppl, emp)
    write(run, "pr", res)
    return res


def crop(path, box, label, size=112):
    import cv2
    im = cv2.imread(str(B.SRC / path))
    H, W = im.shape[:2]
    cx, cy = int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2)
    h = size // 2
    x0, y0 = min(max(0, cx - h), W - size), min(max(0, cy - h), H - size)
    c = im[y0:y0 + size, x0:x0 + size].copy()
    cv2.rectangle(c, (int(box[0]) - x0, int(box[1]) - y0), (int(box[2]) - x0, int(box[3]) - y0), (0, 0, 255), 1)
    c = cv2.resize(c, (size * 2, size * 2), interpolation=cv2.INTER_NEAREST)
    cv2.putText(c, label, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 255, 255), 1)
    return c


def sheet(tiles, cols=6):
    import cv2
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return cv2.vconcat([cv2.hconcat(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def gallery(run, n=30):
    import cv2
    BL.MATCH_IOU = .3  # a box slightly off a real person is not a false alarm for this purpose
    dep = deployable(run)
    fa, miss = [], []
    for s, r, p in test_items(run):
        det = sorted(p, key=lambda d: -d[4])
        m = BL.match(det, r["boxes"])
        fa += [(d[4], s, r["path"], d) for d, g in zip(det, m) if g < 0 and d[4] >= dep[s]]
        hit = {g for d, g in zip(det, m) if g >= 0 and d[4] >= dep[s]}
        miss += [(s, r["path"], b) for j, b in enumerate(r["boxes"]) if j not in hit]
    fa.sort(key=lambda x: -x[0])
    random.Random(0).shuffle(miss)
    OUT.mkdir(parents=True, exist_ok=True)
    top = fa[:n]
    cv2.imwrite(str(OUT / f"{run}_false_alarms.png"), sheet([crop(p, d, f"{s} {c:.2f}") for c, s, p, d in top]))
    cv2.imwrite(str(OUT / f"{run}_missed.png"), sheet([crop(p, b, f"{s} {int(b[2] - b[0])}x{int(b[3] - b[1])}px") for s, p, b in miss[:n]]))
    size = [max(b[2] - b[0], b[3] - b[1]) for _, _, b in miss]
    res = {"false_alarms_at_deployable": len(fa), "by_site": {s: sum(x[1] == s for x in fa) for s in SITES},
           "false_alarm_paths_top": [[round(c, 3), p] for c, _, p, _ in top],
           "missed_people_boxes": len(miss), "missed_box_size_px_median": round(float(np.median(size)), 1) if size else None}
    write(run, "gallery", res)
    return res


def birdsai(run, site="Airfield", step=10):
    """One fold model (it never saw BIRDSAI). Detections over a threshold are sorted into: on a person, on an animal
    (of which species), or on nothing labelled. Boxes are tiny, so 'on' means the detection centre lies inside the
    labelled box grown by 4 px, or IoU >= 0.1."""
    from PIL import Image
    from winter.review import rfdetr_fold as F
    m = F.model(Q / run / site / "train" / "weights" / "best.pt")
    frames = []
    for ann in sorted((BIRDS / "annotations").glob("*.csv")):
        seq = ann.stem
        lab = {}
        for row in csv.reader(open(ann)):
            f, _, x, y, w, h, cls, sp = map(int, row[:8])
            lab.setdefault(f, []).append((x, y, x + w, y + h, SPECIES.get(sp, str(sp))))
        ims = sorted((BIRDS / "images" / seq).glob("*.jpg"))
        for im in ims[::step]:
            frames.append((im, lab.get(int(im.stem.split("_")[-1]), [])))
    counts = {t: {"on_person": 0, "on_animal": 0, "on_nothing": 0, "animal_species": {}} for t in (.5, .7, .9)}
    people = animals = 0
    found = {t: 0 for t in (.5, .7, .9)}
    examples = []
    for i in range(0, len(frames), 32):
        q = frames[i:i + 32]
        out = m.predict([str(f) for f, _ in q], threshold=.3)
        out = out if isinstance(out, list) else [out]
        for (f, labs), d in zip(q, out):
            people += sum(l[4] == "human" for l in labs)
            animals += sum(l[4] != "human" for l in labs)
            got = {t: set() for t in found}
            for b, c in zip(d.xyxy.tolist(), d.confidence.tolist()):
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                on = [j for j, l in enumerate(labs) if (l[0] - 4 <= cx <= l[2] + 4 and l[1] - 4 <= cy <= l[3] + 4) or B.iou(b, l[:4]) >= .1]
                kind = labs[on[0]][4] if on else None
                for t in counts:
                    if c < t:
                        continue
                    if kind == "human":
                        counts[t]["on_person"] += 1
                        got[t].add(on[0])
                    elif kind:
                        counts[t]["on_animal"] += 1
                        counts[t]["animal_species"][kind] = counts[t]["animal_species"].get(kind, 0) + 1
                    else:
                        counts[t]["on_nothing"] += 1
                if kind and kind != "human" and c >= .5 and len(examples) < 30:
                    examples.append((str(f), b, f"{kind} {c:.2f}"))
            for t in found:
                found[t] += len(got[t])
    res = {"run": run, "fold_model": site, "frames": len(frames), "labelled_people": people, "labelled_animals": animals,
           "detections": counts, "people_found_share": {t: round(found[t] / max(1, people), 3) for t in found}}
    if examples:
        import cv2
        tiles = []
        for f, b, lab in examples:
            im = cv2.imread(f)
            H, W = im.shape[:2]
            cx, cy, h = int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2), 48
            x0, y0 = min(max(0, cx - h), W - 2 * h), min(max(0, cy - h), H - 2 * h)
            c = im[y0:y0 + 2 * h, x0:x0 + 2 * h].copy()
            cv2.rectangle(c, (int(b[0]) - x0, int(b[1]) - y0), (int(b[2]) - x0, int(b[3]) - y0), (0, 0, 255), 1)
            c = cv2.resize(c, (224, 224), interpolation=cv2.INTER_NEAREST)
            cv2.putText(c, lab, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 255, 255), 1)
            tiles.append(c)
        cv2.imwrite(str(OUT / f"{run}_birdsai_animals_called_people.png"), sheet(tiles))
    write(run, "birdsai", res)
    return res


def write(run, kind, res):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{run}_{kind}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res)[:3000], flush=True)



def latency(run, site="Airfield", n=60):
    """Seconds per frame on this GPU: one frame at a time (what a live drone feed needs) and in batches of 32."""
    import time
    import torch
    from winter.review import rfdetr_fold as F
    m = F.model(Q / run / site / "train" / "weights" / "best.pt")
    paths = [str(B.SRC / r["path"]) for r in BL.fold(site)["test"][:n]]
    from PIL import Image
    ims = [Image.open(p).convert("RGB") for p in paths]  # decode outside the timer
    m.predict(ims[:2], threshold=.3)
    res = {"gpu": torch.cuda.get_device_name(0), "imgsz": BL.SIZE, "frame_size": list(ims[0].size)}
    for bs in (1, 32):
        torch.cuda.synchronize()
        t = time.time()
        for i in range(0, n, bs):
            m.predict(ims[i:i + bs], threshold=.3)
        torch.cuda.synchronize()
        res[f"ms_per_frame_batch{bs}"] = round((time.time() - t) / n * 1000, 1)
    write(run, "latency", res)
    return res


if __name__ == "__main__":
    {"pr": pr, "gallery": gallery, "birdsai": birdsai, "latency": latency}[sys.argv[1]](sys.argv[2])
