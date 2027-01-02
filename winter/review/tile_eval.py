"""Inference-time tiling for a trained RF-DETR fold: no retraining.

Result 2027-01-01 (q09 RF-DETR-M, Karen, GRID=2 ZOOM=3): AP50 0.607 -> 0.510; hard flights not helped. The model was
trained at one scale, and enlarged tiles move people off it. Tiling needs training on tiles too.

  SRC_RUN=/mnt/scratch/winter_q/q09_rfdetrM1280_e12 BASELINE_OUT=/mnt/scratch/winter_q/q09_tiled RFDETR_SIZE=medium \
  python -m winter.review.tile_eval SITE

Each frame is predicted whole (at the training resolution) and as a GRID x GRID set of overlapping tiles, each enlarged
by ZOOM, so an 11 px person becomes ~11*ZOOM*model_scale px. Boxes are mapped back, merged by NMS and written as
preds_{val,test}.json into BASELINE_OUT/SITE, then baseline.score runs on them, so numbers compare with every other run.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from winter.review import rfdetr_fold as RF
from winter.clean import baseline as BL
from winter.clean import build as B

SRC = Path(os.environ["SRC_RUN"])
GRID, OVERLAP, ZOOM = int(os.environ.get("GRID", 2)), float(os.environ.get("OVERLAP", .25)), float(os.environ.get("ZOOM", 3))
NMS_IOU = float(os.environ.get("NMS_IOU", .5))


def tiles(w, h):
    tw, th = int(w / (GRID - (GRID - 1) * OVERLAP)), int(h / (GRID - (GRID - 1) * OVERLAP))
    xs = np.linspace(0, w - tw, GRID).astype(int)
    ys = np.linspace(0, h - th, GRID).astype(int)
    return [(x, y, tw, th) for y in ys for x in xs]


def nms(b, iou):
    if not len(b):
        return b
    b = b[b[:, 4].argsort()[::-1]]
    keep = []
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    alive = np.ones(len(b), bool)
    for i in range(len(b)):
        if not alive[i]:
            continue
        keep.append(i)
        xx1, yy1 = np.maximum(b[i, 0], b[:, 0]), np.maximum(b[i, 1], b[:, 1])
        xx2, yy2 = np.minimum(b[i, 2], b[:, 2]), np.minimum(b[i, 3], b[:, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        alive &= inter / (area[i] + area - inter + 1e-9) <= iou
        alive[i] = False
    return b[keep]


def shape_for(tw, th):
    s = lambda v: max(64, int(round(v * ZOOM / 64)) * 64)
    return (s(th), s(tw))  # RF-DETR wants (height, width), multiples of 64


def main(site):
    out = BL.RUNS / site
    (out / "train" / "weights").mkdir(parents=True, exist_ok=True)
    w = out / "train" / "weights" / "best.pt"
    if not w.exists():
        w.symlink_to(SRC / site / "train" / "weights" / "best.pt")
    m = RF.model(SRC / site / "train" / "weights" / "best.pt")
    parts = BL.fold(site)
    for part in ("val", "test"):
        preds = {}
        for r in parts[part]:
            im = Image.open(B.SRC / r["path"]).convert("RGB")
            W, H = im.size
            boxes = []
            whole = m.predict(im, threshold=.001)
            boxes.append(np.c_[whole.xyxy, whole.confidence])
            T = tiles(W, H)
            crops = [im.crop((x, y, x + tw, y + th)) for x, y, tw, th in T]
            dets = m.predict(crops, threshold=.001, shape=shape_for(T[0][2], T[0][3]))
            dets = dets if isinstance(dets, list) else [dets]
            for (x, y, tw, th), d in zip(T, dets):
                if len(d):
                    boxes.append(np.c_[d.xyxy + [x, y, x, y], d.confidence])
            b = nms(np.concatenate(boxes) if boxes else np.zeros((0, 5)), NMS_IOU)[:100]
            preds[r["path"]] = b.round(4).tolist()
        (out / f"preds_{part}.json").write_text(json.dumps(preds))
    return BL.score(site)


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]))[:600])
