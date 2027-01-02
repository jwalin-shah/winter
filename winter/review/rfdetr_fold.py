"""RF-DETR on the same leave-one-site-out folds as YOLO, scored by the same code.

  python -m winter.review.rfdetr_fold prep|train|score SITE

prep reuses round1.prep (same frames, same extras), then lays the chosen train/val frames out flat, the way RF-DETR's
YOLO reader wants them (one images/ and one labels/ folder per split, label matched by file stem).
train fine-tunes RF-DETR (DINOv2 backbone) for EPOCHS and keeps the final weights.
score predicts every val/test frame at conf 0.001 into preds_{val,test}.json, the format baseline.score reads, then
calls baseline.score so the numbers are comparable with the YOLO runs.
Settings come from the same environment as round1: RFDETR_SIZE (small|medium|large), IMGSZ, EPOCHS, BATCH, SEED.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

from winter.review import round1 as R  # applies folds, decisions, IMGSZ and the other round settings
from winter.clean import baseline as BL
from winter.clean import build as B

SIZE_NAME = os.environ.get("RFDETR_SIZE", "medium")
LIMIT = int(os.environ.get("RFDETR_LIMIT", 0))  # smoke tests only: cap frames per split


def flat(p: str) -> str:
    return p.replace("/", "__").replace(" ", "_")


def layout(site):
    run = BL.RUNS / site
    root = run / "rfd"
    shutil.rmtree(root, ignore_errors=True)
    counts = {}
    for part, split in (("train", "train"), ("val", "valid")):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        lines = [l for l in (run / "data" / f"{part}.txt").read_text().splitlines() if l]
        if LIMIT:
            lines = lines[:: max(1, len(lines) // LIMIT)][:LIMIT]
        seen, missing_labels = set(), 0
        for l in lines:
            im = Path(l)
            lab = Path(str(im).replace("/data/images/", "/data/labels/", 1)).with_suffix(".txt")
            name = flat(str(im.relative_to(run / "data" / "images")))
            assert name not in seen, name
            seen.add(name)
            (root / split / "images" / name).symlink_to(im.resolve())
            if not lab.exists():
                missing_labels += 1
            (root / split / "labels" / name).with_suffix(".txt").write_text(lab.read_text() if lab.exists() else "")
        counts[split] = len(lines)
        counts[f"{split}_missing_label_files"] = missing_labels  # a missing file trains as an empty frame: should be 0
    # RF-DETR's YOLO reader also wants a test split; reuse validation (the real test never goes through RF-DETR training)
    os.symlink(root / "valid", root / "test")
    (root / "data.yaml").write_text(f"path: {root}\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 1\nnames: ['human']\n")
    return counts


def prep(site):
    info = R.prep(site)
    info["rfdetr_layout"] = layout(site)
    info["model"] = f"rfdetr-{SIZE_NAME}"
    (BL.RUNS / site / "prep.json").write_text(json.dumps(info, indent=1))
    return info


def model(weights=None):
    import rfdetr
    cls = {"small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium, "large": rfdetr.RFDETRLarge}[SIZE_NAME]
    kw = {"resolution": BL.SIZE}
    if weights:
        kw["pretrain_weights"] = str(weights)
    return cls(**kw)


def train(site):
    run, t = BL.RUNS / site, time.time()
    out = run / "rfd_out"
    batch = int(os.environ.get("BATCH", 8))
    model().train(dataset_dir=str(run / "rfd"), dataset_file="yolo", output_dir=str(out), epochs=R.EPOCHS, batch_size=batch,
                  grad_accum_steps=max(1, 16 // batch), num_workers=int(os.environ.get("LOADERS", 8)), seed=R.SEED,
                  early_stopping=False, tensorboard=False, progress_bar=False, checkpoint_interval=1000)
    cands = sorted(out.glob("*.pth"), key=lambda p: p.stat().st_mtime)
    last = out / "last_ema.pth"  # final epoch (EMA weights), as with the YOLO runs; checkpoint_best_* are picked on validation
    assert last.exists(), [p.name for p in cands]
    w = run / "train" / "weights"
    w.mkdir(parents=True, exist_ok=True)
    shutil.copy(last, w / "best.pt")  # baseline.score only checks that predictions are newer than this file
    r = {"minutes": round((time.time() - t) / 60, 1), "epochs_run": R.EPOCHS, "model": f"rfdetr-{SIZE_NAME}", "imgsz": BL.SIZE,
         "seed": R.SEED, "scored_weights": last.name, "checkpoints": [p.name for p in cands]}
    (run / "train.json").write_text(json.dumps(r, indent=1))
    return r


def score(site):
    run = BL.RUNS / site
    m = model(run / "train" / "weights" / "best.pt")
    parts = BL.fold(site)
    for part in ("val", "test"):
        rows = parts[part]
        preds = {}
        for i in range(0, len(rows), 32):
            q = rows[i:i + 32]
            dets = m.predict([str(B.SRC / r["path"]) for r in q], threshold=.001)
            dets = dets if isinstance(dets, list) else [dets]
            for r, d in zip(q, dets):
                keep = d.class_id == 0 if d.class_id is not None and len(set(d.class_id.tolist())) > 1 else slice(None)
                xy, cf = d.xyxy[keep], d.confidence[keep]
                order = cf.argsort()[::-1][:100]
                preds[r["path"]] = [[*map(float, xy[j].round(4)), round(float(cf[j]), 4)] for j in order]
        (run / f"preds_{part}.json").write_text(json.dumps(preds))
    return BL.score(site)


if __name__ == "__main__":
    step, site = sys.argv[1], sys.argv[2]
    print(json.dumps({"prep": prep, "train": train, "score": score}[step](site), indent=1)[:2000])
