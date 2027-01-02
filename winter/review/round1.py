"""Round 1: retrain the six leave-one-site-out folds with corrected labels.

  VARIANT=a BASELINE_OUT=/mnt/scratch/winter_round1a ROTATE_VAL=1 python -m winter.review.round1 prep|train|score SITE

a: same detector and settings as Round 0, plus review decisions (Baker Enterprise IR_2 is unlabelled, not empty)
   and a rotating validation site. Measures what the label fix and fairer validation alone are worth.
b: a, plus three changes aimed at false alarms:
   * frames inside persistent unlabelled detections (suspect tracks of 3+ frames, possibly people nobody labelled)
     are left out of training and validation, never taught as "nobody here". Test frames are never changed;
   * flickering unlabelled detections (suspect tracks under 3 frames, found by the model that never saw that site)
     mark hard empty frames, added to training on top of the usual empty sample;
   * hot/cold inversion of a third of training images (people can be darker than sun-warmed rock), and a wider
     brightness range.
"""
from __future__ import annotations

import json
import os
import shutil
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from winter.review import folds  # noqa: F401  applies decisions.json and the rotated validation sites
from winter.clean import baseline as BL

VARIANT = os.environ.get("VARIANT", "a")
REVIEW = Path(os.environ.get("REVIEW_OUT", "/mnt/scratch/winter_review_v1"))
INVERT_SHARE, HSV_V = 1 / 3, .6
# Round 2+: input size, fixed epochs (no early stopping on one validation site) and scoring the final weights.
BL.SIZE = int(os.environ.get("IMGSZ", BL.SIZE))
BL.MODEL = os.environ.get("MODEL", BL.MODEL)
EXTRA = [x for x in os.environ.get("EXTRA", "").split(",") if x]  # extra training datasets, e.g. hituav
HITUAV = Path(os.environ.get("HITUAV", "/mnt/scratch/winter_data/hit_uav/data"))
FPIR = Path(os.environ.get("FPIR", "/mnt/scratch/winter_data/forestpersons_ir"))
FPIR_STEP = int(os.environ.get("FPIR_STEP", 5))
EPOCHS, PATIENCE, SEED = int(os.environ.get("EPOCHS", 60)), int(os.environ.get("PATIENCE", 15)), int(os.environ.get("SEED", 0))
FINAL_WEIGHTS = os.environ.get("SCORE_WEIGHTS") == "last"


def suspects():
    return [json.loads(l) for l in open(REVIEW / "suspects.jsonl")]


if VARIANT == "b":
    S = suspects()
    UNSURE = {p for t in S if t["frames"] >= 3 for p in t["paths"]}
    HARD = {p for t in S if t["frames"] < 3 for p in t["paths"]} - UNSURE
    _fold = BL.fold

    def fold_b(site):
        parts = _fold(site)
        for k in ("train", "val"):
            parts[k] = [r for r in parts[k] if not (r["status"] == "empty" and r["path"] in UNSURE)]
        return parts

    BL.fold = fold_b
    _choose = BL.choose

    def choose_b(rows, track_of, skip=()):
        person, empty = _choose(rows, track_of, skip)
        have = set(empty)
        hard = sorted(r["path"] for r in rows if r["status"] == "empty" and r["path"] in HARD and r["path"] not in have)
        return person, sorted(empty + hard[: len(person) // 2])

    BL.choose = choose_b


def invert(site, seed=0):
    """Add inverted copies of a share of the training images, with the same labels."""
    data = BL.RUNS / site / "data"
    names = (data / "train.txt").read_text().splitlines()  # file names contain spaces
    rng = random.Random(seed)
    extra = []
    for n in rng.sample(names, int(len(names) * INVERT_SHARE)):
        src = Path(n)
        rel = src.relative_to(data / "images")
        dst = data / "images" / "INV" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), 255 - cv2.imread(str(src)))
        lab = (data / "labels" / rel).with_suffix(".txt")
        out = (data / "labels" / "INV" / rel).with_suffix(".txt")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(lab.read_text())
        extra.append(str(dst))
    (data / "train.txt").write_text("\n".join(names + extra) + "\n")
    return len(extra)


def add_hituav(site):
    """HIT-UAV train+valid (never its test split), people only; frames with only cars or bikes stay as negatives."""
    data = BL.RUNS / site / "data"
    names, n_person = [], 0
    for part in ("train", "valid"):
        for im in sorted((HITUAV / "images" / part).glob("*.jpg")):
            lab = HITUAV / "labels" / part / (im.stem + ".txt")
            keep = [l for l in (lab.read_text().splitlines() if lab.exists() else []) if l.split() and l.split()[0] == "0"]
            dst = data / "images" / "EXTRA" / "hituav" / part / im.name
            out = (data / "labels" / "EXTRA" / "hituav" / part / im.name).with_suffix(".txt")
            dst.parent.mkdir(parents=True, exist_ok=True)
            out.parent.mkdir(parents=True, exist_ok=True)
            if not dst.is_symlink():
                dst.symlink_to(im)
            out.write_text("".join(l + "\n" for l in keep))
            n_person += bool(keep)
            names.append(str(dst))
    t = data / "train.txt"
    t.write_text(t.read_text() + "\n".join(names) + "\n")
    return {"hituav_images": len(names), "hituav_with_people": n_person}


def add_forestpersons(site):
    """ForestPersonsIR train+val (never its test split): thermal people in forest, labelled by pose and visibility
    (100/70/40/20% visible). Every FPIR_STEP-th frame of the sequences on disk; all poses become one class."""
    data = BL.RUNS / site / "data"
    names, boxes = [], 0
    for part in ("train", "val"):
        d = json.load(open(FPIR / "annotations" / "annotations" / f"{part}.json"))
        by_img = {}
        for a in d["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a["bbox"])
        for im in sorted(d["images"], key=lambda i: i["file_name"])[::FPIR_STEP]:
            src = FPIR / "images" / im["file_name"]
            if not src.exists():
                continue
            dst = data / "images" / "EXTRA" / "fpir" / im["file_name"]
            out = (data / "labels" / "EXTRA" / "fpir" / im["file_name"]).with_suffix(".txt")
            dst.parent.mkdir(parents=True, exist_ok=True)
            out.parent.mkdir(parents=True, exist_ok=True)
            if not dst.is_symlink():
                dst.symlink_to(src)
            W, H = im["width"], im["height"]
            bb = by_img.get(im["id"], [])
            out.write_text("".join(f"0 {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}\n" for x, y, w, h in bb))
            boxes += len(bb)
            names.append(str(dst))
    t = data / "train.txt"
    t.write_text(t.read_text() + "\n".join(names) + "\n")
    return {"fpir_images": len(names), "fpir_boxes": boxes}


TILE_GRID, TILE_OVERLAP, TILE_SHARE = int(os.environ.get("TILE_GRID", 2)), .25, float(os.environ.get("TILE_SHARE", .5))


def _tile_one(args):
    """Crop one training frame into overlapping tiles; keep boxes at least half inside a tile, clipped to it."""
    src, lab, dst_dir, lab_dir = args
    im = cv2.imread(src)
    if im is None:
        return []
    H, W = im.shape[:2]
    tw, th = int(W / (TILE_GRID - (TILE_GRID - 1) * TILE_OVERLAP)), int(H / (TILE_GRID - (TILE_GRID - 1) * TILE_OVERLAP))
    boxes = []
    for l in (Path(lab).read_text().splitlines() if Path(lab).exists() else []):
        c, x, y, w, h = map(float, l.split())
        boxes.append(((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H))
    out = []
    stem = Path(src).stem.replace(" ", "_")
    for k, (x0, y0) in enumerate((x, y) for y in np.linspace(0, H - th, TILE_GRID).astype(int) for x in np.linspace(0, W - tw, TILE_GRID).astype(int)):
        keep = []
        for a, b, c, d in boxes:
            ia = max(0, min(c, x0 + tw) - max(a, x0)) * max(0, min(d, y0 + th) - max(b, y0))
            if ia >= .5 * (c - a) * (d - b):
                a, b, c, d = max(a, x0) - x0, max(b, y0) - y0, min(c, x0 + tw) - x0, min(d, y0 + th) - y0
                keep.append(f"0 {(a + c) / 2 / tw:.6f} {(b + d) / 2 / th:.6f} {(c - a) / tw:.6f} {(d - b) / th:.6f}\n")
        name = f"{stem}__t{k}"
        cv2.imwrite(str(Path(dst_dir) / f"{name}.jpg"), im[y0:y0 + th, x0:x0 + tw], [cv2.IMWRITE_JPEG_QUALITY, 95])
        (Path(lab_dir) / f"{name}.txt").write_text("".join(keep))
        out.append(str(Path(dst_dir) / f"{name}.jpg"))
    return out


def add_tiles(site):
    """TILES=1: a random TILE_SHARE of WiSARD training frames also enter as TILE_GRID x TILE_GRID crops."""
    from concurrent.futures import ProcessPoolExecutor
    data = BL.RUNS / site / "data"
    t = data / "train.txt"
    own = [l for l in t.read_text().splitlines() if l and "/EXTRA/" not in l and "/INV/" not in l]
    random.Random(0).shuffle(own)
    pick = own[: int(len(own) * TILE_SHARE)]
    jobs = []
    for l in pick:
        rel = Path(l).relative_to(data / "images")
        dst = data / "images" / "TILES" / rel.parent
        lab = data / "labels" / "TILES" / rel.parent
        dst.mkdir(parents=True, exist_ok=True)
        lab.mkdir(parents=True, exist_ok=True)
        jobs.append((str(Path(l).resolve()), str((data / "labels" / rel).with_suffix(".txt")), str(dst), str(lab)))
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        names = [n for r in ex.map(_tile_one, jobs, chunksize=32) for n in r]
    t.write_text(t.read_text() + "\n".join(names) + "\n")
    return {"tiled_frames": len(pick), "tiles": len(names)}


def prep(site):
    info = BL.prep(site)
    if os.environ.get("TILES") == "1":
        info.update(add_tiles(site))
    if "fpir" in EXTRA:
        info.update(add_forestpersons(site))
    if "hituav" in EXTRA:
        info.update(add_hituav(site))
    if VARIANT == "b" or os.environ.get("INVERT") == "1":
        info["inverted_copies"] = invert(site)
    if VARIANT == "b":
        info["hard_empty_available"] = len(HARD)
    info["model"], info["imgsz"], info["extra"] = BL.MODEL, BL.SIZE, EXTRA
    info["variant"], info["val_site"] = VARIANT, folds.VAL[site] if os.environ.get("ROTATE_VAL") == "1" else "released split"
    (BL.RUNS / site / "prep.json").write_text(json.dumps(info, indent=1))
    return info


def train(site, epochs=None):
    from ultralytics import YOLO
    import shutil
    t = time.time()
    YOLO(BL.MODEL).train(data=str(BL.RUNS / site / "data.yaml"), epochs=epochs or EPOCHS, patience=PATIENCE, imgsz=BL.SIZE, batch=int(os.environ.get("BATCH", 32)),
                         workers=int(os.environ.get("LOADERS", 16)), cache=os.environ.get("CACHE", "ram") if os.environ.get("CACHE") != "none" else False, device=0, seed=SEED, hsv_h=0, hsv_s=0,
                         hsv_v=HSV_V if VARIANT == "b" else .4, project=str(BL.RUNS / site), name="train", exist_ok=True, plots=False)
    n = sum(1 for _ in open(BL.RUNS / site / "train" / "results.csv")) - 1
    w = BL.RUNS / site / "train" / "weights"
    if FINAL_WEIGHTS:  # BL.score reads best.pt; keep the validation pick as best_val.pt and score the final epoch
        shutil.move(w / "best.pt", w / "best_val.pt")
        shutil.copy(w / "last.pt", w / "best.pt")
    r = {"minutes": round((time.time() - t) / 60, 1), "epochs_run": n, "variant": VARIANT, "imgsz": BL.SIZE, "seed": SEED,
         "scored_weights": "last" if FINAL_WEIGHTS else "best on validation"}
    (BL.RUNS / site / "train.json").write_text(json.dumps(r))
    return r


if __name__ == "__main__":
    step, site = sys.argv[1], sys.argv[2]
    if BL.MODEL.startswith("rfdetr"):  # MODEL=rfdetr-medium etc.: same fold, RF-DETR adapter, its own dependencies
        os.environ["RFDETR_SIZE"] = BL.MODEL.split("-", 1)[1]
        uv = shutil.which("uv") or "/root/.local/bin/uv"
        os.execv(uv, [uv, "run", "--no-project", "--with", "rfdetr[train,loggers]", "--with", "ultralytics", "--with", "numpy",
                      "--with", "opencv-python-headless", "--with", "pillow", "python3", "-m", "winter.review.rfdetr_fold", step, site])
    print(json.dumps({"prep": prep, "train": train, "score": BL.score}[step](site)))
