"""Stage A of the label review: suspects from each held-out model, linked into tracks, checked against RGB labels. CPU only.

  python -m winter.review.suspects          writes suspects.jsonl and suspects_report.json under REVIEW_OUT

A suspect is a detection at or above the fold's "deployable" threshold (half the validation site's people
found) that overlaps no label by 0.3 or more. Only the model that never trained on a site judges that site,
so the model has not been taught that site's empty labels.

Suspects are linked into tracks with the build's camera-motion tracker: one unlabelled person seen in 200
frames is one decision, not 200.

Independent evidence used here: the RGB camera's labels, drawn by people separately from the thermal labels.
A thermal suspect with an RGB-labelled person at the projected spot in the paired frame is a likely missed
thermal label. No RGB box there is weak evidence only: trees often hide people from RGB but not from thermal.
"""
from __future__ import annotations

import collections as C
import json
import os
from pathlib import Path

import numpy as np

from winter.clean import baseline as BL
from winter.clean import build as B

OUT = Path(os.environ.get("REVIEW_OUT", "/mnt/scratch/winter_review_v1"))
MATCH, NEAR_PX = .3, 25.0  # NEAR_PX: RGB->thermal mapping error is 2-10 px median, about 20 px at the 90th percentile
MIN_FRAMES = 3


def threshold(site):
    run = BL.RUNS / site
    parts, tr = BL.fold(site), BL.tracks()
    V = BL.table(parts["val"], json.loads((run / "preds_val.json").read_text()), tr)
    total, hit = sum(V["size"].values()), 0
    for d in V["det"]:
        hit += d[1]
        if hit / total >= .5:
            return d[0]
    return .001


def inside(d, boxes, pad=.25):
    """Detection centre inside a (padded) labelled box: a part or a second box on a labelled person, not a missed one."""
    cx, cy = (d[0] + d[2]) / 2, (d[1] + d[3]) / 2
    for g in boxes:
        w, h = (g[2] - g[0]) * pad, (g[3] - g[1]) * pad
        if g[0] - w <= cx <= g[2] + w and g[1] - h <= cy <= g[3] + h:
            return True
    return False


def unmatched(site, thr):
    """{path: [box + conf]} of confident detections that touch no label and do not sit on a labelled person."""
    preds = json.loads((BL.RUNS / site / "preds_test.json").read_text())
    out = {}
    for r in BL.fold(site)["test"]:
        det = sorted((d for d in preds.get(r["path"], []) if d[4] >= thr), key=lambda d: -d[4])
        free = [d for d in det if max((B.iou(d, g) for g in r["boxes"]), default=0) < MATCH and not inside(d, r["boxes"])]
        if free:
            out[r["path"]] = free
    return out


def mappings():
    """flight-specific RGB->thermal affine where it was fitted, else the common one."""
    rep = json.load(open(B.OUT / "projection_report.json"))
    common, _ = B.common_mapping()
    own = {f: np.array(v["matrix"]) for f, v in rep.items() if v["matrix"]}
    return own, common


def to_rgb(m, box):
    """Thermal box centre (640x512 px) -> normalised RGB centre, by inverting the RGB->thermal mapping."""
    A, t = m[:, :2], m[:, 2]
    c = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    v = np.linalg.solve(A, c - t)
    return v / np.array([640, 512])


def rgb_support(m, box, vis):
    """Distance in thermal pixels from the suspect to the nearest RGB-labelled person, projected into thermal."""
    if not vis["boxes"]:
        return None
    q = np.c_[B.centres(vis) * np.array([640, 512]), np.ones(len(vis["boxes"]))] @ m.T
    c = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    return float(np.hypot(*(q - c).T).min())


def run():
    rows = {r["path"]: r for r in B.load()}
    motion = json.load(open(B.OUT / "motion.json"))
    pair = {l["ir"]: l for l in map(json.loads, open(B.OUT / "pairs.jsonl"))}
    own, common = mappings()
    sites = sorted(p.parent.name for p in BL.RUNS.glob("*/preds_test.json"))
    all_tracks, report = [], {}
    for site in sites:
        thr = threshold(site)
        U = unmatched(site, thr)
        F = C.defaultdict(list)
        for p, ds in U.items():
            r = rows[p]
            F[r["flight"]].append({**r, "boxes": [d[:4] for d in ds], "conf": [d[4] for d in ds]})
        n_site = 0
        for flight, q in sorted(F.items()):
            shift = {n: (dx, dy) for n, _, dx, dy, rr in motion.get(flight, []) if rr > .1}
            byp = {r["path"]: r for r in q}
            T = C.defaultdict(list)
            for path, j, t in B.link_tracks(q, shift):
                T[t].append((byp[path], j))
            for t, items in T.items():
                items.sort(key=lambda x: x[0]["frame"])
                frames = [r["frame"] for r, _ in items]
                conf = [r["conf"][j] for r, j in items]
                sup, paired = [], 0
                for r, j in items:
                    l = pair.get(r["path"])
                    if not l or l["vis"] not in rows or rows[l["vis"]]["status"] == "unlabelled":
                        continue
                    paired += 1
                    m = own.get(l["vis_flight"], common)
                    d = rgb_support(m, r["boxes"][j], rows[l["vis"]])
                    sup.append(d is not None and d <= NEAR_PX)
                rec = {"id": f"{flight}#s{t}", "site": site, "flight": flight, "threshold": round(thr, 4), "frames": len(items),
                       "first": frames[0], "last": frames[-1], "persistence": round(len(items) / (frames[-1] - frames[0] + 1), 3),
                       "conf_max": round(max(conf), 3), "conf_mean": round(float(np.mean(conf)), 3),
                       "size_px": round(float(np.median([max(r["boxes"][j][2] - r["boxes"][j][0], r["boxes"][j][3] - r["boxes"][j][1]) for r, j in items])), 1),
                       "on_empty_frames": sum(r["status"] == "empty" for r, _ in items),
                       "rgb_paired_frames": paired, "rgb_label_support_frames": sum(sup),
                       "paths": [r["path"] for r, _ in items],
                       "examples": [{"path": r["path"], "box": [round(v, 1) for v in r["boxes"][j]], "conf": round(r["conf"][j], 3)}
                                    for r, j in [items[int(i)] for i in np.linspace(0, len(items) - 1, min(5, len(items)))]]}
                all_tracks.append(rec)
                n_site += 1
        mine = [x for x in all_tracks if x["site"] == site]
        big = [x for x in mine if x["frames"] >= MIN_FRAMES]
        report[site] = {"threshold": round(thr, 4), "suspect_detections": sum(len(v) for v in U.values()), "suspect_tracks": len(mine),
                        f"tracks_{MIN_FRAMES}plus_frames": len(big), "frames_in_those": sum(x["frames"] for x in big),
                        "with_rgb_pairs": sum(x["rgb_paired_frames"] > 0 for x in big),
                        "rgb_label_supported": sum(x["rgb_label_support_frames"] >= 2 for x in big),
                        "on_empty_frames": sum(x["on_empty_frames"] for x in big)}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "suspects.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in sorted(all_tracks, key=lambda x: (-x["frames"], x["id"])))
    (OUT / "suspects_report.json").write_text(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
