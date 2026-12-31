"""WiSARD clean-data build. Reads the extracted archive read-only; writes only to OUT.

Stages (run in order; each caches its own output):
  manifest  sensor/site/flight/frame number from the folder name, labels, exact duplicates
  motion    per-frame motion + consecutive-frame shift, and a per-flight static-overlay mask
  pairs     RGB<->thermal lag from motion, checked per segment, joined on frame number
  labels    label problems: duplicates, tiny, out of frame, track gaps, sensor disagreement
  project   RGB->thermal mapping fitted on flights labelled in both, scored on held-out flights
  propose   suggested thermal boxes for unlabelled flights, tested for real heat at the spot
  tracks    one number per continuous appearance of a person (not an identity)
  splits    leave-one-site-out folds with the locked site kept apart
  sheets    contact sheets for human review
Hannegan is the locked final test: it is never used to fit, propose or mine anything.
"""
from __future__ import annotations

import collections as C
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import cv2
import numpy as np

cv2.setNumThreads(1)
SRC = Path(os.environ.get("WISARD_SRC", "/mnt/scratch/winter_data/wisard/extracted"))
OUT = Path(os.environ.get("CLEAN_OUT", "/mnt/scratch/winter_clean_v1"))
WORKERS = int(os.environ.get("CLEAN_WORKERS", "14"))
LOCKED_SITES = {"Hannegan"}
# Empty label files that do not mean "nobody here"; checked by eye 2026-12-31. flight: first bad frame.
# 0404: labels stop at frame 215 while up to five people stay in view for the remaining 1,201 frames.
# 0135: a person stands in the open in frames marked empty, so none of its empty frames can be trusted.
FALSE_EMPTY = {"210924_FHL_Enterprise_IR_0404": 216, "210924_FHL_Enterprise_IR_0135": 0,
               "210924_FHL_Enterprise_VIS_0407": 869,  # labels stop with two people on the rocks
               "210924_FHL_Enterprise_VIS_0134": 0}  # same standing person as 0135
FOLDER = re.compile(r"^(\d{6})_([A-Za-z]+)_(.+?)_(IR|VIS)(?:_(\w+))?$")


def parse_folder(name):
    m = FOLDER.match(name)
    if not m:
        raise ValueError(f"unrecognised flight folder: {name}")
    date, site, camera, sensor, clip = m.groups()
    return {"date": date, "site": site, "camera": camera, "sensor": sensor, "clip": clip or ""}


def frame_number(filename):
    """Last run of digits in the stem; the names hold recording times earlier on."""
    return int(re.findall(r"\d+", Path(filename).stem)[-1])


def pair_folder(name):
    """DJI Enterprise writes RGB as clip N and thermal as clip N+1. Baker 2022 was renamed to 1/1."""
    p = parse_folder(name)
    if p["sensor"] != "VIS" or p["camera"] != "Enterprise":
        return None
    clip = p["clip"] if len(p["clip"]) < 3 else f"{int(p['clip']) + 1:0{len(p['clip'])}d}"
    return f"{p['date']}_{p['site']}_{p['camera']}_IR_{clip}"


def read_labels(txt, w, h):
    """(status, boxes, problems). A missing file is unlabelled, never empty."""
    if not txt.exists():
        return "unlabelled", [], []
    boxes, seen, bad = [], set(), []
    for line in txt.read_text().splitlines():
        v = line.split()
        if not v:
            continue
        if len(v) < 5:
            bad.append("malformed")
            continue
        if int(float(v[0])) != 0:
            bad.append(f"class_{v[0]}")
            continue
        xc, yc, bw, bh = (float(x) for x in v[1:5])
        b = [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h]
        if min(b) < -1 or b[2] > w + 1 or b[3] > h + 1:
            bad.append("out_of_frame")
        b = [round(max(0, b[0]), 1), round(max(0, b[1]), 1), round(min(w, b[2]), 1), round(min(h, b[3]), 1)]
        if b[2] - b[0] <= 0 or b[3] - b[1] <= 0:
            bad.append("zero_size")
            continue
        if tuple(b) in seen:
            bad.append("duplicate_box")
            continue
        seen.add(tuple(b))
        if min(b[2] - b[0], b[3] - b[1]) < 4:
            bad.append("under_4px")
        boxes.append(b)
    return ("person" if boxes else "empty"), boxes, bad


def _rec(p):
    p = Path(p)
    im = cv2.imread(str(p), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    raw = p.read_bytes()
    from PIL import Image
    with Image.open(p) as i:
        w, h = i.size
    st, boxes, bad = read_labels(p.with_suffix(".txt"), w, h)
    f = parse_folder(p.parent.name)
    return {"path": f"{p.parent.name}/{p.name}", "flight": p.parent.name, "frame": frame_number(p.name), **f,
            "w": w, "h": h, "status": st, "boxes": boxes, "problems": bad, "readable": im is not None,
            "sha256": hashlib.sha256(raw).hexdigest(), "locked": f["site"] in LOCKED_SITES}


def trust(r):
    """The manifest keeps the released labels; this turns known false empties into unlabelled frames."""
    if r["status"] == "empty" and r["frame"] >= FALSE_EMPTY.get(r["flight"], float("inf")):
        r["status"] = "unlabelled"
    return r


def load():
    return [trust(json.loads(l)) for l in open(OUT / "manifest.jsonl")]


def by_flight(rows):
    d = C.defaultdict(list)
    for r in rows:
        d[r["flight"]].append(r)
    return {k: sorted(v, key=lambda r: r["frame"]) for k, v in sorted(d.items())}


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=1))


def s_manifest(ex):
    files = [str(p) for p in SRC.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    rows = sorted(ex.map(_rec, files, chunksize=64), key=lambda r: (r["flight"], r["frame"]))
    clash = [k for k, n in C.Counter((r["flight"], r["frame"]) for r in rows).items() if n > 1]
    first = {}
    for r in rows:
        r["duplicate_of"] = first.get(r["sha256"])
        first.setdefault(r["sha256"], r["path"])
    with open(OUT / "manifest.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return {"images": len(rows), "unreadable": sum(not r["readable"] for r in rows), "frame_number_clashes": len(clash),
            "exact_duplicates": sum(bool(r["duplicate_of"]) for r in rows),
            "status": {s: dict(C.Counter(r["status"] for r in rows if r["sensor"] == s)) for s in ("IR", "VIS")},
            "problems": dict(C.Counter(p for r in rows for p in r["problems"]))}


def _small(path):
    g = cv2.imread(str(SRC / path), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    h, w = g.shape
    return cv2.resize(g[int(.08 * h):int(.9 * h)], (160, 120), interpolation=cv2.INTER_AREA).astype(np.float32)


def _motion(chunk):
    out, prev, pn = [], None, None
    win = cv2.createHanningWindow((160, 120), cv2.CV_32F)
    for path, n in chunk:
        g = _small(path)
        g = (g - g.mean()) / (g.std() + 3)
        if prev is not None and n == pn + 1:
            (dx, dy), r = cv2.phaseCorrelate(prev, g, win)
            out.append((n, float(np.abs(g - prev).mean()), dx / 160, dy / 120, r))
        prev, pn = g, n
    return out


def _overlay(args):
    """Pixels that never change across a moving flight are burnt-in graphics, not scene."""
    flight, paths = args
    st = np.stack([cv2.imread(str(SRC / p), cv2.IMREAD_GRAYSCALE) for p in paths]).astype(np.float32)
    ref = np.abs(np.diff(st, axis=0)).mean(0)
    mask = (ref < max(1.5, .12 * float(np.median(ref)))).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cv2.imwrite(str(OUT / "overlay" / f"{flight}.png"), mask * 255)
    ys, _ = np.nonzero(mask)
    return flight, {"share": round(float(mask.mean()), 5), "first_row": int(np.percentile(ys, 2)) if len(ys) else None,
                    "median_change": round(float(np.median(ref)), 2)}


def s_motion(ex):
    (OUT / "overlay").mkdir(exist_ok=True)
    F = by_flight(load())
    jobs, keys = [], []
    for f, q in F.items():
        s = [(r["path"], r["frame"]) for r in q]
        for i in range(0, len(s), 150):
            jobs.append(s[max(0, i - 1):i + 150])
            keys.append(f)
    M = C.defaultdict(list)
    for k, o in zip(keys, ex.map(_motion, jobs)):
        M[k] += o
    dump("motion.json", M)
    ov = [(f, [q[int(i)]["path"] for i in np.linspace(0, len(q) - 1, 24)]) for f, q in F.items() if q[0]["sensor"] == "IR"]
    res = dict(ex.map(_overlay, ov))
    dump("overlay.json", res)
    return {"flights": len(M), "ir_overlay_share_median": float(np.median([v["share"] for v in res.values()]))}


def series(m):
    n = np.array([x[0] for x in m])
    y = np.log(np.array([x[1] for x in m]) + 1e-3)
    k = np.ones(31) / 31
    return n, y - np.convolve(np.pad(y, 15, "edge"), k, "valid")


def corr_at(a, b, lag):
    """lag L means RGB frame n shows the same instant as thermal frame n+L."""
    _, i, j = np.intersect1d(a[0] + lag, b[0], return_indices=True)
    return (float(np.corrcoef(a[1][i], b[1][j])[0, 1]), len(i)) if len(i) > 60 else (-1.0, len(i))


def best_lag(a, b, span=30):
    s = [(corr_at(a, b, l)[0], l) for l in range(-span, span + 1)]
    top = max(s)
    second = max((c for c, l in s if abs(l - top[1]) > 2), default=-1)
    return top[1], top[0], second


def segment_lags(a, b, lag, width=200, step=100):
    """The two recordings drift by a frame or two, so estimate the lag along the flight.

    Keeps (middle frame, lag, r) for windows with a clear match within 3 frames of the whole-flight lag."""
    out = []
    lo, hi = int(a[0].min()), int(a[0].max())
    for s in range(lo, max(lo + 1, hi - width + step), step):
        k = (a[0] >= s) & (a[0] < s + width)
        if k.sum() < 80:
            continue
        r, l = max((corr_at((a[0][k], a[1][k]), b, x)[0], x) for x in range(lag - 3, lag + 4))
        if r >= .4:
            out.append((s + width // 2, l, round(r, 2)))
    return out


def s_pairs(ex):
    M = json.load(open(OUT / "motion.json"))
    F = by_flight(load())
    rep, links = {}, []
    for v in F:
        i = pair_folder(v)
        if not i or i not in F:
            continue
        a, b = series(M[v]), series(M[i])
        lag, r, second = best_lag(a, b)
        seg = segment_lags(a, b, lag)
        good = r >= .4 and bool(seg)
        ir = {q["frame"]: q for q in F[i]}
        n = 0
        for q in F[v]:
            if not good:
                break
            mid, l2, r2 = min(seg, key=lambda x: abs(x[0] - q["frame"]))
            t = ir.get(q["frame"] + l2)
            if t and abs(mid - q["frame"]) <= 200:
                n += 1
                links.append({"vis": q["path"], "ir": t["path"], "vis_flight": v, "ir_flight": i, "lag": l2, "r": r2, "locked": q["locked"]})
        rep[f"{v} -> {i}"] = {"lag": lag, "r": round(r, 2), "next_best_r": round(second, 2), "segment_lags": seg, "accepted": bool(good), "pairs": n}
    with open(OUT / "pairs.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in links)
    dump("pairs_report.json", rep)
    return {"flight_pairs": len(rep), "accepted": sum(x["accepted"] for x in rep.values()), "pairs": len(links),
            "unlocked_pairs": sum(not x["locked"] for x in links), "drifting": sum(len({l for _, l, _ in x["segment_lags"]}) > 1 for x in rep.values()),
            "rejected": [k for k, x in rep.items() if not x["accepted"]]}


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    s = w * h
    return s / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - s)


def track_gaps(rows, shift, max_gap=5):
    """A box present before and after a 1-5 frame hole, moving with the camera, is a likely missed label.

    Boxes are tested with the scene shift applied, so camera motion alone does not hide or invent a gap."""
    fr = {r["frame"]: r for r in rows}
    pos = {n: np.array(shift.get(n, (0.0, 0.0))) for n in fr}
    out = []

    def near(b, boxes, tol):
        c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
        return any(np.hypot(*(c - [(x[0] + x[2]) / 2, (x[1] + x[3]) / 2])) < tol for x in boxes)

    for n, r in fr.items():
        nx = fr.get(n + 1)
        if not nx or r["status"] != "person" or nx["status"] == "unlabelled":
            continue
        for b in r["boxes"]:
            tol = max(14, 1.2 * max(b[2] - b[0], b[3] - b[1]))
            moved, k = np.array(b, float), 1
            while k <= max_gap + 1 and n + k in fr:
                d = pos[n + k] * (r["w"], r["h"])
                moved = moved + [d[0], d[1], d[0], d[1]]
                if near(moved, fr[n + k]["boxes"], tol):
                    if k > 1:
                        out.append({"path": fr[n + k // 2]["path"], "flight": r["flight"], "from": n, "to": n + k,
                                    "box": [round(float(x), 1) for x in moved], "kind": "track_gap"})
                    break
                k += 1
    return out


def _gap_job(a):
    return track_gaps(*a)


def s_labels(ex):
    rows = load()
    F = by_flight(rows)
    M = json.load(open(OUT / "motion.json"))
    lab = [f for f, q in F.items() if any(r["status"] != "unlabelled" for r in q) and not q[0]["locked"]]
    shift = {f: {n: (dx, dy) for n, _, dx, dy, r in M[f] if r > .1} for f in lab}
    gaps = [g for o in ex.map(_gap_job, [(F[f], shift[f]) for f in lab]) for g in o]
    P = {r["path"]: r for r in rows}
    dis, table = [], C.defaultdict(C.Counter)
    for l in map(json.loads, open(OUT / "pairs.jsonl")):
        v, i = P[l["vis"]], P[l["ir"]]
        if "unlabelled" in (v["status"], i["status"]) or l["locked"]:
            continue
        table[l["ir_flight"]][f"rgb_{v['status']}/ir_{i['status']}"] += 1
        if v["status"] != i["status"]:
            dis.append({"vis": l["vis"], "ir": l["ir"], "flight": l["ir_flight"], "rgb": len(v["boxes"]), "ir_n": len(i["boxes"]), "kind": "sensor_disagree"})
    with open(OUT / "review_queue.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in gaps + dis)
    s = {"track_gaps": len(gaps), "gap_frames": len({g["path"] for g in gaps}), "sensor_disagree": len(dis),
         "gaps_by_flight": dict(C.Counter(g["flight"] for g in gaps).most_common(12)), "sensor_table": {k: dict(v) for k, v in table.items()}}
    dump("labels_report.json", s)
    return s


def centres(r):
    b = np.array(r["boxes"], float).reshape(-1, 4)
    return np.c_[(b[:, 0] + b[:, 2]) / 2 / r["w"], (b[:, 1] + b[:, 3]) / 2 / r["h"]]


def putative(links, P):
    a, b = [], []
    for l in links:
        v, i = P[l["vis"]], P[l["ir"]]
        if v["boxes"] and i["boxes"] and len(v["boxes"]) <= 4 and len(i["boxes"]) <= 4:
            for x in centres(v):
                for y in centres(i):
                    a.append(x)
                    b.append(y)
    return np.array(a), np.array(b)


def fit(a, b, seed=0, tol=12.0, tries=4000):
    """RGB->thermal scale and offset per axis, in thermal pixels.

    The cameras are fixed side by side, so flips, shear and shrinking are ruled out: without that
    limit a fit can collapse every person onto one spot and still look accurate."""
    s = np.array([640, 512], float)
    a, b = a * s, b * s
    rng = np.random.default_rng(seed)
    best, keep = None, None
    for _ in range(tries):
        i, j = rng.integers(len(a), size=2)
        d = a[i] - a[j]
        if min(abs(d)) < 25:
            continue
        k = (b[i] - b[j]) / d
        if not ((k > .7) & (k < 2.5)).all():
            continue
        t = b[i] - k * a[i]
        ok = np.hypot(*(a * k + t - b).T) < tol
        if best is None or ok.sum() > best:
            best, keep = ok.sum(), ok
    if keep is None or keep.sum() < 20:
        return None, 0.0
    m = np.zeros((2, 3))
    for x in (0, 1):
        m[x, x], m[x, 2] = np.polyfit(a[keep, x], b[keep, x], 1)
    return m, float(keep.mean())


def score(m, links, P):
    s = np.array([640, 512], float)
    d = []
    for l in links:
        v, i = P[l["vis"]], P[l["ir"]]
        if not v["boxes"] or not i["boxes"]:
            continue
        q = np.c_[centres(v) * s, np.ones(len(v["boxes"]))] @ m.T
        t = centres(i) * s
        k = (q[:, 0] > 0) & (q[:, 0] < 640) & (q[:, 1] > 0) & (q[:, 1] < 512)
        for x in q[k]:
            d.append(float(np.hypot(*(t - x).T).min()))
    return d


def s_project(ex):
    P = {r["path"]: r for r in load()}
    G = C.defaultdict(list)
    for l in map(json.loads, open(OUT / "pairs.jsonl")):
        if not l["locked"]:
            G[l["vis_flight"]].append(l)
    both = {f: ls for f, ls in G.items() if sum(bool(P[l["vis"]]["boxes"]) and bool(P[l["ir"]]["boxes"]) for l in ls) >= 40}
    M = {f: fit(*putative(ls, P))[0] for f, ls in both.items()}
    rep = {}
    med = lambda d: [round(float(np.percentile(d, q)), 1) for q in (50, 90)] if d else None
    for f, m in M.items():
        o = [x for g, x in M.items() if g != f and x is not None]
        mo = np.median(o, axis=0)
        rep[f] = {"frames": len(both[f]), "own_px_p50_p90": med(score(m, both[f], P)) if m is not None else None,
                  "other_flights_px_p50_p90": med(score(mo, both[f], P)), "matrix": None if m is None else np.round(m, 3).tolist()}
    dump("projection_report.json", rep)
    return rep


def common_mapping():
    """Median mapping over the flights that agree with each other; an odd camera setup is left out."""
    m = {f: np.array(v["matrix"]) for f, v in json.load(open(OUT / "projection_report.json")).items() if v["matrix"]}
    mid = np.median(list(m.values()), axis=0)
    used = [f for f, x in m.items() if np.abs(x[:, :2] - mid[:, :2]).max() < .15 and np.abs(x[:, 2] - mid[:, 2]).max() < 40]
    return np.median([m[f] for f in used], axis=0), used


def _heat(a):
    """Contrast of a projected spot against the ring around it, and the same for spots moved aside."""
    path, pts, sizes = a
    g = cv2.GaussianBlur(cv2.imread(str(SRC / path), cv2.IMREAD_GRAYSCALE), (3, 3), 0).astype(np.float32)

    def c(x, y, r):
        x, y, R = int(x), int(y), int(r + 14)
        o = g[max(0, y - R):y + R, max(0, x - R):x + R]
        i = g[max(0, y - r):y + r, max(0, x - r):x + r]
        return float((i.max() - np.median(o)) / (o.std() + 3)) if i.size and o.size else None

    out = []
    for (x, y), z in zip(pts, sizes):
        r = int(max(8, z / 2 + 5))
        away = [c(x + dx, y + dy, r) for dx, dy in ((70, 0), (-70, 0), (0, 70), (0, -70)) if 0 < x + dx < 640 and 0 < y + dy < 512]
        out.append((c(x, y, r), [v for v in away if v is not None]))
    return path, out


def s_propose(ex):
    """Suggest thermal boxes for unlabelled thermal flights from their labelled RGB twin. Suggestions only."""
    P = {r["path"]: r for r in load()}
    m, used = common_mapping()
    G = C.defaultdict(list)
    for l in map(json.loads, open(OUT / "pairs.jsonl")):
        if l["locked"] or P[l["vis"]]["status"] == "unlabelled":
            continue
        G[l["ir_flight"]].append(l)
    rep, out = {}, []
    for f, ls in G.items():
        jobs, boxes = [], {}
        for l in ls:
            v = P[l["vis"]]
            q = []
            for b in v["boxes"]:
                k = np.array([640 / v["w"], 512 / v["h"]] * 2) * b
                x0, y0, x1, y1 = k * np.tile([m[0, 0], m[1, 1]], 2) + np.tile(m[:, 2], 2)
                if 0 < (x0 + x1) / 2 < 640 and 0 < (y0 + y1) / 2 < 512:
                    q.append([round(float(z), 1) for z in (x0, y0, x1, y1)])
            if q:
                boxes[l["ir"]] = (q, l["vis"])
                jobs.append((l["ir"], [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in q], [max(b[2] - b[0], b[3] - b[1]) for b in q]))
        hit, base = [], []
        for path, r in ex.map(_heat, jobs, chunksize=16):
            hit += [c for c, _ in r if c is not None]
            base += [c for _, a in r for c in a]
            if P[path]["status"] == "unlabelled":
                out.append({"ir": path, "vis": boxes[path][1], "flight": f, "boxes": boxes[path][0], "contrast": [c for c, _ in r]})
        cut = float(np.percentile(base, 90))
        rep[f] = {"labelled_already": P[ls[0]["ir"]]["status"] != "unlabelled", "boxes": len(hit), "median_contrast": round(float(np.median(hit)), 2),
                  "median_contrast_elsewhere": round(float(np.median(base)), 2), "share_above_90pct_of_elsewhere": round(float(np.mean(np.array(hit) > cut)), 2)}
    with open(OUT / "proposals.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in out)
    r = {"mapping": np.round(m, 3).tolist(), "fitted_on": used, "proposed_frames": len(out), "flights": rep}
    dump("proposals_report.json", r)
    return r


def link_tracks(rows, shift, gap=25):
    """[(path, box index, track number)] following each box between frames, with the camera shift removed.

    A track is one continuous appearance, not an identity: a person who leaves and returns gets a new one."""
    live, out, count, last = [], [], 0, None
    for r in sorted(rows, key=lambda r: r["frame"]):
        n = r["frame"]
        step, last = (n - last if last is not None else 1), n
        d = np.array(shift.get(n, (0, 0))) * (r["w"], r["h"])
        for t in live:
            t["p"] = t["p"] + d + t["v"] * step
        live = [t for t in live if n - t["n"] <= gap]
        B = [(np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]), max(b[2] - b[0], b[3] - b[1])) for b in r["boxes"]]
        cand = []
        for i, t in enumerate(live):
            for j, (c, z) in enumerate(B):
                far = np.hypot(*(c - t["p"]))
                if far < max(.03 * r["w"], 1.5 * max(z, t["s"])) * (1 + .15 * (n - t["n"] - 1)) and .4 < z / t["s"] < 2.5:
                    cand.append((far, i, j))
        ti, tj = set(), {}
        for _, i, j in sorted(cand):
            if i in ti or j in tj:
                continue
            ti.add(i)
            tj[j] = live[i]["id"]
            t, (c, z) = live[i], B[j]
            t["v"] = .7 * t["v"] + .3 * np.clip((c - t["p"]) / max(1, n - t["n"]), -20, 20)
            t.update(p=c, s=z, n=n)
        for j, (c, z) in enumerate(B):
            if j not in tj:
                live.append({"p": c, "v": np.zeros(2), "s": z, "n": n, "id": count})
                tj[j] = count
                count += 1
            out.append((r["path"], j, tj[j]))
    return out


def s_tracks(ex):
    F, M = by_flight(load()), json.load(open(OUT / "motion.json"))
    F = {f: q for f, q in F.items() if q[0]["status"] != "unlabelled" and not q[0]["locked"]}
    res = list(ex.map(link_tracks, F.values(), [{n: (dx, dy) for n, _, dx, dy, r in M[f] if r > .1} for f in F]))
    size = C.Counter()
    with open(OUT / "tracks.jsonl", "w") as f:
        for name, o in zip(F, res):
            for path, j, t in o:
                size[name, t] += 1
                f.write(json.dumps({"path": path, "box": j, "track": f"{name}#{t}"}) + "\n")
    ir = {k: v for k, v in size.items() if F[k[0]][0]["sensor"] == "IR"}
    return {"boxes": sum(size.values()), "tracks": len(size), "ir_tracks_5plus": sum(v >= 5 for v in ir.values())}


def s_splits(ex):
    """One fold per labelled thermal site: that site is the test, another whole site is validation."""
    rows = load()
    use = [r for r in rows if r["status"] != "unlabelled" and not r["locked"] and not r["duplicate_of"]]
    sites = sorted({r["site"] for r in use if r["sensor"] == "IR"})
    folds = {}
    for t in sites:
        val = "Carnation" if t != "Carnation" else "Baker"
        parts = {"test": [t], "val": [val], "train": sorted({r["site"] for r in use} - {t, val})}
        q = {k: [r for r in use if r["site"] in v] for k, v in parts.items()}
        assert not set(parts["train"]) & {t, val} and not any(r["locked"] for x in q.values() for r in x)
        folds[t] = {"sites": parts, "flights": {k: sorted({r["flight"] for r in x}) for k, x in q.items()},
                    "thermal": {k: dict(C.Counter(r["status"] for r in x if r["sensor"] == "IR")) for k, x in q.items()}}
    lock = [r["path"] for r in rows if r["locked"]]
    dump("splits.json", {"rule": "leave one site out; both sensors of a site move together", "locked_final_test": {"sites": sorted(LOCKED_SITES), "images": len(lock),
         "sha256_of_list": hashlib.sha256("\n".join(sorted(lock)).encode()).hexdigest()}, "folds": folds})
    return {"folds": {k: v["thermal"] for k, v in folds.items()}, "locked_images": len(lock)}


def _tile(path, boxes, colour, extra=None, tag=""):
    g = cv2.imread(str(SRC / path))
    h, w = g.shape[:2]
    g = cv2.resize(g, (640, int(640 * h / w)))
    for bs, c in ((boxes, colour), (extra or [], (0, 0, 255))):
        for b in bs:
            p = [int(v * 640 / w) for v in b]
            cv2.rectangle(g, (p[0] - 3, p[1] - 3), (p[2] + 3, p[3] + 3), c, 1)
    g = cv2.resize(cv2.copyMakeBorder(g, 0, 512 - g.shape[0], 0, 0, cv2.BORDER_CONSTANT) if g.shape[0] < 512 else g, (640, 512))
    cv2.putText(g, tag, (4, 14), 0, .42, (0, 255, 255), 1)
    return g


def _sheet(a):
    name, tiles = a
    t = [_tile(*x) for x in tiles]
    while len(t) % 3:
        t.append(np.zeros_like(t[0]))
    cv2.imwrite(str(OUT / "sheets" / name), np.vstack([np.hstack(t[i:i + 3]) for i in range(0, len(t), 3)]), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return name


def s_sheets(ex):
    (OUT / "sheets").mkdir(exist_ok=True)
    P = {r["path"]: r for r in load()}
    Q = [json.loads(l) for l in open(OUT / "review_queue.jsonl")]
    rng = np.random.default_rng(0)
    jobs = []
    pick = lambda q, n: [q[i] for i in rng.permutation(len(q))[:n]]
    for f, q in C.Counter(g["flight"] for g in Q if g["kind"] == "track_gap").most_common(10):
        g = pick([x for x in Q if x["kind"] == "track_gap" and x["flight"] == f], 9)
        jobs.append((f"gap_{f}.jpg", [(x["path"], P[x["path"]]["boxes"], (0, 255, 0), [x["box"]], f"{x['from']}-{x['to']}") for x in g]))
    for f in sorted({x["flight"] for x in Q if x["kind"] == "sensor_disagree"}):
        t = []
        for x in pick([x for x in Q if x["kind"] == "sensor_disagree" and x["flight"] == f], 6):
            t += [(x["vis"], P[x["vis"]]["boxes"], (0, 255, 0), None, "RGB"), (x["ir"], P[x["ir"]]["boxes"], (0, 255, 0), None, "THERMAL")]
        jobs.append((f"disagree_{f}.jpg", t))
    for f, q in by_flight(P.values()).items():
        q = [r for r in q if r["status"] != "unlabelled" and not r["locked"]]
        if q:
            jobs.append((f"sample_{f}.jpg", [(r["path"], r["boxes"], (0, 255, 0), None, str(r["frame"])) for r in pick(q, 9)]))
    pr = [json.loads(l) for l in open(OUT / "proposals.jsonl")]
    for f in sorted({x["flight"] for x in pr}):
        t = []
        for x in pick([x for x in pr if x["flight"] == f], 6):
            t += [(x["vis"], P[x["vis"]]["boxes"], (0, 255, 0), None, "RGB labels"), (x["ir"], [], (0, 255, 0), x["boxes"], "THERMAL proposal")]
        jobs.append((f"propose_{f}.jpg", t))
    return {"sheets": len(list(ex.map(_sheet, jobs)))}


STAGES = {"manifest": s_manifest, "motion": s_motion, "pairs": s_pairs, "labels": s_labels, "project": s_project, "propose": s_propose, "tracks": s_tracks, "splits": s_splits, "sheets": s_sheets}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        for name in (sys.argv[1:] or STAGES):
            t = time.time()
            r = STAGES[name](ex)
            r = {"stage": name, "seconds": round(time.time() - t, 1), **r}
            with open(OUT / "log.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)
