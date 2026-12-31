"""Contact sheets for suspect tracks: thermal frame (red = suspect, green = thermal labels) beside the paired RGB frame (green = RGB labels).

  python -m winter.review.sheets [site] [n] [only_rgb_supported]
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np

from winter.clean import build as B
from winter.review.suspects import OUT


def tile(path, green, red=None, tag=""):
    g = B._tile(path, green, (0, 255, 0), red, tag)
    return g


def sheet(t, rows, pair):
    cells = []
    for e in t["examples"][:3]:
        r = rows[e["path"]]
        cells.append(tile(e["path"], r["boxes"], [e["box"]], f"{t['id'][-30:]} f{r['frame']} c{e['conf']}"))
        l = pair.get(e["path"])
        if l and l["vis"] in rows:
            cells.append(tile(l["vis"], rows[l["vis"]]["boxes"], None, f"RGB {rows[l['vis']]['status']}"))
        else:
            cells.append(np.zeros_like(cells[-1]))
    return np.hstack(cells)


def main(site=None, n=8, supported=False):
    rows = {r["path"]: r for r in B.load()}
    pair = {l["ir"]: l for l in map(json.loads, open(B.OUT / "pairs.jsonl"))}
    T = [json.loads(l) for l in open(OUT / "suspects.jsonl")]
    T = [t for t in T if (site is None or t["site"] == site) and t["frames"] >= 3 and (not supported or t["rgb_label_support_frames"] >= 2)]
    (OUT / "sheets").mkdir(parents=True, exist_ok=True)
    name = f"{site or 'all'}_{'rgb' if supported else 'top'}.jpg"
    img = np.vstack([sheet(t, rows, pair) for t in T[:n]])
    img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2))
    cv2.imwrite(str(OUT / "sheets" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return name, len(T)


if __name__ == "__main__":
    a = sys.argv[1:]
    print(main(a[0] if a else None, int(a[1]) if len(a) > 1 else 8, len(a) > 2 and a[2] == "1"))
