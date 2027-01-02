"""Shared fold and label settings for review-era runs. Importing this module applies them to the clean baseline.

ROTATE_VAL=1: each test site gets the next site (alphabetical, wrapping) as validation, instead of Carnation for
five of six folds. Early stopping and the deployable threshold then stop leaning on one site.
SENSOR=IR (default) or VIS: which camera's frames make up every split. Both cameras of a site were filmed on the same
flights and sit in the same fold, so IR and VIS runs are scored on the same sites, same people.
VIS_EXTRA_SITES=1: also train on the five colour-only sites (Bellingham, Everson, Mission, SkookumCreek, SuddenValley);
they never enter validation or test.
USE_DECISIONS=1 (default): released "empty" frames listed in decisions.json become unlabelled. Original files untouched.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from winter.clean import baseline as BL
from winter.clean import build as B

SITES = ["Airfield", "Baker", "Carnation", "FHL", "Karen", "MtErie"]
SENSOR = os.environ.get("SENSOR", "IR")
VIS_ONLY_SITES = {"Bellingham", "Everson", "Mission", "SkookumCreek", "SuddenValley"}
assert SENSOR in ("IR", "VIS"), SENSOR
VAL = {s: SITES[(i + 1) % len(SITES)] for i, s in enumerate(SITES)}
DECISIONS = Path(__file__).with_name("decisions.json")

if os.environ.get("USE_DECISIONS", "1") == "1" and DECISIONS.exists():
    B.FALSE_EMPTY.update({f: v["from_frame"] for f, v in json.load(open(DECISIONS))["false_empty"].items()})

_released_fold = BL.fold


def rotated_fold(site):
    rows = [r for r in B.load() if r["sensor"] == SENSOR and r["status"] != "unlabelled" and not r["locked"] and not r["duplicate_of"]]
    sites = {"test": {site}, "val": {VAL[site]}}
    sites["train"] = set(SITES) - sites["test"] - sites["val"]
    if SENSOR == "VIS" and os.environ.get("VIS_EXTRA_SITES") == "1":
        sites["train"] |= VIS_ONLY_SITES
    parts = {k: [r for r in rows if r["site"] in v] for k, v in sites.items()}
    extra = VIS_ONLY_SITES if SENSOR == "VIS" else set()
    assert {r["site"] for r in rows} <= set(SITES) | extra, "a site outside the labelled ones"
    return parts


if os.environ.get("ROTATE_VAL") == "1":
    BL.fold = rotated_fold
