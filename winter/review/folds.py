"""Shared fold and label settings for review-era runs. Importing this module applies them to the clean baseline.

ROTATE_VAL=1: each test site gets the next site (alphabetical, wrapping) as validation, instead of Carnation for
five of six folds. Early stopping and the deployable threshold then stop leaning on one site.
USE_DECISIONS=1 (default): released "empty" frames listed in decisions.json become unlabelled. Original files untouched.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from winter.clean import baseline as BL
from winter.clean import build as B

SITES = ["Airfield", "Baker", "Carnation", "FHL", "Karen", "MtErie"]
VAL = {s: SITES[(i + 1) % len(SITES)] for i, s in enumerate(SITES)}
DECISIONS = Path(__file__).with_name("decisions.json")

if os.environ.get("USE_DECISIONS", "1") == "1" and DECISIONS.exists():
    B.FALSE_EMPTY.update({f: v["from_frame"] for f, v in json.load(open(DECISIONS))["false_empty"].items()})

_released_fold = BL.fold


def rotated_fold(site):
    rows = [r for r in B.load() if r["sensor"] == "IR" and r["status"] != "unlabelled" and not r["locked"] and not r["duplicate_of"]]
    sites = {"test": {site}, "val": {VAL[site]}}
    sites["train"] = set(SITES) - sites["test"] - sites["val"]
    parts = {k: [r for r in rows if r["site"] in v] for k, v in sites.items()}
    assert {r["site"] for r in rows} <= set(SITES), "a thermal site outside the six labelled ones"
    return parts


if os.environ.get("ROTATE_VAL") == "1":
    BL.fold = rotated_fold
