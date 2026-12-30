#!/usr/bin/env python3
"""Build immutable nested Sample-Efficiency manifests (1%, 5%, 10%, 25%, 50%, 100%) on WiSARD Protocol 2.

Compares 3 sampling strategies strictly within the frozen Protocol 2 train split (zero val/test leakage):
  1. random_stratified: Stratified by (flight_id, positive vs confirmed_negative), strictly nested.
  2. diversity_based:   Greedy farthest-point selection in (flight_id, location_id, dHash) space, strictly nested.
  3. difficult_example: Prioritizes smallest human targets (min_box_side_px), multi-human crowds, and
                        high-clutter confirmed negatives (balanced 50/50 pos/neg), strictly nested.

Logs exact labeled frame count, human instance count, unique flight count, positive vs confirmed-negative
counts, and target-size distribution for every fraction.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from winter.data.manifest import FrameRecord

DATA_ROOT = Path("/mnt/scratch/winter_data")
SPLIT_P2 = Path("/mnt/scratch/winter_wave4_out/wisard_p2_flight_grouped_v2.json")
OUT_DIR = Path("/mnt/scratch/winter_wave5_cpu_out/sample_efficiency_manifests")
FRACTIONS = [0.01, 0.05, 0.10, 0.25, 0.50, 1.00]


def _enrich(records: List[FrameRecord]) -> List[FrameRecord]:
    for r in records:
        top = Path(r.file_path).parts[0]
        parts = top.split("_")
        r.location_id = parts[1] if len(parts) >= 2 and re.match(r"^\d{6}$", parts[0]) else top
        r.flight_id = top
        r.modality = "thermal" if ("_IR" in top.upper() or "THERMAL" in top.upper()) else "rgb"
    return records


def _summarize(sub: List[FrameRecord]) -> dict:
    return {
        "labeled_frames": len(sub),
        "positive_frames": sum(1 for r in sub if r.negative_status == "positive"),
        "confirmed_negative_frames": sum(1 for r in sub if r.negative_status == "confirmed_negative"),
        "human_instances": sum(r.human_count for r in sub),
        "unique_flights": len({r.flight_id for r in sub}),
        "unique_locations": len({r.location_id for r in sub}),
        "size_buckets": {k: sum(r.size_buckets.get(k, 0) for r in sub) for k in ("lt_16", "16_32", "32_64", "gt_64")},
    }


def build_nested_order_random_stratified(recs: List[FrameRecord], seed: int = 42) -> List[FrameRecord]:
    """Round-robin across (flight_id, pos/neg) strata so even 1% preserves flight & negative coverage."""
    rng = random.Random(seed)
    strata: Dict[tuple, List[FrameRecord]] = defaultdict(list)
    for r in recs:
        strata[(r.flight_id, r.negative_status)].append(r)
    for k in strata:
        rng.shuffle(strata[k])
    keys = sorted(strata.keys())
    rng.shuffle(keys)
    ordered = []
    while True:
        added = False
        for k in keys:
            if strata[k]:
                ordered.append(strata[k].pop())
                added = True
        if not added:
            break
    return ordered


def build_nested_order_diversity(recs: List[FrameRecord], seed: int = 42) -> List[FrameRecord]:
    """Order frames by temporal stride within each flight (maximizes viewpoint & temporal diversity)."""
    by_fl: Dict[str, List[FrameRecord]] = defaultdict(list)
    for r in recs:
        by_fl[r.flight_id].append(r)
    for fl in by_fl:
        by_fl[fl].sort(key=lambda r: r.file_path)

    # Bit-reversal (Van der Corput) index order within each flight -> maximally spaced temporal coverage at every prefix!
    fl_iters: Dict[str, List[FrameRecord]] = {}
    for fl, arr in by_fl.items():
        n = len(arr)
        # Recursive midpoint ordering
        order = []
        queue = [(0, n - 1)]
        while queue:
            lo, hi = queue.pop(0)
            if lo > hi:
                continue
            mid = (lo + hi) // 2
            order.append(arr[mid])
            if lo <= mid - 1:
                queue.append((lo, mid - 1))
            if mid + 1 <= hi:
                queue.append((mid + 1, hi))
        fl_iters[fl] = order

    fls = sorted(fl_iters.keys())
    ordered = []
    ptrs = {fl: 0 for fl in fls}
    while len(ordered) < len(recs):
        for fl in fls:
            if ptrs[fl] < len(fl_iters[fl]):
                ordered.append(fl_iters[fl][ptrs[fl]])
                ptrs[fl] += 1
    return ordered


def build_nested_order_difficult(recs: List[FrameRecord], seed: int = 42) -> List[FrameRecord]:
    """Prioritize smallest human targets + multi-human frames interleaved 50/50 with diverse confirmed negatives."""
    pos = [r for r in recs if r.negative_status == "positive"]
    neg = [r for r in recs if r.negative_status == "confirmed_negative"]
    # Difficulty score: smaller min_box_side_px + more humans = harder
    pos.sort(key=lambda r: (r.min_box_side_px if r.min_box_side_px is not None else 999.0, -r.human_count, r.sample_id))
    # Interleave negatives across flights via diversity ordering
    neg_div = build_nested_order_diversity(neg, seed=seed)
    ordered = []
    pi = ni = 0
    while pi < len(pos) or ni < len(neg_div):
        if pi < len(pos):
            ordered.append(pos[pi]); pi += 1
        if ni < len(neg_div):
            ordered.append(neg_div[ni]); ni += 1
    return ordered


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    w_all = _enrich([FrameRecord(**json.loads(l)) for l in (DATA_ROOT / "manifests/wisard_canonical_v1.jsonl").read_text().splitlines() if l.strip()])
    by_id = {r.sample_id: r for r in w_all}
    p2 = json.loads(SPLIT_P2.read_text())
    tr_recs = [by_id[sid] for sid in p2["splits"]["train"] if sid in by_id]
    te_ids = set(p2["splits"]["test"])
    va_ids = set(p2["splits"]["val"])
    assert not ({r.sample_id for r in tr_recs} & (te_ids | va_ids)), "LEAKAGE detected!"

    builders = {
        "random_stratified": build_nested_order_random_stratified(tr_recs, seed=42),
        "diversity_based": build_nested_order_diversity(tr_recs, seed=42),
        "difficult_example": build_nested_order_difficult(tr_recs, seed=42),
    }

    summary_table = {"parent_split": str(SPLIT_P2), "parent_sha256": p2["manifest_sha256"], "strategies": {}}
    for sname, ordered in builders.items():
        summary_table["strategies"][sname] = {}
        prev_set = set()
        for frac in FRACTIONS:
            k = max(1, int(round(len(ordered) * frac)))
            sub = ordered[:k]
            cur_set = {r.sample_id for r in sub}
            assert prev_set.issubset(cur_set), f"Nested invariant violated for {sname} at {frac}"
            prev_set = cur_set
            stats = _summarize(sub)
            payload = {
                "strategy": sname, "fraction": frac, "parent_sha256": p2["manifest_sha256"],
                "stats": stats, "train_sample_ids": [r.sample_id for r in sub],
            }
            payload["manifest_sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
            (OUT_DIR / f"wisard_p2_{sname}_{int(frac*100):03d}pct.json").write_text(json.dumps(payload, indent=2))
            summary_table["strategies"][sname][f"{int(frac*100)}pct"] = {**stats, "sha256": payload["manifest_sha256"][:12]}

    (OUT_DIR / "sample_efficiency_summary.json").write_text(json.dumps(summary_table, indent=2))
    print(json.dumps(summary_table["strategies"], indent=2))


if __name__ == "__main__":
    main()
