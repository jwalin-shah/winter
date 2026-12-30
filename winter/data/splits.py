"""WINTER Leakage-Resistant Splitting Engine & Automated Integrity Verifier.

Supports 3 evaluation protocols:
  1. published_repro: Positive-only sequence/geolocation split (matching MicroSlicer 63.0/15.6/21.4)
  2. flight_grouped:  70/15/15 grouped by (flight_id, pair_id, near-duplicate dHash cluster), preserving confirmed negatives
  3. held_out_loc:    Whole location_id held out for val and test, preserving confirmed negatives

Enforces 7 automated leakage assertions before writing immutable, SHA256-versioned split manifests.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

from winter.data.manifest import FrameRecord


def _hamming_hex(h1: str, h2: str) -> int:
    return bin(int(h1, 16) ^ int(h2, 16)).count("1")


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def build_atomic_groups(records: List[FrameRecord], protocol: str, max_dhash_hamming: int = 4) -> List[List[int]]:
    """Cluster indices that MUST stay in the same split (exact sha256, near-dup dHash, pair_id, and protocol group)."""
    n = len(records)
    uf = UnionFind(n)

    def _union_by_key(key_fn):
        seen: Dict[str, int] = {}
        for i, r in enumerate(records):
            k = key_fn(r)
            if not k:
                continue
            if k in seen:
                uf.union(i, seen[k])
            else:
                seen[k] = i

    # Always keep exact duplicates and synchronized RGB-T pairs together
    _union_by_key(lambda r: r.sha256)
    _union_by_key(lambda r: r.pair_id or "")
    _union_by_key(lambda r: r.dhash)

    if protocol == "published_repro":
        _union_by_key(lambda r: r.sequence_id)
    elif protocol == "flight_grouped":
        _union_by_key(lambda r: r.flight_id)
    elif protocol == "held_out_loc":
        _union_by_key(lambda r: r.location_id)
        _union_by_key(lambda r: r.flight_id)
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    # Near-duplicate perceptual hash clustering (within bounded window for scalability)
    if max_dhash_hamming > 0 and n <= 5000:
        unique_hashes = list({r.dhash for r in records})
        h_to_idx: Dict[str, int] = {}
        for i, r in enumerate(records):
            h_to_idx.setdefault(r.dhash, i)
        for i in range(len(unique_hashes)):
            for j in range(i + 1, len(unique_hashes)):
                if _hamming_hex(unique_hashes[i], unique_hashes[j]) <= max_dhash_hamming:
                    uf.union(h_to_idx[unique_hashes[i]], h_to_idx[unique_hashes[j]])

    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)
    return list(groups.values())


def assign_groups_to_splits(
    records: List[FrameRecord],
    protocol: str = "flight_grouped",
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> Dict[str, List[FrameRecord]]:
    """Assign atomic groups to train/val/test via greedy size-balanced bin packing."""
    if protocol == "published_repro":
        # MicroSlicer protocol: positive frames only
        records = [r for r in records if r.negative_status == "positive"]
        ratios = (0.63, 0.156, 0.214)
    else:
        # Exclude unverified_missing_label frames from train/val/test; preserve confirmed_negative!
        records = [r for r in records if r.negative_status in ("positive", "confirmed_negative")]

    groups = build_atomic_groups(records, protocol=protocol)
    # Sort largest groups first for tight greedy bin packing
    groups.sort(key=lambda g: (-len(g), records[g[0]].sample_id))

    total = max(1, len(records))
    targets = {"train": ratios[0] * total, "val": ratios[1] * total, "test": ratios[2] * total}
    counts = {"train": 0, "val": 0, "test": 0}
    splits: Dict[str, List[FrameRecord]] = {"train": [], "val": [], "test": []}

    for g in groups:
        # Pick partition with largest remaining fractional deficit
        best_split = max(("train", "val", "test"), key=lambda s: (targets[s] - counts[s]) / max(1.0, targets[s]))
        for idx in g:
            splits[best_split].append(records[idx])
        counts[best_split] += len(g)

    return splits


def verify_split_integrity(splits: Dict[str, List[FrameRecord]], protocol: str) -> Dict[str, object]:
    """Run all automated leakage assertions. Raises AssertionError on any violation."""
    parts = ("train", "val", "test")

    def _sets(attr: str) -> Dict[str, Set[str]]:
        out = {}
        for p in parts:
            vals = {getattr(r, attr) for r in splits[p] if getattr(r, attr) is not None}
            out[p] = vals
        return out

    def _assert_disjoint(attr: str, label: str):
        sets = _sets(attr)
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                overlap = sets[parts[i]] & sets[parts[j]]
                assert not overlap, f"LEAKAGE [{label}] between {parts[i]} and {parts[j]}: {list(overlap)[:5]}"

    # 1. Exact sample_id and sha256 disjointness
    _assert_disjoint("sample_id", "sample_id")
    _assert_disjoint("sha256", "exact_sha256")
    # 2. Perceptual hash disjointness
    _assert_disjoint("dhash", "exact_dhash")
    # 3. Cross-modal pair integrity
    _assert_disjoint("pair_id", "rgb_thermal_pair_id")
    # 4. Group boundary disjointness
    if protocol == "published_repro":
        _assert_disjoint("sequence_id", "sequence_id")
        for p in parts:
            assert all(r.negative_status == "positive" for r in splits[p]), "Protocol 1 must be positive-only"
    elif protocol == "flight_grouped":
        _assert_disjoint("flight_id", "flight_id")
    elif protocol == "held_out_loc":
        _assert_disjoint("location_id", "location_id")
        _assert_disjoint("flight_id", "flight_id")

    # 5. No unverified_missing_label frames silently leaked in
    for p in parts:
        bad = [r.sample_id for r in splits[p] if r.negative_status == "unverified_missing_label"]
        assert not bad, f"Unverified missing-label frames found in {p}: {bad[:5]}"

    total = sum(len(splits[p]) for p in parts)
    stats = {
        "protocol": protocol,
        "integrity_passed": True,
        "total_frames": total,
        "partitions": {
            p: {
                "frames": len(splits[p]),
                "fraction": round(len(splits[p]) / max(1, total), 4),
                "positive_frames": sum(1 for r in splits[p] if r.negative_status == "positive"),
                "confirmed_negative_frames": sum(1 for r in splits[p] if r.negative_status == "confirmed_negative"),
                "human_boxes": sum(r.human_count for r in splits[p]),
                "unique_flights": len({r.flight_id for r in splits[p]}),
                "unique_locations": len({r.location_id for r in splits[p]}),
            }
            for p in parts
        },
    }
    return stats


def write_versioned_split_manifest(splits: Dict[str, List[FrameRecord]], protocol: str, out_path: Path, version: str = "v1") -> Dict[str, object]:
    """Verify integrity, compute immutable SHA256 manifest hash, and persist split JSON."""
    stats = verify_split_integrity(splits, protocol=protocol)
    payload = {
        "version": version,
        "protocol": protocol,
        "stats": stats,
        "splits": {p: [r.sample_id for r in splits[p]] for p in ("train", "val", "test")},
    }
    canonical = json.dumps(payload, sort_keys=True).encode()
    payload["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    return payload
