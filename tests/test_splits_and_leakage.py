"""Automated leakage and split-integrity tests for WINTER."""
import tempfile
from pathlib import Path

import pytest

from winter.data.manifest import FrameRecord
from winter.data.splits import assign_groups_to_splits, verify_split_integrity, write_versioned_split_manifest


def _make_synthetic_records() -> list[FrameRecord]:
    recs = []
    idx = 0
    for loc_i in range(4):
        for fl_i in range(3):
            fl_id = f"loc{loc_i}_flight{fl_i}"
            loc_id = f"loc{loc_i}"
            for f_i in range(4):
                pair_id = f"pair_{loc_i}_{fl_i}_{f_i}"
                is_pos = (f_i < 3)
                boxes = [[10.0, 10.0, 22.0, 24.0]] if is_pos else []
                neg_st = "positive" if is_pos else "confirmed_negative"
                for mod in ("rgb", "thermal"):
                    sid = f"s_{idx:04d}"
                    recs.append(FrameRecord(
                        sample_id=sid, dataset="wisard_synth", file_path=f"{loc_id}/{fl_id}/{mod}_{f_i}.png",
                        sha256=f"{idx:064x}", dhash=f"{idx * 17:016x}", modality=mod,
                        flight_id=fl_id, sequence_id=fl_id, location_id=loc_id, timestamp_utc="2026-01-01T00:00:00Z",
                        pair_id=pair_id, paired_path=f"{loc_id}/{fl_id}/other_{f_i}.png",
                        spatial_registration_status="temporal_only_unverified",
                        width=640, height=512, bit_depth=8, channels=3 if mod == "rgb" else 1,
                        boxes_xyxy=boxes, human_count=len(boxes), box_areas_px=[168.0] if is_pos else [],
                        min_box_side_px=12.0 if is_pos else None,
                        size_buckets={"lt_16": 1 if is_pos else 0, "16_32": 0, "32_64": 0, "gt_64": 0},
                        negative_status=neg_st,
                    ))
                    idx += 1
    return recs


def test_all_three_protocols_pass_integrity_and_preserve_pairs():
    recs = _make_synthetic_records()
    for proto in ("published_repro", "flight_grouped", "held_out_loc"):
        splits = assign_groups_to_splits(recs, protocol=proto)
        stats = verify_split_integrity(splits, protocol=proto)
        assert stats["integrity_passed"] is True
        assert stats["total_frames"] > 0
        with tempfile.TemporaryDirectory() as td:
            manifest = write_versioned_split_manifest(splits, proto, Path(td) / f"{proto}.json")
            assert len(manifest["manifest_sha256"]) == 64


def test_leakage_detector_catches_cross_modal_and_flight_leakage():
    recs = _make_synthetic_records()
    splits = assign_groups_to_splits(recs, protocol="flight_grouped")
    # Deliberately move one thermal frame into val while its RGB pair & flight stay in train
    leaked_item = splits["train"].pop(0)
    splits["val"].append(leaked_item)
    with pytest.raises(AssertionError, match="LEAKAGE"):
        verify_split_integrity(splits, protocol="flight_grouped")


def test_unverified_missing_labels_are_excluded_from_splits():
    recs = _make_synthetic_records()
    recs[0].negative_status = "unverified_missing_label"
    splits = assign_groups_to_splits(recs, protocol="flight_grouped")
    all_ids = {r.sample_id for p in splits.values() for r in p}
    assert recs[0].sample_id not in all_ids
