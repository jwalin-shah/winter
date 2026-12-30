"""WINTER Canonical Dataset Manifest Builder & Spatial Registration Auditor.

Preserves original data strictly read-only. Produces immutable JSONL manifests with:
  - SHA256 file checksum & perceptual dHash for near-duplicate clustering
  - Sensor modality (rgb | thermal), flight/sequence/location/timestamp metadata
  - RGB-thermal pairing & explicit spatial registration audit (never assumes spatial alignment)
  - Image dimensions, bit depth, channels
  - Bounding boxes, human count, target pixel sizes & size buckets
  - Strict distinction between 'positive', 'confirmed_negative', and 'unverified_missing_label'
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


@dataclass
class FrameRecord:
    sample_id: str
    dataset: str
    file_path: str
    sha256: str
    dhash: str
    modality: str  # "rgb" | "thermal"
    flight_id: str
    sequence_id: str
    location_id: str
    timestamp_utc: str
    pair_id: Optional[str]
    paired_path: Optional[str]
    spatial_registration_status: str  # "unimodal" | "temporal_only_unverified" | "verified_aligned" | "misaligned"
    width: int
    height: int
    bit_depth: int
    channels: int
    boxes_xyxy: List[List[float]] = field(default_factory=list)
    human_count: int = 0
    box_areas_px: List[float] = field(default_factory=list)
    min_box_side_px: Optional[float] = None
    size_buckets: Dict[str, int] = field(default_factory=dict)
    negative_status: str = "unverified_missing_label"  # "positive" | "confirmed_negative" | "unverified_missing_label"
    environment: Dict[str, str] = field(default_factory=dict)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """64-bit difference perceptual hash for fast near-duplicate detection."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def parse_yolo_labels(label_path: Path, width: int, height: int, person_class_ids: Tuple[int, ...] = (0,)) -> Tuple[List[List[float]], str]:
    """Parse YOLO normalized xywh labels. Distinguishes explicit empty file (confirmed_negative) vs missing file."""
    if not label_path.exists():
        return [], "unverified_missing_label"
    raw = label_path.read_text().strip()
    if not raw:
        return [], "confirmed_negative"
    boxes = []
    for line in raw.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        if cls_id not in person_class_ids:
            continue
        xc, yc, bw, bh = map(float, parts[1:5])
        x1 = max(0.0, (xc - bw / 2.0) * width)
        y1 = max(0.0, (yc - bh / 2.0) * height)
        x2 = min(float(width), (xc + bw / 2.0) * width)
        y2 = min(float(height), (yc + bh / 2.0) * height)
        if x2 > x1 and y2 > y1:
            boxes.append([round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)])
    status = "positive" if boxes else "confirmed_negative"
    return boxes, status


def size_bucket_summary(boxes_xyxy: List[List[float]]) -> Tuple[List[float], Optional[float], Dict[str, int]]:
    buckets = {"lt_16": 0, "16_32": 0, "32_64": 0, "gt_64": 0}
    areas = []
    min_side = None
    for x1, y1, x2, y2 in boxes_xyxy:
        w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
        area = w * h
        areas.append(round(area, 2))
        s = min(w, h)
        min_side = s if min_side is None else min(min_side, s)
        side_eq = area ** 0.5
        if side_eq < 16:
            buckets["lt_16"] += 1
        elif side_eq < 32:
            buckets["16_32"] += 1
        elif side_eq < 64:
            buckets["32_64"] += 1
        else:
            buckets["gt_64"] += 1
    return areas, (round(min_side, 2) if min_side is not None else None), buckets


def infer_metadata_from_path(rel_path: str) -> Tuple[str, str, str, str, str]:
    """Extract modality, flight_id, sequence_id, location_id, timestamp_utc conservatively from path."""
    low = rel_path.lower()
    modality = "thermal" if any(k in low for k in ("thermal", "lwir", "ir_", "/ir/", "flir")) else "rgb"
    parts = Path(rel_path).parts
    location_id = parts[0] if len(parts) >= 3 else "unknown_location"
    flight_id = parts[-2] if len(parts) >= 2 else "unknown_flight"
    m_seq = re.search(r"(flight[_-]?\d+|seq[_-]?\d+|\d{4}-\d{2}-\d{2})", low)
    sequence_id = m_seq.group(1) if m_seq else flight_id
    m_ts = re.search(r"(\d{4}[-_]?\d{2}[-_]?\d{2}[T_-]?\d{2}[-_:]?\d{2}[-_:]?\d{2})", rel_path)
    timestamp_utc = m_ts.group(1) if m_ts else "unknown"
    return modality, flight_id, sequence_id, location_id, timestamp_utc


def audit_rgb_thermal_registration(records: List[FrameRecord]) -> Dict[str, object]:
    """Audit spatial alignment on paired RGB-thermal frames via normalized box-center offset & IoU."""
    by_pair: Dict[str, Dict[str, FrameRecord]] = {}
    for r in records:
        if r.pair_id:
            by_pair.setdefault(r.pair_id, {})[r.modality] = r

    offsets = []
    ious = []
    paired_with_boxes = 0
    for pid, mods in by_pair.items():
        if "rgb" not in mods or "thermal" not in mods:
            continue
        rgb, th = mods["rgb"], mods["thermal"]
        if not rgb.boxes_xyxy or not th.boxes_xyxy:
            continue
        paired_with_boxes += 1
        # Normalize boxes to [0,1]x[0,1] before comparing across different sensor resolutions
        rb = [[x1 / rgb.width, y1 / rgb.height, x2 / rgb.width, y2 / rgb.height] for x1, y1, x2, y2 in rgb.boxes_xyxy]
        tb = [[x1 / th.width, y1 / th.height, x2 / th.width, y2 / th.height] for x1, y1, x2, y2 in th.boxes_xyxy]
        for b1 in rb:
            c1x, c1y = 0.5 * (b1[0] + b1[2]), 0.5 * (b1[1] + b1[3])
            best_d, best_iou = 999.0, 0.0
            for b2 in tb:
                c2x, c2y = 0.5 * (b2[0] + b2[2]), 0.5 * (b2[1] + b2[3])
                d = ((c1x - c2x) ** 2 + (c1y - c2y) ** 2) ** 0.5
                ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
                ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
                a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
                iou = inter / max(1e-9, a1 + a2 - inter)
                if d < best_d:
                    best_d, best_iou = d, iou
            offsets.append(best_d)
            ious.append(best_iou)

    if not offsets:
        return {"paired_with_boxes": 0, "status": "no_paired_annotations_found"}
    med_off = float(np.median(offsets))
    med_iou = float(np.median(ious))
    aligned = (med_off <= 0.02 and med_iou >= 0.50)
    return {
        "paired_with_boxes": paired_with_boxes,
        "median_norm_center_offset": round(med_off, 4),
        "p90_norm_center_offset": round(float(np.percentile(offsets, 90)), 4),
        "median_cross_modal_iou": round(med_iou, 4),
        "spatially_aligned_for_early_fusion": aligned,
    }


def build_manifest_from_directory(
    root_dir: Path,
    dataset_name: str,
    out_jsonl: Path,
    default_modality: Optional[str] = None,
    person_class_ids: Tuple[int, ...] = (0,),
    max_files: Optional[int] = None,
) -> Dict[str, object]:
    """Scan an image+YOLO-label dataset directory without modifying originals and write canonical JSONL manifest."""
    root_dir = Path(root_dir)
    img_paths = sorted(p for p in root_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if max_files is not None:
        img_paths = img_paths[:max_files]

    records: List[FrameRecord] = []
    for p in img_paths:
        rel = str(p.relative_to(root_dir))
        mod, flight_id, seq_id, loc_id, ts = infer_metadata_from_path(rel)
        if default_modality:
            mod = default_modality

        # Locate sibling or parallel labels/ file
        lbl_candidates = [
            p.with_suffix(".txt"),
            Path(str(p).replace("/images/", "/labels/")).with_suffix(".txt"),
        ]
        lbl_path = next((c for c in lbl_candidates if c.exists()), lbl_candidates[0])

        with Image.open(p) as im:
            w, h = im.size
            mode = im.mode
            channels = len(im.getbands())
            bit_depth = 16 if mode in ("I;16", "I;16B", "I;16L", "I") else 8
            dh = compute_dhash(im)

        boxes, neg_status = parse_yolo_labels(lbl_path, w, h, person_class_ids=person_class_ids)
        areas, min_side, buckets = size_bucket_summary(boxes)
        sid = hashlib.sha256(f"{dataset_name}:{rel}".encode()).hexdigest()[:16]
        records.append(FrameRecord(
            sample_id=sid, dataset=dataset_name, file_path=rel, sha256=sha256_file(p), dhash=dh,
            modality=mod, flight_id=flight_id, sequence_id=seq_id, location_id=loc_id,
            timestamp_utc=ts, pair_id=None, paired_path=None, spatial_registration_status="unimodal",
            width=w, height=h, bit_depth=bit_depth, channels=channels,
            boxes_xyxy=boxes, human_count=len(boxes), box_areas_px=areas,
            min_box_side_px=min_side, size_buckets=buckets, negative_status=neg_status,
        ))

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w") as f:
        for r in records:
            f.write(json.dumps(asdict(r)) + "\n")

    summary = {
        "dataset": dataset_name,
        "total_frames": len(records),
        "positive_frames": sum(1 for r in records if r.negative_status == "positive"),
        "confirmed_negative_frames": sum(1 for r in records if r.negative_status == "confirmed_negative"),
        "unverified_missing_label_frames": sum(1 for r in records if r.negative_status == "unverified_missing_label"),
        "total_human_boxes": sum(r.human_count for r in records),
        "unique_flights": len({r.flight_id for r in records}),
        "unique_locations": len({r.location_id for r in records}),
        "unique_sha256": len({r.sha256 for r in records}),
        "modalities": {m: sum(1 for r in records if r.modality == m) for m in sorted({r.modality for r in records})},
        "size_buckets": {
            k: sum(r.size_buckets.get(k, 0) for r in records) for k in ("lt_16", "16_32", "32_64", "gt_64")
        },
        "registration_audit": audit_rgb_thermal_registration(records),
        "manifest_path": str(out_jsonl),
    }
    return summary
