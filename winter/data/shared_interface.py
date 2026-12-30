"""Phase 1 — Shared Multimodal Data & Memmap Feature Cache Interface.

Provides a single unified interface across:
  - Thermal IR & RGB full frames (WiSARD, ForestPersonsIR, HIT-UAV, frozen BIRDSAI)
  - Oracle human crops, verified background crops, animal crops (BIRDSAI), hard-negative crops
  - Flight-isolated temporal triplets [T-2, T-1, T]
  - RAM-backed / NVMe memory-mapped (np.memmap) caches for decoded images, mathematical
    representations ([Raw, CLAHE, RobustP5P95, LocalDoG]), and learned embeddings, eliminating
    duplicated dataset preprocessing across experiments.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ObservationSample:
    sample_id: str
    dataset: str
    modality: str               # "thermal" | "rgb"
    split: str                  # "train" | "val" | "test" | "frozen_external"
    flight_id: str
    location_id: str
    file_path: str
    width: int
    height: int
    boxes_xyxy: List[List[float]] = field(default_factory=list)
    class_labels: List[str] = field(default_factory=list)  # "human" | "animal" | "background" | "hard_negative"
    annotation_status: str = "verified_annotated"
    temporal_prev_paths: List[str] = field(default_factory=list)


def compute_thermal_representations(gray_u8: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute canonical mathematical thermal representations from uint8 grayscale frame."""
    import cv2

    raw = gray_u8.astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(raw)

    # Percentile-clipped robust normalization (suppresses single-pixel hot artifacts & mean shifts)
    p5, p95 = np.percentile(raw, [5.0, 95.0])
    denom = max(1.0, float(p95 - p5))
    robust = np.clip((raw.astype(np.float32) - p5) / denom * 255.0, 0.0, 255.0).astype(np.uint8)

    # Multi-scale Difference-of-Gaussians local thermal hotspot contrast
    g1 = cv2.GaussianBlur(raw.astype(np.float32), (3, 3), 0)
    g2 = cv2.GaussianBlur(raw.astype(np.float32), (15, 15), 0)
    dog_f = g1 - g2
    dog = np.clip((dog_f - dog_f.mean()) / (dog_f.std() + 1e-5) * 40.0 + 128.0, 0.0, 255.0).astype(np.uint8)

    return {
        "raw": raw,
        "clahe": clahe,
        "robust_p5_p95": robust,
        "local_dog": dog,
        "stack_raw_robust_dog": np.stack([raw, robust, dog], axis=-1),
        "stack_raw_clahe_dog": np.stack([raw, clahe, dog], axis=-1),
    }


def extract_patch_math_features(patch_u8: np.ndarray) -> Dict[str, float]:
    """Extract interpretable mathematical features for a crop (human vs clutter vs background)."""
    import cv2

    f = patch_u8.astype(np.float32)
    mean_v = float(f.mean())
    std_v = float(f.std())
    p95_v = float(np.percentile(f, 95))
    p50_v = float(np.percentile(f, 50))
    # Center-vs-border local thermal SNR (humans are compact warm blobs surrounded by cooler ground)
    h, w = f.shape[:2]
    cy1, cy2 = max(0, h // 4), max(h // 4 + 1, 3 * h // 4)
    cx1, cx2 = max(0, w // 4), max(w // 4 + 1, 3 * w // 4)
    center = f[cy1:cy2, cx1:cx2]
    mask = np.ones_like(f, dtype=bool)
    mask[cy1:cy2, cx1:cx2] = False
    border = f[mask] if mask.any() else f
    center_snr = float((center.mean() - border.mean()) / (border.std() + 1e-5))

    lap = cv2.Laplacian(f, cv2.CV_32F)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)

    hist, _ = np.histogram(patch_u8, bins=16, range=(0, 256), density=True)
    hist = hist[hist > 0]
    entropy = float(-(hist * np.log2(hist)).sum()) if len(hist) else 0.0

    return {
        "mean": mean_v,
        "std": std_v,
        "p95_minus_p50": p95_v - p50_v,
        "center_border_snr": center_snr,
        "laplacian_var": float(lap.var()),
        "grad_mean": float(grad_mag.mean()),
        "entropy_16bin": entropy,
    }


class MemmapFeatureCache:
    """NVMe-persisted, RAM-mapped (np.memmap) cache for derived embeddings & feature matrices."""

    def __init__(self, cache_dir: Path, name: str):
        self.cache_dir = Path(cache_dir)
        self.name = name
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.cache_dir / f"{name}.meta.json"
        self.bin_path = self.cache_dir / f"{name}.memmap"

    def write(self, sample_ids: Sequence[str], array: np.ndarray, extra_meta: Optional[Dict[str, Any]] = None) -> Path:
        assert len(sample_ids) == array.shape[0], "sample_ids length must match array.shape[0]"
        mm = np.memmap(self.bin_path, dtype=array.dtype, mode="w+", shape=array.shape)
        mm[:] = array[:]
        mm.flush()
        meta = {
            "name": self.name,
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "num_samples": len(sample_ids),
            "sample_ids_sha256": hashlib.sha256("\n".join(sample_ids).encode()).hexdigest()[:16],
            "sample_ids": list(sample_ids),
            "extra": extra_meta or {},
        }
        self.meta_path.write_text(json.dumps(meta, indent=2))
        return self.bin_path

    def exists(self) -> bool:
        return self.meta_path.exists() and self.bin_path.exists()

    def open_readonly(self) -> Tuple[List[str], np.memmap, Dict[str, Any]]:
        meta = json.loads(self.meta_path.read_text())
        mm = np.memmap(
            self.bin_path,
            dtype=np.dtype(meta["dtype"]),
            mode="r",
            shape=tuple(meta["shape"]),
        )
        return meta["sample_ids"], mm, meta
