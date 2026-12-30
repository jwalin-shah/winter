#!/usr/bin/env python3
"""Phase 2 — Parallel CPU Wilderness Visual Intelligence Research Suite.

Runs strictly on host CPUs (zero GPU interference, zero frozen-test tuning):
  1. Mathematical separability analysis: Oracle human crops vs confirmed-negative background crops
     vs hard-negative clutter peaks (from p2_train / p2_val only!).
  2. Persists derived feature matrix to NVMe via MemmapFeatureCache (/mnt/scratch/winter_cache/).
  3. Multiscale DoG anomaly candidate-recall vs investigation-burden curve on p2_val (500 frames).
  4. Hard-negative clutter clustering (k=4 k-means on p2_train confirmed-negative DoG peaks).
  5. Generates actual visual diagnostic image gallery PNG (Oracle Humans vs Hard-Negative Clutter
     vs Normal Backgrounds + [Raw | RobustNorm | LocalDoG] comparison).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from winter.data.shared_interface import (
    MemmapFeatureCache,
    compute_thermal_representations,
    extract_patch_math_features,
)

DATA_ROOT = Path("/mnt/scratch/winter_data")
REPO_ROOT = Path("/mnt/nvme/winter")
CACHE_DIR = Path("/mnt/scratch/winter_cache")
OUT_DIR = Path("/mnt/scratch/winter_integrated_cpu_out")


def _crop_32(img: np.ndarray, cx: int, cy: int, size: int = 32) -> np.ndarray:
    h, w = img.shape[:2]
    half = size // 2
    x1, y1 = max(0, cx - half), max(0, cy - half)
    x2, y2 = min(w, cx + half), min(h, cy + half)
    patch = img[y1:y2, x1:x2]
    if patch.size == 0:
        return np.zeros((size, size), dtype=np.uint8)
    return cv2.resize(patch, (size, size), interpolation=cv2.INTER_LINEAR)


def _find_dog_peaks(img: np.ndarray, top_k: int = 40, min_dist: int = 16) -> List[Tuple[int, int, float]]:
    g1 = cv2.GaussianBlur(img.astype(np.float32), (3, 3), 0)
    g2 = cv2.GaussianBlur(img.astype(np.float32), (15, 15), 0)
    dog = g1 - g2
    dog_norm = (dog - dog.mean()) / (dog.std() + 1e-5)
    # Local max suppression via dilation
    dil = cv2.dilate(dog_norm, np.ones((min_dist, min_dist), np.uint8))
    ys, xs = np.where((dog_norm == dil) & (dog_norm > 1.5))
    if len(xs) == 0:
        return []
    scores = dog_norm[ys, xs]
    order = np.argsort(-scores)[:top_k]
    return [(int(xs[i]), int(ys[i]), float(scores[i])) for i in order]


def _box_iou(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1e-6, ua)


def build_gallery(
    human_patches: List[np.ndarray],
    hard_neg_patches: List[np.ndarray],
    bg_patches: List[np.ndarray],
    sample_frame: np.ndarray,
    out_png: Path,
) -> None:
    cell = 96
    cols = 6
    # 3 rows of 6 patches (humans, hard negs, normal bg) + 1 bottom row showing Raw | RobustNorm | LocalDoG
    w_img = cols * cell + 20
    h_img = 3 * (cell + 26) + 220
    canvas = Image.new("RGB", (w_img, h_img), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)

    row_specs = [
        ("Row 1: Oracle Human Crops (WiSARD p2_train/val)", human_patches[:cols]),
        ("Row 2: Hard-Negative Clutter Peaks (Confirmed-Neg p2_train)", hard_neg_patches[:cols]),
        ("Row 3: Random Confirmed-Negative Backgrounds", bg_patches[:cols]),
    ]
    for r_idx, (title, patches) in enumerate(row_specs):
        y0 = r_idx * (cell + 26) + 6
        draw.text((10, y0), title, fill=(230, 235, 245))
        for c_idx, p in enumerate(patches):
            tile = cv2.resize(p, (cell - 6, cell - 6), interpolation=cv2.INTER_NEAREST)
            rgb = cv2.applyColorMap(tile, cv2.COLORMAP_INFERNO)[:, :, ::-1]
            canvas.paste(Image.fromarray(rgb), (10 + c_idx * cell, y0 + 20))

    # Bottom strip: Raw | RobustP5P95 | LocalDoG on a clutter-heavy validation frame
    y_bot = 3 * (cell + 26) + 12
    draw.text((10, y_bot), "Row 4: Clutter Frame Comparison — [Raw]  |  [Robust p5-p95 Norm]  |  [Local DoG]", fill=(230, 235, 245))
    reps = compute_thermal_representations(sample_frame)
    strip_w = (w_img - 36) // 3
    for i, key in enumerate(["raw", "robust_p5_p95", "local_dog"]):
        im = cv2.resize(reps[key], (strip_w, 175), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
        canvas.paste(Image.fromarray(rgb), (10 + i * (strip_w + 8), y_bot + 22))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p2 = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    raw: Dict[str, dict] = {}
    for l in (DATA_ROOT / "manifests/wisard_canonical_v1.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            raw[r["sample_id"]] = r
    root = DATA_ROOT / "wisard/extracted"
    rng = np.random.default_rng(42)

    # 1. Collect crops strictly from p2_train (for fitting/clustering) & p2_val (for evaluation)
    feat_names = ["mean", "std", "p95_minus_p50", "center_border_snr", "laplacian_var", "grad_mean", "entropy_16bin"]
    human_feats, bg_feats, hard_neg_feats = [], [], []
    human_patches, bg_patches, hard_neg_patches = [], [], []
    cache_ids, cache_rows = [], []

    train_ids = list(p2["splits"]["train"])
    rng.shuffle(train_ids)
    for sid in train_ids:
        if len(human_feats) >= 500 and len(bg_feats) >= 500 and len(hard_neg_feats) >= 500:
            break
        r = raw[sid]
        img = cv2.imread(str(root / r["file_path"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape[:2]
        if r["boxes_xyxy"] and len(human_feats) < 500:
            b = r["boxes_xyxy"][0]
            cx, cy = int(0.5 * (b[0] + b[2])), int(0.5 * (b[1] + b[3]))
            p = _crop_32(img, cx, cy, 32)
            f = extract_patch_math_features(p)
            vec = [f[k] for k in feat_names]
            human_feats.append(vec)
            cache_ids.append(f"human_{sid}")
            cache_rows.append(vec)
            if len(human_patches) < 12:
                human_patches.append(p)
        elif (not r["boxes_xyxy"]) and (len(bg_feats) < 500 or len(hard_neg_feats) < 500):
            if len(bg_feats) < 500:
                cx, cy = int(rng.integers(20, max(21, w - 20))), int(rng.integers(20, max(21, h - 20)))
                p = _crop_32(img, cx, cy, 32)
                f = extract_patch_math_features(p)
                vec = [f[k] for k in feat_names]
                bg_feats.append(vec)
                cache_ids.append(f"bg_{sid}")
                cache_rows.append(vec)
                if len(bg_patches) < 12:
                    bg_patches.append(p)
            if len(hard_neg_feats) < 500:
                peaks = _find_dog_peaks(img, top_k=2, min_dist=20)
                if peaks:
                    cx, cy, _ = peaks[0]
                    p = _crop_32(img, cx, cy, 32)
                    f = extract_patch_math_features(p)
                    vec = [f[k] for k in feat_names]
                    hard_neg_feats.append(vec)
                    cache_ids.append(f"hardneg_{sid}")
                    cache_rows.append(vec)
                    if len(hard_neg_patches) < 12:
                        hard_neg_patches.append(p)

    # Persist derived features to NVMe MemmapFeatureCache
    mm_cache = MemmapFeatureCache(CACHE_DIR, "wisard_p2_train_math_features_v1")
    mm_path = mm_cache.write(cache_ids, np.asarray(cache_rows, dtype=np.float32), extra_meta={"features": feat_names})

    H = np.asarray(human_feats, dtype=np.float32)
    B = np.asarray(bg_feats, dtype=np.float32)
    HN = np.asarray(hard_neg_feats, dtype=np.float32)

    # Per-feature univariate AUC (Human vs Random BG, and Human vs Hard-Negative Clutter!)
    sep_report = {}
    for idx, fname in enumerate(feat_names):
        auc_bg = roc_auc_score([1] * len(H) + [0] * len(B), np.concatenate([H[:, idx], B[:, idx]]))
        auc_hn = roc_auc_score([1] * len(H) + [0] * len(HN), np.concatenate([H[:, idx], HN[:, idx]]))
        sep_report[fname] = {
            "human_mean": round(float(H[:, idx].mean()), 2),
            "bg_mean": round(float(B[:, idx].mean()), 2),
            "hard_neg_mean": round(float(HN[:, idx].mean()), 2),
            "auc_human_vs_bg": round(float(max(auc_bg, 1.0 - auc_bg)), 4),
            "auc_human_vs_hard_neg": round(float(max(auc_hn, 1.0 - auc_hn)), 4),
        }

    # Joint linear separability (LogReg on 7 math features, 80/20 split)
    X_hn = np.vstack([H, HN])
    y_hn = np.array([1] * len(H) + [0] * len(HN))
    perm = rng.permutation(len(y_hn))
    tr_i, va_i = perm[: int(0.8 * len(perm))], perm[int(0.8 * len(perm)) :]
    sc = StandardScaler().fit(X_hn[tr_i])
    clf = LogisticRegression(max_iter=500).fit(sc.transform(X_hn[tr_i]), y_hn[tr_i])
    joint_auc_hn = float(roc_auc_score(y_hn[va_i], clf.predict_proba(sc.transform(X_hn[va_i]))[:, 1]))

    # Hard-negative clustering (k=4)
    km = KMeans(n_clusters=4, random_state=42, n_init=10).fit(StandardScaler().fit_transform(HN))
    clusters = {}
    for c in range(4):
        mask = km.labels_ == c
        clusters[f"cluster_{c}"] = {
            "count": int(mask.sum()),
            "mean_intensity": round(float(HN[mask, 0].mean()), 1),
            "center_border_snr": round(float(HN[mask, 3].mean()), 2),
            "laplacian_var": round(float(HN[mask, 4].mean()), 1),
            "entropy": round(float(HN[mask, 6].mean()), 2),
        }

    # Multiscale DoG candidate-recall vs investigation burden on p2_val (400 frames)
    val_ids = list(p2["splits"]["val"])
    sample_val = rng.choice(val_ids, size=min(400, len(val_ids)), replace=False)
    budgets = [5, 10, 20, 40, 80]
    hit30 = {b: 0 for b in budgets}
    hit50 = {b: 0 for b in budgets}
    total_gt = 0
    clutter_sample_frame = None
    best_dog_std = -1.0

    for sid in sample_val:
        r = raw[sid]
        img = cv2.imread(str(root / r["file_path"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        g1 = cv2.GaussianBlur(img.astype(np.float32), (3, 3), 0)
        g2 = cv2.GaussianBlur(img.astype(np.float32), (15, 15), 0)
        ds = float((g1 - g2).std())
        if ds > best_dog_std:
            best_dog_std = ds
            clutter_sample_frame = img
        if not r["boxes_xyxy"]:
            continue
        peaks = _find_dog_peaks(img, top_k=80, min_dist=12)
        cands = [[x - 14, y - 14, x + 14, y + 14] for x, y, _ in peaks]
        for gt in r["boxes_xyxy"]:
            total_gt += 1
            for b in budgets:
                best_iou = max((_box_iou(gt, c) for c in cands[:b]), default=0.0)
                if best_iou >= 0.30:
                    hit30[b] += 1
                if best_iou >= 0.50:
                    hit50[b] += 1

    cand_curve = {
        str(b): {
            "recall_iou30": round(hit30[b] / max(1, total_gt), 4),
            "recall_iou50": round(hit50[b] / max(1, total_gt), 4),
        }
        for b in budgets
    }

    gallery_png = OUT_DIR / "winter_cpu_diagnostic_gallery.png"
    build_gallery(human_patches, hard_neg_patches, bg_patches, clutter_sample_frame, gallery_png)

    report = {
        "memmap_cache_path": str(mm_path),
        "memmap_shape": [len(cache_rows), len(feat_names)],
        "counts": {"humans": len(H), "random_bg": len(B), "hard_neg_clutter": len(HN)},
        "mathematical_separability": sep_report,
        "joint_linear_auc_human_vs_hard_neg": round(joint_auc_hn, 4),
        "hard_negative_clusters_k4": clusters,
        "val_candidate_recall_vs_burden": {"val_frames": len(sample_val), "total_gt_humans": total_gt, "curve": cand_curve},
        "gallery_png": str(gallery_png),
    }
    out_json = OUT_DIR / "integrated_cpu_research_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
