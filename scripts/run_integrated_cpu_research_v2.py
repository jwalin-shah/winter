#!/usr/bin/env python3
"""Phase 2 (v2) — Rigorous Flight-Disjoint CPU Wilderness Visual Intelligence Research.

Addresses all methodological upgrades:
  1. Expanded scale: up to 3,000 crops per category across all 26 p2_train flights.
  2. Strict flight-disjoint evaluation: fit 7-feature classifier on p2_train (26 flights)
     and evaluate strictly on p2_val (3 unseen flights) — NO random 80/20 crop split!
  3. Evaluates BOTH oracle-centered AND candidate-centered / localization-jittered (±4..8px) crops.
  4. Genuine multiscale anomaly detection (3/11, 5/21, 9/35 DoG) including BOTH bright (+DoG)
     and dark (-DoG) anomalies.
  5. Measures center-hit recall (candidate center inside GT box), candidate coverage, and
     IoU >= 0.30 / 0.50 vs investigation burden (5, 10, 20, 40, 80 candidates/frame).
  6. Generates per-cluster visual verification gallery PNG (4 clusters x 8 actual hard-neg patches).
  7. Persists expanded feature matrix to NVMe via MemmapFeatureCache.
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

from winter.data.shared_interface import MemmapFeatureCache, extract_patch_math_features

DATA_ROOT = Path("/mnt/scratch/winter_data")
REPO_ROOT = Path("/mnt/nvme/winter")
CACHE_DIR = Path("/mnt/scratch/winter_cache")
OUT_DIR = Path("/mnt/scratch/winter_integrated_cpu_out")
FEAT_NAMES = ["mean", "std", "p95_minus_p50", "center_border_snr", "laplacian_var", "grad_mean", "entropy_16bin"]


def _crop_32(img: np.ndarray, cx: int, cy: int, size: int = 32) -> np.ndarray:
    h, w = img.shape[:2]
    half = size // 2
    x1, y1 = max(0, cx - half), max(0, cy - half)
    x2, y2 = min(w, cx + half), min(h, cy + half)
    patch = img[y1:y2, x1:x2]
    if patch.size == 0:
        return np.zeros((size, size), dtype=np.uint8)
    return cv2.resize(patch, (size, size), interpolation=cv2.INTER_LINEAR)


def multiscale_bright_dark_anomalies(
    img: np.ndarray,
    top_k: int = 80,
    min_dist: int = 12,
    include_dark: bool = True,
) -> List[Tuple[int, int, float, int, str]]:
    """Genuine multiscale DoG anomaly detector: scales (3/11, 5/21, 9/35), bright (+DoG) & dark (-DoG)."""
    f = img.astype(np.float32)
    best_resp = np.zeros_like(f)
    best_rad = np.full(f.shape, 12, dtype=np.int32)
    best_pol = np.ones(f.shape, dtype=np.int8)  # +1 bright, -1 dark

    for k_small, k_large, rad in [(3, 11, 10), (5, 21, 16), (9, 35, 24)]:
        dog = cv2.GaussianBlur(f, (k_small, k_small), 0) - cv2.GaussianBlur(f, (k_large, k_large), 0)
        z = (dog - dog.mean()) / (dog.std() + 1e-5)
        mag = np.abs(z) if include_dark else np.maximum(0.0, z)
        better = mag > best_resp
        best_resp[better] = mag[better]
        best_rad[better] = rad
        best_pol[better] = np.where(z[better] >= 0, 1, -1)

    dil = cv2.dilate(best_resp, np.ones((min_dist, min_dist), np.uint8))
    ys, xs = np.where((best_resp == dil) & (best_resp > 1.5))
    if len(xs) == 0:
        return []
    scores = best_resp[ys, xs]
    order = np.argsort(-scores)[:top_k]
    return [
        (int(xs[i]), int(ys[i]), float(scores[i]), int(best_rad[ys[i], xs[i]]), "bright" if best_pol[ys[i], xs[i]] > 0 else "dark")
        for i in order
    ]


def _box_iou(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1e-6, ua)


def collect_split_crops(
    sample_ids: List[str],
    raw: Dict[str, dict],
    root: Path,
    rng: np.random.Generator,
    max_per_class: int,
    keep_hn_patches: bool = False,
) -> Dict[str, object]:
    h_oracle, h_jitter, bg, hn = [], [], [], []
    hn_patches: List[np.ndarray] = []
    ids = list(sample_ids)
    rng.shuffle(ids)
    for sid in ids:
        if len(h_oracle) >= max_per_class and len(bg) >= max_per_class and len(hn) >= max_per_class:
            break
        r = raw[sid]
        img = cv2.imread(str(root / r["file_path"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        hh, ww = img.shape[:2]
        if r["boxes_xyxy"] and len(h_oracle) < max_per_class:
            for b in r["boxes_xyxy"][:2]:
                if len(h_oracle) >= max_per_class:
                    break
                cx, cy = int(0.5 * (b[0] + b[2])), int(0.5 * (b[1] + b[3]))
                f_or = extract_patch_math_features(_crop_32(img, cx, cy, 32))
                h_oracle.append([f_or[k] for k in FEAT_NAMES])
                # Localization jitter simulating candidate-centered extraction (±4..8px)
                jx = int(rng.choice([-1, 1]) * rng.integers(4, 9))
                jy = int(rng.choice([-1, 1]) * rng.integers(4, 9))
                f_jt = extract_patch_math_features(_crop_32(img, cx + jx, cy + jy, 32))
                h_jitter.append([f_jt[k] for k in FEAT_NAMES])
        elif (not r["boxes_xyxy"]) and (len(bg) < max_per_class or len(hn) < max_per_class):
            if len(bg) < max_per_class:
                cx, cy = int(rng.integers(20, max(21, ww - 20))), int(rng.integers(20, max(21, hh - 20)))
                f_bg = extract_patch_math_features(_crop_32(img, cx, cy, 32))
                bg.append([f_bg[k] for k in FEAT_NAMES])
            if len(hn) < max_per_class:
                peaks = multiscale_bright_dark_anomalies(img, top_k=3, min_dist=20, include_dark=True)
                for px, py, _, _, _ in peaks[:2]:
                    if len(hn) >= max_per_class:
                        break
                    patch = _crop_32(img, px, py, 32)
                    f_hn = extract_patch_math_features(patch)
                    hn.append([f_hn[k] for k in FEAT_NAMES])
                    if keep_hn_patches:
                        hn_patches.append(patch)
    return {
        "h_oracle": np.asarray(h_oracle, dtype=np.float32),
        "h_jitter": np.asarray(h_jitter, dtype=np.float32),
        "bg": np.asarray(bg, dtype=np.float32),
        "hn": np.asarray(hn, dtype=np.float32),
        "hn_patches": hn_patches,
    }


def save_cluster_gallery(hn_patches: List[np.ndarray], labels: np.ndarray, cluster_meta: Dict[str, dict], out_png: Path) -> None:
    cell = 88
    cols = 8
    w_img = cols * cell + 20
    h_img = 4 * (cell + 28) + 12
    canvas = Image.new("RGB", (w_img, h_img), (16, 18, 24))
    draw = ImageDraw.Draw(canvas)
    for c in range(4):
        idxs = np.where(labels == c)[0][:cols]
        y0 = c * (cell + 28) + 6
        cm = cluster_meta[f"cluster_{c}"]
        title = f"Cluster {c} (n={cm['count']}): mean={cm['mean_intensity']} snr={cm['center_border_snr']} lap={cm['laplacian_var']}"
        draw.text((10, y0), title, fill=(235, 240, 250))
        for j, idx in enumerate(idxs):
            tile = cv2.resize(hn_patches[int(idx)], (cell - 6, cell - 6), interpolation=cv2.INTER_NEAREST)
            rgb = cv2.applyColorMap(tile, cv2.COLORMAP_INFERNO)[:, :, ::-1]
            canvas.paste(Image.fromarray(rgb), (10 + j * cell, y0 + 20))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p2 = json.loads((REPO_ROOT / "splits/wisard_p2_flight_grouped_v2.json").read_text())
    raw = {
        r["sample_id"]: r
        for l in (DATA_ROOT / "manifests/wisard_canonical_v1.jsonl").read_text().splitlines()
        if l.strip() and (r := json.loads(l))
    }
    root = DATA_ROOT / "wisard/extracted"
    rng = np.random.default_rng(42)

    # 1. Expanded flight-disjoint crop extraction: 2,500/class on p2_train (26 flights) & 1,000/class on p2_val (3 unseen flights)
    tr = collect_split_crops(p2["splits"]["train"], raw, root, rng, max_per_class=2500, keep_hn_patches=True)
    va = collect_split_crops(p2["splits"]["val"], raw, root, rng, max_per_class=1000, keep_hn_patches=False)

    # Persist expanded NVMe memmap cache
    all_rows = np.vstack([tr["h_oracle"], tr["h_jitter"], tr["bg"], tr["hn"]])
    all_ids = (
        [f"tr_hor_{i}" for i in range(len(tr["h_oracle"]))]
        + [f"tr_hjt_{i}" for i in range(len(tr["h_jitter"]))]
        + [f"tr_bg_{i}" for i in range(len(tr["bg"]))]
        + [f"tr_hn_{i}" for i in range(len(tr["hn"]))]
    )
    mm_path = MemmapFeatureCache(CACHE_DIR, "wisard_p2_train_math_features_v2_expanded").write(
        all_ids, all_rows, extra_meta={"features": FEAT_NAMES}
    )

    # 2. Strict Flight-Disjoint Evaluation (fit on p2_train -> evaluate on unseen p2_val flights!)
    def _fit_eval(X_tr_pos, X_tr_neg, X_va_pos, X_va_neg):
        Xtr = np.vstack([X_tr_pos, X_tr_neg])
        ytr = np.array([1] * len(X_tr_pos) + [0] * len(X_tr_neg))
        Xva = np.vstack([X_va_pos, X_va_neg])
        yva = np.array([1] * len(X_va_pos) + [0] * len(X_va_neg))
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=500).fit(sc.transform(Xtr), ytr)
        return round(float(roc_auc_score(yva, clf.predict_proba(sc.transform(Xva))[:, 1])), 4)

    flight_disjoint_aucs = {
        "oracle_human_vs_bg_unseen_flights": _fit_eval(tr["h_oracle"], tr["bg"], va["h_oracle"], va["bg"]),
        "oracle_human_vs_hard_neg_unseen_flights": _fit_eval(tr["h_oracle"], tr["hn"], va["h_oracle"], va["hn"]),
        "jittered_human_vs_hard_neg_unseen_flights": _fit_eval(tr["h_jitter"], tr["hn"], va["h_jitter"], va["hn"]),
        "oracle_trained_on_jittered_eval_unseen_flights": _fit_eval(tr["h_oracle"], tr["hn"], va["h_jitter"], va["hn"]),
    }

    # 3. Hard-negative k=4 clustering + visual verification gallery
    km = KMeans(n_clusters=4, random_state=42, n_init=10).fit(StandardScaler().fit_transform(tr["hn"]))
    clusters = {}
    for c in range(4):
        m = km.labels_ == c
        clusters[f"cluster_{c}"] = {
            "count": int(m.sum()),
            "mean_intensity": round(float(tr["hn"][m, 0].mean()), 1),
            "center_border_snr": round(float(tr["hn"][m, 3].mean()), 2),
            "laplacian_var": round(float(tr["hn"][m, 4].mean()), 1),
            "entropy": round(float(tr["hn"][m, 6].mean()), 2),
        }
    cluster_png = OUT_DIR / "hard_negative_clusters_k4_gallery.png"
    save_cluster_gallery(tr["hn_patches"], km.labels_, clusters, cluster_png)

    # 4. Multiscale bright+dark vs bright-only anomaly detection on p2_val (500 frames)
    sample_val = rng.choice(p2["splits"]["val"], size=min(500, len(p2["splits"]["val"])), replace=False)
    budgets = [5, 10, 20, 40, 80]
    curves = {}
    for mode_name, inc_dark in [("multiscale_bright_only", False), ("multiscale_bright_and_dark", True)]:
        center_hit = {b: 0 for b in budgets}
        iou30 = {b: 0 for b in budgets}
        iou50 = {b: 0 for b in budgets}
        frames_covered = {b: 0 for b in budgets}
        pos_frames = 0
        total_gt = 0
        for sid in sample_val:
            r = raw[sid]
            if not r["boxes_xyxy"]:
                continue
            img = cv2.imread(str(root / r["file_path"]), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            pos_frames += 1
            peaks = multiscale_bright_dark_anomalies(img, top_k=80, min_dist=12, include_dark=inc_dark)
            cands = [([x - rad, y - rad, x + rad, y + rad], x, y) for x, y, _, rad, _ in peaks]
            frame_hit_b = {b: False for b in budgets}
            for gt in r["boxes_xyxy"]:
                total_gt += 1
                gx1, gy1, gx2, gy2 = gt
                for b in budgets:
                    sub = cands[:b]
                    c_hit = any(gx1 <= cx <= gx2 and gy1 <= cy <= gy2 for _, cx, cy in sub)
                    best_i = max((_box_iou(gt, box) for box, _, _ in sub), default=0.0)
                    if c_hit:
                        center_hit[b] += 1
                        frame_hit_b[b] = True
                    if best_i >= 0.30:
                        iou30[b] += 1
                    if best_i >= 0.50:
                        iou50[b] += 1
            for b in budgets:
                if frame_hit_b[b]:
                    frames_covered[b] += 1
        curves[mode_name] = {
            "val_pos_frames": pos_frames,
            "total_gt_humans": total_gt,
            "by_burden": {
                str(b): {
                    "center_hit_recall": round(center_hit[b] / max(1, total_gt), 4),
                    "frame_coverage": round(frames_covered[b] / max(1, pos_frames), 4),
                    "recall_iou30": round(iou30[b] / max(1, total_gt), 4),
                    "recall_iou50": round(iou50[b] / max(1, total_gt), 4),
                }
                for b in budgets
            },
        }

    report = {
        "memmap_cache_path": str(mm_path),
        "memmap_shape": list(all_rows.shape),
        "train_crop_counts": {k: len(tr[k]) for k in ("h_oracle", "h_jitter", "bg", "hn")},
        "val_unseen_flight_crop_counts": {k: len(va[k]) for k in ("h_oracle", "h_jitter", "bg", "hn")},
        "flight_disjoint_7feat_classifier_aucs": flight_disjoint_aucs,
        "hard_negative_clusters_k4": clusters,
        "cluster_gallery_png": str(cluster_png),
        "multiscale_anomaly_curves": curves,
    }
    out_json = OUT_DIR / "integrated_cpu_research_v2_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
