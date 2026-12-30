"""E05 (Sensor Fusion + Missing Modality), E06 (Hybrid Perception + Temporal Tracker), E07 (Learning Efficiency), E08 (Compression)."""
from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune

from winter.models.e00_e01_ref_and_classical import classical_thermal_candidates
from winter.models.e02_e03_e04_tiny_spatial import DepthwiseSepBlock, EfficientDepthwiseCNN


# ---------------------------------------------------------------------------
# E05 — RGB-Thermal Sensor Fusion (Early, Intermediate, Late + Missing-Modality Robustness)
# ---------------------------------------------------------------------------
class _TinyEncoder(nn.Module):
    def __init__(self, cin: int, c_out: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, 16, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU6(inplace=True),
            DepthwiseSepBlock(16, 32, stride=2),
            DepthwiseSepBlock(32, c_out, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RGBTFusionDetector(nn.Module):
    """Supports 'early', 'intermediate', and 'late' fusion with explicit missing-modality handling."""
    def __init__(self, fusion_mode: str = "intermediate", num_classes: int = 2, feat_c: int = 64):
        super().__init__()
        assert fusion_mode in ("early", "intermediate", "late")
        self.fusion_mode = fusion_mode
        if fusion_mode == "early":
            self.enc = _TinyEncoder(4, feat_c)
            self.head = nn.Linear(feat_c, num_classes)
        elif fusion_mode == "intermediate":
            self.rgb_enc = _TinyEncoder(3, feat_c)
            self.th_enc = _TinyEncoder(1, feat_c)
            self.fuse_conv = DepthwiseSepBlock(feat_c * 2, feat_c, stride=1)
            self.head = nn.Linear(feat_c, num_classes)
        else:  # late
            self.rgb_enc = _TinyEncoder(3, feat_c)
            self.th_enc = _TinyEncoder(1, feat_c)
            self.rgb_head = nn.Linear(feat_c, num_classes)
            self.th_head = nn.Linear(feat_c, num_classes)
            self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        rgb: Optional[torch.Tensor] = None,
        thermal: Optional[torch.Tensor] = None,
        drop_rgb: bool = False,
        drop_thermal: bool = False,
    ) -> torch.Tensor:
        assert rgb is not None or thermal is not None
        if drop_rgb and rgb is not None:
            rgb = torch.zeros_like(rgb)
        if drop_thermal and thermal is not None:
            thermal = torch.zeros_like(thermal)

        if self.fusion_mode == "early":
            assert rgb is not None and thermal is not None
            if rgb.shape[-2:] != thermal.shape[-2:]:
                thermal = F.interpolate(thermal, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([rgb, thermal], dim=1)
            return self.head(self.enc(x).mean(dim=(-2, -1)))

        if self.fusion_mode == "intermediate":
            f_rgb = self.rgb_enc(rgb) if rgb is not None else None
            f_th = self.th_enc(thermal) if thermal is not None else None
            if f_rgb is None:
                f_rgb = torch.zeros_like(f_th)
            if f_th is None:
                f_th = torch.zeros_like(f_rgb)
            if f_rgb.shape[-2:] != f_th.shape[-2:]:
                f_th = F.interpolate(f_th, size=f_rgb.shape[-2:], mode="bilinear", align_corners=False)
            f = self.fuse_conv(torch.cat([f_rgb, f_th], dim=1))
            return self.head(f.mean(dim=(-2, -1)))

        # Late fusion
        w = torch.sigmoid(self.alpha)
        l_rgb = self.rgb_head(self.rgb_enc(rgb).mean(dim=(-2, -1))) if (rgb is not None and not drop_rgb) else None
        l_th = self.th_head(self.th_enc(thermal).mean(dim=(-2, -1))) if (thermal is not None and not drop_thermal) else None
        if l_rgb is None:
            return l_th
        if l_th is None:
            return l_rgb
        return w * l_th + (1.0 - w) * l_rgb


# ---------------------------------------------------------------------------
# E06 — Hybrid Perception: Classical Proposer + Tiny Neural Verifier + Temporal Consistency
# ---------------------------------------------------------------------------
class HybridPerceptionPipeline:
    """Classical thermal candidate proposer -> Tiny CNN crop verifier -> IoU temporal tracker."""
    def __init__(self, verifier: nn.Module, crop_size: int = 32, z_thresh: float = 2.5, verify_thresh: float = 0.5):
        self.verifier = verifier.eval()
        self.crop_size = crop_size
        self.z_thresh = z_thresh
        self.verify_thresh = verify_thresh
        self._prev_boxes: np.ndarray = np.zeros((0, 4), dtype=np.float32)

    @torch.no_grad()
    def detect_frame(self, thermal_hw: np.ndarray, device: str = "cpu") -> Tuple[np.ndarray, np.ndarray]:
        cand_boxes, cand_scores = classical_thermal_candidates(thermal_hw, z_thresh=self.z_thresh)
        if len(cand_boxes) == 0:
            self._prev_boxes = np.zeros((0, 4), dtype=np.float32)
            return cand_boxes, cand_scores

        h, w = thermal_hw.shape
        crops = []
        for x1, y1, x2, y2 in cand_boxes:
            patch = thermal_hw[int(y1):int(y2), int(x1):int(x2)].astype(np.float32)
            t = torch.from_numpy(patch)[None, None, :, :]
            t = F.interpolate(t, size=(self.crop_size, self.crop_size), mode="bilinear", align_corners=False)
            t = (t - t.mean()) / (t.std() + 1e-5)
            crops.append(t)
        batch = torch.cat(crops, dim=0).to(device)
        probs = F.softmax(self.verifier(batch), dim=-1)[:, 1].cpu().numpy()

        # Simple temporal boost if matched to previous frame track (IoU >= 0.25)
        if len(self._prev_boxes) > 0:
            for i, b in enumerate(cand_boxes):
                ix1 = np.maximum(b[0], self._prev_boxes[:, 0])
                iy1 = np.maximum(b[1], self._prev_boxes[:, 1])
                ix2 = np.minimum(b[2], self._prev_boxes[:, 2])
                iy2 = np.minimum(b[3], self._prev_boxes[:, 3])
                inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                a1 = (b[2] - b[0]) * (b[3] - b[1])
                a2 = (self._prev_boxes[:, 2] - self._prev_boxes[:, 0]) * (self._prev_boxes[:, 3] - self._prev_boxes[:, 1])
                if np.max(inter / np.maximum(1e-9, a1 + a2 - inter)) >= 0.25:
                    probs[i] = min(1.0, float(probs[i]) * 1.15)

        keep = probs >= self.verify_thresh
        out_b, out_s = cand_boxes[keep], probs[keep]
        self._prev_boxes = out_b
        return out_b, out_s


# ---------------------------------------------------------------------------
# E07 — Learning Efficiency Helpers (Data-Fraction Stratified Subsampling)
# ---------------------------------------------------------------------------
def sample_train_fraction(sample_ids: List[str], fraction: float, seed: int = 42) -> List[str]:
    """Deterministic nested data-fraction subsampler (e.g., 10% subset is nested inside 25% subset)."""
    assert 0.0 < fraction <= 1.0
    rng = np.random.RandomState(seed)
    perm = list(rng.permutation(sorted(sample_ids)))
    k = max(1, int(round(len(perm) * fraction)))
    return perm[:k]


# ---------------------------------------------------------------------------
# E08 — Compression: Structured Pruning, INT8 Dynamic Quantization, Logit Distillation
# ---------------------------------------------------------------------------
def apply_l1_structured_pruning(model: nn.Module, amount: float = 0.30) -> nn.Module:
    """Prune Conv2d channels via L1 norm and remove reparameterization hooks for real sparsity."""
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, nn.Conv2d) and mod.groups == 1 and mod.out_channels >= 8:
            prune.ln_structured(mod, name="weight", amount=amount, n=1, dim=0)
            prune.remove(mod, "weight")
    return m


def quantize_model_int8_dynamic(model: nn.Module) -> nn.Module:
    """Apply PyTorch dynamic INT8 quantization to Linear layers (safe on CPU/ARM/x86)."""
    m = copy.deepcopy(model).cpu().eval()
    return torch.ao.quantization.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8)


def distillation_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, labels: torch.Tensor, temp: float = 3.0, alpha: float = 0.5) -> torch.Tensor:
    ce = F.cross_entropy(student_logits, labels)
    kl = F.kl_div(
        F.log_softmax(student_logits / temp, dim=-1),
        F.softmax(teacher_logits.detach() / temp, dim=-1),
        reduction="batchmean",
    ) * (temp * temp)
    return (1.0 - alpha) * ce + alpha * kl
