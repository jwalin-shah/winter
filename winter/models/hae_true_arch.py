"""Phase 3 & 4 — True HAE Space-to-Depth + GhostConv Architecture & Scratch CNN Families.

Implements:
  - SpaceToDepth (2x2 lossless channel folding, preserving stride-4 small-target spatial detail)
  - GhostModule & GhostBottleneck (cheap linear depthwise feature generation)
  - TrueHaeGhostDetector (Space-to-Depth + Ghost backbone + stride-4 anchor-free heatmap/box head)
  - Flexible scratch crop verifiers for FP2 successive screening:
    StandardCropCNN, ResNetCropCNN, DepthwiseCropCNN, GhostCropCNN, MultiscaleCropCNN
    spanning ~1K to ~1M parameters across 16/32/64/128px inputs.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpaceToDepth(nn.Module):
    """Lossless 2x2 spatial-to-channel folding (HAE-style stem, avoids early strided-conv blur)."""

    def __init__(self, block_size: int = 2):
        super().__init__()
        self.bs = block_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.pixel_unshuffle(x, self.bs)


class GhostModule(nn.Module):
    """Ghost convolution: half intrinsic 1x1 conv + half cheap depthwise 3x3 linear ops."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 1, ratio: int = 2, dw_size: int = 3):
        super().__init__()
        self.out_ch = out_ch
        init_ch = math.ceil(out_ch / ratio)
        new_ch = init_ch * (ratio - 1)
        self.primary = nn.Sequential(
            nn.Conv2d(in_ch, init_ch, kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(init_ch),
            nn.SiLU(inplace=True),
        )
        self.cheap = nn.Sequential(
            nn.Conv2d(init_ch, new_ch, dw_size, padding=dw_size // 2, groups=init_ch, bias=False),
            nn.BatchNorm2d(new_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.primary(x)
        x2 = self.cheap(x1)
        return torch.cat([x1, x2], dim=1)[:, : self.out_ch]


class GhostBottleneck(nn.Module):
    def __init__(self, in_ch: int, mid_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.g1 = GhostModule(in_ch, mid_ch, kernel_size=1)
        self.dw = (
            nn.Sequential(
                nn.Conv2d(mid_ch, mid_ch, 3, stride=stride, padding=1, groups=mid_ch, bias=False),
                nn.BatchNorm2d(mid_ch),
            )
            if stride > 1
            else nn.Identity()
        )
        self.g2 = GhostModule(mid_ch, out_ch, kernel_size=1)
        self.short = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if (stride > 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.g2(self.dw(self.g1(x))) + self.short(x)


class TrueHaeGhostDetector(nn.Module):
    """True HAE-inspired Space-to-Depth + Ghost backbone + Stride-4 heatmap & LTRB box head."""

    def __init__(self, in_ch: int = 1, base_ch: int = 32):
        super().__init__()
        self.s2d = SpaceToDepth(2)  # H/2, W/2, 4*in_ch
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch * 4, base_ch, 3, stride=2, padding=1, bias=False),  # H/4, W/4
            nn.BatchNorm2d(base_ch),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            GhostBottleneck(base_ch, base_ch * 2, base_ch, stride=1),
            GhostBottleneck(base_ch, base_ch * 2, base_ch * 2, stride=2),  # H/8
        )
        self.stage2 = nn.Sequential(
            GhostBottleneck(base_ch * 2, base_ch * 4, base_ch * 2, stride=1),
            GhostBottleneck(base_ch * 2, base_ch * 4, base_ch * 4, stride=2),  # H/16
        )
        # Top-down FPN fusion back to stride-4 (H/4, W/4)
        self.lat2 = nn.Conv2d(base_ch * 4, base_ch, 1)
        self.lat1 = nn.Conv2d(base_ch * 2, base_ch, 1)
        self.fuse = nn.Sequential(
            GhostModule(base_ch * 3, base_ch * 2, kernel_size=3),
            GhostModule(base_ch * 2, base_ch, kernel_size=3),
        )
        self.hm_head = nn.Conv2d(base_ch, 1, 1)    # stride-4 objectness/center heatmap logits
        self.box_head = nn.Conv2d(base_ch, 4, 1)   # stride-4 LTRB offsets (ReLU)

    def encode_features(self, x: torch.Tensor) -> torch.Tensor:
        p2 = self.stem(self.s2d(x))
        p3 = self.stage1(p2)
        p4 = self.stage2(p3)
        u4 = F.interpolate(self.lat2(p4), size=p2.shape[-2:], mode="bilinear", align_corners=False)
        u3 = F.interpolate(self.lat1(p3), size=p2.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([p2, u3, u4], dim=1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.encode_features(x)
        return self.hm_head(feat), F.softplus(self.box_head(feat))


def build_crop_verifier(arch: str, width: int, in_ch: int = 1) -> nn.Module:
    """Build scratch crop classifier for FP2 successive screening (~1K to ~1M params)."""
    if arch == "standard":
        return nn.Sequential(
            nn.Conv2d(in_ch, width, 3, stride=2, padding=1), nn.BatchNorm2d(width), nn.SiLU(),
            nn.Conv2d(width, width * 2, 3, stride=2, padding=1), nn.BatchNorm2d(width * 2), nn.SiLU(),
            nn.Conv2d(width * 2, width * 2, 3, stride=2, padding=1), nn.BatchNorm2d(width * 2), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width * 2, 2),
        )
    if arch == "ghost":
        return nn.Sequential(
            SpaceToDepth(2),
            GhostBottleneck(in_ch * 4, max(8, width * 2), width, stride=2),
            GhostBottleneck(width, max(16, width * 3), width * 2, stride=2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width * 2, 2),
        )
    if arch == "depthwise":
        def _dw(ic, oc, s=2):
            return nn.Sequential(
                nn.Conv2d(ic, ic, 3, stride=s, padding=1, groups=ic, bias=False), nn.BatchNorm2d(ic), nn.SiLU(),
                nn.Conv2d(ic, oc, 1, bias=False), nn.BatchNorm2d(oc), nn.SiLU(),
            )
        return nn.Sequential(
            nn.Conv2d(in_ch, width, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(width), nn.SiLU(),
            _dw(width, width * 2, 2), _dw(width * 2, width * 2, 2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width * 2, 2),
        )
    if arch == "resnet":
        class _ResBlock(nn.Module):
            def __init__(self, ic, oc, s=2):
                super().__init__()
                self.f = nn.Sequential(
                    nn.Conv2d(ic, oc, 3, stride=s, padding=1, bias=False), nn.BatchNorm2d(oc), nn.SiLU(),
                    nn.Conv2d(oc, oc, 3, stride=1, padding=1, bias=False), nn.BatchNorm2d(oc),
                )
                self.s = nn.Conv2d(ic, oc, 1, stride=s, bias=False) if (s > 1 or ic != oc) else nn.Identity()

            def forward(self, x):
                return F.silu(self.f(x) + self.s(x))

        return nn.Sequential(
            nn.Conv2d(in_ch, width, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(width), nn.SiLU(),
            _ResBlock(width, width * 2, 2), _ResBlock(width * 2, width * 2, 2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width * 2, 2),
        )
    if arch == "multiscale":
        class _MS(nn.Module):
            def __init__(self, ic, w):
                super().__init__()
                self.b3 = nn.Conv2d(ic, w, 3, stride=2, padding=1)
                self.b5 = nn.Conv2d(ic, w, 5, stride=2, padding=2)
                self.bn1 = nn.BatchNorm2d(w * 2)
                self.c2 = nn.Sequential(
                    nn.Conv2d(w * 2, w * 2, 3, stride=2, padding=1), nn.BatchNorm2d(w * 2), nn.SiLU(),
                    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(w * 2, 2),
                )

            def forward(self, x):
                h = F.silu(self.bn1(torch.cat([self.b3(x), self.b5(x)], dim=1)))
                return self.c2(h)

        return _MS(in_ch, width)
    raise ValueError(f"Unknown arch: {arch}")


class SmallStandardHeatmapDetector(nn.Module):
    """Low-op-count Standard Conv stride-4 dense heatmap & LTRB box detector (beats Ghost on launch overhead)."""

    def __init__(self, in_ch: int = 1, base_ch: int = 32):
        super().__init__()
        self.s2d = SpaceToDepth(2)  # H/2, W/2, 4*in_ch
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_ch * 4, base_ch, 3, stride=2, padding=1, bias=False),  # H/4
            nn.BatchNorm2d(base_ch), nn.SiLU(inplace=True),
            nn.Conv2d(base_ch, base_ch, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_ch), nn.SiLU(inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, 3, stride=2, padding=1, bias=False),  # H/8
            nn.BatchNorm2d(base_ch * 2), nn.SiLU(inplace=True),
            nn.Conv2d(base_ch * 2, base_ch * 2, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 2), nn.SiLU(inplace=True),
        )
        self.lat2 = nn.Conv2d(base_ch * 2, base_ch, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch), nn.SiLU(inplace=True),
        )
        self.hm_head = nn.Conv2d(base_ch, 1, 1)
        self.box_head = nn.Conv2d(base_ch, 4, 1)

    def encode_features(self, x: torch.Tensor) -> torch.Tensor:
        p2 = self.enc1(self.s2d(x))
        p3 = self.enc2(p2)
        u3 = F.interpolate(self.lat2(p3), size=p2.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([p2, u3], dim=1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.encode_features(x)
        return self.hm_head(feat), F.softplus(self.box_head(feat))


class ShallowStride2HeatmapDetector(nn.Module):
    """Ultra-shallow, low-op-count Standard Conv detector with Stride-2 (H/2, W/2) output head.

    Preserves maximum native-resolution spatial detail for tiny (<16px) wilderness thermal targets
    while keeping Conv+BN operator count tiny for NHWC BF16 / CPU ONNX efficiency.
    """

    out_stride: int = 2

    def __init__(self, in_ch: int = 1, base_ch: int = 24):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, stride=2, padding=1, bias=False),  # H/2, W/2
            nn.BatchNorm2d(base_ch), nn.SiLU(inplace=True),
            nn.Conv2d(base_ch, base_ch, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_ch), nn.SiLU(inplace=True),
        )
        self.ctx = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, 3, stride=2, padding=1, bias=False),  # H/4
            nn.BatchNorm2d(base_ch * 2), nn.SiLU(inplace=True),
            nn.Conv2d(base_ch * 2, base_ch * 2, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 2), nn.SiLU(inplace=True),
        )
        self.lat = nn.Conv2d(base_ch * 2, base_ch, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch), nn.SiLU(inplace=True),
        )
        self.hm_head = nn.Conv2d(base_ch, 1, 1)
        self.box_head = nn.Conv2d(base_ch, 4, 1)

    def encode_features(self, x: torch.Tensor) -> torch.Tensor:
        p1 = self.stem(x)
        p2 = self.ctx(p1)
        u2 = F.interpolate(self.lat(p2), size=p1.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([p1, u2], dim=1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.encode_features(x)
        return self.hm_head(feat), F.softplus(self.box_head(feat))


class ShallowStride4HeatmapDetector(nn.Module):
    """Low-op-count Standard Conv stride-4 detector without SpaceToDepth (direct 3x3 s=2 + s=2)."""

    out_stride: int = 4

    def __init__(self, in_ch: int = 1, base_ch: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, stride=2, padding=1, bias=False),  # H/2
            nn.BatchNorm2d(base_ch), nn.SiLU(inplace=True),
            nn.Conv2d(base_ch, base_ch, 3, stride=2, padding=1, bias=False),  # H/4
            nn.BatchNorm2d(base_ch), nn.SiLU(inplace=True),
        )
        self.ctx = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, 3, stride=2, padding=1, bias=False),  # H/8
            nn.BatchNorm2d(base_ch * 2), nn.SiLU(inplace=True),
            nn.Conv2d(base_ch * 2, base_ch * 2, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 2), nn.SiLU(inplace=True),
        )
        self.lat = nn.Conv2d(base_ch * 2, base_ch, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch), nn.SiLU(inplace=True),
        )
        self.hm_head = nn.Conv2d(base_ch, 1, 1)
        self.box_head = nn.Conv2d(base_ch, 4, 1)

    def encode_features(self, x: torch.Tensor) -> torch.Tensor:
        p2 = self.stem(x)
        p3 = self.ctx(p2)
        u3 = F.interpolate(self.lat(p3), size=p2.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([p2, u3], dim=1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.encode_features(x)
        return self.hm_head(feat), F.softplus(self.box_head(feat))


class ContrastiveProjectionHead(nn.Module):
    """Lightweight global-pooled MLP projection head for NT-Xent contrastive + masked latent SSL."""

    def __init__(self, in_ch: int, proj_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_ch, in_ch),
            nn.SiLU(inplace=True),
            nn.Linear(in_ch, proj_dim),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(feat), dim=-1)
