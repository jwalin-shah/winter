"""E02 (Tiny Standard CNNs: ~5K/25K/100K/500K), E03 (Depthwise Separable CNNs), and E04 (Spatial FOMO & Tiny Anchor-Free)."""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# E02 — Tiny Standard CNNs (~5K, 25K, 100K, 500K random-init params)
# ---------------------------------------------------------------------------
E02_CHANNELS = {
    "5k": (8, 12, 16, 16),
    "25k": (16, 24, 36, 48),
    "100k": (24, 48, 72, 96),
    "500k": (48, 96, 160, 224),
}


class TinyStandardCNN(nn.Module):
    """Random-init tiny standard CNN for crop verification (RGB=3, Thermal=1, RGB-T=4)."""
    def __init__(self, in_channels: int = 1, tier: str = "25k", num_classes: int = 2):
        super().__init__()
        c1, c2, c3, c4 = E02_CHANNELS[tier]
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, c1, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c1), nn.ReLU(inplace=True),
            nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c2), nn.ReLU(inplace=True),
            nn.Conv2d(c2, c3, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c3), nn.ReLU(inplace=True),
            nn.Conv2d(c3, c4, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c4), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(c4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x).flatten(1))


# ---------------------------------------------------------------------------
# E03 — Efficient Depthwise-Separable CNNs (Matched Parameter Budgets)
# ---------------------------------------------------------------------------
class DepthwiseSepBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, 3, stride=stride, padding=1, groups=cin, bias=False)
        self.bn1 = nn.BatchNorm2d(cin)
        self.pw = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu6(self.bn1(self.dw(x)), inplace=True)
        return F.relu6(self.bn2(self.pw(x)), inplace=True)


E03_CHANNELS = {
    "5k": (12, 24, 32, 48),
    "25k": (24, 48, 80, 128),
    "100k": (48, 96, 160, 256),
    "500k": (96, 192, 320, 512),
}


class EfficientDepthwiseCNN(nn.Module):
    """MobileNet-inspired depthwise-separable CNN matched to E02 parameter tiers."""
    def __init__(self, in_channels: int = 1, tier: str = "25k", num_classes: int = 2):
        super().__init__()
        c1, c2, c3, c4 = E03_CHANNELS[tier]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU6(inplace=True),
        )
        self.blocks = nn.Sequential(
            DepthwiseSepBlock(c1, c2, stride=2),
            DepthwiseSepBlock(c2, c2, stride=1),
            DepthwiseSepBlock(c2, c3, stride=2),
            DepthwiseSepBlock(c3, c3, stride=1),
            DepthwiseSepBlock(c3, c4, stride=2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(c4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.stem(x)).flatten(1))


# ---------------------------------------------------------------------------
# E04 — Spatial Detection: FOMO Centroid Heatmap & Tiny Anchor-Free Detector
# ---------------------------------------------------------------------------
class FOMOCentroidDetector(nn.Module):
    """FOMO-inspired stride-4/stride-8 dense centroid heatmap detector (high-res, zero anchor overhead)."""
    def __init__(self, in_channels: int = 1, base_c: int = 24, stride: int = 4):
        super().__init__()
        assert stride in (4, 8)
        layers = [
            nn.Conv2d(in_channels, base_c, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(base_c), nn.ReLU6(inplace=True),
            DepthwiseSepBlock(base_c, base_c * 2, stride=2),
            DepthwiseSepBlock(base_c * 2, base_c * 2, stride=1),
        ]
        if stride == 8:
            layers.append(DepthwiseSepBlock(base_c * 2, base_c * 4, stride=2))
            out_c = base_c * 4
        else:
            layers.append(DepthwiseSepBlock(base_c * 2, base_c * 3, stride=1))
            out_c = base_c * 3
        self.backbone = nn.Sequential(*layers)
        self.heatmap_head = nn.Conv2d(out_c, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (B, 1, H/stride, W/stride) centroid logits."""
        return self.heatmap_head(self.backbone(x))


class TinyAnchorFreeDetector(nn.Module):
    """Tiny FCOS/CenterNet-inspired anchor-free detector predicting (heatmap, wh, offset) on high-res stride-4 map."""
    def __init__(self, in_channels: int = 1, base_c: int = 32):
        super().__init__()
        self.s1 = nn.Sequential(
            nn.Conv2d(in_channels, base_c, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(base_c), nn.ReLU6(inplace=True),
            DepthwiseSepBlock(base_c, base_c * 2, stride=2),  # stride 4
        )
        self.s2 = DepthwiseSepBlock(base_c * 2, base_c * 4, stride=2)  # stride 8
        self.up = nn.Conv2d(base_c * 4, base_c * 2, 1, bias=False)
        self.fuse = DepthwiseSepBlock(base_c * 2, base_c * 2, stride=1)
        self.cls_head = nn.Conv2d(base_c * 2, 1, 1)
        self.box_head = nn.Conv2d(base_c * 2, 4, 1)  # (dx, dy, log_w, log_h)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        f4 = self.s1(x)
        f8 = self.s2(f4)
        f = self.fuse(f4 + F.interpolate(self.up(f8), size=f4.shape[-2:], mode="bilinear", align_corners=False))
        return {"heatmap_logits": self.cls_head(f), "box_reg": self.box_head(f)}
