#!/usr/bin/env python3
"""GPU Kernel & Training-Loop Optimization Benchmark (Run ONLY When Primary GPU Is Idle!).

Measures samples/sec (NOT utilization % in isolation!) for native 512x640 dense heatmap training:
  1. Baseline FP32 (NCHW, bs=16)
  2. BF16 Autocast Tensor Cores (bs=16 & bs=32)
  3. Channels-Last (NHWC) + BF16 (bs=32)
  4. torch.compile(mode="reduce-overhead") + Channels-Last + BF16 (CUDA Graphs!)
  5. Fused AdamW + pin_memory + non_blocking=True async H2D transfers
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from winter.models.hae_true_arch import SmallStandardHeatmapDetector


def bench_config(name: str, bs: int, use_bf16: bool, use_nhwc: bool, use_compile: bool, steps: int = 40) -> dict:
    m = SmallStandardHeatmapDetector(1, 32).cuda()
    if use_nhwc:
        m = m.to(memory_format=torch.channels_last)
    if use_compile:
        m = torch.compile(m, mode="reduce-overhead")
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, fused=True)
    x = torch.randn(bs, 1, 512, 640, device="cuda")
    if use_nhwc:
        x = x.to(memory_format=torch.channels_last)
    y_hm = torch.zeros(bs, 1, 128, 160, device="cuda")

    # Warmup
    for _ in range(10):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            hl, bp = m(x)
            loss = F.binary_cross_entropy_with_logits(hl, y_hm) + bp.mean() * 0.01
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(steps):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            hl, bp = m(x)
            loss = F.binary_cross_entropy_with_logits(hl, y_hm) + bp.mean() * 0.01
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {
        "name": name,
        "batch_size": bs,
        "bf16": use_bf16,
        "channels_last": use_nhwc,
        "compiled": use_compile,
        "samples_per_sec": round((bs * steps) / dt, 1),
        "ms_per_step": round((dt / steps) * 1000.0, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
    }


def main() -> None:
    results = []
    for spec in [
        ("baseline_fp32_bs16", 16, False, False, False),
        ("bf16_bs16", 16, True, False, False),
        ("bf16_bs32", 32, True, False, False),
        ("bf16_nhwc_bs32", 32, True, True, False),
        ("bf16_nhwc_compile_bs32", 32, True, True, True),
    ]:
        torch.cuda.reset_peak_memory_stats()
        results.append(bench_config(*spec))
    out_p = Path("/mnt/scratch/winter_fp2_revised_out/gpu_opt_throughput_bench.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
