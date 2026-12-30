"""Unit tests for WINTER shared evaluation harness & all E00-E08 architecture families."""
import numpy as np
import torch

from winter.eval.harness import (
    FramePrediction,
    evaluate_crop_classification,
    evaluate_full_frame_detection,
    profile_model_efficiency,
)
from winter.models import (
    EfficientDepthwiseCNN,
    FOMOCentroidDetector,
    HybridPerceptionPipeline,
    RGBTFusionDetector,
    TileSpec,
    TinyAnchorFreeDetector,
    TinyStandardCNN,
    apply_l1_structured_pruning,
    classical_thermal_candidates,
    distillation_loss,
    quantize_model_int8_dynamic,
    run_tiled_detector,
    sample_train_fraction,
)


def test_eval_harness_full_frame_vs_crop_separation():
    frames = [
        FramePrediction("f1", "fl1", "loc1", [[10, 10, 22, 22]], [[10, 10, 22, 22]], [0.95]),
        FramePrediction("f2", "fl2", "loc1", [[50, 50, 90, 90]], [[50, 50, 90, 90], [200, 200, 220, 220]], [0.90, 0.30]),
        FramePrediction("f3", "fl2", "loc2", [], [[100, 100, 115, 115]], [0.60]),  # negative-only frame with 1 FP
    ]
    res = evaluate_full_frame_detection(frames, score_thresh=0.25, n_bootstrap=50)
    assert res["task_type"] == "full_frame_detection"
    assert res["mAP50"] > 0.5
    assert res["negative_only_frames"]["count"] == 1
    assert res["negative_only_frames"]["false_positives_total"] == 1
    assert res["recall_by_pixel_size"]["lt_16"] == 1.0

    crop_res = evaluate_crop_classification([1, 1, 0, 0], [0.9, 0.8, 0.1, 0.2])
    assert crop_res["task_type"] == "crop_classification"
    assert crop_res["f1"] == 1.0


def test_e00_tiling_and_e01_classical_thermal():
    img = np.zeros((128, 128), dtype=np.float32)
    img[40:46, 50:56] = 255.0  # bright thermal human blob
    boxes, scores = classical_thermal_candidates(img, z_thresh=2.0, min_area=8)
    assert len(boxes) == 1
    assert scores[0] > 0.5

    tb, ts = run_tiled_detector(
        img[:, :, None],
        lambda tile: classical_thermal_candidates(tile[:, :, 0], z_thresh=2.0, min_area=8),
        spec=TileSpec(tile_h=64, tile_w=64, overlap=0.25),
    )
    assert len(tb) == 1


def test_e02_e03_e04_models_and_profiler():
    for tier in ("5k", "25k", "100k", "500k"):
        m2 = TinyStandardCNN(in_channels=1, tier=tier)
        m3 = EfficientDepthwiseCNN(in_channels=1, tier=tier)
        x = torch.randn(2, 1, 32, 32)
        assert m2(x).shape == (2, 2)
        assert m3(x).shape == (2, 2)

    p25 = profile_model_efficiency(TinyStandardCNN(1, "25k"), (1, 1, 32, 32), device="cpu", iters=5)
    assert 10_000 <= p25["params"] <= 40_000
    assert p25["macs_millions"] > 0

    fomo = FOMOCentroidDetector(in_channels=1, base_c=16, stride=4)
    assert fomo(torch.randn(2, 1, 128, 128)).shape == (2, 1, 32, 32)

    af = TinyAnchorFreeDetector(in_channels=1, base_c=16)
    out = af(torch.randn(2, 1, 128, 128))
    assert out["heatmap_logits"].shape == (2, 1, 32, 32)
    assert out["box_reg"].shape == (2, 4, 32, 32)


def test_e05_fusion_e06_hybrid_e07_fraction_e08_compression():
    rgb = torch.randn(2, 3, 64, 64)
    th = torch.randn(2, 1, 32, 32)
    for mode in ("early", "intermediate", "late"):
        fm = RGBTFusionDetector(fusion_mode=mode)
        assert fm(rgb=rgb, thermal=th).shape == (2, 2)
        assert fm(rgb=rgb, thermal=th, drop_rgb=True).shape == (2, 2)
        assert fm(rgb=rgb, thermal=th, drop_thermal=True).shape == (2, 2)

    verifier = EfficientDepthwiseCNN(in_channels=1, tier="5k")
    pipe = HybridPerceptionPipeline(verifier, verify_thresh=0.0)
    frame = np.zeros((128, 128), dtype=np.float32)
    frame[20:26, 30:36] = 255.0
    b1, s1 = pipe.detect_frame(frame)
    b2, s2 = pipe.detect_frame(frame)
    assert len(b1) == 1 and len(b2) == 1

    # Nested fraction sampling
    ids = [f"id_{i:03d}" for i in range(100)]
    s10 = set(sample_train_fraction(ids, 0.10))
    s25 = set(sample_train_fraction(ids, 0.25))
    assert s10.issubset(s25)

    # Compression: pruning, INT8 quantization, distillation
    base = TinyStandardCNN(1, "25k")
    pruned = apply_l1_structured_pruning(base, amount=0.30)
    q_int8 = quantize_model_int8_dynamic(base)
    x = torch.randn(2, 1, 32, 32)
    loss = distillation_loss(pruned(x), base(x), torch.tensor([0, 1]))
    assert torch.isfinite(loss)
    assert q_int8(x).shape == (2, 2)
