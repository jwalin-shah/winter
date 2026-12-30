from winter.models.e00_e01_ref_and_classical import TileSpec, classical_thermal_candidates, generate_overlapping_tiles, nms_xyxy, run_tiled_detector
from winter.models.e02_e03_e04_tiny_spatial import EfficientDepthwiseCNN, FOMOCentroidDetector, TinyAnchorFreeDetector, TinyStandardCNN
from winter.models.e05_e06_e07_e08_fusion_hybrid_compress import (
    HybridPerceptionPipeline,
    RGBTFusionDetector,
    apply_l1_structured_pruning,
    distillation_loss,
    quantize_model_int8_dynamic,
    sample_train_fraction,
)
