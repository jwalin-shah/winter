"""Versioned WiSARD-Enriched v1.0 Annotation Layer Schema & Immutability Guards.

Design invariants:
  1. Original ground-truth annotations (`original_gt_ref`) are strictly read-only references
     and MUST NEVER be overwritten or mutated.
  2. Teacher proposals, pseudo-labels, masks, tracks, and pose/occlusion tags carry explicit
     provenance (`teacher_id`, `model_revision`, `prompt_or_config`, `confidence`) and
     `verification_status` (`unverified_proposal` | `human_confirmed` | `human_rejected`).
  3. Unverified pseudo-labels are NEVER treated as ground truth in evaluation metrics.
  4. Strict flight-disjoint split provenance (`train` | `val` | `frozen_test_untouched`) is
     recorded on every record; frozen `p2_test` is excluded during teacher selection and
     annotation pipeline development.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


SCHEMA_VERSION = "wisard_enriched_v1.0"


@dataclass
class TeacherBoxProposal:
    box_xyxy: List[float]
    score: float
    teacher_id: str
    proposal_kind: str  # "missing_human_proposal" | "refined_gt_box" | "hard_negative"
    matched_gt_index: Optional[int] = None
    iou_with_gt: Optional[float] = None
    verification_status: str = "unverified_proposal"


@dataclass
class SegmentationMaskRef:
    teacher_id: str  # e.g., "facebook/sam3.1" or "facebook/sam2.1-hiera-large"
    box_xyxy: List[float]
    score: float
    area_px: int
    rle_counts_path_or_inline: str  # compact COCO RLE or memmap pointer
    verification_status: str = "unverified_proposal"


@dataclass
class TemporalTrackAnnotation:
    track_id: str
    flight_id: str
    frame_index: int
    box_xyxy: List[float]
    velocity_px_per_frame: List[float]
    track_confidence: float
    tracker_id: str  # e.g., "kalman_appearance_gru_v1" or "sam_video_prop"


@dataclass
class PoseOcclusionProposal:
    box_xyxy: List[float]
    pose_label: str       # "standing" | "crouching" | "prone" | "moving" | "unknown"
    occlusion_level: str  # "clear" | "partial_canopy" | "heavy_occlusion" | "unknown"
    teacher_id: str
    confidence: float
    verification_status: str = "unverified_proposal"


@dataclass
class RGBThermalCorrespondence:
    paired_sample_id: Optional[str]
    paired_modality: Optional[str]   # "rgb" | "thermal"
    pairing_mode: str                # "exact_flight_and_frame_index" | "unpaired"
    homography_3x3: Optional[List[List[float]]] = None
    registration_rmse_px: Optional[float] = None


@dataclass
class WiSARDEnrichedRecord:
    schema_version: str = SCHEMA_VERSION
    sample_id: str = ""
    flight_id: str = ""
    location_id: str = ""
    modality: str = "thermal"  # "thermal" | "rgb"
    split_partition: str = "train"  # "train" | "val" (frozen_test excluded during dev!)
    # 1. Original immutable GT reference
    original_gt_ref: Dict[str, Any] = field(default_factory=dict)  # {file_path, sha256, boxes_xyxy, immutable: True}
    # 2. Proposed missing human annotations
    proposed_missing_humans: List[TeacherBoxProposal] = field(default_factory=list)
    # 3. Refined bounding boxes (IoU-matched to original GT without mutating original_gt_ref)
    refined_boxes: List[TeacherBoxProposal] = field(default_factory=list)
    # 4. Segmentation masks
    segmentation_masks: List[SegmentationMaskRef] = field(default_factory=list)
    # 5. Temporal tracks
    temporal_tracks: List[TemporalTrackAnnotation] = field(default_factory=list)
    # 6. Pose and occlusion proposals
    pose_occlusion_proposals: List[PoseOcclusionProposal] = field(default_factory=list)
    # 7. Hard negatives (high-confidence non-human teacher/detector FPs strictly in train/dev)
    hard_negatives: List[TeacherBoxProposal] = field(default_factory=list)
    # 8. Dense teacher embeddings and logits (pointers to FP16 memmaps to avoid JSON bloat)
    dense_teacher_cache_refs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # 9. RGB-thermal correspondence
    rgbt_correspondence: Optional[RGBThermalCorrespondence] = None
    # 10. Teacher disagreement and annotation uncertainty
    teacher_disagreement: Dict[str, Any] = field(default_factory=dict)  # {box_iou_entropy, score_std, n_teachers_agreeing}
    # 11. Human verification status & provenance
    human_verification_status: str = "unverified_original_gt_only"
    provenance: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
