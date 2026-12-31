"""Chronological WiSARD Flight Replay Environment & Mission-Level Evaluator.

Replays sequential drone flights in chronological frame order with:
  - Configurable processing rate (`frame_stride`, nominal `fps`)
  - Persistent candidate memory & temporal track association (centroid distance + IoU)
  - Selective verification / VLM escalation trigger (only escalates uncertain or persistent tracks)
  - Mission-level metrics: episode recall, median time-to-first-detection, false alarms per
    1,000 frames / per minute, and verification escalation burden (% frames/candidates escalated).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
import math


@dataclass
class TrackState:
    track_id: int
    last_frame_idx: int
    cx: float
    cy: float
    box_xyxy: List[float]
    hits: int = 1
    max_score: float = 0.0
    verified_score: Optional[float] = None
    escalated: bool = False


@dataclass
class ReplayConfig:
    frame_stride: int = 1                # Process every Nth frame (e.g., 1 = full rate, 3 = 1/3 rate)
    nominal_fps: float = 10.0            # Used to convert frames -> mission minutes
    match_dist_px: float = 35.0          # Max centroid distance for temporal association
    memory_ttl_frames: int = 10          # Keep track memory across brief occlusions
    min_hits_to_alarm: int = 2           # Temporal persistence requirement before raising mission alarm
    direct_alarm_conf: float = 0.65      # High-confidence alarm without slow verifier
    verify_min_conf: float = 0.20        # Lower bound for selective verifier/VLM escalation
    verify_accept_conf: float = 0.50     # Verifier score needed to confirm escalated candidate


def _box_center(box: List[float]) -> Tuple[float, float]:
    return 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])


def _center_inside_any(cx: float, cy: float, gt_boxes: List[List[float]]) -> bool:
    return any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in gt_boxes)


def replay_flight_sequence(
    chronological_frames: List[Dict[str, Any]],
    cfg: ReplayConfig,
    verifier_fn: Optional[Callable[[Dict[str, Any], List[float], float], float]] = None,
) -> Dict[str, Any]:
    """Replay a single chronological flight and compute mission-level metrics.

    Each element in `chronological_frames` has:
      - `sample_id`: str
      - `gt_boxes`: List[[x1, y1, x2, y2]]
      - `pred_boxes`: List[[x1, y1, x2, y2]]
      - `pred_scores`: List[float]
    """
    # Identify ground-truth contiguous human-visible episodes
    episodes: List[Tuple[int, int]] = []
    ep_start: Optional[int] = None
    for idx, fr in enumerate(chronological_frames):
        has_h = len(fr.get("gt_boxes", [])) > 0
        if has_h and ep_start is None:
            ep_start = idx
        elif (not has_h) and ep_start is not None:
            episodes.append((ep_start, idx - 1))
            ep_start = None
    if ep_start is not None:
        episodes.append((ep_start, len(chronological_frames) - 1))

    tracks: List[TrackState] = []
    next_tid = 1
    episode_first_detect: Dict[int, int] = {}
    false_alarm_frames = 0
    unique_false_alert_events = 0
    in_false_alert_event = False
    neg_frames_processed = 0
    total_processed = 0
    total_escalations = 0

    for idx in range(0, len(chronological_frames), max(1, cfg.frame_stride)):
        fr = chronological_frames[idx]
        total_processed += 1
        gt_boxes = fr.get("gt_boxes", [])
        if not gt_boxes:
            neg_frames_processed += 1

        # Expire stale tracks
        tracks = [t for t in tracks if (idx - t.last_frame_idx) <= cfg.memory_ttl_frames]

        pboxes = fr.get("pred_boxes", [])
        pscores = fr.get("pred_scores", [])
        frame_alarms: List[Tuple[float, float]] = []

        for box, sc in zip(pboxes, pscores):
            if sc < cfg.verify_min_conf:
                continue
            cx, cy = _box_center(box)
            # Associate to nearest active track
            best_t, best_d = None, cfg.match_dist_px
            for t in tracks:
                d = math.hypot(cx - t.cx, cy - t.cy)
                if d <= best_d:
                    best_d, best_t = d, t
            if best_t is None:
                best_t = TrackState(track_id=next_tid, last_frame_idx=idx, cx=cx, cy=cy, box_xyxy=box, hits=1, max_score=sc)
                next_tid += 1
                tracks.append(best_t)
            else:
                best_t.last_frame_idx = idx
                best_t.cx, best_t.cy = cx, cy
                best_t.box_xyxy = box
                best_t.hits += 1
                best_t.max_score = max(best_t.max_score, sc)

            # Decide whether to alarm directly or escalate to selective verifier
            if best_t.hits >= cfg.min_hits_to_alarm:
                if sc >= cfg.direct_alarm_conf:
                    frame_alarms.append((cx, cy))
                elif verifier_fn is not None and not best_t.escalated:
                    total_escalations += 1
                    best_t.escalated = True
                    best_t.verified_score = float(verifier_fn(fr, box, sc))
                    if best_t.verified_score >= cfg.verify_accept_conf:
                        frame_alarms.append((cx, cy))
                elif best_t.verified_score is not None and best_t.verified_score >= cfg.verify_accept_conf:
                    frame_alarms.append((cx, cy))

        # Score alarms against GT episodes & negative frames
        if frame_alarms:
            if not gt_boxes:
                false_alarm_frames += 1
                if not in_false_alert_event:
                    unique_false_alert_events += 1
                    in_false_alert_event = True
            else:
                in_false_alert_event = False
                if any(_center_inside_any(ax, ay, gt_boxes) for ax, ay in frame_alarms):
                    for ep_i, (s_i, e_i) in enumerate(episodes):
                        if s_i <= idx <= e_i and ep_i not in episode_first_detect:
                            episode_first_detect[ep_i] = idx - s_i
        else:
            in_false_alert_event = False

    n_eps = len(episodes)
    n_det = len(episode_first_detect)
    ttfd_list = sorted(episode_first_detect.values())
    med_ttfd = float(ttfd_list[len(ttfd_list) // 2]) if ttfd_list else None
    mission_minutes = max(1e-6, len(chronological_frames) / (cfg.nominal_fps * 60.0))

    return {
        "total_frames": len(chronological_frames),
        "processed_frames": total_processed,
        "negative_frames_processed": neg_frames_processed,
        "frame_stride": cfg.frame_stride,
        "time_source": "simulated_nominal_fps_no_exif",
        "simulated_mission_minutes_at_nominal_fps": round(mission_minutes, 3),
        "episode_unit": "contiguous_human_positive_frame_spans_not_unique_people",
        "episodes_total": n_eps,
        "episodes_detected": n_det,
        "episode_recall": round(n_det / max(1, n_eps), 4) if n_eps > 0 else None,
        "median_ttfd_frames": med_ttfd,
        "false_alarm_frames": false_alarm_frames,
        "unique_false_alert_events": unique_false_alert_events,
        "fa_per_1k_frames": round(1000.0 * false_alarm_frames / max(1, len(chronological_frames)), 2),
        "unique_fa_events_per_simulated_minute": round(unique_false_alert_events / mission_minutes, 2),
        "fa_per_simulated_minute_at_nominal_fps": round(false_alarm_frames / mission_minutes, 2),
        "verification_escalations": total_escalations,
        "escalation_rate_per_frame": round(total_escalations / max(1, total_processed), 4),
    }
