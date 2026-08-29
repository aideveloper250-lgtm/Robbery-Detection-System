"""Configuration for long-term identity (ReID) layer — weights, TTL, thresholds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class ReIDConfig:
    """Tunable parameters for profile memory and score fusion."""

    # How long a lost profile stays eligible for re-association (frames).
    lost_profile_ttl_frames: int = 300

    # Minimum pose frames before gait embedding is considered reliable.
    min_pose_frames_for_gait: int = 10

    # Fusion weights (should sum to ~1.0 for interpretability; renormalization applied if VLM used).
    gait_weight: float = 0.5
    silhouette_weight: float = 0.25
    behavior_weight: float = 0.25
    # Optional VLM verification score in [0, 1]; weight 0 disables by default.
    vlm_weight: float = 0.0

    # Cosine similarity on fused score is not used — fusion is linear on component scores in [0,1].
    reid_match_threshold: float = 0.55

    # Ultralytics pose checkpoint, e.g. yolov8n-pose.pt. None = mock / no keypoints.
    pose_model_path: Optional[str] = None

    # Ring buffer sizes for trajectory and appearance-free features.
    max_recent_bboxes: int = 30
    max_recent_keypoint_frames: int = 60

    # Next person_id counter is owned by ProfileManager; this is only for tests / deserialization.
    initial_person_counter: int = 1

    # Optional: archive lost profiles instead of dropping after TTL (cap list size).
    max_archived_profiles: int = 500

    def normalized_weights(self) -> Tuple[float, float, float, float]:
        """Return (gait, silhouette, behavior, vlm) summing to 1.0 when vlm_weight > 0."""
        g, s, b, v = (
            self.gait_weight,
            self.silhouette_weight,
            self.behavior_weight,
            self.vlm_weight,
        )
        total = g + s + b + v
        if total <= 0:
            return 0.5, 0.25, 0.25, 0.0
        return g / total, s / total, b / total, v / total
