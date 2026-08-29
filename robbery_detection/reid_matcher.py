"""
Fuses gait, silhouette, behavior, and optional VLM scores into a single match quality in [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .behavior_matcher import BehaviorFeatures, BehaviorMatcher
from .gait_matcher import GaitMatcher
from .reid_config import ReIDConfig
from .silhouette_matcher import SilhouetteMatcher


@dataclass
class ReidScoreBreakdown:
    gait: float
    silhouette: float
    behavior: float
    vlm: float
    final: float


class ReidMatcher:
    def __init__(self, config: ReIDConfig):
        self.config = config
        self.gait_matcher = GaitMatcher()
        self.silhouette_matcher = SilhouetteMatcher()
        self.behavior_matcher = BehaviorMatcher()

    def fuse(
        self,
        gait_score: float,
        silhouette_score: float,
        behavior_score: float,
        vlm_score: Optional[float] = None,
    ) -> float:
        g, s, b, v_w = self.config.normalized_weights()
        v = 0.0 if vlm_score is None else float(vlm_score)
        return float(g * gait_score + s * silhouette_score + b * behavior_score + v_w * v)

    def compare_profiles(
        self,
        gait_emb_a: np.ndarray,
        gait_emb_b: np.ndarray,
        sil_f_a: np.ndarray,
        sil_f_b: np.ndarray,
        beh_a: BehaviorFeatures,
        beh_b: BehaviorFeatures,
        vlm_score: Optional[float] = None,
    ) -> ReidScoreBreakdown:
        gs = GaitMatcher.compare_embeddings(gait_emb_a, gait_emb_b)
        ss = SilhouetteMatcher.compare_features(sil_f_a, sil_f_b)
        bs = self.behavior_matcher.compare(beh_a, beh_b)
        final = self.fuse(gs, ss, bs, vlm_score)
        return ReidScoreBreakdown(
            gait=gs,
            silhouette=ss,
            behavior=bs,
            vlm=0.0 if vlm_score is None else float(vlm_score),
            final=final,
        )

    # Hook for future: plug VLM re-verification given crops / metadata
    @staticmethod
    def placeholder_vlm_score() -> Optional[float]:
        """Return None so fusion ignores VLM unless you wire a real scorer."""
        return None
