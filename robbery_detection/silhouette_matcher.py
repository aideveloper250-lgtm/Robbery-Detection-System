"""
Body geometry / silhouette features from bbox + keypoints — no color or texture.

Feature vector is L2-normalized; similarity via cosine (or Euclidean on same scale).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

LS, RS = 5, 6
LH, RH = 11, 12
LK, RK = 13, 14
LA, RA = 15, 16


class SilhouetteMatcher:
    @staticmethod
    def compute_features(
        bbox: List[float],
        keypoints: Optional[np.ndarray],
        frame_width: Optional[float] = None,
        frame_height: Optional[float] = None,
    ) -> np.ndarray:
        """
        Build a fixed-length geometry descriptor (dim 16).
        If keypoints missing, use bbox-only ratios (weaker but still scale-free aspect cues).
        """
        x1, y1, x2, y2 = [float(x) for x in bbox]
        w = max(1e-6, x2 - x1)
        h = max(1e-6, y2 - y1)
        aspect = w / h

        if keypoints is None or keypoints.shape[0] < 17:
            raw = np.array([h, w, aspect, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            vec = np.zeros(16, dtype=np.float32)
            vec[: len(raw)] = raw
            return SilhouetteMatcher._l2_normalize(vec)

        k = np.asarray(keypoints, dtype=np.float32)[:17, :3]
        # Normalize keypoints into bbox [0,1] x [0,1] for scale invariance to camera distance
        px = (k[:, 0] - x1) / w
        py = (k[:, 1] - y1) / h
        conf = k[:, 2]

        def dist(i: int, j: int) -> float:
            if conf[i] < 0.1 or conf[j] < 0.1:
                return 0.0
            dx = px[i] - px[j]
            dy = py[i] - py[j]
            return float(np.hypot(dx, dy))

        shoulder_w = dist(LS, RS)
        hip_w = dist(LH, RH)
        torso_h = float(np.hypot((px[LS] + px[RS]) * 0.5 - (px[LH] + px[RH]) * 0.5, (py[LS] + py[RS]) * 0.5 - (py[LH] + py[RH]) * 0.5))
        leg_l = 0.5 * (dist(LH, LK) + dist(RH, RK)) + 0.5 * (dist(LK, LA) + dist(RK, RA))

        # Ratios relative to height in normalized box space (h is 1 in py units)
        torso_ratio = torso_h / (h / h)  # normalized coords: height span is 1
        leg_ratio = leg_l  # already normalized by bbox height implicitly

        raw = np.array(
            [
                aspect,
                shoulder_w,
                hip_w,
                shoulder_w / (hip_w + 1e-6),
                torso_ratio,
                leg_ratio,
                dist(LS, LH),
                dist(RS, RH),
                float(np.mean(conf)),
                float(np.std(conf[:5])),  # upper body visibility variance
            ],
            dtype=np.float32,
        )
        vec = np.zeros(16, dtype=np.float32)
        vec[: len(raw)] = raw
        return SilhouetteMatcher._l2_normalize(vec)

    @staticmethod
    def _l2_normalize(v: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v)) + 1e-8
        return (v / n).astype(np.float32)

    @staticmethod
    def compare_features(f1: np.ndarray, f2: np.ndarray) -> float:
        """Cosine similarity in [0, 1] for nonnegative feature vectors."""
        a = np.asarray(f1, dtype=np.float32).ravel()
        b = np.asarray(f2, dtype=np.float32).ravel()
        m = min(a.size, b.size)
        if m == 0:
            return 0.0
        a, b = a[:m], b[:m]
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
        c = float(np.dot(a, b) / denom)
        return float(max(0.0, min(1.0, c)))

    @staticmethod
    def euclidean_similarity(f1: np.ndarray, f2: np.ndarray, sigma: float = 1.0) -> float:
        """Map distance to [0,1] with Gaussian kernel."""
        a = np.asarray(f1, dtype=np.float32).ravel()
        b = np.asarray(f2, dtype=np.float32).ravel()
        m = min(a.size, b.size)
        d = float(np.linalg.norm(a[:m] - b[:m]))
        return float(np.exp(-(d * d) / (2 * sigma * sigma)))
