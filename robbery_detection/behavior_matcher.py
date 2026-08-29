"""
Trajectory / motion behavior features from bbox centers — zones can be layered later.

No appearance: path shape, speed, direction histogram, optional dwell near labeled regions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class Zone:
    """Axis-aligned rectangle in normalized [0,1] frame coordinates (optional)."""

    name: str
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class BehaviorFeatures:
    """Serializable bag for profile storage."""

    direction_hist: List[float]  # 8-bin histogram
    mean_speed: float
    path_length: float
    net_displacement: float
    dwell_zone_fractions: Dict[str, float] = field(default_factory=dict)

    def as_vector(self, zone_names: Sequence[str]) -> np.ndarray:
        """Fixed-size vector for similarity (hist 8 + 3 scalars + one dwell per known zone)."""
        h = np.array(self.direction_hist + [self.mean_speed, self.path_length, self.net_displacement], dtype=np.float32)
        dwell = np.array([self.dwell_zone_fractions.get(z, 0.0) for z in zone_names], dtype=np.float32)
        return np.concatenate([h, dwell])


class BehaviorMatcher:
    """
    Build features from a sequence of (frame_idx, cx, cy) in normalized coordinates [0,1].
    """

    def __init__(self, num_direction_bins: int = 8):
        self.num_direction_bins = num_direction_bins

    @staticmethod
    def centers_from_bboxes(bboxes: Sequence[Sequence[float]]) -> List[Tuple[float, float]]:
        out: List[Tuple[float, float]] = []
        for bb in bboxes:
            if len(bb) != 4:
                continue
            x1, y1, x2, y2 = map(float, bb)
            out.append(((x1 + x2) * 0.5, (y1 + y2) * 0.5))
        return out

    def compute_features(
        self,
        frame_indices: Sequence[int],
        centers_norm: Sequence[Tuple[float, float]],
        zones: Optional[List[Zone]] = None,
    ) -> BehaviorFeatures:
        """
        centers_norm: (cx, cy) per frame in [0,1] relative to frame size (caller normalizes).
        """
        zones = zones or []
        if len(centers_norm) < 2:
            hist = [0.0] * self.num_direction_bins
            return BehaviorFeatures(
                direction_hist=hist,
                mean_speed=0.0,
                path_length=0.0,
                net_displacement=0.0,
                dwell_zone_fractions={z.name: 0.0 for z in zones},
            )

        speeds: List[float] = []
        hist = np.zeros(self.num_direction_bins, dtype=np.float64)
        path_len = 0.0
        dwell_counts = {z.name: 0 for z in zones}

        for t in range(1, len(centers_norm)):
            x0, y0 = centers_norm[t - 1]
            x1, y1 = centers_norm[t]
            dx, dy = x1 - x0, y1 - y0
            dist = float(np.hypot(dx, dy))
            path_len += dist
            df = float(frame_indices[t] - frame_indices[t - 1])
            spd = dist / (df + 1e-6)
            speeds.append(spd)
            if dist > 1e-8:
                ang = np.arctan2(dy, dx)  # [-pi, pi]
                bin_i = int((ang + np.pi) / (2 * np.pi + 1e-9) * self.num_direction_bins) % self.num_direction_bins
                hist[bin_i] += 1.0
            # Dwell: count frames with center inside zone
            cx, cy = x1, y1
            for z in zones:
                if z.x1 <= cx <= z.x2 and z.y1 <= cy <= z.y2:
                    dwell_counts[z.name] += 1

        ssum = float(hist.sum())
        if ssum > 0:
            hist = hist / ssum
        else:
            hist[:] = 1.0 / self.num_direction_bins

        x0, y0 = centers_norm[0]
        x1, y1 = centers_norm[-1]
        net_disp = float(np.hypot(x1 - x0, y1 - y0))

        nframes = max(1, len(centers_norm))
        dwell_fracs = {z.name: float(dwell_counts[z.name] / nframes) for z in zones}

        return BehaviorFeatures(
            direction_hist=hist.astype(float).tolist(),
            mean_speed=float(np.mean(speeds)) if speeds else 0.0,
            path_length=float(path_len),
            net_displacement=net_disp,
            dwell_zone_fractions=dwell_fracs,
        )

    def compare(
        self,
        a: BehaviorFeatures,
        b: BehaviorFeatures,
        zone_order: Optional[Sequence[str]] = None,
    ) -> float:
        """Cosine similarity on concatenated feature vector."""
        zn: List[str] = []
        if zone_order is not None:
            zn = list(zone_order)
        else:
            zn = sorted(set(a.dwell_zone_fractions.keys()) | set(b.dwell_zone_fractions.keys()))
        va = a.as_vector(zn)
        vb = b.as_vector(zn)
        denom = (np.linalg.norm(va) * np.linalg.norm(vb)) + 1e-8
        c = float(np.dot(va, vb) / denom)
        return float(max(0.0, min(1.0, c)))
