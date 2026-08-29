"""
Lightweight gait embedding from pose sequences — placeholder for OpenGait / GaitGraph.

Uses motion and limb statistics only (no appearance). Embeddings are L2-normalized for cosine similarity.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

# Indices (COCO 17)
LS, RS = 5, 6
LH, RH = 11, 12
LK, RK = 13, 14
LA, RA = 15, 16


def _safe_mean(xs: List[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def _safe_std(xs: List[float]) -> float:
    return float(np.std(xs)) if len(xs) > 1 else 0.0


def _midpoint(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a + b) * 0.5


class GaitMatcher:
    """
    Stateful buffer optional; core API matches the requested interface:
    - add_pose_sequence(person_id, keypoints)
    - compute_gait_embedding(sequence)
    - compare_embeddings(emb1, emb2)
    """

    def __init__(self) -> None:
        # Optional per-person rolling buffer if callers want centralized storage
        self._buffers: dict[str, List[Optional[np.ndarray]]] = {}

    def add_pose_sequence(self, person_id: str, keypoints: Optional[np.ndarray]) -> None:
        """Append one frame of keypoints for person_id (or None if pose missing)."""
        if person_id not in self._buffers:
            self._buffers[person_id] = []
        self._buffers[person_id].append(None if keypoints is None else np.asarray(keypoints, dtype=np.float32))

    def clear_person(self, person_id: str) -> None:
        self._buffers.pop(person_id, None)

    @staticmethod
    def compute_gait_embedding(sequence: Sequence[Optional[np.ndarray]]) -> np.ndarray:
        """
        Build a fixed-length embedding from a time series of (17,3) keypoints (x,y,conf).
        Uses normalized bbox-relative coords if caller passes normalized keypoints; statistics are scale-aware
        when combined with silhouette elsewhere.

        Returns L2-normalized vector (dim 32).
        """
        frames: List[np.ndarray] = []
        for k in sequence:
            if k is None:
                continue
            kk = np.asarray(k, dtype=np.float32)
            if kk.size == 0:
                continue
            if kk.ndim == 2 and kk.shape[0] >= 17 and kk.shape[1] >= 2:
                frames.append(kk[:17, :3])

        n = len(frames)
        if n < 2:
            return GaitMatcher._zero_embedding()

        # Normalize coordinates per frame by shoulder width scale for translation/scale invariance within crop
        norm_frames: List[np.ndarray] = []
        for k in frames:
            ls, rs = k[LS, :2], k[RS, :2]
            sw = float(np.linalg.norm(ls - rs)) + 1e-6
            nk = k.copy()
            nk[:, 0] = (k[:, 0] - _midpoint(ls, rs)[0]) / sw
            nk[:, 1] = (k[:, 1] - _midpoint(ls, rs)[1]) / sw
            norm_frames.append(nk)

        # Stride proxy: ankle midpoint displacement per step
        ankle_mid: List[np.ndarray] = []
        for k in norm_frames:
            la, ra = k[LA, :2], k[RA, :2]
            ankle_mid.append(_midpoint(la, ra))
        stride_d = [
            float(np.linalg.norm(ankle_mid[t] - ankle_mid[t - 1]))
            for t in range(1, len(ankle_mid))
        ]
        stride_mean = _safe_mean(stride_d)
        stride_std = _safe_std(stride_d)

        sh_y = [float((_midpoint(f[LS, :2], f[RS, :2]))[1]) for f in norm_frames]
        hip_y = [float((_midpoint(f[LH, :2], f[RH, :2]))[1]) for f in norm_frames]
        shoulder_var = _safe_std(sh_y)
        hip_var = _safe_std(hip_y)

        # Average limb lengths in normalized shoulder space (elbows 7,8)
        arm_lens: List[float] = []
        leg_lens: List[float] = []
        le, re = 7, 8
        for f in norm_frames:
            al = 0.5 * (float(np.linalg.norm(f[LS, :2] - f[le, :2])) + float(np.linalg.norm(f[RS, :2] - f[re, :2])))
            arm_lens.append(al)
            ll = 0.5 * (float(np.linalg.norm(f[LH, :2] - f[LK, :2])) + float(np.linalg.norm(f[RH, :2] - f[RK, :2])))
            leg_lens.append(ll)

        mean_arm = _safe_mean(arm_lens)
        mean_leg = _safe_mean(leg_lens)
        var_arm = _safe_std(arm_lens)
        var_leg = _safe_std(leg_lens)

        # Global temporal variance of all keypoints (proxy for overall body dynamics)
        stacked = np.stack([f[:, :2].ravel() for f in norm_frames], axis=0)
        temp_var = float(np.mean(np.var(stacked, axis=0)))

        # Periodicity proxy: FFT energy on ankle vertical oscillation (if enough frames)
        periodicity = 0.0
        if len(ankle_mid) >= 8:
            ys = np.array([p[1] for p in ankle_mid], dtype=np.float64)
            ys = ys - np.mean(ys)
            spec = np.abs(np.fft.rfft(ys))
            periodicity = float(np.sum(spec[1 : max(2, len(spec) // 4)]))

        raw = np.array(
            [
                stride_mean,
                stride_std,
                shoulder_var,
                hip_var,
                mean_arm,
                mean_leg,
                var_arm,
                var_leg,
                temp_var,
                periodicity,
                float(n),
            ],
            dtype=np.float32,
        )
        # Pad / repeat to fixed dim 32 for future swap with deep gait embeddings
        vec = np.zeros(32, dtype=np.float32)
        rep = int(np.ceil(32 / len(raw)))
        long = np.tile(raw, rep)[:32]
        vec[:] = long
        nrm = float(np.linalg.norm(vec)) + 1e-8
        vec = vec / nrm
        return vec

    @staticmethod
    def _zero_embedding() -> np.ndarray:
        v = np.zeros(32, dtype=np.float32)
        v[0] = 1.0
        return v

    @staticmethod
    def compare_embeddings(emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Cosine similarity in [0, 1] when inputs are non-negative; clip for stability."""
        a = np.asarray(emb1, dtype=np.float32).ravel()
        b = np.asarray(emb2, dtype=np.float32).ravel()
        if a.size == 0 or b.size == 0:
            return 0.0
        m = min(a.size, b.size)
        a, b = a[:m], b[:m]
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
        c = float(np.dot(a, b) / denom)
        # Nonnegative gait features yield cosine in [0, 1] after L2 norm; clip for safety.
        return float(max(0.0, min(1.0, c)))
