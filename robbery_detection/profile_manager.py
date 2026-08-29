"""
Persistent person identities on top of ByteTrack (temporary track_id).

track_id: short-term from ByteTrack
person_id: long-term; multiple track_ids may map to one person_id after re-identification
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .behavior_matcher import BehaviorFeatures, Zone
from .gait_matcher import GaitMatcher
from .pose_extractor import PoseExtractorBase, build_pose_extractor
from .reid_config import ReIDConfig
from .reid_matcher import ReidMatcher, ReidScoreBreakdown
from .silhouette_matcher import SilhouetteMatcher


def _deque_maxlen(maxlen: int) -> Deque:
    return deque(maxlen=maxlen)


@dataclass
class PersonProfile:
    person_id: str
    current_track_ids: List[int] = field(default_factory=list)
    last_track_id: Optional[int] = None
    first_seen_frame: int = 0
    last_seen_frame: int = 0

    # "active" = visible recently; "lost" = awaiting TTL or reid; "matched" = re-associated this frame (optional tag)
    status: str = "active"

    recent_bboxes: Deque[List[float]] = field(default_factory=lambda: _deque_maxlen(30))
    recent_centers: Deque[Tuple[float, float]] = field(default_factory=lambda: _deque_maxlen(30))
    recent_centers_norm: Deque[Tuple[float, float]] = field(default_factory=lambda: _deque_maxlen(30))
    frame_indices: Deque[int] = field(default_factory=lambda: _deque_maxlen(30))
    recent_keypoints: Deque[Optional[np.ndarray]] = field(default_factory=lambda: _deque_maxlen(60))

    gait_embedding: Optional[np.ndarray] = None
    silhouette_features: Optional[np.ndarray] = None
    behavior_features: Optional[BehaviorFeatures] = None

    match_history: List[Dict[str, Any]] = field(default_factory=list)

    # Reserved for future crop-based VLM / audit (not populated by default).
    recent_crops_paths: List[str] = field(default_factory=list)

    lost_at_frame: Optional[int] = None


class ProfileManager:
    """
    Owns active / lost / archived profiles and assigns person_id per detection.
    """

    def __init__(
        self,
        config: Optional[ReIDConfig] = None,
        pose_extractor: Optional[PoseExtractorBase] = None,
        zones: Optional[List[Zone]] = None,
    ):
        self.config = config or ReIDConfig()
        self.pose_extractor = pose_extractor or build_pose_extractor(self.config.pose_model_path)
        self.reid = ReidMatcher(self.config)
        self.behavior_matcher = self.reid.behavior_matcher
        self.zones = zones or []

        self.active_profiles: Dict[str, PersonProfile] = {}
        self.lost_profiles: Dict[str, PersonProfile] = {}
        self.archived_profiles: List[PersonProfile] = []

        self._track_to_person: Dict[int, str] = {}
        self._person_counter = self.config.initial_person_counter

        # Short probe history for tracks not yet linked (usually empty after first frame)
        self._probe_keypoints: Dict[int, Deque[Optional[np.ndarray]]] = {}
        self._probe_centers_norm: Dict[int, Deque[Tuple[float, float]]] = {}
        self._probe_frames: Dict[int, Deque[int]] = {}

    def _next_person_id(self) -> str:
        pid = f"person_{self._person_counter:04d}"
        self._person_counter += 1
        return pid

    def _purge_expired_lost(self, frame_id: int) -> None:
        ttl = self.config.lost_profile_ttl_frames
        expired: List[str] = []
        for pid, prof in self.lost_profiles.items():
            lf = prof.lost_at_frame or prof.last_seen_frame
            if frame_id - lf > ttl:
                expired.append(pid)
        for pid in expired:
            p = self.lost_profiles.pop(pid)
            p.status = "lost"
            if len(self.archived_profiles) < self.config.max_archived_profiles:
                self.archived_profiles.append(p)

    def _normalize_center(self, bbox: Sequence[float], fw: float, fh: float) -> Tuple[float, float]:
        x1, y1, x2, y2 = map(float, bbox)
        cx = ((x1 + x2) * 0.5) / max(fw, 1.0)
        cy = ((y1 + y2) * 0.5) / max(fh, 1.0)
        return cx, cy

    def _update_probe_buffers(
        self,
        tid: int,
        frame_id: int,
        center_n: Tuple[float, float],
        kpts: Optional[np.ndarray],
    ) -> None:
        if tid not in self._probe_keypoints:
            self._probe_keypoints[tid] = deque(maxlen=self.config.max_recent_keypoint_frames)
            self._probe_centers_norm[tid] = deque(maxlen=self.config.max_recent_bboxes)
            self._probe_frames[tid] = deque(maxlen=self.config.max_recent_bboxes)
        self._probe_keypoints[tid].append(kpts)
        self._probe_centers_norm[tid].append(center_n)
        self._probe_frames[tid].append(frame_id)

    def _clear_probe(self, tid: int) -> None:
        self._probe_keypoints.pop(tid, None)
        self._probe_centers_norm.pop(tid, None)
        self._probe_frames.pop(tid, None)

    def _compute_behavior(self, prof: PersonProfile) -> BehaviorFeatures:
        frames = list(prof.frame_indices)
        centers = list(prof.recent_centers_norm)
        return self.behavior_matcher.compute_features(frames, centers, self.zones)

    def _rolling_silhouette(self, prev: Optional[np.ndarray], new_vec: np.ndarray, alpha: float = 0.3) -> np.ndarray:
        if prev is None:
            return new_vec
        m = min(prev.size, new_vec.size)
        blended = (1.0 - alpha) * prev[:m] + alpha * new_vec[:m]
        return SilhouetteMatcher._l2_normalize(blended)

    def _try_reidentify(
        self,
        tid: int,
        frame_id: int,
        bbox: List[float],
        fw: float,
        fh: float,
        kpts: Optional[np.ndarray],
    ) -> Tuple[Optional[str], Optional[ReidScoreBreakdown]]:
        """Return (matched_person_id or None, best score breakdown or None)."""
        self._update_probe_buffers(tid, frame_id, self._normalize_center(bbox, fw, fh), kpts)

        seq = list(self._probe_keypoints.get(tid, []))
        gait_emb = GaitMatcher.compute_gait_embedding(seq)
        sil = SilhouetteMatcher.compute_features(bbox, kpts, fw, fh)

        frames = list(self._probe_frames.get(tid, []))
        centers = list(self._probe_centers_norm.get(tid, []))
        cand_beh = self.behavior_matcher.compute_features(frames, centers, self.zones)

        best_pid: Optional[str] = None
        best_breakdown: Optional[ReidScoreBreakdown] = None

        for pid, lost in self.lost_profiles.items():
            g_l = lost.gait_embedding
            if g_l is None:
                g_l = GaitMatcher._zero_embedding()
            s_l = lost.silhouette_features
            if s_l is None:
                s_l = sil  # weak fallback
            b_l = lost.behavior_features or cand_beh

            br = self.reid.compare_profiles(
                gait_emb,
                g_l,
                sil,
                s_l,
                cand_beh,
                b_l,
                vlm_score=ReidMatcher.placeholder_vlm_score(),
            )
            if best_breakdown is None or br.final > best_breakdown.final:
                best_breakdown = br
                best_pid = pid

        if best_breakdown is not None and best_pid is not None:
            if best_breakdown.final >= self.config.reid_match_threshold:
                return best_pid, best_breakdown

        # Fallback: if no pose at all, rely more on behavior + silhouette (still no color)
        if best_breakdown is not None and best_pid is not None and kpts is None:
            if best_breakdown.silhouette * 0.5 + best_breakdown.behavior * 0.5 >= self.config.reid_match_threshold:
                return best_pid, best_breakdown

        return None, best_breakdown

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        detections: List[Dict[str, Any]],
        frame_id: int,
        frame_width: Optional[float],
        frame_height: Optional[float],
    ) -> None:
        """
        Mutates each person detection dict in place: adds person_id, reid_status, optional keypoints_xy.
        """
        fw = float(frame_width or frame_bgr.shape[1])
        fh = float(frame_height or frame_bgr.shape[0])

        self._purge_expired_lost(frame_id)

        person_dets: List[Dict[str, Any]] = []
        for d in detections:
            cls = str(d.get("class", "")).lower()
            tid = int(d.get("track_id", -1))
            if cls == "person" and tid >= 0:
                person_dets.append(d)

        kpt_map: Dict[int, Optional[np.ndarray]] = self.pose_extractor.extract_for_tracks(frame_bgr, person_dets)

        current_tids = {int(d["track_id"]) for d in person_dets}

        # 1) Tracks that disappeared: mark profiles lost
        vanished_tids = set(self._track_to_person.keys()) - current_tids
        for vt in vanished_tids:
            pid = self._track_to_person.pop(vt, None)
            if pid is None:
                continue
            prof = self.active_profiles.get(pid)
            if prof is None:
                continue
            if vt in prof.current_track_ids:
                prof.current_track_ids = [t for t in prof.current_track_ids if t != vt]
            prof.last_track_id = vt
            if not prof.current_track_ids:
                prof.status = "lost"
                prof.lost_at_frame = frame_id
                self.active_profiles.pop(pid, None)
                self.lost_profiles[pid] = prof
                prof.match_history.append(
                    {"frame": frame_id, "event": "track_lost", "track_id": vt}
                )

        # 2) Update or assign each visible person track
        for d in person_dets:
            tid = int(d["track_id"])
            bbox = d.get("bbox", [])
            if len(bbox) != 4:
                continue
            kpts = kpt_map.get(tid)

            center = self._normalize_center(bbox, fw, fh)
            pid = self._track_to_person.get(tid)

            if pid is not None and pid in self.active_profiles:
                prof = self.active_profiles[pid]
                prof.status = "active"
                prof.last_seen_frame = frame_id
                prof.last_track_id = tid
                if tid not in prof.current_track_ids:
                    prof.current_track_ids.append(tid)
                prof.recent_bboxes.append(list(map(float, bbox)))
                prof.recent_centers.append(
                    ((float(bbox[0]) + float(bbox[2])) * 0.5, (float(bbox[1]) + float(bbox[3])) * 0.5)
                )
                prof.recent_centers_norm.append(center)
                prof.frame_indices.append(frame_id)
                prof.recent_keypoints.append(kpts if kpts is None else np.asarray(kpts, dtype=np.float32))

                sil = SilhouetteMatcher.compute_features(bbox, kpts, fw, fh)
                prof.silhouette_features = self._rolling_silhouette(prof.silhouette_features, sil)
                prof.behavior_features = self._compute_behavior(prof)

                if len([x for x in prof.recent_keypoints if x is not None]) >= self.config.min_pose_frames_for_gait:
                    seq = list(prof.recent_keypoints)
                    prof.gait_embedding = GaitMatcher.compute_gait_embedding(seq)

                d["person_id"] = pid
                d["reid_status"] = "active"
                self._clear_probe(tid)
                continue

            # New track: try ReID against lost pool
            matched_pid, breakdown = self._try_reidentify(tid, frame_id, bbox, fw, fh, kpts)

            if matched_pid is not None:
                prof = self.lost_profiles.pop(matched_pid)
                prof.status = "matched"
                prof.current_track_ids = [tid]
                prof.last_track_id = tid
                prof.last_seen_frame = frame_id
                prof.lost_at_frame = None
                prof.recent_bboxes.append(list(map(float, bbox)))
                prof.recent_centers.append(
                    ((float(bbox[0]) + float(bbox[2])) * 0.5, (float(bbox[1]) + float(bbox[3])) * 0.5)
                )
                prof.recent_centers_norm.append(center)
                prof.frame_indices.append(frame_id)
                prof.recent_keypoints.append(kpts if kpts is None else np.asarray(kpts, dtype=np.float32))
                sil = SilhouetteMatcher.compute_features(bbox, kpts, fw, fh)
                prof.silhouette_features = self._rolling_silhouette(prof.silhouette_features, sil)
                prof.behavior_features = self._compute_behavior(prof)
                seq = list(prof.recent_keypoints)
                prof.gait_embedding = GaitMatcher.compute_gait_embedding(seq)

                detail = {"gait": 0.0, "silhouette": 0.0, "behavior": 0.0, "final": 0.0}
                if breakdown is not None:
                    detail = {
                        "gait": breakdown.gait,
                        "silhouette": breakdown.silhouette,
                        "behavior": breakdown.behavior,
                        "final": breakdown.final,
                    }
                prof.match_history.append(
                    {
                        "frame": frame_id,
                        "event": "reid_matched",
                        "track_id": tid,
                        "scores": detail,
                    }
                )

                self.active_profiles[matched_pid] = prof
                self._track_to_person[tid] = matched_pid
                self._clear_probe(tid)

                d["person_id"] = matched_pid
                d["reid_status"] = "matched_old_profile"
                continue

            # Brand new person
            new_pid = self._next_person_id()
            prof = PersonProfile(person_id=new_pid, first_seen_frame=frame_id, last_seen_frame=frame_id, status="active")
            prof.current_track_ids = [tid]
            prof.last_track_id = tid
            prof.recent_bboxes.append(list(map(float, bbox)))
            prof.recent_centers.append(
                ((float(bbox[0]) + float(bbox[2])) * 0.5, (float(bbox[1]) + float(bbox[3])) * 0.5)
            )
            prof.recent_centers_norm.append(center)
            prof.frame_indices.append(frame_id)
            prof.recent_keypoints.append(kpts if kpts is None else np.asarray(kpts, dtype=np.float32))
            sil = SilhouetteMatcher.compute_features(bbox, kpts, fw, fh)
            prof.silhouette_features = sil
            prof.behavior_features = self._compute_behavior(prof)
            prof.gait_embedding = GaitMatcher.compute_gait_embedding(list(prof.recent_keypoints))

            prof.match_history.append({"frame": frame_id, "event": "new_person", "track_id": tid})

            self.active_profiles[new_pid] = prof
            self._track_to_person[tid] = new_pid
            self._clear_probe(tid)

            d["person_id"] = new_pid
            d["reid_status"] = "new_person"

        # Non-person detections: no person_id
        for d in detections:
            cls = str(d.get("class", "")).lower()
            if cls != "person":
                d["person_id"] = None
                d["reid_status"] = "n/a"

    def reset(self) -> None:
        """New video / session."""
        self.active_profiles.clear()
        self.lost_profiles.clear()
        self._track_to_person.clear()
        self._probe_keypoints.clear()
        self._probe_centers_norm.clear()
        self._probe_frames.clear()
        self._person_counter = self.config.initial_person_counter
