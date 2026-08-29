"""
Build the structured Re-ID / profile payload for the fusion LLM from tracker output + profile memory.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

from .profile_manager import PersonProfile, ProfileManager

_COMPASS = [
    "east",
    "north_east",
    "north",
    "north_west",
    "west",
    "south_west",
    "south",
    "south_east",
]


def _compass_from_direction_hist(hist: List[float]) -> str:
    if not hist:
        return "unknown"
    i = int(np.argmax(np.asarray(hist, dtype=np.float64)))
    return _COMPASS[i % len(_COMPASS)]


def _match_scores_for_profile(prof: PersonProfile) -> Dict[str, float]:
    for ev in reversed(prof.match_history):
        scores = ev.get("scores")
        if isinstance(scores, dict):
            return {
                "gait": float(scores.get("gait", 0.0)),
                "silhouette": float(scores.get("silhouette", 0.0)),
                "behavior": float(scores.get("behavior", 0.0)),
                "final_score": float(scores.get("final", scores.get("final_score", 0.0))),
            }
    return {"gait": 0.0, "silhouette": 0.0, "behavior": 0.0, "final_score": 0.0}


def _avg_speed_px_per_frame(prof: PersonProfile) -> float:
    centers = list(prof.recent_centers)
    frames = list(prof.frame_indices)
    if len(centers) < 2 or len(frames) < 2:
        return 0.0
    speeds: List[float] = []
    for i in range(1, len(centers)):
        dx = float(centers[i][0]) - float(centers[i - 1][0])
        dy = float(centers[i][1]) - float(centers[i - 1][1])
        df = max(1, int(frames[i]) - int(frames[i - 1]))
        speeds.append(float(np.hypot(dx, dy)) / float(df))
    return float(np.mean(speeds)) if speeds else 0.0


def _visited_zones(prof: PersonProfile) -> List[str]:
    beh = prof.behavior_features
    if beh is None or not beh.dwell_zone_fractions:
        return []
    items = sorted(
        beh.dwell_zone_fractions.items(),
        key=lambda kv: kv[1],
        reverse=True,
    )
    return [name for name, frac in items if frac > 0.05]


def _trajectory_summary(prof: PersonProfile) -> Dict[str, Any]:
    beh = prof.behavior_features
    direction = "unknown"
    if beh is not None and beh.direction_hist:
        direction = _compass_from_direction_hist(beh.direction_hist)
    return {
        "direction": direction,
        "avg_speed_px_per_frame": round(_avg_speed_px_per_frame(prof), 3),
        "visited_zones": _visited_zones(prof),
    }


def _enrich_person_detection(
    d: Dict[str, Any],
    prof: Optional[PersonProfile],
) -> Dict[str, Any]:
    bbox = d.get("bbox", [])
    if len(bbox) != 4:
        return {
            "track_id": int(d.get("track_id", -1)),
            "person_id": d.get("person_id"),
            "class": d.get("class", "unknown"),
            "confidence": float(d.get("confidence", 0.0)),
            "bbox": {"x_min": 0, "y_min": 0, "x_max": 0, "y_max": 0},
            "center": {"x": 0.0, "y": 0.0},
            "reid_status": str(d.get("reid_status", "n/a")),
            "match_scores": {"gait": 0.0, "silhouette": 0.0, "behavior": 0.0, "final_score": 0.0},
            "trajectory_summary": {
                "direction": "unknown",
                "avg_speed_px_per_frame": 0.0,
                "visited_zones": [],
            },
        }

    x1, y1, x2, y2 = map(float, bbox)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    base: Dict[str, Any] = {
        "track_id": int(d.get("track_id", -1)),
        "person_id": d.get("person_id"),
        "class": d.get("class", "unknown"),
        "confidence": float(d.get("confidence", 0.0)),
        "bbox": {"x_min": x1, "y_min": y1, "x_max": x2, "y_max": y2},
        "center": {"x": round(cx, 2), "y": round(cy, 2)},
        "reid_status": str(d.get("reid_status", "unknown")),
    }
    if prof is None:
        base["match_scores"] = {"gait": 0.0, "silhouette": 0.0, "behavior": 0.0, "final_score": 0.0}
        base["trajectory_summary"] = {
            "direction": "unknown",
            "avg_speed_px_per_frame": 0.0,
            "visited_zones": [],
        }
        return base

    base["match_scores"] = _match_scores_for_profile(prof)
    base["trajectory_summary"] = _trajectory_summary(prof)
    return base


def _resolve_profile(pm: Optional[ProfileManager], person_id: Optional[str]) -> Optional[PersonProfile]:
    if pm is None or not person_id:
        return None
    if person_id in pm.active_profiles:
        return pm.active_profiles[person_id]
    if person_id in pm.lost_profiles:
        return pm.lost_profiles[person_id]
    return None


def build_reid_structured_frame(
    *,
    frame_id: int,
    camera_id: str,
    timestamp_iso: Optional[str] = None,
    detections: List[Dict[str, Any]],
    profile_manager: Optional[ProfileManager],
    frame_width: Optional[float],
    frame_height: Optional[float],
) -> Dict[str, Any]:
    """
    Re-ID structured payload for the fusion LLM (tracker + profile memory + current frame).
    """
    ts = timestamp_iso or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    out_dets: List[Dict[str, Any]] = []
    for d in detections:
        cls = str(d.get("class", "")).lower()
        pid = d.get("person_id")
        if cls == "person":
            prof = _resolve_profile(profile_manager, pid if isinstance(pid, str) else None)
            out_dets.append(_enrich_person_detection(d, prof))
        else:
            bbox = d.get("bbox", [])
            bb: Dict[str, float]
            if len(bbox) == 4:
                x1, y1, x2, y2 = map(float, bbox)
                bb = {"x_min": x1, "y_min": y1, "x_max": x2, "y_max": y2}
            else:
                bb = {"x_min": 0.0, "y_min": 0.0, "x_max": 0.0, "y_max": 0.0}
            out_dets.append(
                {
                    "track_id": int(d.get("track_id", -1)),
                    "person_id": None,
                    "class": d.get("class", "unknown"),
                    "confidence": float(d.get("confidence", 0.0)),
                    "bbox": bb,
                    "reid_status": "n/a",
                }
            )

    return {
        "frame_id": frame_id,
        "camera_id": camera_id,
        "timestamp": ts,
        "detections": out_dets,
    }
