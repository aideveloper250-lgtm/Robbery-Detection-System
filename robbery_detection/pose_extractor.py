"""
Pose extraction interface — YOLOv8-pose when available, otherwise mock/empty.

Designed so backends can be swapped (OpenPose, RTMPose, etc.) without changing ProfileManager.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# COCO 17 keypoint layout (Ultralytics pose uses the same order).
COCO_KEYPOINT_NAMES = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


def _bbox_iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class PoseExtractorBase(ABC):
    """Abstract pose backend."""

    @abstractmethod
    def extract_for_tracks(
        self,
        frame_bgr: np.ndarray,
        person_detections: List[Dict[str, Any]],
    ) -> Dict[int, Optional[np.ndarray]]:
        """
        Return mapping track_id -> keypoints array shape (17, 3) with x, y, confidence in image space.
        Missing/low-quality detections may map to None.
        """


class MockPoseExtractor(PoseExtractorBase):
    """Placeholder: no keypoints; keeps pipeline wiring and types stable."""

    def extract_for_tracks(
        self,
        frame_bgr: np.ndarray,
        person_detections: List[Dict[str, Any]],
    ) -> Dict[int, Optional[np.ndarray]]:
        out: Dict[int, Optional[np.ndarray]] = {}
        for d in person_detections:
            tid = int(d.get("track_id", -1))
            if tid < 0:
                continue
            out[tid] = None
        return out


class YoloPoseExtractor(PoseExtractorBase):
    """
    Ultralytics YOLO pose model: one forward pass per frame, match pose boxes to track bboxes by IoU.
    """

    def __init__(self, model_path: str, conf: float = 0.25):
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.conf = conf

    def extract_for_tracks(
        self,
        frame_bgr: np.ndarray,
        person_detections: List[Dict[str, Any]],
    ) -> Dict[int, Optional[np.ndarray]]:
        if not person_detections:
            return {}

        results = self.model.predict(frame_bgr, conf=self.conf, verbose=False)
        if not results:
            return {int(d["track_id"]): None for d in person_detections if int(d.get("track_id", -1)) >= 0}

        r0 = results[0]
        boxes = getattr(r0, "boxes", None)
        kpts = getattr(r0, "keypoints", None)
        if boxes is None or kpts is None or len(boxes) == 0:
            return {int(d["track_id"]): None for d in person_detections if int(d.get("track_id", -1)) >= 0}

        # Predicted xyxy and per-instance keypoints
        pred_xyxy = boxes.xyxy.cpu().numpy()
        xy = kpts.xy.cpu().numpy()  # [N, K, 2]
        kconf = getattr(kpts, "conf", None)
        if kconf is not None:
            conf = kconf.cpu().numpy()
        else:
            conf = np.ones((xy.shape[0], xy.shape[1]), dtype=np.float32)

        out: Dict[int, Optional[np.ndarray]] = {}
        for d in person_detections:
            tid = int(d.get("track_id", -1))
            if tid < 0:
                continue
            bbox = d.get("bbox")
            if not bbox or len(bbox) != 4:
                out[tid] = None
                continue
            bb = tuple(float(x) for x in bbox)
            best_iou = 0.0
            best_j = -1
            for j in range(pred_xyxy.shape[0]):
                pb = tuple(float(x) for x in pred_xyxy[j].tolist())
                iou = _bbox_iou_xyxy(bb, pb)
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_j < 0 or best_iou < 0.1:
                out[tid] = None
                continue
            k = xy.shape[1]
            arr = np.zeros((k, 3), dtype=np.float32)
            arr[:, 0] = xy[best_j, :, 0]
            arr[:, 1] = xy[best_j, :, 1]
            arr[:, 2] = conf[best_j, :]
            out[tid] = arr

        return out


def build_pose_extractor(pose_model_path: Optional[str]) -> PoseExtractorBase:
    """Factory: real YOLO pose if path set, else mock."""
    if pose_model_path:
        return YoloPoseExtractor(pose_model_path)
    return MockPoseExtractor()
