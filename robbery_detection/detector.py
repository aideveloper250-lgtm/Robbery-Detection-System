import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

from .profile_manager import ProfileManager
from .reid_config import ReIDConfig
from .utils import draw_detections

# Ultralytics loads ByteTrack from this config; the tracker keeps state on the model's
# predictor when persist=True across sequential frames (same YOLO instance).

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_TRACKER_CONFIG = _PROJECT_ROOT / "config" / "custom_bytetrack.yaml"


class RobberyDetector:
    TRACKER = str(_TRACKER_CONFIG)

    def __init__(
        self,
        model_path: str = "models/yolov8n.pt",
        conf_threshold: float = 0.2,
        imgsz: int = 960,
        reid_config: Optional[ReIDConfig] = None,
        enable_persistent_person_ids: bool = True,
    ):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        # Larger imgsz can tighten boxes on small / fast-moving people; slightly lower conf reduces missed frames.
        self.imgsz = imgsz
        self.reid_config = reid_config or ReIDConfig()
        self.profile_manager: Optional[ProfileManager] = (
            ProfileManager(self.reid_config) if enable_persistent_person_ids else None
        )

    def reset_tracking(self) -> None:
        """Start a new tracking session (e.g. new video) so IDs begin fresh."""
        pred = getattr(self.model, "predictor", None)
        if pred is not None and getattr(pred, "trackers", None):
            for tracker in pred.trackers:
                tracker.reset()
        if self.profile_manager is not None:
            self.profile_manager.reset()

    def _detections_from_result(self, result) -> Tuple[List[Dict[str, Any]], Optional[int], Optional[int]]:
        """Build detection dicts with track_id from a single ultralytics Results object."""
        detections: List[Dict[str, Any]] = []
        frame_width: Optional[int] = None
        frame_height: Optional[int] = None

        if result.orig_shape:
            frame_height, frame_width = result.orig_shape

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return detections, frame_width, frame_height

        names = result.names
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            cls_name = names[cls_id]
            conf = float(boxes.conf[i].item())
            x1, y1, x2, y2 = boxes.xyxy[i].tolist()

            # ByteTrack: high-confidence dets are matched first, then low-conf; Kalman + IoU link frames.
            # IDs persist because the BYTETracker instance on the predictor is updated each frame (persist=True).
            if boxes.is_track and boxes.id is not None:
                track_id = int(boxes.id[i].item())
            else:
                track_id = -1

            detections.append(
                {
                    "track_id": track_id,
                    "class": cls_name,
                    "confidence": round(conf, 4),
                    "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                }
            )

        return detections, frame_width, frame_height

    def track_frame(self, frame_bgr: np.ndarray, frame_id: int) -> Dict[str, Any]:
        """
        Run YOLO + ByteTrack on one BGR frame. Call in temporal order with persist=True
        so the same physical object keeps the same track_id across frames.
        """
        results = self.model.track(
            frame_bgr,
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            tracker=self.TRACKER,
            persist=True,
            verbose=False,
        )

        detections: List[Dict[str, Any]] = []
        frame_width: Optional[int] = None
        frame_height: Optional[int] = None

        for result in results:
            dets, fw, fh = self._detections_from_result(result)
            detections.extend(dets)
            frame_width = fw
            frame_height = fh

        summary = self._build_summary(detections)
        yolo_output = self._build_yolo_output_json(frame_id, detections)

        out: Dict[str, Any] = {
            "frame_id": frame_id,
            "frame_width": frame_width,
            "frame_height": frame_height,
            "detections": detections,
            "summary": summary,
            "yolo_output": yolo_output,
        }
        if self.profile_manager is not None:
            self.profile_manager.process_frame(
                frame_bgr,
                detections,
                frame_id,
                frame_width,
                frame_height,
            )
        return out

    def detect(self, image_path: str) -> Dict[str, Any]:
        """Single image: one-shot track (IDs are still assigned; tracker state is reset first)."""
        self.reset_tracking()
        frame_bgr = cv2.imread(image_path)
        if frame_bgr is None:
            empty_summary = self._build_summary([])
            return {
                "frame_id": 1,
                "frame_width": None,
                "frame_height": None,
                "detections": [],
                "summary": empty_summary,
                "yolo_output": {"frame_id": 1, "detections": []},
            }
        return self.track_frame(frame_bgr, frame_id=1)

    def process_video(
        self,
        video_path: str,
        annotated_out: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """
        Process a full video sequentially so ByteTrack can maintain tracks frame-to-frame.
        Optionally writes an annotated video for visualization.
        """
        self.reset_tracking()

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {
                "error": f"Could not open video: {video_path}",
                "frames": [],
                "annotated_video_path": None,
                "preview_frame_path": None,
                "preview_detection_json": None,
            }

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer: Optional[cv2.VideoWriter] = None
        if annotated_out is not None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(annotated_out), fourcc, fps, (width, height))

        frames_out: List[Dict[str, Any]] = []
        preview_frame_path: Optional[Path] = None
        preview_detection_json: Optional[Dict[str, Any]] = None

        frame_id = 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        mid_frame = max(1, total_frames // 2) if total_frames > 0 else 1

        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_id += 1

            det_json = self.track_frame(frame_bgr, frame_id=frame_id)
            frames_out.append(det_json)

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            annotated = draw_detections(pil, det_json)

            if frame_id == mid_frame or (total_frames == 0 and frame_id == 1):
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
                tmp.close()
                preview_frame_path = Path(tmp.name)
                annotated.save(preview_frame_path)
                preview_detection_json = det_json

            if writer is not None:
                ann_rgb = np.array(annotated)
                writer.write(cv2.cvtColor(ann_rgb, cv2.COLOR_RGB2BGR))

        cap.release()
        if writer is not None:
            writer.release()

        if preview_frame_path is None and frames_out:
            last = frames_out[-1]
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
            tmp.close()
            preview_frame_path = Path(tmp.name)
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            draw_detections(pil, last).save(preview_frame_path)
            preview_detection_json = last

        return {
            "frames": frames_out,
            "annotated_video_path": str(annotated_out) if annotated_out else None,
            "preview_frame_path": str(preview_frame_path) if preview_frame_path else None,
            "preview_detection_json": preview_detection_json,
        }

    @staticmethod
    def _build_yolo_output_json(frame_id: int, detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Snapshot of raw detector output before Re-ID (same image as YOLO input).
        Used as the structured input to the VLM alongside the frame image.
        """
        rows: List[Dict[str, Any]] = []
        for d in detections:
            bbox = d.get("bbox", [])
            if len(bbox) != 4:
                continue
            x1, y1, x2, y2 = map(float, bbox)
            cls = str(d.get("class", "")).lower()
            reid_st = "n/a" if cls != "person" else "pending"
            rows.append(
                {
                    "track_id": int(d.get("track_id", -1)),
                    "class": d.get("class", "unknown"),
                    "confidence": float(d.get("confidence", 0.0)),
                    "bbox": {
                        "x_min": round(x1, 4),
                        "y_min": round(y1, 4),
                        "x_max": round(x2, 4),
                        "y_max": round(y2, 4),
                    },
                    "person_id": None,
                    "reid_status": reid_st,
                }
            )
        return {"frame_id": frame_id, "detections": rows}

    def _build_summary(self, detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        classes = [d["class"].lower() for d in detections]
        person_count = sum(1 for c in classes if c == "person")
        weapon_count = sum(1 for c in classes if c in {"gun", "knife", "pistol", "rifle"})
        return {
            "person_count": person_count,
            "weapon_count": weapon_count,
            "has_person": person_count > 0,
            "has_weapon_like_object": weapon_count > 0,
        }
