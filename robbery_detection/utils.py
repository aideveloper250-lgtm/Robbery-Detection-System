import tempfile
from pathlib import Path
from typing import Any, Dict

from PIL import Image, ImageDraw


def save_uploaded_file(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        return Path(tmp.name)


def draw_detections(image: Image.Image, detection_json: Dict[str, Any]) -> Image.Image:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)

    for det in detection_json.get("detections", []):
        bbox = det.get("bbox", [])
        cls_name = det.get("class", "unknown")
        conf = det.get("confidence", 0.0)
        tid = det.get("track_id")
        pid = det.get("person_id")

        if len(bbox) != 4:
            continue

        x1, y1, x2, y2 = bbox
        if pid is not None and tid is not None and tid >= 0:
            label = f"PID: {pid} | TID: {tid} | {cls_name} | {conf:.2f}"
        elif tid is not None and tid >= 0:
            label = f"TID: {tid} | {cls_name} | {conf:.2f}"
        else:
            label = f"{cls_name} | {conf:.2f}"

        draw.rectangle([x1, y1, x2, y2], width=3)
        draw.text((x1, max(0, y1 - 14)), label)

    return annotated
