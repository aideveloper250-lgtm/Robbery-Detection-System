import json
from typing import Any, Dict

from ollama import chat

from ..scene_output import SceneUnderstanding, scene_understanding_json_schema
from .prompt import build_vlm_prompt


class VLMClassifier:
    def __init__(self, model_name: str = "llama3.2-vision:11b"):
        self.model_name = model_name

    def classify(self, image_path: str, yolo_json: Dict[str, Any]) -> Dict[str, Any]:
        prompt = build_vlm_prompt(yolo_json)

        try:
            response = chat(
                model=self.model_name,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [image_path],
                    }
                ],
                format=scene_understanding_json_schema(),
                options={
                    "temperature": 0.1,
                },
            )

            content = response["message"]["content"]
            parsed = json.loads(content)
            out = self._normalize_scene_dict(parsed)
            out["model"] = self.model_name
            return out

        except Exception as e:
            return {
                "scene_type": "unknown",
                "visual_summary": f"VLM error: {e}",
                "actors": [],
                "visual_indicators": [],
                "weapon_visually_present": False,
                "confidence": 0.0,
                "model": self.model_name,
            }

    @staticmethod
    def _normalize_scene_dict(parsed: Dict[str, Any]) -> Dict[str, Any]:
        try:
            model = SceneUnderstanding.model_validate(parsed)
            d = model.model_dump()
            st = str(d.get("scene_type", "unknown")).lower().strip()
            allowed = {"possible_robbery", "suspicious", "normal", "unknown"}
            if st not in allowed:
                d["scene_type"] = "suspicious"
            else:
                d["scene_type"] = st
            d["confidence"] = max(0.0, min(1.0, float(d.get("confidence", 0.0))))
            return d
        except Exception:
            return {
                "scene_type": "unknown",
                "visual_summary": str(parsed.get("visual_summary", "Invalid VLM JSON")),
                "actors": parsed.get("actors") if isinstance(parsed.get("actors"), list) else [],
                "visual_indicators": parsed.get("visual_indicators")
                if isinstance(parsed.get("visual_indicators"), list)
                else [],
                "weapon_visually_present": bool(parsed.get("weapon_visually_present", False)),
                "confidence": 0.0,
            }
