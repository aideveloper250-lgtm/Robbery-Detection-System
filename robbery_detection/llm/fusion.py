import json
import os
from typing import Any, Dict, Optional

from openai import OpenAI

from ..scene_output import SceneUnderstanding
from ..vlm.prompt import build_fusion_prompt


class FusionLLM:
    """Text-only LLM that merges VLM output with structured Re-ID data (OpenAI Chat Completions)."""

    # Env vars (e.g. from `.env` via python-dotenv): OPENAI_FUSION_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL

    def __init__(
        self,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.model_name = (model_name or "").strip() or os.environ.get("OPENAI_FUSION_MODEL", "gpt-4o-mini")
        self._api_key = (api_key or "").strip() or os.environ.get("OPENAI_API_KEY")
        self._base_url = (base_url or "").strip() or os.environ.get("OPENAI_BASE_URL") or None

    def fuse(self, vlm_output: Dict[str, Any], reid_structured: Dict[str, Any]) -> Dict[str, Any]:
        if not self._api_key:
            return {
                "scene_type": "unknown",
                "visual_summary": "Fusion LLM error: no API key. Set OPENAI_API_KEY in `.env` or the environment.",
                "actors": [],
                "visual_indicators": [],
                "weapon_visually_present": False,
                "confidence": 0.0,
                "model": self.model_name,
            }

        vlm_clean = {k: v for k, v in vlm_output.items() if k != "model"}
        prompt = build_fusion_prompt(vlm_clean, reid_structured)

        try:
            client = OpenAI(api_key=self._api_key, base_url=self._base_url)
            response = client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content
            if not content:
                raise ValueError("Empty model response")
            parsed = json.loads(content)
            out = self._normalize(parsed)
            out["model"] = self.model_name
            return out
        except Exception as e:
            return {
                "scene_type": "unknown",
                "visual_summary": f"Fusion LLM error: {e}",
                "actors": [],
                "visual_indicators": [],
                "weapon_visually_present": False,
                "confidence": 0.0,
                "model": self.model_name,
            }

    @staticmethod
    def _normalize(parsed: Dict[str, Any]) -> Dict[str, Any]:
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
                "visual_summary": str(parsed.get("visual_summary", "Invalid fusion JSON")),
                "actors": parsed.get("actors") if isinstance(parsed.get("actors"), list) else [],
                "visual_indicators": parsed.get("visual_indicators")
                if isinstance(parsed.get("visual_indicators"), list)
                else [],
                "weapon_visually_present": bool(parsed.get("weapon_visually_present", False)),
                "confidence": 0.0,
            }
