import json
from typing import Any, Dict


def build_vlm_prompt(yolo_json: Dict[str, Any]) -> str:
    """
    Prompt for the vision model: same frame as YOLO + raw YOLO/tracker JSON only
    (no Re-ID / profile fields).
    """
    detector_text = json.dumps(yolo_json, indent=2)

    return f"""
You are a retail / surveillance scene analyst.

You receive:
1) The camera frame image (identical to the one fed to the object detector).
2) Structured detector output from YOLO + a multi-object tracker (ByteTrack-style track_id).

Your job:
- Describe the scene and assess whether a robbery or strong threat is visually plausible.
- Use the JSON for class names, boxes, and track ids, but always verify against the image
  (detectors can miss objects or mislabel them).
- Refer to people using actors[].person_id = "track_<track_id>" for each relevant detection
  (the JSON does not yet contain persistent Re-ID person_#### ids).
- weapon_visually_present: true only if a clear weapon-like object is visible in the image.

Return JSON only, matching the schema (scene_type, visual_summary, actors, visual_indicators,
weapon_visually_present, confidence).

Detector output (YOLO + tracker, no Re-ID):
{detector_text}
""".strip()


def build_fusion_prompt(vlm_json: Dict[str, Any], reid_json: Dict[str, Any]) -> str:
    """Prompt for the text LLM that fuses VLM output with structured Re-ID data."""
    vlm_text = json.dumps(vlm_json, indent=2)
    reid_text = json.dumps(reid_json, indent=2)

    return f"""
You fuse vision understanding with tracker + Re-ID telemetry.

Inputs:
A) VLM scene understanding (from a vision model; may reference track ids or tentative roles):
{vlm_text}

B) Structured Re-ID / profile data (persistent person_id, match scores, trajectory):
{reid_text}

Rules:
- Prefer stable person_id values from (B) when reconciling actors mentioned in (A).
- If (A) uses "track_<id>", map to the person_id in (B) for that track_id in this frame.
  Rewrite actors[].person_id to the canonical person_#### form from (B) when available.
- Preserve visual facts from (A) unless (B) clearly contradicts identity linkage only;
  do not invent weapons or actions not supported by the VLM summary.
- Output must use the same JSON schema as the VLM: scene_type, visual_summary, actors
  (person_id + role), visual_indicators, weapon_visually_present, confidence.
- confidence should reflect agreement between visual cues and Re-ID consistency.

Return JSON only.
""".strip()
