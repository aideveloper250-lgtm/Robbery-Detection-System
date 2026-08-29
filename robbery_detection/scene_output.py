"""Shared JSON schema for VLM and fusion LLM outputs."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class ActorOut(BaseModel):
    person_id: str = Field(
        description='Person handle: use "track_<n>" matching YOLO track_id when Re-ID ids are not '
        "in the detector JSON yet; the fusion step may rewrite to person_#### using Re-ID data."
    )
    role: str = Field(
        description="One of: possible_suspect, possible_victim, witness, staff, unknown, other"
    )


class SceneUnderstanding(BaseModel):
    scene_type: str = Field(
        description="One of: possible_robbery, suspicious, normal, unknown"
    )
    visual_summary: str = Field(description="One or two sentences describing what is visible.")
    actors: List[ActorOut] = Field(default_factory=list)
    visual_indicators: List[str] = Field(
        default_factory=list,
        description="Short phrases: proximity, posture, compliance, etc.",
    )
    weapon_visually_present: bool = Field(
        description="True only if a weapon-like object is plausibly visible in the image."
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Overall confidence in this assessment.")


def scene_understanding_json_schema() -> dict:
    return SceneUnderstanding.model_json_schema()
