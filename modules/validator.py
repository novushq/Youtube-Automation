"""Pydantic schema validation for the pipeline contract."""

from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


class VisualEffects(BaseModel):
    pan_direction: Literal[
        "left-to-right", "right-to-left", "up-to-down", "down-to-up", "static"
    ] = "left-to-right"
    zoom_scale: float = Field(default=1.1, ge=1.0, le=1.5)


class Scene(BaseModel):
    scene_id: int
    narration_text: str = Field(min_length=20)
    image_generation_prompt: str = Field(min_length=20)
    visual_effects: VisualEffects = Field(default_factory=VisualEffects)
    # Injected after TTS generation
    audio_duration_sec: Optional[float] = None
    audio_file_path: Optional[str] = None
    image_file_path: Optional[str] = None

    @field_validator("narration_text")
    @classmethod
    def narration_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("narration_text cannot be blank")
        return v.strip()


class Meta(BaseModel):
    channel_niche: str
    video_title: str
    global_language: str = "en-us"
    estimated_total_duration_sec: int = Field(default=480, ge=60)


class PipelineSchema(BaseModel):
    meta: Meta
    scenes: list[Scene] = Field(min_length=5)

    @field_validator("scenes")
    @classmethod
    def scenes_have_unique_ids(cls, v: list[Scene]) -> list[Scene]:
        ids = [s.scene_id for s in v]
        if len(ids) != len(set(ids)):
            raise ValueError("scene_id values must be unique")
        return sorted(v, key=lambda s: s.scene_id)

    def total_word_count(self) -> int:
        return sum(len(s.narration_text.split()) for s in self.scenes)

    def total_audio_duration(self) -> float:
        return sum(s.audio_duration_sec or 0.0 for s in self.scenes)


def validate_pipeline_json(data: dict) -> PipelineSchema:
    """Parse and validate raw dict against the pipeline contract."""
    return PipelineSchema.model_validate(data)
