"""LLM-powered script & visual prompt generator.

Uses any OpenAI-compatible API (OpenRouter, Together, DeepSeek, local Ollama, etc.)
configured via environment variables.
"""

from __future__ import annotations
import json
import os
import random
import logging
from typing import Any

from openai import OpenAI

log = logging.getLogger(__name__)

# Pan directions pool for visual variety (prevents YouTube repetitive content flags)
_PAN_DIRECTIONS = ["left-to-right", "right-to-left", "up-to-down", "down-to-up", "static"]
_ZOOM_SCALES = [1.05, 1.08, 1.10, 1.12, 1.15]

SYSTEM_PROMPT = """\
You are a professional YouTube scriptwriter and visual director.
Your output MUST be a single valid JSON object — no markdown, no commentary.

RULES:
1. Generate exactly the JSON schema shown. No extra keys, no missing keys.
2. Target: 18-22 scenes. Total narration across all scenes ≈ 1,200 words minimum.
3. Each `narration_text` must be a complete, flowing sentence paragraph (50-80 words each).
4. Each `image_generation_prompt` must describe a minimalist webcomic illustration:
   pure white background, flat vector outline art, bright colours, deadpan cartoon faces.
   Make prompts highly specific: describe characters, objects, colours, action.
5. `pan_direction` must be one of: left-to-right | right-to-left | up-to-down | down-to-up | static
6. `zoom_scale` must be a float between 1.05 and 1.15
7. `estimated_total_duration_sec` must be between 480 and 600

SCHEMA:
{
  "meta": {
    "channel_niche": "<string>",
    "video_title": "<string>",
    "global_language": "en-us",
    "estimated_total_duration_sec": <int>
  },
  "scenes": [
    {
      "scene_id": <int starting at 1>,
      "narration_text": "<50-80 word paragraph>",
      "image_generation_prompt": "<detailed minimalist webcomic prompt>",
      "visual_effects": {
        "pan_direction": "<direction>",
        "zoom_scale": <float>
      }
    }
  ]
}
"""

USER_PROMPT_TEMPLATE = """\
Video Idea: {idea}
Channel Niche: {niche}

Write a complete, engaging, educational YouTube script for this topic.
The video must be 8-10 minutes long when read aloud at natural pace (~140 words/minute).
Make the tone conversational, hook the viewer immediately, build suspense, end with a call to action.
Generate 18-22 scenes with rich visual prompts. Return ONLY the JSON object.
"""


def _get_client() -> OpenAI:
    return OpenAI(
        api_key=os.environ["OPENAI_COMPATIBLE_API_KEY"],
        base_url=os.environ.get(
            "OPENAI_COMPATIBLE_BASE_URL", "https://openrouter.ai/api/v1"
        ),
    )


def generate_script(
    idea: str,
    channel_niche: str = "finance & investing",
    model: str | None = None,
    temperature: float = 0.8,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Call LLM to generate the full pipeline JSON contract."""
    client = _get_client()
    model = model or os.environ.get("OPENAI_MODEL", "meta-llama/llama-3.3-70b-instruct")

    user_msg = USER_PROMPT_TEMPLATE.format(idea=idea, niche=channel_niche)

    for attempt in range(1, max_retries + 1):
        log.info("Script generation attempt %d/%d (model=%s)", attempt, max_retries, model)
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=temperature,
                response_format={"type": "json_object"},
                max_tokens=8192,
            )
            raw = response.choices[0].message.content
            data = json.loads(raw)
            _validate_structure(data)
            _randomize_effects(data)  # ensure visual variety
            log.info(
                "Script generated: %d scenes, ~%d words",
                len(data["scenes"]),
                sum(len(s["narration_text"].split()) for s in data["scenes"]),
            )
            return data
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            log.warning("Attempt %d failed: %s", attempt, e)
            if attempt == max_retries:
                raise RuntimeError(
                    f"Script generation failed after {max_retries} attempts: {e}"
                ) from e
            temperature = min(temperature + 0.05, 1.0)  # slight nudge on retry

    raise RuntimeError("Unreachable")


def _validate_structure(data: dict) -> None:
    """Lightweight pre-Pydantic structural check."""
    if "meta" not in data:
        raise ValueError("Missing 'meta' key")
    if "scenes" not in data or not isinstance(data["scenes"], list):
        raise ValueError("Missing or invalid 'scenes' key")
    if len(data["scenes"]) < 5:
        raise ValueError(f"Too few scenes: {len(data['scenes'])}")
    for scene in data["scenes"]:
        for key in ("scene_id", "narration_text", "image_generation_prompt"):
            if key not in scene:
                raise ValueError(f"Scene missing key: {key}")


def _randomize_effects(data: dict) -> None:
    """Ensure no two consecutive scenes share the same pan direction."""
    prev_pan = None
    for scene in data["scenes"]:
        if "visual_effects" not in scene:
            scene["visual_effects"] = {}
        ve = scene["visual_effects"]

        # Randomize pan if missing or same as previous
        if "pan_direction" not in ve or ve["pan_direction"] == prev_pan:
            choices = [d for d in _PAN_DIRECTIONS if d != prev_pan]
            ve["pan_direction"] = random.choice(choices)
        prev_pan = ve["pan_direction"]

        # Randomize zoom if missing
        if "zoom_scale" not in ve:
            ve["zoom_scale"] = random.choice(_ZOOM_SCALES)
