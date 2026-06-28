"""
Generate test fixture data using Claude Haiku and save to tests/fixtures/sample_10min_video.json.

Requires: ANTHROPIC_API_KEY  (or OPENAI_COMPATIBLE_API_KEY + OPENAI_COMPATIBLE_BASE_URL
          pointing to a provider that has claude-haiku-4-5 listed)

Usage:
    python generate_fixture.py
    python generate_fixture.py --topic "How crypto actually works" --niche "tech finance"
    python generate_fixture.py --force   # overwrite existing fixture
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

FIXTURE_PATH = Path("tests/fixtures/sample_10min_video.json")

SYSTEM_PROMPT = """\
You are a YouTube scriptwriter. Output ONLY a valid JSON object — no markdown, no commentary.

Generate a complete video script schema with EXACTLY this structure:
{
  "meta": {
    "channel_niche": "<string>",
    "video_title": "<string>",
    "global_language": "en-us",
    "estimated_total_duration_sec": 600
  },
  "scenes": [
    {
      "scene_id": <int starting at 1>,
      "narration_text": "<60-80 word conversational paragraph>",
      "image_generation_prompt": "<detailed minimalist webcomic prompt: pure white background, flat vector outline art, bright colours, deadpan cartoon faces, specific scene description>",
      "visual_effects": {
        "pan_direction": "<left-to-right|right-to-left|up-to-down|down-to-up|static>",
        "zoom_scale": <float 1.05-1.15>
      }
    }
  ]
}

RULES:
- Exactly 20 scenes
- Total narration ~1,400 words (70 words per scene average)
- Hook viewer in scene 1, build tension, end with strong CTA
- No two consecutive scenes share the same pan_direction
- Alternate zoom_scale values for visual variety
"""

USER_TEMPLATE = """
Topic: {topic}
Channel Niche: {niche}
Target length: 10 minutes (600 seconds)

Write an engaging, educational YouTube script. Tone: conversational, authoritative, slightly dramatic.
Structure: Hook → Problem → Core Concept → Data/Proof → How-To → Myth Busting → CTA
Return ONLY the JSON object.
"""


def _call_haiku_anthropic(topic: str, niche: str) -> dict:
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    msg = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=8192,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": USER_TEMPLATE.format(topic=topic, niche=niche)}],
    )
    raw = msg.content[0].text
    return json.loads(raw)


def _call_haiku_openrouter(topic: str, niche: str) -> dict:
    from openai import OpenAI
    client = OpenAI(
        api_key=os.environ["OPENAI_COMPATIBLE_API_KEY"],
        base_url=os.environ.get("OPENAI_COMPATIBLE_BASE_URL", "https://openrouter.ai/api/v1"),
    )
    resp = client.chat.completions.create(
        model="anthropic/claude-haiku-4-5",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(topic=topic, niche=niche)},
        ],
        response_format={"type": "json_object"},
        max_tokens=8192,
    )
    return json.loads(resp.choices[0].message.content)


def generate(topic: str, niche: str) -> dict:
    """Try Anthropic SDK first, fall back to OpenRouter."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        print("Using Anthropic SDK (claude-haiku-4-5)...")
        return _call_haiku_anthropic(topic, niche)
    elif os.environ.get("OPENAI_COMPATIBLE_API_KEY"):
        print("Using OpenRouter (anthropic/claude-haiku-4-5)...")
        return _call_haiku_openrouter(topic, niche)
    else:
        raise RuntimeError(
            "Set ANTHROPIC_API_KEY or OPENAI_COMPATIBLE_API_KEY to generate fixture.\n"
            "Tip: run with pre-baked fixture already at tests/fixtures/sample_10min_video.json"
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--topic", default="How Index Funds Beat Wall Street and Make You Rich While You Sleep")
    p.add_argument("--niche", default="personal finance & investing")
    p.add_argument("--force", action="store_true", help="Overwrite existing fixture")
    args = p.parse_args()

    if FIXTURE_PATH.exists() and not args.force:
        print(f"Fixture already exists: {FIXTURE_PATH}")
        print("Use --force to regenerate.")
        sys.exit(0)

    data = generate(args.topic, args.niche)

    # Validate structure before saving
    scene_count = len(data.get("scenes", []))
    word_count = sum(len(s["narration_text"].split()) for s in data.get("scenes", []))
    print(f"Generated: {scene_count} scenes, {word_count} words")

    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    print(f"Saved → {FIXTURE_PATH}")


if __name__ == "__main__":
    main()
