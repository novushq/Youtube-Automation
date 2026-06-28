"""LLM-powered SEO package generator.

Produces per-video: title A/B variants, description, tags, chapters,
pinned comment, hashtags, and card suggestions.
Chapters are derived from actual audio_duration_sec values in the execution plan.
"""

from __future__ import annotations
import json
import logging
import os
from typing import Any

from openai import OpenAI

log = logging.getLogger(__name__)

# ── Timestamp math ─────────────────────────────────────────────────────────────

def _seconds_to_ts(sec: float) -> str:
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def _build_scene_timestamps(scenes: list[dict]) -> list[dict]:
    """Return list of {scene_id, start_sec, start_ts, narration_text} dicts."""
    cursor = 0.0
    out = []
    for s in scenes:
        out.append({
            "scene_id": s["scene_id"],
            "start_sec": cursor,
            "start_ts": _seconds_to_ts(cursor),
            "narration_text": s["narration_text"][:80],
        })
        cursor += float(s.get("audio_duration_sec") or _estimate_duration(s["narration_text"]))
    return out


def _estimate_duration(text: str, wpm: float = 140.0) -> float:
    return (len(text.split()) / wpm) * 60.0


# ── System / user prompts ──────────────────────────────────────────────────────

SEO_SYSTEM = """\
You are a YouTube SEO expert specialising in monetizable finance content.
Output ONLY a valid JSON object — no markdown, no commentary.

Schema:
{
  "title_variants": ["<title1>", "<title2>", "<title3>"],
  "selected_title": "<best title>",
  "description": "<full 2500-char YouTube description>",
  "tags": ["<tag1>", ...],
  "chapters": [{"time": "0:00", "label": "<Chapter Name>"}, ...],
  "pinned_comment": "<engagement question for first pinned comment>",
  "hashtags": ["#tag1", "#tag2", "#tag3"],
  "end_screen_suggestion": "<30-word description of next video topic to suggest>",
  "card_keywords": ["<keyword1>", "<keyword2>", "<keyword3>"]
}

RULES for title_variants:
- Variant 1: Curiosity-gap format ("The Secret Wall Street Hides About Index Funds")
- Variant 2: Number/data format ("I Invested $500/Month for 10 Years — The Results")
- Variant 3: How-to format ("How To Beat 90% of Investors Doing Almost Nothing")
- All under 70 characters
- No clickbait that misleads — must match video content

RULES for description:
- First 150 chars = hook visible before "Show more" — must make viewer click
- Include the word "index fund" or topic keyword in first sentence
- List chapters using EXACT timestamps provided, format: "0:00 Chapter Name"
- 3-5 affiliate placeholder lines: "📊 Best brokerage: [AFFILIATE_LINK]"
- End with subscribe CTA + social links placeholders
- Total: 1800-2500 characters

RULES for tags:
- 30-40 tags total
- Mix: 5 broad (investing, finance), 10 medium (index funds, S&P 500), 15 long-tail
- No spaces in individual tags unless multi-word phrase
- Include channel niche tags

RULES for chapters:
- 6-9 chapters maximum
- Use ONLY the timestamps from the provided scene list
- Group semantically (Hook → Problem → Concept → Proof → How-To → Myths → CTA)
- First chapter always "0:00 Introduction"

RULES for hashtags:
- Exactly 3-5 hashtags
- YouTube displays first 3 above description
- Must be relevant and searchable
"""

SEO_USER_TEMPLATE = """\
Video metadata:
- Title (draft): {video_title}
- Channel niche: {channel_niche}
- Total duration: {total_duration_ts} ({total_scenes} scenes)

Scene timestamps (use EXACTLY these for chapters):
{scene_timestamps}

Video summary (first scene): {first_scene}
Video CTA (last scene): {last_scene}

Generate complete YouTube SEO package. Return ONLY the JSON.
"""


# ── Main function ──────────────────────────────────────────────────────────────

def _get_client() -> OpenAI:
    return OpenAI(
        api_key=os.environ["OPENAI_COMPATIBLE_API_KEY"],
        base_url=os.environ.get(
            "OPENAI_COMPATIBLE_BASE_URL", "https://openrouter.ai/api/v1"
        ),
    )


def generate_seo_package(
    schema: dict,
    model: str | None = None,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Generate full SEO package from validated pipeline schema dict.

    Returns SEO dict with description, tags, chapters, title variants, etc.
    Chapters use real audio timestamps from schema['scenes'][*]['audio_duration_sec'].
    """
    client = _get_client()
    model = model or os.environ.get("OPENAI_MODEL", "meta-llama/llama-3.3-70b-instruct")

    scenes = schema["scenes"]
    meta = schema["meta"]

    scene_ts = _build_scene_timestamps(scenes)
    total_sec = scene_ts[-1]["start_sec"] + float(
        scenes[-1].get("audio_duration_sec") or _estimate_duration(scenes[-1]["narration_text"])
    )

    ts_block = "\n".join(
        f"  {s['start_ts']} — Scene {s['scene_id']}: {s['narration_text']}"
        for s in scene_ts
    )

    user_msg = SEO_USER_TEMPLATE.format(
        video_title=meta["video_title"],
        channel_niche=meta["channel_niche"],
        total_duration_ts=_seconds_to_ts(total_sec),
        total_scenes=len(scenes),
        scene_timestamps=ts_block,
        first_scene=scenes[0]["narration_text"][:200],
        last_scene=scenes[-1]["narration_text"][:200],
    )

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        log.info("SEO generation attempt %d/%d", attempt, max_retries)
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SEO_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                response_format={"type": "json_object"},
                max_tokens=4096,
                temperature=0.7,
            )
            data = json.loads(resp.choices[0].message.content)
            _validate_seo(data)
            log.info(
                "SEO generated: %d tags | %d chapters | title: %s",
                len(data.get("tags", [])),
                len(data.get("chapters", [])),
                data.get("selected_title", ""),
            )
            return data
        except Exception as e:
            last_err = e
            log.warning("SEO attempt %d failed: %s", attempt, e)

    raise RuntimeError(f"SEO generation failed after {max_retries} attempts: {last_err}")


def _validate_seo(data: dict) -> None:
    required = ["title_variants", "selected_title", "description", "tags", "chapters"]
    for key in required:
        if key not in data:
            raise ValueError(f"SEO package missing key: {key}")
    if len(data.get("tags", [])) < 10:
        raise ValueError(f"Too few tags: {len(data['tags'])}")
    if len(data.get("chapters", [])) < 3:
        raise ValueError(f"Too few chapters: {len(data['chapters'])}")


def format_description_with_chapters(seo: dict) -> str:
    """Render the final description with chapters block correctly formatted."""
    desc = seo.get("description", "")
    chapters = seo.get("chapters", [])

    # Ensure chapters are embedded in description (some LLMs forget)
    chapter_block = "\n".join(f"{c['time']} {c['label']}" for c in chapters)
    if chapter_block and chapter_block not in desc:
        # Inject after first paragraph
        parts = desc.split("\n\n", 1)
        if len(parts) == 2:
            desc = f"{parts[0]}\n\n📌 CHAPTERS:\n{chapter_block}\n\n{parts[1]}"
        else:
            desc = f"{desc}\n\n📌 CHAPTERS:\n{chapter_block}"

    return desc


def seo_to_upload_metadata(seo: dict, video_file: str, thumbnail_file: str | None = None) -> dict:
    """Convert SEO package into YouTube Data API v3 upload body."""
    hashtags_str = " ".join(seo.get("hashtags", []))
    description = format_description_with_chapters(seo)
    if hashtags_str:
        description = f"{description}\n\n{hashtags_str}"

    return {
        "title": seo["selected_title"],
        "description": description[:5000],  # YouTube hard limit
        "tags": seo.get("tags", [])[:500],  # YouTube allows up to 500 chars of tags
        "categoryId": "27",               # Education category
        "defaultLanguage": "en",
        "defaultAudioLanguage": "en",
        "video_file": video_file,
        "thumbnail_file": thumbnail_file,
    }
