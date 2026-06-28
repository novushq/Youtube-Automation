"""Programmatic thumbnail generator using Pillow.

Creates a 1280×720 thumbnail with:
  - Dark gradient background (channel brand colour)
  - Bold headline text (auto-wrapped, auto-sized)
  - Accent bar + accent emoji/icon
  - Channel watermark text

For AI-generated face thumbnails, set IMAGE_PROVIDER=minimax and pass
a headshot prompt — the pipeline will call generate_image() instead.
"""

from __future__ import annotations
import logging
import os
import textwrap
from pathlib import Path

log = logging.getLogger(__name__)

# ── Dependency check ───────────────────────────────────────────────────────────
try:
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
    _PIL_OK = True
except ImportError:
    _PIL_OK = False
    log.warning("Pillow not installed — thumbnail generation disabled")

# ── Palette presets (one per channel niche) ────────────────────────────────────
PALETTES: dict[str, dict] = {
    "finance": {
        "bg_top": (10, 15, 40),
        "bg_bottom": (0, 0, 0),
        "accent": (0, 200, 100),
        "text": (255, 255, 255),
        "sub_text": (180, 255, 200),
        "bar": (0, 200, 100),
    },
    "tech": {
        "bg_top": (5, 5, 20),
        "bg_bottom": (0, 0, 0),
        "accent": (0, 150, 255),
        "text": (255, 255, 255),
        "sub_text": (150, 200, 255),
        "bar": (0, 150, 255),
    },
    "history": {
        "bg_top": (30, 15, 5),
        "bg_bottom": (0, 0, 0),
        "accent": (220, 160, 30),
        "text": (255, 245, 220),
        "sub_text": (220, 180, 100),
        "bar": (220, 160, 30),
    },
    "default": {
        "bg_top": (15, 10, 30),
        "bg_bottom": (0, 0, 0),
        "accent": (255, 80, 80),
        "text": (255, 255, 255),
        "sub_text": (255, 180, 180),
        "bar": (255, 80, 80),
    },
}

W, H = 1280, 720
FONT_DIR = Path(__file__).parent.parent / "assets" / "fonts"


def _get_palette(channel_niche: str) -> dict:
    niche_lower = channel_niche.lower()
    for key in PALETTES:
        if key in niche_lower:
            return PALETTES[key]
    return PALETTES["default"]


def _load_font(size: int, bold: bool = True) -> "ImageFont.FreeTypeFont":
    """Try to load a good font; fall back to PIL default."""
    candidates = [
        FONT_DIR / ("MontserratBold.ttf" if bold else "Montserrat.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/System/Library/Fonts/Helvetica.ttc"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ]
    for path in candidates:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size)
            except Exception:
                continue
    return ImageFont.load_default()


def _gradient_background(draw: "ImageDraw.Draw", top: tuple, bottom: tuple) -> None:
    for y in range(H):
        t = y / H
        r = int(top[0] * (1 - t) + bottom[0] * t)
        g = int(top[1] * (1 - t) + bottom[1] * t)
        b = int(top[2] * (1 - t) + bottom[2] * t)
        draw.line([(0, y), (W, y)], fill=(r, g, b))


def _wrap_text(text: str, max_chars_per_line: int = 22) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        test = f"{current} {word}".strip()
        if len(test) <= max_chars_per_line:
            current = test
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines[:4]  # max 4 lines


def generate_thumbnail(
    title: str,
    channel_niche: str,
    output_path: str,
    channel_name: str = "",
    accent_emoji: str = "💰",
    subtitle: str = "",
) -> str:
    """Render thumbnail to output_path. Returns path."""
    if not _PIL_OK:
        raise ImportError("Pillow required: pip install Pillow")

    palette = _get_palette(channel_niche)
    img = Image.new("RGB", (W, H))
    draw = ImageDraw.Draw(img)

    # Gradient background
    _gradient_background(draw, palette["bg_top"], palette["bg_bottom"])

    # Left accent bar (8px wide, full height, with glow effect)
    bar_color = palette["bar"]
    draw.rectangle([(0, 0), (8, H)], fill=bar_color)
    # Soft glow — draw semi-transparent wider bars
    for i, alpha in enumerate([60, 30, 15]):
        glow_img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        glow_draw = ImageDraw.Draw(glow_img)
        glow_draw.rectangle([(0, 0), (8 + (i + 1) * 6, H)],
                            fill=(*bar_color, alpha))
        img = Image.alpha_composite(img.convert("RGBA"), glow_img).convert("RGB")
        draw = ImageDraw.Draw(img)

    # Headline text
    lines = _wrap_text(title.upper())
    font_size = 100 if len(lines) <= 2 else (80 if len(lines) == 3 else 65)
    font_bold = _load_font(font_size, bold=True)

    total_text_h = len(lines) * (font_size + 12)
    y_start = (H - total_text_h) // 2 - 30

    for i, line in enumerate(lines):
        y = y_start + i * (font_size + 12)
        # Shadow
        draw.text((54, y + 4), line, font=font_bold, fill=(0, 0, 0))
        # Main text
        draw.text((50, y), line, font=font_bold, fill=palette["text"])

    # Accent word highlight on first line (first 2 words in accent colour)
    first_words = " ".join(lines[0].split()[:2])
    draw.text((50, y_start), first_words, font=font_bold, fill=palette["accent"])

    # Subtitle text
    if subtitle:
        sub_font = _load_font(36, bold=False)
        draw.text(
            (50, y_start + total_text_h + 16),
            subtitle[:60],
            font=sub_font,
            fill=palette["sub_text"],
        )

    # Emoji / icon (large, right side)
    try:
        emoji_font = _load_font(160, bold=False)
        draw.text((W - 220, H // 2 - 90), accent_emoji, font=emoji_font, fill=(255, 255, 255))
    except Exception:
        pass

    # Channel name watermark (bottom right)
    if channel_name:
        wm_font = _load_font(28, bold=False)
        draw.text(
            (W - 20, H - 20),
            channel_name,
            font=wm_font,
            fill=(120, 120, 120),
            anchor="rb",
        )

    # Slight vignette (darken corners)
    vignette = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for step, alpha in [(200, 80), (150, 50), (100, 30)]:
        v_draw = ImageDraw.Draw(vignette)
        v_draw.ellipse(
            [-step, -step, W + step, H + step],
            fill=(0, 0, 0, 0),
            outline=(0, 0, 0, alpha),
            width=step,
        )
    img = Image.alpha_composite(img.convert("RGBA"), vignette).convert("RGB")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, "JPEG", quality=95)
    log.info("Thumbnail saved → %s", output_path)
    return output_path


def generate_thumbnail_variants(
    title_variants: list[str],
    channel_niche: str,
    output_dir: str,
    channel_name: str = "",
) -> list[str]:
    """Generate one thumbnail per title variant for A/B testing."""
    paths = []
    emojis = ["💰", "📈", "🚀", "💡", "🏆"]
    subtitles = [
        "Watch Before Investing",
        "The Numbers Don't Lie",
        "Most People Get This Wrong",
    ]
    for i, title in enumerate(title_variants[:3]):
        out = str(Path(output_dir) / f"thumbnail_variant_{i + 1}.jpg")
        generate_thumbnail(
            title=title,
            channel_niche=channel_niche,
            output_path=out,
            channel_name=channel_name,
            accent_emoji=emojis[i % len(emojis)],
            subtitle=subtitles[i % len(subtitles)],
        )
        paths.append(out)
    return paths
