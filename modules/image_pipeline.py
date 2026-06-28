"""Image generation — MiniMax API (production) or stock images (testing).

IMAGE_PROVIDER env var controls routing:
  minimax  — MiniMax AI image generation (default when MINIMAX_API_KEY set)
  pexels   — Pexels stock photos (needs PEXELS_API_KEY)
  picsum   — Lorem Picsum random photos (no key, zero-config testing)
"""

from __future__ import annotations
import os
import time
import logging
import requests
from pathlib import Path

from modules.stock_image_provider import fetch_stock_image

log = logging.getLogger(__name__)

MINIMAX_BASE = "https://api.minimax.chat"
IMAGE_MODEL = "image-01"
ASPECT_RATIO = "16:9"

# Fallback: generate a plain white placeholder PNG when API is unavailable
_PLACEHOLDER_AVAILABLE = False
try:
    from PIL import Image, ImageDraw, ImageFont
    _PLACEHOLDER_AVAILABLE = True
except ImportError:
    pass


def _headers(api_key: str) -> dict:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def _group_id() -> str:
    gid = os.environ.get("MINIMAX_GROUP_ID", "")
    return gid


def _request_image(prompt: str, api_key: str) -> str:
    """Submit image gen task, poll until done, return URL."""
    endpoint = f"{MINIMAX_BASE}/v1/image_generation"
    payload = {
        "model": IMAGE_MODEL,
        "prompt": prompt,
        "aspect_ratio": ASPECT_RATIO,
        "response_format": "url",
        "n": 1,
    }
    headers = _headers(api_key)
    gid = _group_id()
    if gid:
        headers["MM-Group-Id"] = gid

    resp = requests.post(endpoint, json=payload, headers=headers, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    # Synchronous response: image URL in data.data[0].url
    if "data" in data and isinstance(data["data"], list) and data["data"]:
        return data["data"][0].get("url") or data["data"][0].get("image_url", "")

    # Async task_id pattern
    task_id = data.get("task_id") or data.get("id")
    if task_id:
        return _poll_task(task_id, api_key, headers)

    raise RuntimeError(f"Unexpected MiniMax response: {data}")


def _poll_task(task_id: str, api_key: str, headers: dict, timeout: int = 120) -> str:
    """Poll MiniMax async task until complete."""
    poll_url = f"{MINIMAX_BASE}/v1/query/image_generation?task_id={task_id}"
    deadline = time.time() + timeout
    interval = 3

    while time.time() < deadline:
        time.sleep(interval)
        resp = requests.get(poll_url, headers=headers, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        status = data.get("status", "").lower()

        if status in ("success", "finished", "completed"):
            items = data.get("data", {}).get("image_urls") or data.get("file_urls") or []
            if items:
                return items[0]
            raise RuntimeError(f"Task {task_id} finished but no URLs found: {data}")

        if status in ("failed", "error"):
            raise RuntimeError(f"MiniMax task {task_id} failed: {data}")

        log.debug("Task %s status: %s — polling in %ds", task_id, status, interval)
        interval = min(interval * 1.5, 15)

    raise TimeoutError(f"MiniMax task {task_id} did not complete within {timeout}s")


def _download_image(url: str, path: str) -> None:
    resp = requests.get(url, timeout=60, stream=True)
    resp.raise_for_status()
    with open(path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)


def _write_placeholder(path: str, scene_id: int, prompt: str) -> None:
    """Write a white 1920×1080 PNG with centred text as fallback."""
    if not _PLACEHOLDER_AVAILABLE:
        # Minimal valid PNG bytes (1×1 white pixel, repeated pattern)
        import struct, zlib
        def chunk(name, data):
            c = name + data
            return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
        png = b"\x89PNG\r\n\x1a\n"
        png += chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        png += chunk(b"IDAT", zlib.compress(b"\x00\xff\xff\xff"))
        png += chunk(b"IEND", b"")
        with open(path, "wb") as f:
            f.write(png)
        return

    img = Image.new("RGB", (1920, 1080), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    label = f"Scene {scene_id}\n[Placeholder — image API unavailable]\n\n{prompt[:120]}"
    draw.multiline_text((960, 540), label, fill=(100, 100, 100), anchor="mm", align="center")
    img.save(path, "PNG")


def generate_image(
    scene: dict,
    output_dir: str,
    max_retries: int = 3,
) -> dict:
    """Generate/fetch image for scene, return mutated copy with image_file_path.

    Routing priority (IMAGE_PROVIDER env var):
      minimax  — MiniMax AI generation (requires MINIMAX_API_KEY)
      pexels   — Pexels stock photos (requires PEXELS_API_KEY)
      picsum   — Lorem Picsum random photos (no key needed, for testing)
    """
    scene = dict(scene)
    scene_id = scene["scene_id"]
    prompt = scene["image_generation_prompt"]

    img_dir = Path(output_dir) / "assets" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    output_path = str(img_dir / f"scene_{scene_id}.png")

    provider = os.environ.get("IMAGE_PROVIDER", "").lower()
    minimax_key = os.environ.get("MINIMAX_API_KEY", "")

    # Determine effective provider
    if provider in ("pexels", "picsum"):
        effective = provider
    elif minimax_key:
        effective = "minimax"
    else:
        # No keys set — default to picsum for zero-config testing
        effective = "picsum"

    log.info("Image provider: %s | scene %d", effective, scene_id)

    if effective in ("pexels", "picsum"):
        try:
            fetch_stock_image(prompt, output_path, provider=effective, max_retries=max_retries)
        except Exception as e:
            log.warning("Stock image failed for scene %d: %s — writing placeholder", scene_id, e)
            _write_placeholder(output_path, scene_id, prompt)
        scene["image_file_path"] = output_path
        return scene

    # MiniMax path
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            log.info("MiniMax image gen scene %d (attempt %d)", scene_id, attempt)
            url = _request_image(prompt, minimax_key)
            _download_image(url, output_path)
            log.info("Scene %d image saved → %s", scene_id, output_path)
            scene["image_file_path"] = output_path
            return scene
        except Exception as e:
            last_err = e
            log.warning("MiniMax attempt %d for scene %d failed: %s", attempt, scene_id, e)
            time.sleep(2 ** attempt)

    log.error("MiniMax failed for scene %d — falling back to stock images", scene_id)
    try:
        fetch_stock_image(prompt, output_path, provider="picsum", max_retries=2)
    except Exception:
        _write_placeholder(output_path, scene_id, prompt)
    scene["image_file_path"] = output_path
    return scene
