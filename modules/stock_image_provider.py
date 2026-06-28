"""Stock image provider for testing — Pexels (primary) + Picsum (fallback).

Extracts search keywords from the image_generation_prompt and downloads
a contextually relevant photo from free stock image APIs.

Providers:
  pexels  — https://www.pexels.com/api/ (free, needs PEXELS_API_KEY)
  picsum  — https://picsum.photos/ (no key, deterministic by seed)

Set IMAGE_PROVIDER=pexels|picsum in .env (default: picsum for zero-config testing).
"""

from __future__ import annotations
import hashlib
import logging
import os
import re
import time
from pathlib import Path

import requests

log = logging.getLogger(__name__)

PEXELS_API = "https://api.pexels.com/v1/search"
PICSUM_URL = "https://picsum.photos/seed/{seed}/1920/1080"

# Words to strip before building keyword query
_STOP_WORDS = frozenset({
    "minimalist", "webcomic", "illustration", "cartoon", "white",
    "background", "flat", "vector", "outline", "style", "bright",
    "colours", "colors", "deadpan", "expressive", "clean", "hand",
    "drawn", "pure", "simple", "bold", "lines", "modern", "internet",
    "aesthetic", "tone", "image", "scene", "visual", "frame",
})


def _extract_keywords(prompt: str, max_words: int = 5) -> str:
    """Extract meaningful search terms from an image prompt."""
    words = re.findall(r"[a-zA-Z]{4,}", prompt.lower())
    keywords = [w for w in words if w not in _STOP_WORDS]
    # Deduplicate while preserving order
    seen: set[str] = set()
    unique = [w for w in keywords if not (w in seen or seen.add(w))]  # type: ignore[func-returns-value]
    return " ".join(unique[:max_words])


def _download(url: str, path: str, headers: dict | None = None) -> None:
    resp = requests.get(url, headers=headers or {}, timeout=30, stream=True, allow_redirects=True)
    resp.raise_for_status()
    content_type = resp.headers.get("content-type", "")
    if "image" not in content_type and len(resp.content) < 1000:
        raise RuntimeError(f"Response does not look like an image: {content_type}")
    with open(path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=16384):
            f.write(chunk)


# ── Pexels ─────────────────────────────────────────────────────────────────────

def _pexels(prompt: str, path: str, api_key: str) -> None:
    query = _extract_keywords(prompt)
    log.info("Pexels search: %r", query)
    resp = requests.get(
        PEXELS_API,
        headers={"Authorization": api_key},
        params={"query": query, "per_page": 5, "orientation": "landscape"},
        timeout=20,
    )
    resp.raise_for_status()
    photos = resp.json().get("photos", [])
    if not photos:
        raise RuntimeError(f"No Pexels results for: {query!r}")
    url = photos[0]["src"]["original"]
    log.info("Pexels → %s", url)
    _download(url, path, headers={"Authorization": api_key})


# ── Picsum ─────────────────────────────────────────────────────────────────────

def _picsum(prompt: str, path: str) -> None:
    # Deterministic seed from prompt so same prompt → same image on re-runs
    seed = hashlib.md5(prompt.encode()).hexdigest()[:8]
    url = PICSUM_URL.format(seed=seed)
    log.info("Picsum → %s", url)
    _download(url, path)


# ── Public API ─────────────────────────────────────────────────────────────────

def fetch_stock_image(
    prompt: str,
    output_path: str,
    provider: str | None = None,
    max_retries: int = 3,
) -> None:
    """Download stock image to output_path based on prompt keywords."""
    provider = provider or os.environ.get("IMAGE_PROVIDER", "picsum").lower()
    pexels_key = os.environ.get("PEXELS_API_KEY", "")

    # Auto-fallback: if pexels requested but no key, use picsum
    if provider == "pexels" and not pexels_key:
        log.warning("IMAGE_PROVIDER=pexels but PEXELS_API_KEY not set — falling back to picsum")
        provider = "picsum"

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            if provider == "pexels":
                _pexels(prompt, output_path, pexels_key)
            else:
                _picsum(prompt, output_path)
            log.info("Stock image saved → %s", output_path)
            return
        except Exception as e:
            last_err = e
            log.warning("Stock image attempt %d failed: %s", attempt, e)
            if provider == "pexels" and attempt < max_retries:
                log.info("Retrying with picsum fallback")
                provider = "picsum"
            time.sleep(1.5 ** attempt)

    raise RuntimeError(
        f"Stock image fetch failed after {max_retries} attempts: {last_err}"
    ) from last_err
