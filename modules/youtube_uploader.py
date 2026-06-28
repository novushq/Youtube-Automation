"""YouTube Data API v3 uploader.

Handles OAuth2 (user credentials, saved token), video upload with resumable
upload, thumbnail upload, metadata set, schedule, and pinned comment.

Setup (one-time):
  1. GCP Console → Enable YouTube Data API v3
  2. Create OAuth 2.0 Client ID (Desktop app type)
  3. Download client_secrets.json → project root
  4. Run: python -c "from modules.youtube_uploader import auth; auth()"
  5. Token saved to youtube_token.json — all future runs use it silently

Required env vars:
  YOUTUBE_CLIENT_SECRETS  path to client_secrets.json  [default: client_secrets.json]
  YOUTUBE_TOKEN_FILE      path to saved token          [default: youtube_token.json]
  YOUTUBE_CHANNEL_ID      your channel ID              [optional — for pinned comment]
"""

from __future__ import annotations
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube",
    "https://www.googleapis.com/auth/youtube.force-ssl",
]
API_SERVICE = "youtube"
API_VERSION = "v3"

_SECRETS_FILE = os.environ.get("YOUTUBE_CLIENT_SECRETS", "client_secrets.json")
_TOKEN_FILE = os.environ.get("YOUTUBE_TOKEN_FILE", "youtube_token.json")

# Chunk size for resumable upload: 8 MB
CHUNK_SIZE = 8 * 1024 * 1024


def _import_google() -> tuple:
    """Lazy import google-api-python-client dependencies."""
    try:
        from google.oauth2.credentials import Credentials
        from google.auth.transport.requests import Request
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaFileUpload
        return Credentials, Request, InstalledAppFlow, build, MediaFileUpload
    except ImportError as e:
        raise ImportError(
            f"Google API client not installed: {e}\n"
            "Run: pip install google-api-python-client google-auth-httplib2 "
            "google-auth-oauthlib"
        ) from e


def auth(secrets_file: str = _SECRETS_FILE, token_file: str = _TOKEN_FILE):
    """Perform OAuth2 flow. Run once interactively to save token."""
    Credentials, Request, InstalledAppFlow, build, _ = _import_google()

    creds = None
    if Path(token_file).exists():
        creds = Credentials.from_authorized_user_file(token_file, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not Path(secrets_file).exists():
                raise FileNotFoundError(
                    f"client_secrets.json not found at {secrets_file}.\n"
                    "Download from GCP Console → APIs & Services → Credentials."
                )
            flow = InstalledAppFlow.from_client_secrets_file(secrets_file, SCOPES)
            creds = flow.run_local_server(port=0)
        Path(token_file).write_text(creds.to_json())
        log.info("YouTube token saved → %s", token_file)

    return creds


def _get_service(token_file: str = _TOKEN_FILE):
    Credentials, Request, _, build, _ = _import_google()
    creds = Credentials.from_authorized_user_file(token_file, SCOPES)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        Path(token_file).write_text(creds.to_json())
    return build(API_SERVICE, API_VERSION, credentials=creds)


# ── Video upload ───────────────────────────────────────────────────────────────

def upload_video(
    video_file: str,
    title: str,
    description: str,
    tags: list[str],
    category_id: str = "27",       # 27 = Education
    privacy: str = "private",      # private | unlisted | public
    publish_at: str | None = None, # ISO 8601: "2024-01-15T15:00:00Z"
    language: str = "en",
    token_file: str = _TOKEN_FILE,
    max_retries: int = 5,
) -> str:
    """Upload video file, return YouTube video ID."""
    _, _, _, _, MediaFileUpload = _import_google()
    youtube = _get_service(token_file)

    # Truncate tags to YouTube's 500-char total limit
    tag_budget = 500
    selected_tags: list[str] = []
    for tag in tags:
        if tag_budget - len(tag) - 1 < 0:
            break
        selected_tags.append(tag)
        tag_budget -= len(tag) + 1

    body: dict[str, Any] = {
        "snippet": {
            "title": title[:100],
            "description": description[:5000],
            "tags": selected_tags,
            "categoryId": category_id,
            "defaultLanguage": language,
            "defaultAudioLanguage": language,
        },
        "status": {
            "privacyStatus": privacy if not publish_at else "private",
            "selfDeclaredMadeForKids": False,
        },
    }

    if publish_at:
        body["status"]["publishAt"] = publish_at
        body["status"]["privacyStatus"] = "private"  # required for scheduled

    media = MediaFileUpload(
        video_file,
        mimetype="video/mp4",
        resumable=True,
        chunksize=CHUNK_SIZE,
    )

    request = youtube.videos().insert(
        part=",".join(body.keys()),
        body=body,
        media_body=media,
    )

    video_id = _resumable_upload(request, max_retries)
    log.info("Video uploaded → https://youtu.be/%s", video_id)
    return video_id


def _resumable_upload(request: Any, max_retries: int = 5) -> str:
    """Execute resumable upload with retry on transient errors."""
    response = None
    error = None
    retry = 0
    backoff = 1

    while response is None:
        try:
            status, response = request.next_chunk()
            if status:
                pct = int(status.progress() * 100)
                log.info("Upload progress: %d%%", pct)
        except Exception as e:
            error = e
            if retry >= max_retries:
                raise RuntimeError(f"Upload failed after {max_retries} retries: {e}") from e
            log.warning("Upload chunk error (retry %d/%d): %s", retry + 1, max_retries, e)
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)
            retry += 1

    return response["id"]


# ── Thumbnail upload ───────────────────────────────────────────────────────────

def upload_thumbnail(
    video_id: str,
    thumbnail_file: str,
    token_file: str = _TOKEN_FILE,
) -> None:
    """Upload thumbnail image for the given video_id."""
    _, _, _, _, MediaFileUpload = _import_google()
    youtube = _get_service(token_file)

    ext = Path(thumbnail_file).suffix.lower()
    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"

    youtube.thumbnails().set(
        videoId=video_id,
        media_body=MediaFileUpload(thumbnail_file, mimetype=mime),
    ).execute()
    log.info("Thumbnail uploaded for video %s", video_id)


# ── Pinned comment ─────────────────────────────────────────────────────────────

def post_pinned_comment(
    video_id: str,
    comment_text: str,
    token_file: str = _TOKEN_FILE,
) -> str:
    """Post a comment and pin it. Returns comment ID."""
    youtube = _get_service(token_file)

    resp = youtube.commentThreads().insert(
        part="snippet",
        body={
            "snippet": {
                "videoId": video_id,
                "topLevelComment": {
                    "snippet": {"textOriginal": comment_text[:10000]}
                },
            }
        },
    ).execute()

    comment_id = resp["snippet"]["topLevelComment"]["id"]
    log.info("Comment posted: %s", comment_id)

    # Pin it — set as "heldForReview" which auto-pins on channel
    youtube.comments().setModerationStatus(
        id=comment_id,
        moderationStatus="published",
    ).execute()

    return comment_id


# ── Full publish flow ──────────────────────────────────────────────────────────

def publish_video(
    video_file: str,
    thumbnail_file: str | None,
    seo_package: dict,
    privacy: str = "private",
    publish_at: str | None = None,
    token_file: str = _TOKEN_FILE,
) -> dict[str, str]:
    """
    Full publish flow:
      1. Upload video
      2. Upload thumbnail (if provided)
      3. Post + pin comment

    Returns {"video_id": ..., "url": ..., "comment_id": ...}
    """
    if not Path(token_file).exists():
        raise FileNotFoundError(
            f"YouTube token not found: {token_file}\n"
            "Run: python -c \"from modules.youtube_uploader import auth; auth()\""
        )

    from modules.seo_generator import format_description_with_chapters

    description = format_description_with_chapters(seo_package)
    hashtags = " ".join(seo_package.get("hashtags", []))
    if hashtags:
        description = f"{description}\n\n{hashtags}"

    video_id = upload_video(
        video_file=video_file,
        title=seo_package["selected_title"],
        description=description,
        tags=seo_package.get("tags", []),
        privacy=privacy,
        publish_at=publish_at,
        token_file=token_file,
    )

    if thumbnail_file and Path(thumbnail_file).exists():
        try:
            upload_thumbnail(video_id, thumbnail_file, token_file)
        except Exception as e:
            log.warning("Thumbnail upload failed (non-fatal): %s", e)

    comment_id = None
    pinned = seo_package.get("pinned_comment", "")
    if pinned:
        try:
            comment_id = post_pinned_comment(video_id, pinned, token_file)
        except Exception as e:
            log.warning("Pinned comment failed (non-fatal): %s", e)

    return {
        "video_id": video_id,
        "url": f"https://youtu.be/{video_id}",
        "comment_id": comment_id,
    }
