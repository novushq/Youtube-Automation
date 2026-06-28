"""
YoutubeAutomation Orchestrator
==============================
Entry point for the full automated video pipeline.

Usage:
    python orchestrator.py --idea "The hidden cost of credit card debt" [OPTIONS]

Options:
    --idea TEXT           Video concept (required)
    --niche TEXT          Channel niche [default: finance & investing]
    --channel-name TEXT   Channel display name (watermark on thumbnails)
    --output-dir PATH     Output directory [default: runs/<run_id>]
    --model TEXT          LLM model override
    --voice TEXT          Kokoro TTS voice [default: af_sarah]
    --review-script       Pause after script gen for manual review/edit
    --skip-images         Skip image generation (use placeholders)
    --skip-audio          Skip TTS (for dry-run / Remotion testing)
    --skip-seo            Skip SEO package generation
    --skip-thumbnail      Skip thumbnail generation
    --upload              Upload to YouTube after render (requires auth setup)
    --publish-at TEXT     Schedule publish time ISO 8601: "2024-01-15T15:00:00Z"
    --privacy TEXT        Video privacy: private|unlisted|public [default: private]
    --auto-loop           Loop continuously generating videos
    --loop-count INT      Number of videos to generate in loop [default: 0 = infinite]
    --log-level TEXT      Logging level [default: INFO]
"""

from __future__ import annotations
import argparse
import json
import logging
import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.logging import RichHandler

# ── Bootstrap ─────────────────────────────────────────────────────────────────

load_dotenv()
console = Console()

from modules.validator import validate_pipeline_json, PipelineSchema
from modules.asset_library import init_db, save_asset
from modules.script_generator import generate_script
from modules.audio_processor import generate_audio
from modules.image_pipeline import generate_image
from modules.seo_generator import generate_seo_package, seo_to_upload_metadata
from modules.thumbnail_generator import generate_thumbnail_variants


# ── Logging ───────────────────────────────────────────────────────────────────

def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )


log = logging.getLogger("orchestrator")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _run_dir(base: str | None, run_id: str) -> Path:
    root = Path(base) if base else Path("runs") / run_id
    root.mkdir(parents=True, exist_ok=True)
    return root


def _save_json(data: dict, path: Path) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    log.debug("Saved JSON → %s", path)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _review_pause(plan_path: Path) -> dict:
    """Let operator edit the execution plan JSON before continuing."""
    console.print(f"\n[bold yellow]REVIEW MODE:[/] Edit the script at:\n  {plan_path}\n")
    console.print("Press [bold]ENTER[/] when ready to continue (or Ctrl-C to abort).")
    try:
        input()
    except KeyboardInterrupt:
        console.print("\n[red]Aborted.[/]")
        sys.exit(0)
    return _load_json(plan_path)


# ── Core pipeline steps ───────────────────────────────────────────────────────

def step1_generate_script(
    idea: str,
    niche: str,
    model: str | None,
    run_dir: Path,
) -> PipelineSchema:
    console.rule("[bold cyan]STEP 1: Script Generation")
    data = generate_script(idea=idea, channel_niche=niche, model=model)
    schema = validate_pipeline_json(data)
    log.info(
        "Script: %d scenes | %d words | est. %.0fs",
        len(schema.scenes),
        schema.total_word_count(),
        schema.meta.estimated_total_duration_sec,
    )
    plan_path = run_dir / "execution_plan_draft.json"
    _save_json(data, plan_path)
    return schema


def step2_generate_audio(
    schema: PipelineSchema,
    run_dir: Path,
    voice: str,
    skip: bool = False,
) -> PipelineSchema:
    console.rule("[bold cyan]STEP 2: Audio Synthesis (Kokoro TTS)")
    if skip:
        log.warning("Audio skipped — injecting dummy durations")
        for scene in schema.scenes:
            words = len(scene.narration_text.split())
            scene.audio_duration_sec = round(words / 2.3, 2)  # ~140 wpm
            scene.audio_file_path = str(run_dir / "assets" / "audio" / f"scene_{scene.scene_id}.wav")
        return schema

    updated_scenes = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Generating audio...", total=len(schema.scenes))

        # Process sequentially (Kokoro pipelines are stateful / GPU memory bound)
        for scene in schema.scenes:
            scene_dict = scene.model_dump()
            updated = generate_audio(scene_dict, str(run_dir), voice=voice)
            updated_scenes.append(updated)
            progress.advance(task)

    # Rebuild schema with injected audio data
    raw = schema.model_dump()
    raw["scenes"] = updated_scenes
    return validate_pipeline_json(raw)


def step3_generate_images(
    schema: PipelineSchema,
    run_dir: Path,
    skip: bool = False,
) -> PipelineSchema:
    console.rule("[bold cyan]STEP 3: Image Generation (MiniMax)")
    if skip or not os.environ.get("MINIMAX_API_KEY"):
        log.warning("Image gen skipped / no API key — writing placeholders")
        skip = True

    updated_scenes = []
    max_workers = 1 if skip else int(os.environ.get("IMAGE_PARALLEL_WORKERS", "3"))

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Generating images...", total=len(schema.scenes))

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(
                    generate_image,
                    scene.model_dump(),
                    str(run_dir),
                ): scene.scene_id
                for scene in schema.scenes
            }
            scene_map: dict[int, dict] = {}
            for future in as_completed(futures):
                sid = futures[future]
                try:
                    result = future.result()
                    scene_map[sid] = result
                except Exception as e:
                    log.error("Image failed for scene %d: %s", sid, e)
                    # keep original scene dict
                    scene_map[sid] = schema.scenes[sid - 1].model_dump()
                progress.advance(task)

    # Preserve original order
    raw = schema.model_dump()
    raw["scenes"] = [scene_map[sid] for sid in sorted(scene_map)]
    return validate_pipeline_json(raw)


def step4_cache_assets(schema: PipelineSchema, run_id: str) -> None:
    console.rule("[bold cyan]STEP 4: Asset Library Cache")
    for scene in schema.scenes:
        if scene.image_file_path:
            save_asset(
                image_path=scene.image_file_path,
                base_prompt=scene.image_generation_prompt,
                scene_context=scene.narration_text,
                channel_niche=schema.meta.channel_niche,
                run_id=run_id,
            )
    log.info("Cached %d assets into stock_library.db", len(schema.scenes))


def step5_write_execution_plan(schema: PipelineSchema, run_dir: Path) -> Path:
    """Write final execution_plan.json consumed by Remotion render.mjs."""
    console.rule("[bold cyan]STEP 5: Execution Plan Export")
    data = schema.model_dump()
    plan_path = run_dir / "execution_plan.json"
    _save_json(data, plan_path)
    log.info("Execution plan → %s", plan_path)
    return plan_path


def step6_generate_seo(
    schema: PipelineSchema,
    run_dir: Path,
    skip: bool = False,
) -> dict:
    """Call LLM to generate full SEO package; save seo_package.json."""
    console.rule("[bold cyan]STEP 6: SEO Package Generation")
    if skip:
        log.warning("SEO skipped — using minimal stub")
        stub = {
            "selected_title": schema.meta.video_title,
            "title_variants": [schema.meta.video_title],
            "description": schema.meta.video_title,
            "tags": [schema.meta.channel_niche.replace(" ", ""), "investing", "finance"],
            "chapters": [{"time": "0:00", "label": "Introduction"}],
            "pinned_comment": "What did you learn from this video? Drop it below!",
            "hashtags": ["#finance", "#investing"],
            "end_screen_suggestion": "Watch next: more finance content",
            "card_keywords": [],
        }
        _save_json(stub, run_dir / "seo_package.json")
        return stub

    seo = generate_seo_package(schema.model_dump())
    _save_json(seo, run_dir / "seo_package.json")
    log.info(
        "SEO: title=%r | %d tags | %d chapters",
        seo.get("selected_title"),
        len(seo.get("tags", [])),
        len(seo.get("chapters", [])),
    )
    return seo


def step7_generate_thumbnails(
    seo: dict,
    schema: PipelineSchema,
    run_dir: Path,
    channel_name: str = "",
    skip: bool = False,
) -> list[str]:
    """Render 3 thumbnail A/B variants; return list of file paths."""
    console.rule("[bold cyan]STEP 7: Thumbnail Generation")
    if skip:
        log.warning("Thumbnail skipped")
        return []

    thumb_dir = str(run_dir / "output" / "thumbnails")
    try:
        paths = generate_thumbnail_variants(
            title_variants=seo.get("title_variants", [schema.meta.video_title]),
            channel_niche=schema.meta.channel_niche,
            output_dir=thumb_dir,
            channel_name=channel_name,
        )
        log.info("Thumbnails generated: %s", paths)
        return paths
    except Exception as e:
        log.warning("Thumbnail generation failed (non-fatal): %s", e)
        return []


def step8_trigger_render(plan_path: Path, run_dir: Path) -> Path:
    """Invoke the Remotion render.mjs via Node.js."""
    import subprocess
    console.rule("[bold cyan]STEP 8: Remotion Video Render")

    remotion_dir = Path(__file__).parent / "remotion"
    render_script = remotion_dir / "render.mjs"

    if not render_script.exists():
        log.error("render.mjs not found at %s", render_script)
        raise FileNotFoundError(render_script)

    output_path = run_dir / "output" / "final_output.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "node",
        str(render_script),
        "--plan", str(plan_path),
        "--output", str(output_path),
    ]
    log.info("Running: %s", " ".join(cmd))
    result = subprocess.run(cmd, cwd=str(remotion_dir), capture_output=False, text=True)

    if result.returncode != 0:
        raise RuntimeError(f"Remotion render exited with code {result.returncode}")

    log.info("Render complete → %s", output_path)
    return output_path


def step9_upload_youtube(
    video_path: Path,
    thumbnail_paths: list[str],
    seo: dict,
    privacy: str,
    publish_at: str | None,
) -> dict:
    """Upload to YouTube; returns {video_id, url, comment_id}."""
    console.rule("[bold cyan]STEP 9: YouTube Upload")
    from modules.youtube_uploader import publish_video

    best_thumb = thumbnail_paths[0] if thumbnail_paths else None
    result = publish_video(
        video_file=str(video_path),
        thumbnail_file=best_thumb,
        seo_package=seo,
        privacy=privacy,
        publish_at=publish_at,
    )
    console.print(f"\n[bold green]Uploaded:[/] {result['url']}")
    return result


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(args: argparse.Namespace) -> Path:
    run_id = str(uuid.uuid4())[:8]
    run_dir = _run_dir(args.output_dir, run_id)

    console.print(f"\n[bold green]Run ID:[/] {run_id}")
    console.print(f"[bold green]Output:[/] {run_dir}\n")

    init_db()

    # Step 1 — Script
    schema = step1_generate_script(args.idea, args.niche, args.model, run_dir)

    # Optional review pause
    if args.review_script:
        draft_path = run_dir / "execution_plan_draft.json"
        raw = _review_pause(draft_path)
        schema = validate_pipeline_json(raw)

    # Step 2 — Audio
    schema = step2_generate_audio(schema, run_dir, args.voice, skip=args.skip_audio)

    # Step 3 — Images
    schema = step3_generate_images(schema, run_dir, skip=args.skip_images)

    # Step 4 — Cache
    step4_cache_assets(schema, run_id)

    # Step 5 — Export execution plan (with audio durations injected)
    plan_path = step5_write_execution_plan(schema, run_dir)

    # Step 6 — SEO package (uses audio durations for accurate chapter timestamps)
    seo = step6_generate_seo(schema, run_dir, skip=getattr(args, "skip_seo", False))

    # Step 7 — Thumbnails A/B variants
    thumb_paths = step7_generate_thumbnails(
        seo, schema, run_dir,
        channel_name=getattr(args, "channel_name", ""),
        skip=getattr(args, "skip_thumbnail", False),
    )

    # Step 8 — Render
    output_path = step8_trigger_render(plan_path, run_dir)

    # Step 9 — Optional YouTube upload
    if getattr(args, "upload", False):
        upload_result = step9_upload_youtube(
            output_path,
            thumb_paths,
            seo,
            privacy=getattr(args, "privacy", "private"),
            publish_at=getattr(args, "publish_at", None),
        )
        _save_json(upload_result, run_dir / "upload_result.json")

    console.print(f"\n[bold green]Done![/] Video → {output_path}")
    if thumb_paths:
        console.print(f"[bold green]Thumbnails:[/] {thumb_paths[0]} (+ {len(thumb_paths)-1} variants)")
    console.print(f"[bold green]SEO:[/] {run_dir / 'seo_package.json'}")
    return output_path


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="YoutubeAutomation — end-to-end AI video factory",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Content
    p.add_argument("--idea", required=True, help="Video concept / topic")
    p.add_argument("--niche", default="finance & investing", help="Channel niche")
    p.add_argument("--channel-name", default="", dest="channel_name",
                   help="Channel name watermark on thumbnails")

    # Infrastructure
    p.add_argument("--output-dir", default=None, help="Override output directory")
    p.add_argument("--model", default=None, help="LLM model override")
    p.add_argument("--voice", default=None, help="Kokoro TTS voice (af_sarah, am_michael)")
    p.add_argument("--log-level", default="INFO", help="Logging verbosity")

    # Skip flags (for dev / partial runs)
    p.add_argument("--review-script", action="store_true",
                   help="Pause after script gen for review")
    p.add_argument("--skip-images", action="store_true", help="Skip image generation")
    p.add_argument("--skip-audio", action="store_true", help="Skip TTS")
    p.add_argument("--skip-seo", action="store_true", help="Skip SEO package generation")
    p.add_argument("--skip-thumbnail", action="store_true", help="Skip thumbnail render")

    # Upload
    p.add_argument("--upload", action="store_true",
                   help="Upload to YouTube after render (requires auth setup)")
    p.add_argument("--privacy", default="private",
                   choices=["private", "unlisted", "public"],
                   help="YouTube privacy status")
    p.add_argument("--publish-at", default=None, dest="publish_at",
                   help="Schedule publish: ISO 8601 e.g. 2024-01-15T15:00:00Z")

    # Loop
    p.add_argument("--auto-loop", action="store_true", help="Loop continuously")
    p.add_argument("--loop-count", type=int, default=0, help="Loop count (0=infinite)")
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    setup_logging(args.log_level)

    if not args.auto_loop:
        run_pipeline(args)
        return

    iteration = 0
    while True:
        iteration += 1
        console.print(f"\n[bold magenta]═══ AUTO-LOOP ITERATION {iteration} ═══[/]\n")
        try:
            run_pipeline(args)
        except Exception as e:
            log.error("Pipeline iteration %d failed: %s", iteration, e, exc_info=True)

        if args.loop_count > 0 and iteration >= args.loop_count:
            console.print("[bold]Loop count reached — exiting.[/]")
            break

        delay = int(os.environ.get("AUTO_LOOP_DELAY_SEC", "10"))
        log.info("Next iteration in %ds...", delay)
        time.sleep(delay)


if __name__ == "__main__":
    main()
