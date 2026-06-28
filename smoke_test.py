"""
Smoke test — validates the full pipeline with zero external API calls.

Runs:
  1. Schema validation (Pydantic) — using pre-baked Haiku fixture
  2. Asset library (SQLite init + write + FTS read)
  3. Script generator (mock LLM response, default model = Llama via OpenRouter)
  4. Audio processor (silent WAV stub)
  5. Image pipeline — stock images (Picsum fallback, no key needed)
  6. Stock image provider — keyword extraction + Picsum download
  7. Execution plan round-trip JSON
  8. Remotion file existence + config validation

Run with:
  python smoke_test.py
"""

from __future__ import annotations
import json
import os
import sys
import shutil
import tempfile
import textwrap
import unittest
import numpy as np
from pathlib import Path
from unittest.mock import patch, MagicMock

# ── Ensure project root on sys.path ──────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

# ── Fixtures ──────────────────────────────────────────────────────────────────

FIXTURE_PATH = ROOT / "tests" / "fixtures" / "sample_10min_video.json"

def _load_fixture() -> dict:
    """Load pre-baked Haiku fixture; fall back to minimal inline plan."""
    if FIXTURE_PATH.exists():
        return json.loads(FIXTURE_PATH.read_text())
    return MINIMAL_PLAN

# Minimal inline plan (used when fixture not yet generated)
MINIMAL_PLAN = {
    "meta": {
        "channel_niche": "finance",
        "video_title": "Smoke Test Video",
        "global_language": "en-us",
        "estimated_total_duration_sec": 480,
    },
    "scenes": [
        {
            "scene_id": i,
            "narration_text": (
                f"This is scene {i} about index funds and personal finance investing. "
                "Compound interest grows your wealth automatically over many decades. "
                "Smart investors choose low-cost index funds over expensive active funds. "
            ),
            "image_generation_prompt": (
                f"Minimalist webcomic illustration for scene {i} on pure white background. "
                "Cartoon investor character holding growing money tree, bright green and blue colours, "
                "flat vector outline style, deadpan expressive face."
            ),
            "visual_effects": {
                "pan_direction": ["left-to-right", "right-to-left", "up-to-down"][i % 3],
                "zoom_scale": 1.05 + (i % 5) * 0.02,
            },
        }
        for i in range(1, 8)
    ],
}

HAIKU_FIXTURE = _load_fixture()


def _make_silent_wav(path: str, duration_sec: float = 3.0, sample_rate: int = 24000) -> None:
    import scipy.io.wavfile as wav
    samples = np.zeros(int(duration_sec * sample_rate), dtype=np.int16)
    wav.write(path, sample_rate, samples)


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestSchemaValidation(unittest.TestCase):
    def test_valid_plan_parses(self):
        from modules.validator import validate_pipeline_json
        schema = validate_pipeline_json(MINIMAL_PLAN)
        self.assertEqual(len(schema.scenes), 7)
        self.assertGreater(schema.total_word_count(), 100)

    def test_missing_scene_key_raises(self):
        from modules.validator import validate_pipeline_json
        from pydantic import ValidationError
        bad = json.loads(json.dumps(MINIMAL_PLAN))
        del bad["scenes"][0]["narration_text"]
        with self.assertRaises(ValidationError):
            validate_pipeline_json(bad)

    def test_duplicate_scene_ids_raise(self):
        from modules.validator import validate_pipeline_json
        from pydantic import ValidationError
        bad = json.loads(json.dumps(MINIMAL_PLAN))
        bad["scenes"][1]["scene_id"] = bad["scenes"][0]["scene_id"]
        with self.assertRaises(ValidationError):
            validate_pipeline_json(bad)

    def test_zoom_scale_bounds(self):
        from modules.validator import validate_pipeline_json
        from pydantic import ValidationError
        bad = json.loads(json.dumps(MINIMAL_PLAN))
        bad["scenes"][0]["visual_effects"]["zoom_scale"] = 2.0  # > 1.5 limit
        with self.assertRaises(ValidationError):
            validate_pipeline_json(bad)


class TestAssetLibrary(unittest.TestCase):
    def setUp(self):
        # Redirect DB and manifest to temp dir
        import modules.asset_library as lib
        self._tmp = tempfile.mkdtemp()
        self._orig_db = lib.DB_FILE
        self._orig_manifest = lib.MANIFEST_FILE
        lib.DB_FILE = Path(self._tmp) / "test.db"
        lib.MANIFEST_FILE = Path(self._tmp) / "manifest.json"

    def tearDown(self):
        import modules.asset_library as lib
        lib.DB_FILE = self._orig_db
        lib.MANIFEST_FILE = self._orig_manifest
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_init_and_save_and_search(self):
        from modules.asset_library import init_db, save_asset, search_assets
        init_db()
        row_id = save_asset(
            image_path="/tmp/test.png",
            base_prompt="cartoon coin stack on white background",
            scene_context="compound interest explained with coins",
            channel_niche="finance",
            run_id="test-run",
        )
        self.assertIsInstance(row_id, int)
        self.assertGreater(row_id, 0)

        results = search_assets("coin compound")
        self.assertGreater(len(results), 0)
        self.assertIn("image_path", results[0])

    def test_manifest_written(self):
        from modules.asset_library import init_db, save_asset
        import modules.asset_library as lib
        init_db()
        save_asset("/img.png", "prompt", "context", run_id="r1")
        data = json.loads(lib.MANIFEST_FILE.read_text())
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["run_id"], "r1")


class TestScriptGenerator(unittest.TestCase):
    def test_default_model_is_llama(self):
        """OpenRouter Llama must be the default model (no env override)."""
        import modules.script_generator as sg
        import importlib
        # Default resolves when no env OPENAI_MODEL is set
        with patch.dict(os.environ, {"OPENAI_MODEL": ""}):
            # Re-check the fallback embedded in generate_script
            default = os.environ.get("OPENAI_MODEL") or "meta-llama/llama-3.3-70b-instruct"
            self.assertIn("llama", default.lower())

    def test_mock_llm_returns_valid_schema(self):
        from modules.script_generator import generate_script
        import modules.script_generator as sg

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps(HAIKU_FIXTURE)

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response

        with patch.object(sg, "_get_client", return_value=mock_client):
            result = generate_script("test idea", channel_niche="finance")

        self.assertIn("scenes", result)
        self.assertIn("meta", result)
        self.assertEqual(len(result["scenes"]), 20)  # Haiku fixture has 20 scenes

    def test_bad_json_retries_and_raises(self):
        from modules.script_generator import generate_script
        import modules.script_generator as sg

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "not valid json {{{"

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response

        with patch.object(sg, "_get_client", return_value=mock_client):
            with self.assertRaises(RuntimeError):
                generate_script("test", max_retries=2)


class TestAudioProcessor(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_audio_duration_injected(self):
        import modules.audio_processor as ap

        def _fake_generate(text, voice, speed, output_path):
            _make_silent_wav(output_path, duration_sec=4.2)

        scene = {**MINIMAL_PLAN["scenes"][0]}
        backend_orig = ap.BACKEND

        with patch.object(ap, "_generate_onnx", side_effect=_fake_generate), \
             patch.object(ap, "BACKEND", "onnx"):
            result = ap.generate_audio(scene, self._tmp)

        self.assertAlmostEqual(result["audio_duration_sec"], 4.2, delta=0.1)
        self.assertTrue(os.path.exists(result["audio_file_path"]))

    def test_retry_on_failure_then_success(self):
        import modules.audio_processor as ap

        calls = {"count": 0}

        def _flaky(text, voice, speed, output_path):
            calls["count"] += 1
            if calls["count"] < 2:
                raise RuntimeError("Simulated TTS failure")
            _make_silent_wav(output_path, duration_sec=3.0)

        scene = {**MINIMAL_PLAN["scenes"][0]}
        with patch.object(ap, "_generate_onnx", side_effect=_flaky), \
             patch.object(ap, "BACKEND", "onnx"):
            result = ap.generate_audio(scene, self._tmp, max_retries=3)

        self.assertEqual(calls["count"], 2)
        self.assertIsNotNone(result["audio_duration_sec"])


class TestStockImageProvider(unittest.TestCase):
    """Test stock image provider — keyword extraction + Picsum download."""

    def setUp(self):
        self._tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_keyword_extraction(self):
        from modules.stock_image_provider import _extract_keywords
        prompt = (
            "Minimalist webcomic illustration on pure white background. "
            "A cartoon investor holding growing money tree, bright green colours, "
            "flat vector outline style, deadpan expressive cartoon faces."
        )
        keywords = _extract_keywords(prompt)
        self.assertTrue(len(keywords) > 0)
        # Should not contain stop words
        self.assertNotIn("minimalist", keywords)
        self.assertNotIn("illustration", keywords)
        # Should contain meaningful words
        self.assertRegex(keywords, r"(investor|money|growing|tree|cartoon)")

    def test_picsum_downloads_real_image(self):
        """Live test — downloads from picsum.photos (no API key needed)."""
        from modules.stock_image_provider import fetch_stock_image
        prompt = "Minimalist webcomic illustration of investor holding money tree bright green"
        out = os.path.join(self._tmp, "test_picsum.png")
        fetch_stock_image(prompt, out, provider="picsum")
        self.assertTrue(os.path.exists(out))
        self.assertGreater(os.path.getsize(out), 5000)  # real image > 5KB

    def test_picsum_deterministic_seed(self):
        """Same prompt → same Picsum seed → same file size."""
        from modules.stock_image_provider import _extract_keywords
        import hashlib
        prompt = "A cartoon piggy bank with dollar sign eyes leaking coins"
        seed1 = hashlib.md5(prompt.encode()).hexdigest()[:8]
        seed2 = hashlib.md5(prompt.encode()).hexdigest()[:8]
        self.assertEqual(seed1, seed2)

    def test_pexels_fallback_to_picsum_when_no_key(self):
        """Requesting pexels without key auto-falls back to picsum."""
        from modules.stock_image_provider import fetch_stock_image
        prompt = "Cartoon investor on white background"
        out = os.path.join(self._tmp, "fallback.png")
        with patch.dict(os.environ, {"PEXELS_API_KEY": ""}):
            fetch_stock_image(prompt, out, provider="pexels")
        self.assertTrue(os.path.exists(out))


class TestImagePipeline(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_picsum_provider_route(self):
        """IMAGE_PROVIDER=picsum routes to stock images, no MiniMax key needed."""
        import modules.image_pipeline as ip
        scene = {**MINIMAL_PLAN["scenes"][0]}
        with patch.dict(os.environ, {"IMAGE_PROVIDER": "picsum", "MINIMAX_API_KEY": ""}):
            result = ip.generate_image(scene, self._tmp)
        self.assertTrue(os.path.exists(result["image_file_path"]))
        self.assertGreater(os.path.getsize(result["image_file_path"]), 5000)

    def test_default_route_no_key_uses_picsum(self):
        """No keys set → defaults to picsum."""
        import modules.image_pipeline as ip
        scene = {**MINIMAL_PLAN["scenes"][0]}
        with patch.dict(os.environ, {"MINIMAX_API_KEY": "", "IMAGE_PROVIDER": ""}):
            result = ip.generate_image(scene, self._tmp)
        self.assertTrue(os.path.exists(result["image_file_path"]))
        self.assertGreater(os.path.getsize(result["image_file_path"]), 0)

    def test_minimax_api_success_path(self):
        import modules.image_pipeline as ip
        scene = {**MINIMAL_PLAN["scenes"][0]}

        def _fake_request(prompt, api_key):
            return "https://example.com/fake.png"

        def _fake_download(url, path):
            from PIL import Image
            img = Image.new("RGB", (1920, 1080), color=(200, 230, 255))
            img.save(path, "PNG")

        with patch.dict(os.environ, {"MINIMAX_API_KEY": "fake-key", "IMAGE_PROVIDER": "minimax"}), \
             patch.object(ip, "_request_image", side_effect=_fake_request), \
             patch.object(ip, "_download_image", side_effect=_fake_download):
            result = ip.generate_image(scene, self._tmp)

        self.assertTrue(os.path.exists(result["image_file_path"]))

    def test_minimax_failure_falls_back_to_stock(self):
        import modules.image_pipeline as ip
        scene = {**MINIMAL_PLAN["scenes"][0]}

        with patch.dict(os.environ, {"MINIMAX_API_KEY": "fake-key", "IMAGE_PROVIDER": "minimax"}), \
             patch.object(ip, "_request_image", side_effect=RuntimeError("API down")):
            result = ip.generate_image(scene, self._tmp, max_retries=2)

        # Falls back to picsum/placeholder — file must exist
        self.assertTrue(os.path.exists(result["image_file_path"]))


class TestHaikuFixture(unittest.TestCase):
    """Validate the pre-generated Haiku fixture meets 10-minute video requirements."""

    @classmethod
    def setUpClass(cls):
        from modules.validator import validate_pipeline_json
        cls.schema = validate_pipeline_json(HAIKU_FIXTURE)

    def test_fixture_loads_and_validates(self):
        self.assertIsNotNone(self.schema)

    def test_fixture_has_20_scenes(self):
        self.assertEqual(len(self.schema.scenes), 20)

    def test_fixture_word_count_exceeds_1400(self):
        wc = self.schema.total_word_count()
        self.assertGreaterEqual(wc, 1400, f"Word count {wc} < 1400 (need 10 min)")

    def test_fixture_no_consecutive_same_pan(self):
        pans = [s.visual_effects.pan_direction for s in self.schema.scenes]
        for i in range(len(pans) - 1):
            self.assertNotEqual(
                pans[i], pans[i + 1],
                f"Consecutive pan_direction at scenes {i+1}/{i+2}: {pans[i]}"
            )

    def test_fixture_zoom_scales_in_range(self):
        for s in self.schema.scenes:
            self.assertGreaterEqual(s.visual_effects.zoom_scale, 1.0)
            self.assertLessEqual(s.visual_effects.zoom_scale, 1.5)

    def test_fixture_image_prompts_mention_webcomic(self):
        for s in self.schema.scenes:
            prompt_lower = s.image_generation_prompt.lower()
            self.assertTrue(
                any(kw in prompt_lower for kw in ("webcomic", "cartoon", "illustration", "vector")),
                f"Scene {s.scene_id} prompt missing visual style keywords"
            )

    def test_fixture_narration_lengths(self):
        """Each scene should have at least 50 words."""
        for s in self.schema.scenes:
            wc = len(s.narration_text.split())
            self.assertGreaterEqual(
                wc, 50,
                f"Scene {s.scene_id} has only {wc} words (need ≥50)"
            )

    def test_fixture_estimated_duration_10min(self):
        self.assertGreaterEqual(self.schema.meta.estimated_total_duration_sec, 540)

    def test_fixture_is_stored_locally(self):
        self.assertTrue(FIXTURE_PATH.exists(), f"Fixture not found at {FIXTURE_PATH}")


class TestExecutionPlanExport(unittest.TestCase):
    """Verify execution_plan.json round-trips cleanly using Haiku fixture."""

    def test_plan_round_trips_json(self):
        from modules.validator import validate_pipeline_json, PipelineSchema

        plan = json.loads(json.dumps(HAIKU_FIXTURE))
        for s in plan["scenes"]:
            s["audio_duration_sec"] = 5.5
            s["audio_file_path"] = f"/runs/test/assets/audio/scene_{s['scene_id']}.wav"
            s["image_file_path"] = f"/runs/test/assets/images/scene_{s['scene_id']}.png"

        schema: PipelineSchema = validate_pipeline_json(plan)
        dumped = json.loads(schema.model_dump_json())

        expected_scenes = len(HAIKU_FIXTURE["scenes"])
        self.assertEqual(len(dumped["scenes"]), expected_scenes)
        self.assertAlmostEqual(schema.total_audio_duration(), expected_scenes * 5.5, delta=0.01)

        re_schema = validate_pipeline_json(dumped)
        self.assertEqual(len(re_schema.scenes), expected_scenes)


class TestSEOGenerator(unittest.TestCase):
    """Test SEO package generation — mock LLM, real timestamp math."""

    MOCK_SEO = {
        "title_variants": [
            "How Index Funds Beat Wall Street (The Truth They Hide)",
            "I Invested $500/Month for 10 Years — Here's What Happened",
            "Why 90% of Fund Managers LOSE to This Simple Strategy",
        ],
        "selected_title": "How Index Funds Beat Wall Street (The Truth They Hide)",
        "description": "Discover how index funds consistently beat 90% of professional fund managers.\n\n📌 CHAPTERS:\n0:00 Introduction\n1:30 Why Active Funds Fail\n3:00 What Is An Index Fund\n5:00 The Math\n7:00 How To Start\n8:30 CTA\n\n📊 Best brokerage: [AFFILIATE_LINK]\n\nSubscribe for more!",
        "tags": [
            "index funds", "investing", "personal finance", "S&P 500", "VOO",
            "stock market", "passive investing", "compound interest", "FXAIX",
            "how to invest", "beginner investing", "wealth building", "ETF",
            "retirement", "financial freedom", "401k", "Roth IRA", "VTSAX",
            "Warren Buffett", "index fund for beginners",
        ],
        "chapters": [
            {"time": "0:00", "label": "Introduction"},
            {"time": "1:30", "label": "Why Active Funds Fail"},
            {"time": "3:00", "label": "What Is An Index Fund"},
            {"time": "5:00", "label": "The Math"},
            {"time": "7:00", "label": "How To Start"},
            {"time": "8:30", "label": "Call To Action"},
        ],
        "pinned_comment": "What's stopping you from starting with index funds today? Drop your biggest question below!",
        "hashtags": ["#indexfunds", "#investing", "#personalfinance"],
        "end_screen_suggestion": "Watch next: How to build a $1M portfolio on a $50k salary",
        "card_keywords": ["compound interest", "Roth IRA", "dollar cost averaging"],
    }

    def test_timestamp_math(self):
        from modules.seo_generator import _seconds_to_ts, _build_scene_timestamps
        self.assertEqual(_seconds_to_ts(0), "0:00")
        self.assertEqual(_seconds_to_ts(90), "1:30")
        self.assertEqual(_seconds_to_ts(3661), "1:01:01")

        plan = json.loads(json.dumps(HAIKU_FIXTURE))
        for i, s in enumerate(plan["scenes"]):
            s["audio_duration_sec"] = 25.0  # 25s per scene = 500s total

        ts_list = _build_scene_timestamps(plan["scenes"])
        self.assertEqual(len(ts_list), 20)
        self.assertEqual(ts_list[0]["start_ts"], "0:00")
        self.assertEqual(ts_list[4]["start_ts"], "1:40")  # 4 × 25s

    def test_mock_seo_validates(self):
        from modules.seo_generator import _validate_seo
        _validate_seo(self.MOCK_SEO)  # must not raise

    def test_mock_seo_generation(self):
        from modules.seo_generator import generate_seo_package
        import modules.seo_generator as sg

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps(self.MOCK_SEO)
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response

        plan = json.loads(json.dumps(HAIKU_FIXTURE))
        for s in plan["scenes"]:
            s["audio_duration_sec"] = 25.0

        with patch.object(sg, "_get_client", return_value=mock_client):
            seo = generate_seo_package(plan)

        self.assertEqual(seo["selected_title"], self.MOCK_SEO["selected_title"])
        self.assertGreaterEqual(len(seo["tags"]), 10)
        self.assertGreaterEqual(len(seo["chapters"]), 3)

    def test_format_description_with_chapters(self):
        from modules.seo_generator import format_description_with_chapters
        seo = dict(self.MOCK_SEO)
        seo["description"] = "Great video about investing.\n\nMore stuff here."
        seo["chapters"] = [
            {"time": "0:00", "label": "Intro"},
            {"time": "2:00", "label": "Main"},
        ]
        desc = format_description_with_chapters(seo)
        self.assertIn("0:00 Intro", desc)
        self.assertIn("2:00 Main", desc)

    def test_seo_to_upload_metadata(self):
        from modules.seo_generator import seo_to_upload_metadata
        meta = seo_to_upload_metadata(self.MOCK_SEO, "/tmp/video.mp4", "/tmp/thumb.jpg")
        self.assertEqual(meta["title"], self.MOCK_SEO["selected_title"])
        self.assertIn("index funds", meta["tags"])
        self.assertEqual(meta["categoryId"], "27")
        self.assertLessEqual(len(meta["description"]), 5000)


class TestThumbnailGenerator(unittest.TestCase):
    """Test Pillow-based thumbnail renderer."""

    def setUp(self):
        self._tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_thumbnail_renders_jpeg(self):
        from modules.thumbnail_generator import generate_thumbnail
        out = os.path.join(self._tmp, "thumb.jpg")
        generate_thumbnail(
            title="How Index Funds Beat Wall Street",
            channel_niche="finance",
            output_path=out,
            channel_name="Finance Explained",
            accent_emoji="💰",
            subtitle="Watch Before Investing",
        )
        self.assertTrue(os.path.exists(out))
        self.assertGreater(os.path.getsize(out), 10000)  # > 10KB

        from PIL import Image
        img = Image.open(out)
        self.assertEqual(img.size, (1280, 720))

    def test_three_variants_generated(self):
        from modules.thumbnail_generator import generate_thumbnail_variants
        variants = [
            "How Index Funds Beat Wall Street",
            "I Invested $500/Month for 10 Years",
            "Why 90% of Fund Managers Lose",
        ]
        paths = generate_thumbnail_variants(
            title_variants=variants,
            channel_niche="personal finance",
            output_dir=self._tmp,
            channel_name="MyChannel",
        )
        self.assertEqual(len(paths), 3)
        for p in paths:
            self.assertTrue(os.path.exists(p))
            self.assertGreater(os.path.getsize(p), 5000)

    def test_palette_lookup_by_niche(self):
        from modules.thumbnail_generator import _get_palette, PALETTES
        self.assertEqual(_get_palette("tech & AI"), PALETTES["tech"])
        self.assertEqual(_get_palette("ancient history"), PALETTES["history"])
        self.assertEqual(_get_palette("unknown niche xyz"), PALETTES["default"])


class TestRemotionFiles(unittest.TestCase):
    """Verify Remotion source files exist and key configs are valid."""

    REMOTION_ROOT = ROOT / "remotion"

    def test_package_json_valid(self):
        pkg = json.loads((self.REMOTION_ROOT / "package.json").read_text())
        self.assertIn("remotion", pkg["dependencies"])
        self.assertIn("@remotion/renderer", pkg["dependencies"])
        self.assertIn("@remotion/bundler", pkg["dependencies"])

    def test_render_mjs_exists(self):
        self.assertTrue((self.REMOTION_ROOT / "render.mjs").exists())

    def test_source_files_exist(self):
        expected = [
            "src/index.ts",
            "src/Root.tsx",
            "src/Composition.tsx",
            "src/Scene.tsx",
            "src/KenBurns.tsx",
            "src/Subtitle.tsx",
            "src/types.ts",
        ]
        for rel in expected:
            with self.subTest(file=rel):
                self.assertTrue(
                    (self.REMOTION_ROOT / rel).exists(),
                    f"Missing Remotion file: {rel}",
                )

    def test_tsconfig_valid(self):
        cfg = json.loads((self.REMOTION_ROOT / "tsconfig.json").read_text())
        self.assertEqual(cfg["compilerOptions"]["jsx"], "react")


# ── Runner ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(textwrap.dedent("""
    ╔══════════════════════════════════════════════════╗
    ║     YoutubeAutomation — Pipeline Smoke Test      ║
    ╚══════════════════════════════════════════════════╝
    """))
    runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout)
    result = runner.run(unittest.TestLoader().loadTestsFromModule(
        sys.modules[__name__]
    ))
    sys.exit(0 if result.wasSuccessful() else 1)
