"""Local TTS via Kokoro (kokoro-onnx primary, kokoro KPipeline fallback).

Writes WAV files, measures duration, injects `audio_duration_sec` into scene dict.
"""

from __future__ import annotations
import os
import logging
import numpy as np
from pathlib import Path

log = logging.getLogger(__name__)

# ── Backend detection (lazy — evaluated on first use) ─────────────────────────

_BACKEND: str | None = None  # None = not yet resolved


def _detect_backend() -> str:
    try:
        import kokoro_onnx  # noqa: F401
        return "onnx"
    except ImportError:
        pass
    try:
        from kokoro import KPipeline  # noqa: F401
        return "kokoro"
    except ImportError:
        pass
    raise ImportError(
        "No Kokoro backend found. Install either:\n"
        "  pip install kokoro-onnx onnxruntime\n"
        "  pip install kokoro  (requires torch)"
    )


def _get_backend() -> str:
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = _detect_backend()
        log.info("Kokoro backend: %s", _BACKEND)
    return _BACKEND


# Module-level alias for external patching in tests
BACKEND: str = "lazy"  # real value resolved on first generate_audio() call

# ── Audio utils ───────────────────────────────────────────────────────────────

def _wav_duration(path: str) -> float:
    """Return duration in seconds from a WAV file."""
    try:
        import scipy.io.wavfile as wav
        rate, data = wav.read(path)
        return len(data) / float(rate)
    except Exception:
        try:
            from pydub import AudioSegment
            audio = AudioSegment.from_wav(path)
            return len(audio) / 1000.0
        except Exception:
            import wave
            with wave.open(path, "r") as wf:
                return wf.getnframes() / float(wf.getframerate())


def _save_wav(samples: np.ndarray, sample_rate: int, path: str) -> None:
    import scipy.io.wavfile as wav
    if samples.dtype != np.int16:
        # Normalize float32 → int16
        samples = np.clip(samples, -1.0, 1.0)
        samples = (samples * 32767).astype(np.int16)
    wav.write(path, sample_rate, samples)


# ── ONNX backend ──────────────────────────────────────────────────────────────

def _generate_onnx(
    text: str,
    voice: str,
    speed: float,
    output_path: str,
) -> None:
    from kokoro_onnx import Kokoro

    model_file = os.environ.get("KOKORO_ONNX_MODEL", "kokoro-v1.0.onnx")
    voices_file = os.environ.get("KOKORO_ONNX_VOICES", "voices-v1.0.bin")

    kokoro = Kokoro(model_file, voices_file)
    samples, sample_rate = kokoro.create(text, voice=voice, speed=speed, lang="en-us")
    _save_wav(np.array(samples), sample_rate, output_path)


# ── Kokoro KPipeline backend ──────────────────────────────────────────────────

_KOKORO_PIPELINE = None


def _get_kokoro_pipeline(lang_code: str = "a"):
    global _KOKORO_PIPELINE
    if _KOKORO_PIPELINE is None:
        from kokoro import KPipeline
        _KOKORO_PIPELINE = KPipeline(lang_code=lang_code)
    return _KOKORO_PIPELINE


def _generate_kokoro(
    text: str,
    voice: str,
    speed: float,
    output_path: str,
) -> None:
    pipeline = _get_kokoro_pipeline()
    all_audio: list[np.ndarray] = []
    sample_rate = 24000  # Kokoro default

    generator = pipeline(text, voice=voice, speed=speed)
    for _gs, _ps, audio in generator:
        all_audio.append(np.array(audio))

    combined = np.concatenate(all_audio) if all_audio else np.zeros(sample_rate, dtype=np.float32)
    _save_wav(combined, sample_rate, output_path)


# ── Public API ────────────────────────────────────────────────────────────────

def generate_audio(
    scene: dict,
    output_dir: str,
    voice: str | None = None,
    speed: float | None = None,
    max_retries: int = 3,
) -> dict:
    """Generate WAV for scene, inject audio_duration_sec + audio_file_path.

    Returns mutated copy of `scene`.
    """
    scene = dict(scene)
    scene_id = scene["scene_id"]
    text = scene["narration_text"]

    voice = voice or os.environ.get("KOKORO_VOICE", "af_sarah")
    speed = speed or float(os.environ.get("KOKORO_SPEED", "1.0"))

    audio_dir = Path(output_dir) / "assets" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    output_path = str(audio_dir / f"scene_{scene_id}.wav")

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            log.info("TTS scene %d (attempt %d, voice=%s)", scene_id, attempt, voice)
            # Use module-level BACKEND if explicitly patched (tests), else detect lazily
            backend = BACKEND if BACKEND != "lazy" else _get_backend()
            if backend == "onnx":
                _generate_onnx(text, voice, speed, output_path)
            else:
                _generate_kokoro(text, voice, speed, output_path)

            duration = _wav_duration(output_path)
            scene["audio_duration_sec"] = round(duration, 3)
            scene["audio_file_path"] = output_path
            log.info("Scene %d audio: %.2fs → %s", scene_id, duration, output_path)
            return scene

        except Exception as e:
            last_err = e
            log.warning("TTS attempt %d for scene %d failed: %s", attempt, scene_id, e)

    raise RuntimeError(
        f"Audio generation failed for scene {scene_id} after {max_retries} attempts: {last_err}"
    ) from last_err
