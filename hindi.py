"""
╔══════════════════════════════════════════════════════════════════════╗
║          Hindi Narration → Cinematic Video Generator                 ║
║  Pipeline: Audio → Transcribe → Translate → Search → Sync → Export  ║
╚══════════════════════════════════════════════════════════════════════╝

SETUP INSTRUCTIONS:
──────────────────
1. Install dependencies:
   pip install faster-whisper moviepy requests deep-translator python-dotenv
   pip install numpy opencv-python Pillow

2. FFmpeg must be installed:
   - Ubuntu/Debian: sudo apt install ffmpeg
   - macOS:         brew install ffmpeg
   - Windows:       https://ffmpeg.org/download.html

3. Copy .env.example to .env and add your own API keys there.

USAGE:
──────
   python hindi_video_generator.py \
       --audio path/to/hindi_narration.mp3 \
       --output final_video.mp4

   Or pass overrides at runtime and keep secrets out of source control.
"""

import os
import re
import sys
import json
import time
import math
import shutil
import logging
import argparse
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np
import requests
from dotenv import load_dotenv
from PIL import Image
try:
    from moviepy import (
        AudioFileClip,
        ColorClip,
        CompositeVideoClip,
        ImageClip,
        VideoClip,
        VideoFileClip,
        concatenate_videoclips,
        vfx,
    )
    legacy_resize = None
except ImportError:
    from moviepy.editor import (  # type: ignore[attr-defined]
        VideoFileClip, ImageClip, AudioFileClip, CompositeVideoClip,
        concatenate_videoclips, ColorClip, VideoClip
    )
    from moviepy.video.fx.all import resize as legacy_resize  # type: ignore[attr-defined]
    vfx = None
from faster_whisper import WhisperModel
try:
    from deep_translator import GoogleTranslator
except ImportError:
    GoogleTranslator = None

load_dotenv()

_TRANSLATOR_WARNING_EMITTED = False

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  <- prefer .env for secrets
# ─────────────────────────────────────────────────────────────────────────────
CONFIG = {
    # ── API Keys ──────────────────────────────────────────────────────────────
    "PEXELS_API_KEY":   os.getenv("PEXELS_API_KEY", "YOUR_PEXELS_API_KEY_HERE"),  # https://www.pexels.com/api/

    # ── Whisper model (tiny / base / small / medium / large-v2) ──────────────
    "WHISPER_MODEL":    "base",         # "small" for better accuracy
    "WHISPER_DEVICE":   "cpu",          # "cuda" if GPU available
    "WHISPER_COMPUTE":  "int8",         # "float16" for GPU

    # ── Video settings ────────────────────────────────────────────────────────
    "OUTPUT_WIDTH":     1280,
    "OUTPUT_HEIGHT":    720,
    "OUTPUT_FPS":       24,
    "OUTPUT_CODEC":     "libx264",
    "OUTPUT_AUDIO_CODEC": "aac",

    # ── Media search ─────────────────────────────────────────────────────────
    "PREFER_VIDEO":     True,           # prefer video over image
    "MIN_VIDEO_RES":    720,            # minimum video height in px
    "TRANSITION_DUR":   0.0,            # keep cuts clean; no crossfade transitions
    "MIN_SCENE_DUR":    4.0,            # merge short phrases into longer visual scenes
    "SEGMENT_SILENCE_MS": 700,          # longer pause required before starting a new scene

    # ── Ken Burns motion (applied to images) ─────────────────────────────────
    "ZOOM_STRENGTH":    0.08,           # 0.0 = no zoom, 0.15 = strong zoom
    "PAN_STRENGTH":     0.05,           # horizontal pan fraction

    # ── Temp / cache directories ──────────────────────────────────────────────
    "CACHE_DIR":        "./media_cache",
    "TEMP_DIR":         "./temp_clips",
}

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("HindiVideoGen")


# ═════════════════════════════════════════════════════════════════════════════
# MODULE 1 ── AUDIO TRANSCRIPTION & SEGMENTATION
# ═════════════════════════════════════════════════════════════════════════════

def transcribe_audio(audio_path: str) -> list[dict]:
    """
    Use faster-whisper to transcribe Hindi audio.
    Returns a list of segments:
        [{"start": float, "end": float, "text": str}, ...]

    Segments are based on natural speech pauses (meaningful phrases),
    NOT fixed time intervals.
    """
    log.info("Loading Whisper model: %s", CONFIG["WHISPER_MODEL"])
    model = WhisperModel(
        CONFIG["WHISPER_MODEL"],
        device=CONFIG["WHISPER_DEVICE"],
        compute_type=CONFIG["WHISPER_COMPUTE"],
    )

    log.info("Transcribing audio: %s", audio_path)
    segments_iter, info = model.transcribe(
        audio_path,
        language="hi",          # force Hindi
        beam_size=5,
        word_timestamps=True,   # enables fine-grained timing
        vad_filter=True,        # remove silence with VAD
        vad_parameters={
            "min_silence_duration_ms": CONFIG["SEGMENT_SILENCE_MS"],
            "speech_pad_ms": 100,
        },
    )

    log.info("Detected language: %s (prob=%.2f)", info.language, info.language_probability)

    raw_segments = []
    for seg in segments_iter:
        raw_segments.append({
            "start": round(seg.start, 3),
            "end":   round(seg.end,   3),
            "text":  seg.text.strip(),
        })
        log.debug("  [%.1f → %.1f]  %s", seg.start, seg.end, seg.text.strip())

    # Merge very short segments into longer scenes so visuals do not switch every sentence.
    merged = merge_short_segments(raw_segments, min_duration=CONFIG["MIN_SCENE_DUR"])
    log.info("Segments after merge: %d", len(merged))
    return merged


def merge_short_segments(segments: list[dict], min_duration: float = 1.5) -> list[dict]:
    """
    Merge segments that are shorter than min_duration into the following segment.
    Prevents single-word clips that look jarring.
    """
    if not segments:
        return segments

    result = []
    buffer = segments[0].copy()

    for seg in segments[1:]:
        duration = buffer["end"] - buffer["start"]
        if duration < min_duration:
            # Extend buffer to include this segment
            buffer["end"]  = seg["end"]
            buffer["text"] = buffer["text"] + " " + seg["text"]
        else:
            result.append(buffer)
            buffer = seg.copy()

    result.append(buffer)
    return result


# ═════════════════════════════════════════════════════════════════════════════
# MODULE 2 ── LANGUAGE PROCESSING & QUERY GENERATION
# ═════════════════════════════════════════════════════════════════════════════

# Keywords to strip from search queries (stop-words / conjunctions)
_STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been",
    "to", "of", "in", "on", "at", "and", "or", "but", "for",
    "with", "as", "by", "from", "that", "this", "it", "its",
    "how", "what", "when", "where", "which", "who", "why",
}

# Domain-specific expansions to enrich thin queries
_QUERY_EXPANSIONS = {
    "moon":        "moon gravity lunar",
    "ocean":       "ocean waves sea",
    "sun":         "sun solar bright",
    "rain":        "rain rainfall monsoon",
    "mountain":    "mountain peak landscape",
    "river":       "river flowing water",
    "forest":      "forest trees nature",
    "city":        "city urban skyline",
    "space":       "space universe cosmos",
    "earth":       "earth planet globe",
    "water":       "water drops liquid",
    "fire":        "fire flame burning",
    "sky":         "sky clouds aerial",
    "flower":      "flower blooming nature",
    "child":       "child playing happy",
    "family":      "family together love",
    "technology":  "technology digital future",
    "science":     "science research laboratory",
}


def translate_to_english(hindi_text: str) -> str:
    """Translate a Hindi string to English using Google Translate."""
    global _TRANSLATOR_WARNING_EMITTED
    if GoogleTranslator is None:
        if not _TRANSLATOR_WARNING_EMITTED:
            log.warning("deep_translator is not installed; using original Hindi text as the query source.")
            _TRANSLATOR_WARNING_EMITTED = True
        return hindi_text
    try:
        translator = GoogleTranslator(source="hi", target="en")
        translated = translator.translate(hindi_text)
        return translated.strip()
    except Exception as exc:
        log.warning("Translation failed: %s — using raw text", exc)
        return hindi_text  # fallback: return original


def build_search_query(english_text: str) -> str:
    """
    Improve the raw English translation into a punchy search query:
      1. Lowercase + tokenise
      2. Remove stop-words
      3. Apply domain expansions
      4. Keep max 6 tokens
    """
    tokens = re.findall(r"\b[a-zA-Z]+\b", english_text.lower())
    tokens = [t for t in tokens if t not in _STOP_WORDS]

    # Expand domain keywords
    expanded = []
    seen = set()
    for tok in tokens:
        expanded.append(tok)
        seen.add(tok)
        if tok in _QUERY_EXPANSIONS:
            for extra in _QUERY_EXPANSIONS[tok].split():
                if extra not in seen:
                    expanded.append(extra)
                    seen.add(extra)

    query = " ".join(expanded[:6])
    return query if query else english_text


def enrich_segment(segment: dict) -> dict:
    """
    Add English translation and search query to a segment dict.
    Returns the same dict with "english" and "query" fields added.
    """
    english = translate_to_english(segment["text"])
    query   = build_search_query(english)
    segment["english"] = english
    segment["query"]   = query
    log.info("  [QUERY] '%s'  →  '%s'", segment["text"][:40], query)
    return segment


# ═════════════════════════════════════════════════════════════════════════════
# MODULE 3 ── MEDIA SEARCH (PEXELS ONLY)
# ═════════════════════════════════════════════════════════════════════════════

def _ensure_cache_dir():
    Path(CONFIG["CACHE_DIR"]).mkdir(parents=True, exist_ok=True)


def _cached_path(url: str, ext: str) -> str:
    """Return a deterministic local path for a URL."""
    _ensure_cache_dir()
    fname = re.sub(r"[^\w]", "_", url)[-60:] + ext
    return os.path.join(CONFIG["CACHE_DIR"], fname)


def download_file(url: str, dest: str) -> bool:
    """Download url → dest, return True on success."""
    if os.path.exists(dest):
        return True  # already cached
    try:
        log.debug("Downloading: %s", url)
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                              "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
                "Accept": "*/*",
                "Referer": "https://www.pexels.com/",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response, \
             open(dest, "wb") as out:
            shutil.copyfileobj(response, out)
        return True
    except Exception as exc:
        log.warning("Download failed (%s): %s", url, exc)
        if os.path.exists(dest):
            os.remove(dest)
        return False


# ── Pexels ────────────────────────────────────────────────────────────────────

def search_pexels_video(query: str) -> Optional[dict]:
    """
    Search Pexels for a video matching query.
    Returns {"url": str, "type": "video"} or None.
    """
    if not CONFIG["PEXELS_API_KEY"] or CONFIG["PEXELS_API_KEY"] == "YOUR_PEXELS_API_KEY_HERE":
        return None
    headers = {"Authorization": CONFIG["PEXELS_API_KEY"]}
    params  = {"query": query, "per_page": 5, "orientation": "landscape"}
    try:
        r = requests.get(
            "https://api.pexels.com/videos/search",
            headers=headers, params=params, timeout=15
        )
        if r.status_code == 429:
            log.warning("Pexels video rate-limited for query: %s", query)
            return None
        r.raise_for_status()
        data = r.json()
        for video in data.get("videos", []):
            for file in video.get("video_files", []):
                if (file.get("quality") in ("hd", "sd") and
                        file.get("height", 0) >= CONFIG["MIN_VIDEO_RES"]):
                    return {"url": file["link"], "type": "video"}
            # Accept any file if none matches min resolution
            files = video.get("video_files", [])
            if files:
                return {"url": files[0]["link"], "type": "video"}
    except Exception as exc:
        log.warning("Pexels video search error: %s", exc)
    return None


def search_pexels_image(query: str) -> Optional[dict]:
    """Search Pexels for an image. Returns {"url": str, "type": "image"} or None."""
    if not CONFIG["PEXELS_API_KEY"] or CONFIG["PEXELS_API_KEY"] == "YOUR_PEXELS_API_KEY_HERE":
        return None
    headers = {"Authorization": CONFIG["PEXELS_API_KEY"]}
    params  = {"query": query, "per_page": 3, "orientation": "landscape"}
    try:
        r = requests.get(
            "https://api.pexels.com/v1/search",
            headers=headers, params=params, timeout=15
        )
        if r.status_code == 429:
            log.warning("Pexels image rate-limited for query: %s", query)
            return None
        r.raise_for_status()
        photos = r.json().get("photos", [])
        if photos:
            url = photos[0]["src"].get("large2x") or photos[0]["src"]["original"]
            return {"url": url, "type": "image"}
    except Exception as exc:
        log.warning("Pexels image search error: %s", exc)
    return None


# ── Pixabay ───────────────────────────────────────────────────────────────────

# ── Orchestrator ──────────────────────────────────────────────────────────────

def find_media(query: str) -> Optional[dict]:
    """
    Search strategy:
      1. Pexels video
      2. Pexels image   (fallback)
    Returns {"url": str, "type": "video"|"image"} or None.
    """
    log.info("  Searching media for: '%s'", query)

    if CONFIG["PREFER_VIDEO"]:
        result = (
            search_pexels_video(query) or
            search_pexels_image(query)
        )
    else:
        result = (
            search_pexels_image(query)  or
            search_pexels_video(query)
        )

    if result:
        log.info("    ✓ Found %s: %s", result["type"], result["url"][:60])
    else:
        log.warning("    ✗ No media found for '%s'", query)
    return result


# ═════════════════════════════════════════════════════════════════════════════
# MODULE 4 ── CLIP BUILDING (DURATION MATCHING + EFFECTS)
# ═════════════════════════════════════════════════════════════════════════════

W = CONFIG["OUTPUT_WIDTH"]
H = CONFIG["OUTPUT_HEIGHT"]


def _resize_frame(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize a numpy image frame without requiring OpenCV."""
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    return np.array(Image.fromarray(frame).resize(size, resample=resampling))


def _resize_clip(clip, new_size):
    if hasattr(clip, "resized"):
        return clip.resized(new_size=new_size)
    return clip.resize(new_size)


def _crop_clip(clip, **kwargs):
    if hasattr(clip, "cropped"):
        return clip.cropped(**kwargs)
    return clip.crop(**kwargs)


def _with_duration(clip, duration: float):
    if hasattr(clip, "with_duration"):
        return clip.with_duration(duration)
    return clip.set_duration(duration)


def _with_start(clip, start: float):
    if hasattr(clip, "with_start"):
        return clip.with_start(start)
    return clip.set_start(start)


def _with_audio(clip, audio_clip):
    if hasattr(clip, "with_audio"):
        return clip.with_audio(audio_clip)
    return clip.set_audio(audio_clip)


def _with_fps(clip, fps: int):
    if hasattr(clip, "with_fps"):
        return clip.with_fps(fps)
    return clip.set_fps(fps)


def _subclip(clip, start: float, end: float):
    if hasattr(clip, "subclipped"):
        return clip.subclipped(start, end)
    return clip.subclip(start, end)


def _resize_clip_dynamic(clip, new_size):
    if hasattr(clip, "with_effects") and vfx is not None:
        return clip.with_effects([vfx.Resize(new_size)])
    return clip.fx(legacy_resize, new_size)


def _with_fades(clip, duration: float):
    if hasattr(clip, "with_effects") and vfx is not None:
        return clip.with_effects([vfx.FadeIn(duration), vfx.FadeOut(duration)])
    return clip.fadein(duration).fadeout(duration)


def _resize_to_fill(clip, target_w=W, target_h=H):
    """Resize a clip to fill target dimensions (crop if needed)."""
    scale = max(target_w / clip.w, target_h / clip.h)
    new_w, new_h = int(clip.w * scale), int(clip.h * scale)
    clip = _resize_clip(clip, (new_w, new_h))
    # Centre-crop
    x1 = (new_w - target_w) // 2
    y1 = (new_h - target_h) // 2
    return _crop_clip(clip, x1=x1, y1=y1, x2=x1 + target_w, y2=y1 + target_h)


def _apply_ken_burns(img_clip, duration: float, zoom_in: bool = True) -> VideoClip:
    """
    Apply Ken Burns effect (zoom + slight pan) to an image clip.
    Makes static images feel cinematic and alive.
    """
    z_strength = CONFIG["ZOOM_STRENGTH"]
    p_strength = CONFIG["PAN_STRENGTH"]
    fps        = CONFIG["OUTPUT_FPS"]

    def make_frame(t):
        progress = t / duration  # 0.0 → 1.0
        if zoom_in:
            scale = 1.0 + z_strength * progress
        else:
            scale = 1.0 + z_strength * (1 - progress)

        pan_x = int(p_strength * W * progress)

        frame = img_clip.get_frame(0)  # static image
        h, w  = frame.shape[:2]

        new_w = int(w * scale)
        new_h = int(h * scale)
        resized = _resize_frame(frame, (new_w, new_h))

        # Centre crop with pan offset
        cx  = (new_w - W) // 2 + pan_x
        cy  = (new_h - H) // 2
        cx  = max(0, min(cx, new_w - W))
        cy  = max(0, min(cy, new_h - H))
        return resized[cy:cy + H, cx:cx + W]

    return _with_fps(VideoClip(make_frame, duration=duration, is_mask=False), fps)


def build_video_clip(media_path: str, required_duration: float) -> VideoFileClip:
    """
    Build a moviepy VideoFileClip of EXACTLY required_duration seconds.

    CASE 1: clip > required → trim
    CASE 2: clip < required → loop with slight variation
    """
    clip = VideoFileClip(media_path, audio=False)
    clip = _resize_to_fill(clip)

    available = clip.duration
    td        = CONFIG["TRANSITION_DUR"]

    if available >= required_duration:
        # ── CASE 1: trim ────────────────────────────────────────────────────
        clip = _subclip(clip, 0, required_duration)

    else:
        # ── CASE 2: loop with variation ────────────────────────────────────
        loops_needed = math.ceil(required_duration / available)
        parts = []
        for i in range(loops_needed):
            part = clip.copy()
            # Alternate zoom direction for visual variety
            if i % 2 == 1:
                part = _resize_clip_dynamic(part, lambda t: 1.0 + 0.04 * (t / available))
            parts.append(part)
        looped = concatenate_videoclips(parts)
        clip   = _subclip(looped, 0, required_duration)

    return clip


def build_image_clip(media_path: str, required_duration: float,
                     index: int = 0) -> ImageClip:
    """
    Build an animated ImageClip with Ken Burns effect.
    index controls zoom direction (alternates in/out).
    """
    img   = Image.open(media_path).convert("RGB")
    frame = np.array(img)

    # Resize to fill canvas first
    scale = max(W / frame.shape[1], H / frame.shape[0])
    nw    = int(frame.shape[1] * scale)
    nh    = int(frame.shape[0] * scale)
    frame = _resize_frame(frame, (nw, nh))

    static = _with_duration(ImageClip(frame), required_duration)
    return _apply_ken_burns(static, required_duration, zoom_in=(index % 2 == 0))


def download_and_build_clip(scene: dict, index: int) -> Optional[object]:
    """
    Download media for a scene and return a positioned moviepy clip.
    Keeps timing aligned with the narration and only applies transitions when enabled.
    """
    url           = scene["media_url"]
    media_type    = scene["media_type"]
    start         = scene["start"]
    required_dur  = scene["end"] - scene["start"]
    td            = CONFIG["TRANSITION_DUR"]

    if required_dur <= 0:
        log.warning("Skipping scene %d — non-positive duration %.3f.", index, required_dur)
        return None

    if not url:
        log.warning("Skipping scene %d — no media URL available.", index)
        return None

    ext  = ".mp4" if media_type == "video" else ".jpg"
    dest = _cached_path(url, ext)

    if not download_file(url, dest):
        log.warning("Skipping scene %d — download failed.", index)
        return None

    try:
        if media_type == "video":
            clip = build_video_clip(dest, required_dur)
        else:
            clip = build_image_clip(dest, required_dur, index=index)

        if td > 0:
            clip = _with_fades(clip, td)
        clip = _with_start(clip, start)

        log.info("  ✓ Clip [%d] built: %.2f → %.2f s (%s)",
                 index, start, start + required_dur, media_type)
        return clip

    except Exception as exc:
        log.error("Failed to build clip %d: %s", index, exc)
        return None


# ═════════════════════════════════════════════════════════════════════════════
# MODULE 5 ── FINAL VIDEO ASSEMBLY
# ═════════════════════════════════════════════════════════════════════════════

def _placeholder_clip(start: float, duration: float) -> ColorClip:
    """Return a black clip as a fallback when media is unavailable."""
    return _with_duration(
        _with_start(ColorClip(size=(W, H), color=(0, 0, 0)), start),
        duration,
    )


def assemble_video(scenes: list[dict], audio_path: str, output_path: str):
    """
    Core assembly function:
      1. Build all clips (with exact timing)
      2. Layer them on a CompositeVideoClip
      3. Attach original audio
      4. Export MP4
    """
    log.info("═" * 60)
    log.info("Assembling final video  (%d scenes)", len(scenes))

    Path(CONFIG["TEMP_DIR"]).mkdir(parents=True, exist_ok=True)

    # ── Build clips ──────────────────────────────────────────────────────────
    clips = []
    for i, scene in enumerate(scenes):
        log.info("Building scene %d/%d: '%s'", i + 1, len(scenes),
                 scene.get("english", "")[:50])
        clip = download_and_build_clip(scene, i)
        if clip is None:
            # Fallback: black clip so timeline stays intact
            clip = _placeholder_clip(scene["start"], scene["end"] - scene["start"])
        clips.append(clip)

    if not clips:
        log.error("No clips were built. Aborting.")
        return

    # ── Determine total duration from audio ──────────────────────────────────
    audio_clip      = AudioFileClip(audio_path)
    total_duration  = audio_clip.duration

    # ── Composite ─────────────────────────────────────────────────────────────
    background = _with_duration(ColorClip(size=(W, H), color=(0, 0, 0)), total_duration)
    final      = CompositeVideoClip(
        [background] + clips,
        size=(W, H),
        use_bgclip=True,
    )
    final = _with_duration(final, total_duration)

    # ── Attach audio ──────────────────────────────────────────────────────────
    final = _with_audio(final, audio_clip)

    # ── Export ────────────────────────────────────────────────────────────────
    log.info("Exporting → %s", output_path)
    final.write_videofile(
        output_path,
        fps=CONFIG["OUTPUT_FPS"],
        codec=CONFIG["OUTPUT_CODEC"],
        audio_codec=CONFIG["OUTPUT_AUDIO_CODEC"],
        threads=4,
        preset="fast",
        logger="bar",
    )

    # Cleanup
    audio_clip.close()
    for clip in clips:
        try:
            clip.close()
        except Exception:
            pass

    log.info("✓ Video saved: %s", output_path)


# ═════════════════════════════════════════════════════════════════════════════
# MODULE 6 ── JSON OUTPUT
# ═════════════════════════════════════════════════════════════════════════════

def save_scene_json(scenes: list[dict], output_path: str):
    """
    Save scene metadata to a JSON file.
    Format:
    [
      {
        "start":   3.0,
        "end":     7.0,
        "text":    "चाँद समुद्र की लहरों को प्रभावित करता है",
        "english": "Moon affects ocean tides",
        "query":   "moon gravity ocean tides earth",
        "media":   "https://...",
        "type":    "video"
      },
      ...
    ]
    """
    out = []
    for scene in scenes:
        out.append({
            "start":   scene["start"],
            "end":     scene["end"],
            "text":    scene.get("text", ""),
            "english": scene.get("english", ""),
            "query":   scene.get("query", ""),
            "media":   scene.get("media_url", ""),
            "type":    scene.get("media_type", ""),
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    log.info("✓ Scene JSON saved: %s", output_path)


# ═════════════════════════════════════════════════════════════════════════════
# MODULE 7 ── PIPELINE ORCHESTRATOR
# ═════════════════════════════════════════════════════════════════════════════

def run_pipeline(audio_path: str, output_video: str = "final_video.mp4"):
    """
    Master pipeline:
      Step 1 → Transcribe & segment audio (Whisper)
      Step 2 → Translate + build search queries
      Step 3 → Search & cache media (Pexels)
      Step 4 → Build precise clips
      Step 5 → Assemble & export video
      Step 6 → Save JSON metadata
    """
    if not os.path.exists(audio_path):
        log.error("Audio file not found: %s", audio_path)
        sys.exit(1)

    log.info("═" * 60)
    log.info(" Hindi Video Generator  ─  Starting Pipeline")
    log.info("═" * 60)

    # ── STEP 1: Transcribe ───────────────────────────────────────────────────
    log.info("[1/5] Transcribing audio …")
    raw_segments = transcribe_audio(audio_path)

    # ── STEP 2: Translate & query generation ─────────────────────────────────
    log.info("[2/5] Translating segments & building queries …")
    for seg in raw_segments:
        enrich_segment(seg)      # adds "english" and "query"
        time.sleep(0.3)          # be polite to Google Translate

    # ── STEP 3: Media search ─────────────────────────────────────────────────
    log.info("[3/5] Searching media for each segment …")
    scenes = []
    seen_urls: set[str] = set()

    for seg in raw_segments:
        query  = seg["query"]
        result = find_media(query)

        # Avoid reusing the exact same URL back-to-back
        if result and result["url"] in seen_urls:
            alt = find_media(query + " nature")
            result = alt or result

        if result:
            seen_urls.add(result["url"])
            seg["media_url"]  = result["url"]
            seg["media_type"] = result["type"]
        else:
            seg["media_url"]  = ""
            seg["media_type"] = "image"   # will render as black clip

        scenes.append(seg)

    # ── STEP 4 + 5: Build clips & export video ────────────────────────────────
    log.info("[4/5] Building clips & assembling video …")
    assemble_video(scenes, audio_path, output_video)

    # ── STEP 6: Save JSON ────────────────────────────────────────────────────
    json_output = output_video.replace(".mp4", "_scenes.json")
    log.info("[5/5] Saving scene metadata …")
    save_scene_json(scenes, json_output)

    log.info("═" * 60)
    log.info("  ALL DONE!")
    log.info("  Video  : %s", output_video)
    log.info("  JSON   : %s", json_output)
    log.info("═" * 60)


# ═════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Convert Hindi narration audio into a cinematic synced video."
    )
    parser.add_argument(
        "--audio",
        required=True,
        help="Path to Hindi audio file (.mp3 / .wav / .m4a)",
    )
    parser.add_argument(
        "--output",
        default="final_video.mp4",
        help="Output video filename (default: final_video.mp4)",
    )
    parser.add_argument(
        "--pexels-key",
        help="Override Pexels API key (or set PEXELS_API_KEY in CONFIG)",
    )
    parser.add_argument(
        "--whisper-model",
        default=CONFIG["WHISPER_MODEL"],
        choices=["tiny", "base", "small", "medium", "large-v2"],
        help="Whisper model size (default: base)",
    )

    args = parser.parse_args()

    # Apply CLI overrides
    if args.pexels_key:
        CONFIG["PEXELS_API_KEY"] = args.pexels_key
    CONFIG["WHISPER_MODEL"] = args.whisper_model

    # Validate keys
    if CONFIG["PEXELS_API_KEY"] == "YOUR_PEXELS_API_KEY_HERE":
        log.warning("⚠  Pexels API key not set — Pexels searches will fail.")

    run_pipeline(args.audio, args.output)


if __name__ == "__main__":
    main()
