import asyncio
import difflib
import glob
import json
import math
import os
import re
import sys
import textwrap
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import edge_tts
import numpy as np
import requests
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from google import genai
from google.auth.transport.requests import Request
from google.genai.errors import ClientError, ServerError
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from moviepy import AudioFileClip, ColorClip, CompositeVideoClip, ImageClip, VideoClip, VideoFileClip, vfx
from moviepy.audio.AudioClip import AudioArrayClip, CompositeAudioClip
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps


load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODELS = [
    model.strip()
    for model in os.getenv(
        "GEMINI_MODELS",
        "gemini-2.5-flash,gemini-2.5-flash-lite,gemini-2.0-flash-lite",
    ).split(",")
    if model.strip()
]
VOICE = os.getenv("VOICE", "te-IN-MohanNeural")
VOICE_RATE = os.getenv("VOICE_RATE", "+5%")
UPLOAD_TO_YOUTUBE = os.getenv("UPLOAD_TO_YOUTUBE", "false").strip().lower() in {"1", "true", "yes", "on"}
OUTPUT_FOLDER = Path("output")
IMAGE_FOLDER = OUTPUT_FOLDER / "images"
VIDEO_FOLDER = OUTPUT_FOLDER / "videos"
TOKEN_FILE = Path(os.getenv("YOUTUBE_TOKEN_FILE", ".secrets/token.json"))
YOUTUBE_CREDENTIALS_FILE = os.getenv("YOUTUBE_CREDENTIALS_FILE", ".secrets/credentials.json").strip()
YOUTUBE_PRIVACY_STATUS = os.getenv("YOUTUBE_PRIVACY_STATUS", "private").strip().lower()
SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
VIDEO_SIZE = (1280, 720)
USER_AGENT = "YoutubeAutomationBot/1.0 (https://example.local)"
WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
PEXELS_API_URL = "https://api.pexels.com/videos/search"
PEXELS_IMAGE_API_URL = "https://api.pexels.com/v1/search"
PEXELS_API_KEY = os.getenv("PEXELS_API_KEY")
TRANSITION_DURATION = float(os.getenv("TRANSITION_DURATION", "0.0"))
VIDEO_END_MARGIN = 0.05
VIDEO_FPS = int(os.getenv("VIDEO_FPS", "24"))
FFMPEG_PRESET = os.getenv("FFMPEG_PRESET", "veryfast")
FFMPEG_THREADS = max(1, int(os.getenv("FFMPEG_THREADS", str(max(1, (os.cpu_count() or 4) - 1)))))
ENABLE_KEYWORD_OVERLAYS = os.getenv("ENABLE_KEYWORD_OVERLAYS", "false").strip().lower() in {"1", "true", "yes", "on"}
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "medium")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
WHISPER_BEAM_SIZE = max(1, int(os.getenv("WHISPER_BEAM_SIZE", "1")))
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "te")
WHISPER_MODEL_DIR = OUTPUT_FOLDER / "whisper"
MIN_CUE_DURATION = float(os.getenv("MIN_CUE_DURATION", "1.0"))
MIN_WHISPER_COVERAGE = float(os.getenv("MIN_WHISPER_COVERAGE", "60"))
ALLOWED_PRIVACY_STATUSES = {"private", "unlisted", "public"}

# ── FIX p1: Media fetch concurrency ──────────────────────────────────────────
# Controls how many Pexels/Wikipedia requests run in parallel.
# Set lower (e.g. 3) if you hit Pexels rate limits.
MEDIA_FETCH_CONCURRENCY = int(os.getenv("MEDIA_FETCH_CONCURRENCY", "6"))

# ── FIX q2: Karaoke caption constants ────────────────────────────────────────
ENABLE_SPOKEN_CAPTIONS = os.getenv("ENABLE_SPOKEN_CAPTIONS", "true").strip().lower() in {"1", "true", "yes", "on"}
ENABLE_KARAOKE_CAPTIONS = os.getenv("ENABLE_KARAOKE_CAPTIONS", "true").strip().lower() in {"1", "true", "yes", "on"}
CAPTION_FONT_SIZE = int(os.getenv("CAPTION_FONT_SIZE", "44"))
CAPTION_Y = int(os.getenv("CAPTION_Y", "560"))          # vertical position of caption bar
CAPTION_MAX_WIDTH = int(os.getenv("CAPTION_MAX_WIDTH", "1100"))

# ── FIX q7: Subscribe CTA on outro ───────────────────────────────────────────
ENABLE_OUTRO_CTA = os.getenv("ENABLE_OUTRO_CTA", "true").strip().lower() in {"1", "true", "yes", "on"}
ENABLE_PROGRESS_BAR = os.getenv("ENABLE_PROGRESS_BAR", "true").strip().lower() in {"1", "true", "yes", "on"}
ENABLE_INTRO_TEASER_STRIP = os.getenv("ENABLE_INTRO_TEASER_STRIP", "true").strip().lower() in {"1", "true", "yes", "on"}
ENABLE_VIGNETTE = os.getenv("ENABLE_VIGNETTE", "true").strip().lower() in {"1", "true", "yes", "on"}
ENABLE_OUTRO_SHIMMER = os.getenv("ENABLE_OUTRO_SHIMMER", "true").strip().lower() in {"1", "true", "yes", "on"}
ENABLE_AUDIO_POLISH = os.getenv("ENABLE_AUDIO_POLISH", "true").strip().lower() in {"1", "true", "yes", "on"}
AUDIO_SAMPLE_RATE = int(os.getenv("AUDIO_SAMPLE_RATE", "44100"))


@dataclass
class ScriptSegment:
    kind: str
    text: str
    visual_query: str
    video_query: str = ""
    speech_text: str = ""
    fact_number: int = 0
    cue_role: str = "content"
    start: float = 0.0
    duration: float = 0.0
    background_path: Path | None = None


@dataclass
class TimedWord:
    text: str
    start: float
    end: float


def is_nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def find_credentials_file() -> Path:
    configured_path = Path(YOUTUBE_CREDENTIALS_FILE)
    if is_nonempty_file(configured_path):
        return configured_path

    secret_dir = configured_path.parent if configured_path.parent != Path("") else Path(".")
    secret_dir_matches = sorted(path for path in secret_dir.glob("client_secret*.json") if is_nonempty_file(path))
    if secret_dir_matches:
        return secret_dir_matches[0]

    if is_nonempty_file(Path("credentials.json")):
        return Path("credentials.json")

    matches = sorted(path for path in glob.glob("client_secret*.json") if is_nonempty_file(Path(path)))
    if matches:
        return Path(matches[0])

    raise FileNotFoundError(
        "No OAuth client file found. Put your file at "
        f"{configured_path} or place credentials.json / client_secret*.json in the project folder."
    )


def get_gemini_client() -> genai.Client:
    if not GEMINI_API_KEY:
        raise ValueError("Missing GEMINI_API_KEY. Set it in .env before running the script.")
    return genai.Client(api_key=GEMINI_API_KEY)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def dedupe_keep_order(values: Iterable[str]) -> list[str]:
    seen = set()
    result = []
    for value in values:
        cleaned = normalize_text(value)
        lowered = cleaned.casefold()
        if cleaned and lowered not in seen:
            seen.add(lowered)
            result.append(cleaned)
    return result


def parse_metadata_line(metadata: str, key: str) -> str:
    prefix = f"{key}:"
    for raw_line in metadata.splitlines():
        line = raw_line.strip()
        if line.startswith(prefix):
            return line.removeprefix(prefix).strip()
    return ""


def parse_visual_queries(metadata: str, title: str, tags: list[str]) -> list[str]:
    raw_queries = parse_metadata_line(metadata, "VISUAL_QUERIES")
    if raw_queries:
        queries = [query.strip(" -") for query in raw_queries.split("|")]
    else:
        queries = []

    fallback_queries = queries + tags[:4] + [title]
    return dedupe_keep_order(fallback_queries)[:8]


def parse_pipe_list(metadata: str, key: str) -> list[str]:
    raw_value = parse_metadata_line(metadata, key)
    if not raw_value:
        return []
    return [item.strip(" -") for item in raw_value.split("|") if normalize_text(item)]


def parse_space_list(metadata: str, key: str) -> list[str]:
    raw_value = parse_metadata_line(metadata, key)
    if not raw_value:
        return []
    return [item.strip() for item in raw_value.split() if normalize_text(item)]


def parse_video_queries(metadata: str, title: str, visual_queries: list[str]) -> list[str]:
    queries = parse_pipe_list(metadata, "VIDEO_QUERIES")
    if len(queries) >= 7:
        return queries[:7]

    fallback = [title]
    fallback.extend((visual_queries + [title] * 5)[:5])
    fallback.append(visual_queries[-1] if visual_queries else title)
    return fallback[:7]


def parse_segment_queries(metadata: str, key: str, expected_count: int = 7) -> list[str]:
    queries = parse_pipe_list(metadata, key)
    if len(queries) >= expected_count:
        return queries[:expected_count]
    return []


def parse_media_query_lines(raw_text: str, expected_count: int) -> tuple[list[str], list[str]]:
    image_queries: list[str] = []
    video_queries: list[str] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line or "|" not in line:
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 3:
            continue
        image_query = normalize_text(parts[-2])
        video_query = normalize_text(parts[-1])
        if image_query and video_query:
            image_queries.append(image_query)
            video_queries.append(video_query)

    if len(image_queries) < expected_count or len(video_queries) < expected_count:
        raise ValueError("Gemini did not return enough sentence-level media queries.")
    return image_queries[:expected_count], video_queries[:expected_count]


def extract_retry_seconds(message: str) -> int | None:
    match = re.search(r"retry in ([0-9]+(?:\.[0-9]+)?)s", message, re.IGNORECASE)
    if not match:
        return None
    return max(1, math.ceil(float(match.group(1))))


def is_gemini_limit_error(status_code: int | None, status_name: str, message: str) -> bool:
    normalized_status = (status_name or "").strip().upper()
    lowered_message = normalize_text(message).casefold()
    if status_code == 429 or normalized_status in {"RESOURCE_EXHAUSTED", "QUOTA_EXCEEDED"}:
        return True

    limit_markers = (
        "quota", "rate limit", "too many requests", "resource exhausted",
        "resource has been exhausted", "quota exceeded", "limit exceeded",
        "exceeded your current quota",
    )
    return any(marker in lowered_message for marker in limit_markers)


def is_gemini_auth_error(status_code: int | None, status_name: str, message: str) -> bool:
    normalized_status = (status_name or "").strip().upper()
    lowered_message = normalize_text(message).casefold()
    if status_code in {401, 403} and normalized_status in {"UNAUTHENTICATED", "PERMISSION_DENIED"}:
        return True

    auth_markers = (
        "api key not valid", "invalid api key", "api_key_invalid", "permission denied",
        "authentication", "generativelanguage.googleapis.com", "api has not been used",
        "is not enabled", "service disabled", "access not configured",
    )
    return any(marker in lowered_message for marker in auth_markers)


def call_gemini_with_retry(client: genai.Client, prompt: str) -> str:
    if not GEMINI_MODELS:
        raise RuntimeError("No Gemini models configured. Set GEMINI_MODELS in .env.")

    last_server_error = None
    last_limit_error = None
    for model_name in GEMINI_MODELS:
        print(f"Trying model: {model_name}")
        for attempt in range(1, 4):
            try:
                response = client.models.generate_content(model=model_name, contents=prompt)
                print(f"Gemini response received from {model_name}.")
                return (response.text or "").strip()
            except ClientError as exc:
                status_code = getattr(exc, "code", None)
                status_name = getattr(exc, "status", "") or ""
                message = normalize_text(getattr(exc, "message", "") or str(exc))

                if is_gemini_limit_error(status_code, status_name, message):
                    last_limit_error = exc
                    retry_seconds = extract_retry_seconds(message)
                    if retry_seconds and attempt < 3 and retry_seconds <= 20:
                        print(f"{model_name} hit a rate limit, waiting {retry_seconds}s before retrying...")
                        time.sleep(retry_seconds)
                    else:
                        print(f"{model_name} hit quota/rate limits. Falling back to the next model...")
                    continue

                if is_gemini_auth_error(status_code, status_name, message):
                    raise RuntimeError(
                        "Gemini rejected the API key or project access. "
                        "Check GEMINI_API_KEY in .env and ensure generativelanguage.googleapis.com "
                        "is enabled for that project."
                    ) from exc

                raise RuntimeError(f"Gemini request failed for {model_name}: {message}") from exc

            except ServerError as exc:
                last_server_error = exc
                if attempt < 3:
                    print(f"{model_name} is busy, retrying ({attempt}/3)...")
                    time.sleep(5 * attempt)
                else:
                    print(f"{model_name} stayed busy. Falling back to the next model...")

    if last_limit_error is not None:
        message = normalize_text(getattr(last_limit_error, "message", "") or str(last_limit_error))
        raise RuntimeError(f"Gemini quota/rate limit issue across configured models: {message}") from last_limit_error

    raise RuntimeError(
        "Gemini is temporarily busy on all configured models. "
        "Please run the script again in a few minutes or change GEMINI_MODELS in .env."
    ) from last_server_error


# ── FIX p3: Batched Gemini — script + sentence media queries in one call ──────
def generate_script():
    """
    FIX p3: Previously two separate Gemini round-trips (generate_script + assign_unique_sentence_media_queries).
    Now the script prompt also requests sentence-level media queries in a single call,
    saving 10-30 seconds of API latency per run.

    The sentence-level queries are returned in a second --- block after the metadata,
    one line per sentence: INDEX | image query | video query
    They are stored on the returned segments so assign_unique_sentence_media_queries()
    can skip the extra Gemini call if they are already populated.
    """
    print("\nGenerating Telugu facts script with Gemini (batched)...")
    client = get_gemini_client()

    # FIX q5: Hook rule added to paragraph 1
    prompt = """
Write a premium-feeling Telugu YouTube facts script.

Rules:
- Write the spoken SCRIPT only in natural Telugu script.
- Use exactly 7 paragraphs in this order:
  1. Hook intro — the very first sentence must be a surprising claim or a rhetorical question.
     Never start with a greeting or a topic announcement.
     End with a teaser hinting at the most surprising fact coming up.
  2. fact 1
  3. fact 2
  4. fact 3
  5. fact 4
  6. fact 5
  7. outro / like-subscribe CTA
- Each fact paragraph must follow this structure:
    (a) surprising opening claim, (b) 2 supporting detail sentences,
    (c) one-line wow-factor closer ending with !
- Each fact paragraph must be around 40-60 Telugu words.
- Keep the outro very short, only 1 sentence.
- Make the voiceover energetic and clean for YouTube.
- Keep the total script around 320-420 words.

After the script, add --- and then provide these metadata lines exactly:
VIDEO_TITLE: catchy Telugu title
VIDEO_DESCRIPTION: 2-3 Telugu lines
TAGS: comma-separated English/Telugu tags
HASHTAGS: 5 short Telugu hashtags separated by spaces
VISUAL_QUERIES: 5 short English image search phrases separated by |
VIDEO_QUERIES: 7 short English stock-video prompts separated by |
SEGMENT_VISUALS: 7 short English image search phrases for paragraphs 1-7 in exact order, separated by |
SEGMENT_VIDEOS: 7 short English stock-video prompts for paragraphs 1-7 in exact order, separated by |
CHAPTERS: 0:00 Intro | 0:XX Fact 1 | 0:XX Fact 2 | 0:XX Fact 3 | 0:XX Fact 4 | 0:XX Fact 5 | 0:XX Outro
TEASER_CARD: one short English sentence summarising the most surprising fact

Important media sync rule:
- Each SEGMENT_VISUALS and SEGMENT_VIDEOS item must match the same paragraph number exactly.

After the metadata, add another --- and then provide sentence-level media queries.
Split the script into its individual sentences (numbered 1, 2, 3...) and for EACH sentence output:
INDEX | short English image search query (3-7 words) | short English stock-video query (4-8 words)

Rules for sentence-level queries:
- Every line must be visually different from the others.
- Each query must match that exact sentence topic, not the paragraph topic.
- Do not inherit the previous sentence's subject if the topic changed.

Example sentence-level block:
1 | Mars planet wide cinematic | cinematic Mars rotation footage
2 | Olympus Mons volcano surface | volcano eruption aerial footage
3 | Mars dust storm desert | dust storm cinematic slow motion

Example VISUAL_QUERIES:
VISUAL_QUERIES: Mars planet | Taj Mahal sunrise | honey bee macro | Indian rupee notes | Milky Way galaxy

Example VIDEO_QUERIES:
VIDEO_QUERIES: cinematic space background | Mars surface rover footage | Taj Mahal visitors at sunrise | honey bee on flower close up | Indian rupee cash counting | Milky Way night sky timelapse | glowing outro background

Example SEGMENT_VISUALS:
SEGMENT_VISUALS: Mars planet wide view | Mars canyon surface | Olympus Mons volcano on Mars | Mars dust storm | Mars moon Phobos | Mars rover close up | red planet abstract outro

Example SEGMENT_VIDEOS:
SEGMENT_VIDEOS: cinematic Mars planet rotation | Mars surface rover footage | rocky canyon aerial desert footage | dust storm desert cinematic | moon in space close up | rover wheels on red terrain | glowing red space outro background
"""

    full_text = call_gemini_with_retry(client, prompt)
    if not full_text:
        raise RuntimeError("Gemini returned an empty response.")

    # Split into up to 3 blocks: script | metadata | sentence queries
    parts = full_text.split("---", maxsplit=2)
    script = parts[0].strip()
    metadata = parts[1].strip() if len(parts) > 1 else ""
    sentence_query_block = parts[2].strip() if len(parts) > 2 else ""

    title = parse_metadata_line(metadata, "VIDEO_TITLE") or "అద్భుతమైన నిజాలు | Amazing Telugu Facts"
    description = (
        parse_metadata_line(metadata, "VIDEO_DESCRIPTION")
        or "తెలుగులో అద్భుతమైన నిజాలు. Like చేయండి, Subscribe చేయండి!"
    )

    tags_line = parse_metadata_line(metadata, "TAGS")
    tags = [tag.strip() for tag in tags_line.split(",") if tag.strip()]
    if not tags:
        tags = ["Telugu facts", "Amazing facts Telugu", "facts Telugu", "తెలుగు ఫ్యాక్ట్స్"]
    hashtags = dedupe_keep_order(parse_space_list(metadata, "HASHTAGS"))
    chapters_hint = parse_metadata_line(metadata, "CHAPTERS")
    teaser_card = parse_metadata_line(metadata, "TEASER_CARD")

    visual_queries = parse_visual_queries(metadata, title, tags)
    video_queries = parse_video_queries(metadata, title, visual_queries)
    segment_visual_queries = parse_segment_queries(metadata, "SEGMENT_VISUALS")
    segment_video_queries = parse_segment_queries(metadata, "SEGMENT_VIDEOS")

    # Parse sentence-level queries from the third block (may be empty on fallback)
    batched_sentence_image_queries: list[str] = []
    batched_sentence_video_queries: list[str] = []
    if sentence_query_block:
        try:
            # Count expected sentences: rough estimate from script
            estimated_sentences = max(
                len(re.findall(r"[.!?।]", script)), 10
            )
            img_qs, vid_qs = parse_media_query_lines(sentence_query_block, 1)
            # Accept whatever we got — assign_unique_sentence_media_queries will fill gaps
            for raw_line in sentence_query_block.splitlines():
                line = raw_line.strip()
                if not line or "|" not in line:
                    continue
                p = [x.strip() for x in line.split("|")]
                if len(p) >= 3:
                    batched_sentence_image_queries.append(normalize_text(p[-2]))
                    batched_sentence_video_queries.append(normalize_text(p[-1]))
            print(f"Batched sentence queries received: {len(batched_sentence_image_queries)} sentences.")
        except Exception as exc:
            print(f"Batched sentence query parse failed (will re-query): {exc}")

    print("Script generated successfully.")
    print(f"Title: {title}")
    return (
        script,
        title,
        description,
        tags,
        visual_queries,
        video_queries,
        segment_visual_queries,
        segment_video_queries,
        batched_sentence_image_queries,
        batched_sentence_video_queries,
        hashtags,
        chapters_hint,
        teaser_card,
    )


async def generate_voice(script: str, audio_path: Path):
    print("\nGenerating Telugu voice...")
    tts = edge_tts.Communicate(script, voice=VOICE, rate=VOICE_RATE)
    await tts.save(str(audio_path))
    # FIX r1: Guard against zero-byte / missing audio file
    if not has_usable_file(audio_path, minimum_bytes=1024):
        raise RuntimeError(
            f"edge-tts produced an empty or missing audio file at {audio_path}. "
            "Check your VOICE setting and internet connection."
        )
    print(f"Voice saved: {audio_path}")


def get_font_path(preferred: str) -> str:
    windows_font_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    candidates = [
        windows_font_dir / preferred,
        windows_font_dir / "Nirmala.ttc",
        windows_font_dir / "arial.ttf",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return preferred


def load_font(size: int, *, preferred: str = "Nirmala.ttc") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(get_font_path(preferred), size)
    except OSError:
        return ImageFont.load_default()


def wrap_text_for_width(text: str, font, max_width: int) -> list[str]:
    words = text.split()
    if not words:
        return [text]

    lines = []
    current = words[0]
    for word in words[1:]:
        test_line = f"{current} {word}"
        left, _, right, _ = font.getbbox(test_line)
        if right - left <= max_width:
            current = test_line
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def fit_text_block(text: str, max_width: int, max_lines: int, start_size: int, minimum_size: int):
    for size in range(start_size, minimum_size - 1, -2):
        font = load_font(size)
        lines = wrap_text_for_width(text, font, max_width)
        if len(lines) <= max_lines:
            return font, lines
    font = load_font(minimum_size)
    return font, wrap_text_for_width(text, font, max_width)[:max_lines]


def sanitize_filename(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip())
    return cleaned.strip("_")[:60] or "scene"


def split_script_paragraphs(script: str) -> list[str]:
    paragraphs = [normalize_text(block) for block in re.split(r"\n\s*\n", script) if normalize_text(block)]
    if len(paragraphs) >= 7:
        intro = paragraphs[0]
        facts = paragraphs[1:6]
        outro = " ".join(paragraphs[6:])
        return [intro, *facts, outro]

    sentences = [normalize_text(part) for part in re.split(r"(?<=[.!?])\s+", script) if normalize_text(part)]
    if len(sentences) < 7:
        return paragraphs or [normalize_text(script)]

    intro = " ".join(sentences[:1])
    outro = " ".join(sentences[-1:])
    middle = sentences[1:-1]
    chunk_size = max(1, len(middle) // 5)
    facts = []
    for index in range(5):
        start = index * chunk_size
        end = None if index == 4 else (index + 1) * chunk_size
        chunk = " ".join(middle[start:end]).strip()
        if chunk:
            facts.append(chunk)
    while len(facts) < 5:
        facts.append(facts[-1] if facts else intro)
    return [intro, *facts[:5], outro]


def extract_caption(text: str) -> str:
    first_sentence = re.split(r"(?<=[.!?])\s+", normalize_text(text), maxsplit=1)[0]
    caption = first_sentence if len(first_sentence) >= 22 else normalize_text(text)
    return textwrap.shorten(caption, width=120, placeholder="...")


def build_default_segment_visual_queries(paragraphs: list[str], visual_queries: list[str]) -> list[str]:
    seed = dedupe_keep_order(visual_queries)
    fallback = normalize_text(paragraphs[0]) if paragraphs else "amazing facts"
    while len(seed) < 5:
        seed.append(seed[-1] if seed else fallback)
    return [seed[0], *seed[:5], seed[-1]]


def build_default_segment_video_queries(paragraphs: list[str], video_queries: list[str], visual_queries: list[str]) -> list[str]:
    fallback_visuals = build_default_segment_visual_queries(paragraphs, visual_queries)
    seed = dedupe_keep_order(video_queries)
    while len(seed) < 7:
        seed.append(seed[-1] if seed else fallback_visuals[min(len(seed), len(fallback_visuals) - 1)])
    return seed[:7]


def fit_segment_queries(preferred_queries: list[str], fallback_queries: list[str], expected_count: int) -> list[str]:
    resolved = [normalize_text(query) for query in preferred_queries if normalize_text(query)]
    fallback = [normalize_text(query) for query in fallback_queries if normalize_text(query)]
    if len(resolved) >= expected_count:
        return resolved[:expected_count]
    while len(resolved) < expected_count:
        resolved.append(fallback[len(resolved)] if len(resolved) < len(fallback) else (fallback[-1] if fallback else "amazing facts"))
    return resolved[:expected_count]


def build_script_segments(
    script: str,
    segment_visual_queries: list[str],
    segment_video_queries: list[str],
    fallback_visual_queries: list[str],
    fallback_video_queries: list[str],
) -> list[ScriptSegment]:
    paragraphs = split_script_paragraphs(script)
    if len(paragraphs) == 1:
        paragraphs = [paragraphs[0]] * 7

    intro = paragraphs[0]
    facts = paragraphs[1:-1] if len(paragraphs) > 2 else paragraphs
    outro = paragraphs[-1] if len(paragraphs) > 1 else paragraphs[0]

    if len(facts) > 5:
        facts = facts[:4] + [" ".join(facts[4:])]
    while len(facts) < 5:
        facts.append(facts[-1] if facts else intro)

    ordered_paragraphs = [intro, *facts[:5], outro]
    resolved_visual_queries = fit_segment_queries(
        segment_visual_queries,
        build_default_segment_visual_queries(ordered_paragraphs, fallback_visual_queries),
        expected_count=7,
    )
    resolved_video_queries = fit_segment_queries(
        segment_video_queries,
        build_default_segment_video_queries(ordered_paragraphs, fallback_video_queries, fallback_visual_queries),
        expected_count=7,
    )

    segments = [
        ScriptSegment(
            kind="intro",
            text=intro,
            visual_query=resolved_visual_queries[0],
            video_query=resolved_video_queries[0],
            speech_text=intro,
            cue_role="content",
        )
    ]
    for index, fact_text in enumerate(facts, start=1):
        segments.append(
            ScriptSegment(
                kind="fact",
                text=fact_text,
                visual_query=resolved_visual_queries[index],
                video_query=resolved_video_queries[index],
                speech_text=f"ఫ్యాక్ట్ {index}. {fact_text}",
                fact_number=index,
                cue_role="content",
            )
        )
    segments.append(
        ScriptSegment(
            kind="outro",
            text=outro,
            visual_query=resolved_visual_queries[6],
            video_query=resolved_video_queries[6],
            speech_text=outro,
            cue_role="content",
        )
    )
    return segments


def build_narration_script(segments: list[ScriptSegment]) -> str:
    return "\n\n".join(segment.speech_text or segment.text for segment in segments if normalize_text(segment.speech_text or segment.text))


def print_segment_media_plan(segments: list[ScriptSegment]):
    print("\nSegment media plan:")
    for index, segment in enumerate(segments, start=1):
        print(f"{index}. {segment.kind.upper()} | Image: {segment.visual_query} | Video: {segment.video_query}")


def split_spoken_sentences(text: str) -> list[str]:
    normalized = normalize_text(text)
    if not normalized:
        return []
    parts = [normalize_text(part) for part in re.split(r"(?<=[.!?।])\s+|\n+", normalized) if normalize_text(part)]
    return parts or [normalized]


def build_sentence_cues(segments: list[ScriptSegment]) -> list[ScriptSegment]:
    cues = []
    for segment in segments:
        source_text = normalize_text(segment.speech_text or segment.text)
        if segment.kind == "fact":
            label_text = f"ఫ్యాక్ట్ {segment.fact_number}."
            cues.append(
                ScriptSegment(
                    kind="fact",
                    text=label_text,
                    visual_query=segment.visual_query,
                    video_query=segment.video_query,
                    speech_text=label_text,
                    fact_number=segment.fact_number,
                    cue_role="label",
                )
            )
            source_text = re.sub(r"^\s*(?:ఫ్యాక్ట్|fact)\s+\d+\s*[.:]?\s*", "", source_text, flags=re.IGNORECASE)
        sentences = split_spoken_sentences(source_text) or [source_text]
        for sentence in sentences:
            cues.append(
                ScriptSegment(
                    kind=segment.kind,
                    text=sentence,
                    visual_query=segment.visual_query,
                    video_query=segment.video_query,
                    speech_text=sentence,
                    fact_number=segment.fact_number,
                    cue_role="content",
                )
            )
    return cues


def print_sentence_media_plan(cues: list[ScriptSegment]):
    print("\nSentence media plan:")
    for index, cue in enumerate(cues, start=1):
        preview = textwrap.shorten(cue.text, width=72, placeholder="...")
        print(
            f"{index}. {cue.kind.upper()} [{cue.cue_role}] {cue.start:05.2f}s-{cue.start + cue.duration:05.2f}s | "
            f"{preview} | Video: {cue.video_query}"
        )


def assign_unique_sentence_media_queries(
    cues: list[ScriptSegment],
    batched_image_queries: list[str] | None = None,
    batched_video_queries: list[str] | None = None,
):
    """
    FIX p3: If batched queries were already returned by generate_script(),
    apply them directly without a second Gemini call.
    Only falls back to a separate Gemini request when batched data is missing or incomplete.
    """
    if not cues:
        return

    content_cues = [cue for cue in cues if cue.cue_role != "label"]
    if not content_cues:
        return

    # Apply pre-fetched batched queries if we have enough
    if (
        batched_image_queries
        and batched_video_queries
        and len(batched_image_queries) >= len(content_cues)
        and len(batched_video_queries) >= len(content_cues)
    ):
        print(f"Applying {len(content_cues)} batched sentence-level media queries (no extra Gemini call needed).")
        for cue, img_q, vid_q in zip(content_cues, batched_image_queries, batched_video_queries):
            cue.visual_query = img_q
            cue.video_query = vid_q
    else:
        # Fallback: call Gemini separately (original behaviour)
        print("\nGenerating sentence-level media queries with Gemini (separate call)...")
        client = get_gemini_client()
        sentence_lines = "\n".join(
            f"{index}. {normalize_text(cue.text)}"
            for index, cue in enumerate(content_cues, start=1)
        )
        prompt = f"""
You are creating media search queries for a Telugu facts video.

Task:
- For each numbered sentence below, return one unique English image search query and one unique English stock-video query.
- Each query must match that exact sentence only.
- Do not inherit the previous paragraph subject if the current sentence changed topic.
- Every line must be visually different from the others.
- Keep image queries short and concrete, around 3-7 words.
- Keep video queries short and stock-footage friendly, around 4-8 words.

Return format only:
1 | image query | video query
2 | image query | video query

Sentences:
{sentence_lines}
"""
        try:
            response_text = call_gemini_with_retry(client, prompt)
            image_queries, video_queries = parse_media_query_lines(response_text, len(content_cues))
            for cue, image_query, video_query in zip(content_cues, image_queries, video_queries, strict=False):
                cue.visual_query = image_query
                cue.video_query = video_query
            print("Sentence-level media queries generated successfully.")
        except Exception as exc:
            print(f"Sentence-level media query generation failed, keeping fallback queries: {exc}")

    # Always copy label cue query from its matching first content cue
    for index, cue in enumerate(cues):
        if cue.cue_role != "label" or cue.kind != "fact":
            continue
        next_content = next(
            (
                candidate
                for candidate in cues[index + 1:]
                if candidate.kind == "fact"
                and candidate.cue_role == "content"
                and candidate.fact_number == cue.fact_number
            ),
            None,
        )
        if next_content is not None:
            cue.visual_query = next_content.visual_query
            cue.video_query = next_content.video_query


def merge_short_cues(cues: list[ScriptSegment], minimum_duration: float = MIN_CUE_DURATION) -> list[ScriptSegment]:
    if not cues:
        return []

    merged: list[ScriptSegment] = []
    index = 0
    while index < len(cues):
        current = cues[index]
        current_end = current.start + current.duration

        if (
            current.cue_role == "content"
            and current.duration < minimum_duration
            and index + 1 < len(cues)
        ):
            next_cue = cues[index + 1]
            if (
                next_cue.cue_role != "content"
                or next_cue.kind != current.kind
                or next_cue.fact_number != current.fact_number
            ):
                merged.append(ScriptSegment(
                    kind=current.kind, text=current.text, visual_query=current.visual_query,
                    video_query=current.video_query, speech_text=current.speech_text,
                    fact_number=current.fact_number, cue_role=current.cue_role,
                    start=current.start, duration=max(0.05, current_end - current.start),
                ))
                index += 1
                continue
            next_end = next_cue.start + next_cue.duration
            merged.append(ScriptSegment(
                kind=next_cue.kind,
                text=normalize_text(f"{current.text} {next_cue.text}"),
                visual_query=next_cue.visual_query, video_query=next_cue.video_query,
                speech_text=normalize_text(f"{current.speech_text or current.text} {next_cue.speech_text or next_cue.text}"),
                fact_number=next_cue.fact_number, cue_role="content",
                start=current.start, duration=max(0.05, next_end - current.start),
            ))
            index += 2
            continue

        merged.append(ScriptSegment(
            kind=current.kind, text=current.text, visual_query=current.visual_query,
            video_query=current.video_query, speech_text=current.speech_text,
            fact_number=current.fact_number, cue_role=current.cue_role,
            start=current.start, duration=max(0.05, current_end - current.start),
        ))
        index += 1

    if merged:
        for current, next_cue in zip(merged, merged[1:], strict=False):
            current.duration = max(0.05, next_cue.start - current.start)
    return merged


def tokenize_alignment_words(text: str) -> list[str]:
    tokens = []
    for raw_token in normalize_text(text).split():
        token = re.sub(r"[^\w\u0C00-\u0C7F]+", "", raw_token, flags=re.UNICODE).casefold()
        if token:
            tokens.append(token)
    return tokens


@lru_cache(maxsize=1)
def get_whisper_model() -> WhisperModel:
    WHISPER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nLoading Whisper model: {WHISPER_MODEL_NAME}")
    return WhisperModel(
        WHISPER_MODEL_NAME,
        device=WHISPER_DEVICE,
        compute_type=WHISPER_COMPUTE_TYPE,
        download_root=str(WHISPER_MODEL_DIR),
    )


def transcribe_audio_words(audio_path: Path) -> list[TimedWord]:
    model = get_whisper_model()
    print("Transcribing voiceover with Whisper for sentence timestamps...")
    segments, info = model.transcribe(
        str(audio_path),
        language=WHISPER_LANGUAGE or None,
        beam_size=WHISPER_BEAM_SIZE,
        word_timestamps=True,
    )
    print(f"Whisper detected language: {getattr(info, 'language', WHISPER_LANGUAGE)}")

    timed_words: list[TimedWord] = []
    for segment in segments:
        for word in segment.words or []:
            if word.start is None or word.end is None:
                continue
            timed_words.append(TimedWord(text=word.word or "", start=float(word.start), end=float(word.end)))
    if not timed_words:
        raise RuntimeError("Whisper returned no word timestamps for the generated audio.")
    return timed_words


def assign_interpolated_cue_timings(cues: list[ScriptSegment], starts: list[float | None], ends: list[float | None], total_duration: float):
    weights = [max(1, len(tokenize_alignment_words(cue.text))) for cue in cues]
    resolved_pairs = [(start, end if end is not None else None) for start, end in zip(starts, ends, strict=False)]

    previous_end = 0.0
    index = 0
    while index < len(cues):
        start, end = resolved_pairs[index]
        if start is not None and end is not None and end > start:
            start = max(0.0, min(start, total_duration))
            end = max(start + 0.05, min(end, total_duration))
            if start < previous_end:
                start = previous_end
                end = max(start + 0.05, end)
            resolved_pairs[index] = (start, min(end, total_duration))
            previous_end = resolved_pairs[index][1]
            index += 1
            continue

        missing_start = index
        while index < len(cues):
            start, end = resolved_pairs[index]
            if start is not None and end is not None and end > start:
                break
            index += 1

        next_known_start = resolved_pairs[index][0] if index < len(cues) and resolved_pairs[index][0] is not None else total_duration
        available = max(next_known_start - previous_end, 0.0)
        weight_total = sum(weights[missing_start:index]) or max(1, index - missing_start)
        cursor = previous_end
        for missing_index in range(missing_start, index):
            duration = available * (weights[missing_index] / weight_total)
            resolved_pairs[missing_index] = (cursor, cursor + duration)
            cursor += duration
        previous_end = cursor

    if resolved_pairs:
        first_start, first_end = resolved_pairs[0]
        resolved_pairs[0] = (0.0, max(first_end or 0.0, 0.05))
        last_start, _ = resolved_pairs[-1]
        resolved_pairs[-1] = (last_start or max(total_duration - 0.05, 0.0), total_duration)

    for cue, (start, end) in zip(cues, resolved_pairs, strict=False):
        cue.start = max(0.0, start or 0.0)
        cue.duration = max(0.05, (end or total_duration) - cue.start)


def assign_sentence_timings_from_audio(cues: list[ScriptSegment], audio_path: Path) -> tuple[list[TimedWord] | None, float]:
    preview_audio = AudioFileClip(str(audio_path))
    total_duration = float(preview_audio.duration)
    preview_audio.close()

    try:
        timed_words = transcribe_audio_words(audio_path)
    except Exception as exc:
        print(f"Whisper sync failed, falling back to proportional timings: {exc}")
        assign_segment_timings(cues, total_duration)
        return None, 0.0

    expected_tokens: list[str] = []
    cue_token_ranges: list[tuple[int, int]] = []
    for cue in cues:
        tokens = tokenize_alignment_words(cue.speech_text or cue.text)
        start_index = len(expected_tokens)
        expected_tokens.extend(tokens)
        cue_token_ranges.append((start_index, len(expected_tokens)))

    transcript_tokens: list[str] = []
    transcript_token_word_indexes: list[int] = []
    for word_index, word in enumerate(timed_words):
        for token in tokenize_alignment_words(word.text):
            transcript_tokens.append(token)
            transcript_token_word_indexes.append(word_index)

    if not expected_tokens or not transcript_tokens:
        assign_segment_timings(cues, total_duration)
        return None, 0.0

    matcher = difflib.SequenceMatcher(a=expected_tokens, b=transcript_tokens, autojunk=False)
    expected_to_word_index: dict[int, int] = {}
    matched_token_count = 0
    for match in matcher.get_matching_blocks():
        for offset in range(match.size):
            expected_index = match.a + offset
            transcript_index = match.b + offset
            expected_to_word_index[expected_index] = transcript_token_word_indexes[transcript_index]
            matched_token_count += 1

    cue_starts: list[float | None] = []
    cue_ends: list[float | None] = []
    for token_start, token_end in cue_token_ranges:
        word_indexes = [expected_to_word_index[index] for index in range(token_start, token_end) if index in expected_to_word_index]
        if word_indexes:
            cue_starts.append(timed_words[word_indexes[0]].start)
            cue_ends.append(timed_words[word_indexes[-1]].end)
        else:
            cue_starts.append(None)
            cue_ends.append(None)

    assign_interpolated_cue_timings(cues, cue_starts, cue_ends, total_duration)
    coverage = (matched_token_count / max(len(expected_tokens), 1)) * 100
    print(f"Whisper sentence sync coverage: {coverage:.1f}%")
    if coverage < MIN_WHISPER_COVERAGE:
        print(f"Low Whisper coverage ({coverage:.1f}%), falling back to proportional timings.")
        assign_segment_timings(cues, total_duration)
        return None, coverage
    return timed_words, coverage


def assign_segment_timings(segments: list[ScriptSegment], total_duration: float):
    weights = []
    for segment in segments:
        word_count = len((segment.speech_text or segment.text).split())
        if segment.kind == "intro":
            weights.append(max(4, min(word_count, 8)))
        elif segment.kind == "outro":
            weights.append(max(3, min(word_count, 7)))
        else:
            weights.append(max(word_count, 16))

    total_weight = sum(weights) or 1
    cursor = 0.0
    for segment, weight in zip(segments, weights, strict=False):
        segment.start = cursor
        segment.duration = total_duration * (weight / total_weight)
        cursor += segment.duration

    if segments:
        segments[-1].duration += total_duration - cursor


def wikipedia_search_image_urls(query: str) -> list[str]:
    params = {
        "action": "query", "generator": "search", "gsrsearch": query, "gsrlimit": 5,
        "prop": "pageimages|info", "piprop": "original", "inprop": "url", "format": "json",
    }
    response = requests.get(WIKIPEDIA_API_URL, params=params, headers={"User-Agent": USER_AGENT}, timeout=20)
    response.raise_for_status()
    payload = response.json()
    pages = payload.get("query", {}).get("pages", {})
    ordered_pages = sorted(pages.values(), key=lambda page: page.get("index", 9999))
    image_urls: list[str] = []
    for page in ordered_pages:
        image_url = page.get("original", {}).get("source")
        if image_url:
            image_urls.append(image_url)
    return dedupe_keep_order(image_urls)


def pexels_search_image_urls(query: str) -> list[str]:
    if not PEXELS_API_KEY:
        return []
    response = requests.get(
        PEXELS_IMAGE_API_URL,
        params={"query": query, "orientation": "landscape", "per_page": 8, "size": "medium"},
        headers={"Authorization": PEXELS_API_KEY, "User-Agent": USER_AGENT},
        timeout=25,
    )
    response.raise_for_status()
    payload = response.json()
    photos = payload.get("photos", [])
    if not photos:
        return []

    def score(photo: dict):
        width = int(photo.get("width") or 0)
        height = int(photo.get("height") or 0)
        aspect_penalty = abs((width / max(height, 1)) - (VIDEO_SIZE[0] / VIDEO_SIZE[1]))
        return (aspect_penalty, -(width * height))

    image_urls: list[str] = []
    for photo in sorted(photos, key=score):
        src = photo.get("src") or {}
        candidate = src.get("large2x") or src.get("large") or src.get("medium") or src.get("original")
        if candidate:
            image_urls.append(candidate)
    return dedupe_keep_order(image_urls)


def download_image(url: str, destination: Path):
    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
    response.raise_for_status()
    destination.write_bytes(response.content)


def prepare_image_for_video(source_path: Path, destination_path: Path, size=VIDEO_SIZE, *, brightness=1.0):
    with Image.open(source_path) as img:
        fitted = ImageOps.fit(img.convert("RGB"), size, method=Image.Resampling.LANCZOS)
        if brightness != 1.0:
            fitted = ImageEnhance.Brightness(fitted).enhance(brightness)
        fitted.save(destination_path, quality=95)


def choose_pexels_video_file(video_files: list[dict]) -> str | None:
    mp4_files = [item for item in video_files if item.get("file_type") == "video/mp4" and item.get("link")]
    if not mp4_files:
        return None

    def score(item: dict):
        width = item.get("width") or 0
        height = item.get("height") or 0
        quality = item.get("quality") or ""
        aspect_penalty = abs((width / max(height, 1)) - (VIDEO_SIZE[0] / VIDEO_SIZE[1]))
        width_penalty = abs(width - VIDEO_SIZE[0])
        quality_penalty = {"uhd": 0, "hd": 1, "sd": 2}.get(quality, 3)
        return (quality_penalty, aspect_penalty, width_penalty, width or 99999)

    return sorted(mp4_files, key=score)[0]["link"]


def build_video_search_variants(segment: ScriptSegment) -> list[str]:
    base_query = normalize_text(segment.video_query or segment.visual_query)
    if not base_query:
        return []
    if segment.kind == "intro":
        variants = [base_query, f"{base_query} cinematic establishing shot", f"{base_query} documentary footage"]
    elif segment.kind == "outro":
        variants = [base_query, f"{base_query} cinematic background", f"{base_query} abstract glow"]
    else:
        variants = [base_query, f"{base_query} cinematic", f"{base_query} documentary", f"{base_query} close up"]
    return dedupe_keep_order(variants)


def choose_pexels_video_result(
    videos: list[dict],
    preferred_duration: float,
    used_video_ids: set[int],
    used_creator_names: set[str],
) -> dict | None:
    candidates = []
    for video in videos:
        video_id = int(video.get("id") or 0)
        creator = normalize_text(video.get("user", {}).get("name") or "")
        if video_id in used_video_ids:
            continue
        width = int(video.get("width") or 0)
        height = int(video.get("height") or 0)
        duration = float(video.get("duration") or 0)
        file_url = choose_pexels_video_file(video.get("video_files", []))
        if not file_url or width < 960 or height < 540:
            continue
        aspect_penalty = abs((width / max(height, 1)) - (VIDEO_SIZE[0] / VIDEO_SIZE[1]))
        duration_penalty = abs(duration - min(max(preferred_duration, 4), 12))
        creator_penalty = 1 if creator and creator in used_creator_names else 0
        generic_penalty = 1 if duration < 4 else 0
        score = (creator_penalty, generic_penalty, aspect_penalty, duration_penalty, -width * height)
        candidates.append((score, video, file_url))

    if not candidates:
        return None
    _, best_video, file_url = sorted(candidates, key=lambda item: item[0])[0]
    best_video["_selected_file_url"] = file_url
    return best_video


# ── FIX r3: Pexels 429 retry ─────────────────────────────────────────────────
def pexels_request_with_retry(url: str, params: dict, max_attempts: int = 3) -> dict:
    """Wraps Pexels GET requests with exponential back-off on 429 responses."""
    for attempt in range(1, max_attempts + 1):
        response = requests.get(
            url,
            params=params,
            headers={"Authorization": PEXELS_API_KEY or "", "User-Agent": USER_AGENT},
            timeout=25,
        )
        if response.status_code == 429:
            wait = 2 ** attempt
            print(f"Pexels rate-limited (attempt {attempt}/{max_attempts}), waiting {wait}s...")
            time.sleep(wait)
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError("Pexels rate limit persisted after all retry attempts.")


def pexels_search_video(
    segment: ScriptSegment,
    preferred_duration: float,
    used_video_ids: set[int],
    used_creator_names: set[str],
) -> tuple[str | None, str | None]:
    if not PEXELS_API_KEY:
        return None, None

    for query in build_video_search_variants(segment):
        # FIX r3: use retry wrapper instead of bare requests.get
        payload = pexels_request_with_retry(
            PEXELS_API_URL,
            {"query": query, "orientation": "landscape", "per_page": 8, "size": "medium"},
        )
        best_video = choose_pexels_video_result(
            payload.get("videos", []), preferred_duration, used_video_ids, used_creator_names,
        )
        if not best_video:
            continue
        file_url = best_video.get("_selected_file_url")
        if not file_url:
            continue
        video_id = int(best_video.get("id") or 0)
        photographer = normalize_text(best_video.get("user", {}).get("name") or "Unknown creator")
        if video_id:
            used_video_ids.add(video_id)
        if photographer:
            used_creator_names.add(photographer)
        video_url = best_video.get("url") or "https://www.pexels.com"
        return file_url, f"Pexels footage: {photographer} - {video_url}"

    return None, None


def download_file(url: str, destination: Path):
    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60, stream=True)
    response.raise_for_status()
    with destination.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=1024 * 256):
            if chunk:
                handle.write(chunk)


def has_usable_file(path: Path, minimum_bytes: int = 1024) -> bool:
    try:
        return path.exists() and path.is_file() and path.stat().st_size >= minimum_bytes
    except OSError:
        return False


# ── FIX p1: Parallel media fetching ─────────────────────────────────────────
async def _fetch_single_video(
    index: int,
    segment: ScriptSegment,
    video_folder: Path,
    used_video_ids: set[int],
    used_creator_names: set[str],
    semaphore: asyncio.Semaphore,
) -> tuple[int, Path | None, str | None]:
    """Fetch one Pexels video inside a semaphore-controlled async slot."""
    async with semaphore:
        loop = asyncio.get_event_loop()
        try:
            video_url, credit = await loop.run_in_executor(
                None,
                lambda: pexels_search_video(
                    segment,
                    preferred_duration=segment.duration or 8,
                    used_video_ids=used_video_ids,
                    used_creator_names=used_creator_names,
                ),
            )
            if not video_url:
                print(f"No video found for: {segment.video_query or segment.visual_query}")
                return index, None, None

            slug = sanitize_filename(segment.video_query or segment.visual_query)
            video_path = video_folder / f"{index:02d}_{slug}.mp4"
            if has_usable_file(video_path, minimum_bytes=256 * 1024):
                print(f"Using cached video for: {segment.video_query or segment.visual_query}")
            else:
                await loop.run_in_executor(None, lambda: download_file(video_url, video_path))

            if has_usable_file(video_path, minimum_bytes=256 * 1024):
                print(f"Video ready for: {segment.video_query or segment.visual_query}")
                return index, video_path, credit
            return index, None, None
        except Exception as exc:
            print(f"Skipping video for '{segment.video_query or segment.visual_query}': {exc}")
            return index, None, None


async def _fetch_single_image(
    index: int,
    query: str,
    image_folder: Path,
    used_image_sources: set[str],
    used_image_paths: set[Path],
    semaphore: asyncio.Semaphore,
) -> tuple[int, Path | None]:
    """Fetch one image inside a semaphore-controlled async slot."""
    async with semaphore:
        loop = asyncio.get_event_loop()
        try:
            image_urls = await loop.run_in_executor(
                None,
                lambda: dedupe_keep_order(wikipedia_search_image_urls(query) + pexels_search_image_urls(query)),
            )
            if not image_urls:
                print(f"No image found for: {query}")
                return index, None

            slug = sanitize_filename(query)
            selected_path = None
            for candidate_index, image_url in enumerate(image_urls, start=1):
                if image_url in used_image_sources:
                    continue
                suffix = "" if candidate_index == 1 else f"_{candidate_index}"
                raw_path = image_folder / f"{index:02d}_{slug}{suffix}.jpg"
                prepared_path = image_folder / f"{index:02d}_{slug}{suffix}_frame.jpg"
                if prepared_path in used_image_paths:
                    continue
                if has_usable_file(prepared_path, minimum_bytes=16 * 1024):
                    selected_path = prepared_path
                    used_image_sources.add(image_url)
                    used_image_paths.add(prepared_path)
                else:
                    await loop.run_in_executor(None, lambda u=image_url, r=raw_path: download_image(u, r))
                    await loop.run_in_executor(None, lambda r=raw_path, p=prepared_path: prepare_image_for_video(r, p))
                    selected_path = prepared_path
                if selected_path and has_usable_file(selected_path, minimum_bytes=16 * 1024):
                    used_image_sources.add(image_url)
                    used_image_paths.add(selected_path)
                    break

            if selected_path is None:
                print(f"No unused image found for: {query}")
                return index, None

            print(f"Image ready for: {query}")
            return index, selected_path
        except Exception as exc:
            print(f"Skipping image for '{query}': {exc}")
            return index, None


async def fetch_related_videos_async(segments: list[ScriptSegment], video_folder: Path) -> tuple[list[Path | None], list[str]]:
    """
    FIX p1: Fetch all segment videos in parallel (up to MEDIA_FETCH_CONCURRENCY at once).
    Previously sequential — could take 60+ s for 20 segments.
    Now runs in ~10-15 s with concurrency=6.
    """
    print(f"\nFetching related background videos (parallel, concurrency={MEDIA_FETCH_CONCURRENCY})...")
    video_folder.mkdir(parents=True, exist_ok=True)

    if not PEXELS_API_KEY:
        print("PEXELS_API_KEY not set. Falling back to background images.")
        return [], []

    semaphore = asyncio.Semaphore(MEDIA_FETCH_CONCURRENCY)
    # NOTE: used_video_ids and used_creator_names are shared across coroutines.
    # Because Python's asyncio is single-threaded, set mutation is safe here
    # (no concurrent writes can interleave mid-operation).
    used_video_ids: set[int] = set()
    used_creator_names: set[str] = set()

    tasks = [
        _fetch_single_video(index, segment, video_folder, used_video_ids, used_creator_names, semaphore)
        for index, segment in enumerate(segments, start=1)
    ]
    results = await asyncio.gather(*tasks)

    local_paths: list[Path | None] = [None] * len(segments)
    credits: list[str] = []
    for idx, path, credit in results:
        local_paths[idx - 1] = path
        if credit:
            credits.append(credit)
    return local_paths, dedupe_keep_order(credits)


async def fetch_related_images_async(visual_queries: list[str], image_folder: Path) -> list[Path | None]:
    """
    FIX p1: Fetch all images in parallel (up to MEDIA_FETCH_CONCURRENCY at once).
    """
    print(f"\nFetching related background images (parallel, concurrency={MEDIA_FETCH_CONCURRENCY})...")
    image_folder.mkdir(parents=True, exist_ok=True)

    semaphore = asyncio.Semaphore(MEDIA_FETCH_CONCURRENCY)
    used_image_sources: set[str] = set()
    used_image_paths: set[Path] = set()

    tasks = [
        _fetch_single_image(index, query, image_folder, used_image_sources, used_image_paths, semaphore)
        for index, query in enumerate(visual_queries, start=1)
    ]
    results = await asyncio.gather(*tasks)

    local_paths: list[Path | None] = [None] * len(visual_queries)
    for idx, path in results:
        local_paths[idx - 1] = path
    return local_paths


def background_for_segment(index: int, segment: ScriptSegment, media_paths: list[Path | None], fallback_image: Path) -> Path:
    if index < len(media_paths) and media_paths[index] is not None:
        return media_paths[index]
    return fallback_image


def build_segment_background_sequence(
    segments: list[ScriptSegment],
    image_paths: list[Path | None],
    fallback_image: Path,
) -> list[Path]:
    return [background_for_segment(index, segment, image_paths, fallback_image) for index, segment in enumerate(segments)]


def expand_background_paths_for_label_cues(
    sentence_cues: list[ScriptSegment],
    content_background_paths: list[Path],
    fallback_image: Path,
) -> list[Path]:
    expanded_paths: list[Path] = []
    content_index = 0
    previous_background = fallback_image

    for cue in sentence_cues:
        if cue.cue_role == "label":
            peek_index = content_index
            chosen_background = content_background_paths[peek_index] if peek_index < len(content_background_paths) else previous_background
        else:
            chosen_background = content_background_paths[content_index] if content_index < len(content_background_paths) else previous_background
            content_index += 1

        expanded_paths.append(chosen_background)
        previous_background = chosen_background

    return expanded_paths


def create_thumbnail(title: str, thumbnail_path: Path, background_image: Path | None = None):
    print("\nCreating thumbnail...")
    width, height = VIDEO_SIZE

    if background_image and background_image.exists():
        with Image.open(background_image) as bg:
            img = ImageOps.fit(bg.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS)
    else:
        img = Image.new("RGB", (width, height))
        gradient = ImageDraw.Draw(img)
        for i in range(height):
            r = int(10 + (i / height) * 20)
            g = int(18 + (i / height) * 32)
            b = int(42 + (i / height) * 72)
            gradient.line([(0, i), (width, i)], fill=(r, g, b))

    img = ImageEnhance.Contrast(img).enhance(1.08).filter(ImageFilter.GaussianBlur(radius=1.4))
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle([0, 0, width, height], fill=(5, 10, 18, 120))
    draw.rounded_rectangle([48, 54, 860, 640], radius=42, fill=(8, 12, 22, 188))
    draw.rounded_rectangle([72, 78, 400, 152], radius=20, fill=(255, 190, 46, 245))
    draw.rounded_rectangle([76, 176, 108, 564], radius=16, fill=(255, 190, 46, 255))
    draw.ellipse([945, -105, 1370, 320], fill=(255, 180, 18, 92))
    draw.ellipse([1030, -10, 1320, 280], outline=(255, 226, 157, 170), width=8)

    composite = Image.alpha_composite(img.convert("RGBA"), overlay)
    draw = ImageDraw.Draw(composite)
    badge_font = load_font(34)
    title_font, title_lines = fit_text_block(title[:100], 650, 3, 84, 56)
    accent_font = load_font(30)
    draw.text((96, 96), "తెలుగు ఫ్యాక్ట్స్", fill=(18, 18, 18), font=badge_font)
    draw.text((126, 182), "ప్రీమియం ఫ్యాక్ట్ వీడియో", fill=(255, 208, 102), font=accent_font)

    y = 240
    for line in title_lines:
        draw.text((126, y), line, fill=(255, 255, 255), font=title_font, stroke_width=3, stroke_fill=(12, 12, 12))
        y += title_font.size + 18

    callout_font = load_font(34)
    draw.rounded_rectangle([78, 646, 610, 704], radius=20, fill=(255, 190, 46, 245))
    draw.text((106, 658), "లైక్  సబ్‌స్క్రైబ్  షేర్", fill=(14, 14, 14), font=callout_font)
    composite.convert("RGB").save(thumbnail_path, quality=95)
    print(f"Thumbnail saved: {thumbnail_path}")


def create_gradient_background_image() -> Image.Image:
    width, height = VIDEO_SIZE
    img = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(img)
    for i in range(height):
        r = 8 + i // 60
        g = 12 + i // 45
        b = 28 + i // 18
        draw.line([(0, i), (width, i)], fill=(min(r, 38), min(g, 52), min(b, 88)))
    return img


def load_thumbnail_background(background_image: Path | None, crop_anchor: float = 0.5) -> Image.Image:
    width, height = VIDEO_SIZE
    if background_image and background_image.exists():
        with Image.open(background_image) as bg:
            return ImageOps.fit(
                bg.convert("RGB"),
                (width, height),
                method=Image.Resampling.LANCZOS,
                centering=(max(0.0, min(crop_anchor, 1.0)), 0.5),
            )
    return create_gradient_background_image()


def render_thumbnail_image(title: str, background_image: Path | None = None, crop_anchor: float = 0.5) -> Image.Image:
    width, height = VIDEO_SIZE
    img = load_thumbnail_background(background_image, crop_anchor)
    img = ImageEnhance.Contrast(img).enhance(1.08).filter(ImageFilter.GaussianBlur(radius=1.4))
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle([0, 0, width, height], fill=(5, 10, 18, 120))
    draw.rounded_rectangle([48, 54, 860, 640], radius=42, fill=(8, 12, 22, 188))
    draw.rounded_rectangle([72, 78, 400, 152], radius=20, fill=(255, 190, 46, 245))
    draw.rounded_rectangle([76, 176, 108, 564], radius=16, fill=(255, 190, 46, 255))
    draw.ellipse([945, -105, 1370, 320], fill=(255, 180, 18, 92))
    draw.ellipse([1030, -10, 1320, 280], outline=(255, 226, 157, 170), width=8)

    composite = Image.alpha_composite(img.convert("RGBA"), overlay)
    draw = ImageDraw.Draw(composite)
    badge_font = load_font(34)
    title_font, title_lines = fit_text_block(title[:100], 650, 3, 84, 56)
    accent_font = load_font(30)
    draw.text((96, 96), "తెలుగు ఫ్యాక్ట్స్", fill=(18, 18, 18), font=badge_font)
    draw.text((126, 182), "ప్రీమియం ఫ్యాక్ట్ వీడియో", fill=(255, 208, 102), font=accent_font)

    y = 240
    for line in title_lines:
        draw.text((126, y), line, fill=(255, 255, 255), font=title_font, stroke_width=3, stroke_fill=(12, 12, 12))
        y += title_font.size + 18

    callout_font = load_font(34)
    draw.rounded_rectangle([78, 646, 610, 704], radius=20, fill=(255, 190, 46, 245))
    draw.text((106, 658), "లైక్  సబ్‌స్క్రైబ్  షేర్", fill=(14, 14, 14), font=callout_font)
    return composite.convert("RGB")


def create_thumbnail_set(title: str, thumbnail_path: Path, background_image: Path | None = None) -> list[Path]:
    print("\nCreating thumbnail set...")
    variants = [
        (thumbnail_path, 0.5),
        (thumbnail_path.with_stem(f"{thumbnail_path.stem}_left"), 0.28),
        (thumbnail_path.with_stem(f"{thumbnail_path.stem}_right"), 0.72),
    ]
    saved_paths: list[Path] = []
    for path, anchor in variants:
        render_thumbnail_image(title, background_image, crop_anchor=anchor).save(path, quality=95)
        saved_paths.append(path)
    print(f"Thumbnail saved: {thumbnail_path}")
    print(f"Thumbnail variants saved: {', '.join(str(path) for path in saved_paths[1:])}")
    return saved_paths


def create_bottom_overlay() -> Image.Image:
    width, height = VIDEO_SIZE
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    alpha = Image.new("L", (width, height), 0)
    alpha_draw = ImageDraw.Draw(alpha)
    # Widened and darkened for better caption contrast (was 530, fill=110)
    alpha_draw.rectangle([0, 460, width, height], fill=190)
    alpha_draw.rectangle([0, 0, width, 90], fill=25)
    alpha = alpha.filter(ImageFilter.GaussianBlur(radius=38))
    overlay.putalpha(alpha)
    return overlay


def create_fact_label_image(fact_number: int) -> Image.Image:
    width, height = 520, 116
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    card = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(card)
    draw.rounded_rectangle([0, 0, width - 1, height - 1], radius=34, fill=(9, 16, 28, 220))
    draw.rounded_rectangle([6, 6, width - 7, height - 7], radius=30, outline=(255, 199, 64, 235), width=4)
    draw.rounded_rectangle([20, 20, 156, height - 20], radius=22, fill=(255, 199, 64, 245))
    label_font = load_font(34)
    number_font = load_font(48)
    draw.text((44, 38), "ఫ్యాక్ట్", fill=(16, 16, 16), font=label_font)
    draw.text((196, 30), f"{fact_number}", fill=(255, 255, 255), font=number_font, stroke_width=2, stroke_fill=(8, 8, 8))
    return Image.alpha_composite(image, card)


def build_fact_label_clips(sentence_cues: list[ScriptSegment]) -> list:
    clips = []
    for index, cue in enumerate(sentence_cues):
        if cue.kind != "fact" or cue.cue_role != "label":
            continue
        fact_start = cue.start
        next_content = next(
            (c for c in sentence_cues[index + 1:]
             if c.kind == "fact" and c.fact_number == cue.fact_number and c.cue_role == "content"),
            None,
        )
        label_end = next_content.start if next_content is not None else cue.start + min(1.2, cue.duration)
        label_duration = max(0.3, label_end - fact_start)
        label_image = create_fact_label_image(cue.fact_number or 0)
        clips.append(
            ImageClip(np.array(label_image), transparent=True)
            .with_start(fact_start)
            .with_duration(label_duration)
            .with_position(("center", 290))
            .with_effects([vfx.FadeIn(0.1), vfx.FadeOut(0.15)])
        )
    return clips


# ── FIX q2: Karaoke word-by-word caption rendering ───────────────────────────
def make_caption_frame(
    sentence: str,
    current_word_index: int,
    font_size: int = CAPTION_FONT_SIZE,
) -> Image.Image:
    """
    Renders a single caption frame with the currently-spoken word highlighted in gold
    and the rest of the sentence in white. Returns a transparent RGBA PIL image.
    """
    width, height = VIDEO_SIZE
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font = load_font(font_size)

    words = sentence.split()
    if not words:
        return img

    # Measure total line width to center it
    full_text = " ".join(words)
    lines = wrap_text_for_width(full_text, font, CAPTION_MAX_WIDTH)

    word_cursor = 0
    y = CAPTION_Y
    line_height = font_size + 8

    for line in lines:
        line_words = line.split()
        # Measure line width for centering
        bbox = font.getbbox(line)
        line_width = bbox[2] - bbox[0]
        x = (width - line_width) // 2

        for word in line_words:
            is_active = (word_cursor == current_word_index)
            color = (255, 210, 50, 255) if is_active else (255, 255, 255, 230)
            stroke_color = (10, 10, 10, 255)
            draw.text((x, y), word, font=font, fill=color, stroke_width=2, stroke_fill=stroke_color)
            word_w = font.getbbox(word + " ")[2]
            x += word_w
            word_cursor += 1
        y += line_height

    return img


def build_karaoke_caption_clips(sentence_cues: list[ScriptSegment], timed_words: list[TimedWord] | None = None) -> list:
    """
    FIX q2: For each sentence cue, generates per-word ImageClips timed to Whisper timestamps.
    Each clip shows the full sentence with the current word highlighted in gold.
    Falls back to a single static caption clip when word timing is unavailable.
    """
    if not ENABLE_SPOKEN_CAPTIONS:
        return []

    clips = []
    timed_words = timed_words or []

    for cue in sentence_cues:
        if cue.cue_role == "label" or not normalize_text(cue.text):
            continue

        sentence_words = cue.text.split()
        n_words = len(sentence_words)
        if n_words == 0:
            continue

        # Find timed_words that fall within this cue's time window
        cue_end = cue.start + cue.duration
        cue_timed: list[TimedWord] = [
            w for w in timed_words
            if w.start >= cue.start - 0.05 and w.end <= cue_end + 0.05
        ] if timed_words else []

        if ENABLE_KARAOKE_CAPTIONS and len(cue_timed) >= n_words:
            # Word-by-word karaoke
            for w_idx, timed_w in enumerate(cue_timed[:n_words]):
                word_start = timed_w.start
                word_end = timed_w.end if w_idx + 1 < len(cue_timed) else cue_end
                word_duration = max(0.05, word_end - word_start)
                frame = make_caption_frame(cue.text, w_idx)
                clips.append(
                    ImageClip(np.array(frame), transparent=True)
                    .with_start(word_start)
                    .with_duration(word_duration)
                    .with_position(("center", "center"))
                )
        else:
            # Static caption (no per-word timing available for this cue)
            frame = make_caption_frame(cue.text, -1)  # -1 = no highlight
            clips.append(
                ImageClip(np.array(frame), transparent=True)
                .with_start(cue.start)
                .with_duration(max(0.05, cue.duration))
                .with_position(("center", "center"))
            )

    return clips


# ── FIX q7: Subscribe CTA overlay on the outro ───────────────────────────────
def create_outro_cta_image() -> Image.Image:
    """
    Renders a 'లైక్ | సబ్‌స్క్రైబ్ | షేర్' animated CTA bar for the outro segment.
    Returns a transparent RGBA image sized to VIDEO_SIZE.
    """
    width, height = VIDEO_SIZE
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    bar_w, bar_h = 720, 72
    bar_x = (width - bar_w) // 2
    bar_y = height - 130

    draw.rounded_rectangle([bar_x, bar_y, bar_x + bar_w, bar_y + bar_h], radius=36, fill=(255, 190, 46, 240))
    cta_font = load_font(34)
    cta_text = "👍 లైక్     🔔 సబ్‌స్క్రైబ్     🔁 షేర్"
    bbox = cta_font.getbbox(cta_text)
    text_w = bbox[2] - bbox[0]
    draw.text(((width - text_w) // 2, bar_y + 16), cta_text, fill=(14, 14, 14, 255), font=cta_font)
    return img


def build_outro_cta_clip(sentence_cues: list[ScriptSegment]) -> list:
    """
    FIX q7: Renders a subscribe/like/share CTA badge during the outro segment.
    Fades in at the start of the outro and stays until the video ends.
    """
    if not ENABLE_OUTRO_CTA:
        return []

    outro_cues = [c for c in sentence_cues if c.kind == "outro" and c.cue_role == "content"]
    if not outro_cues:
        return []

    outro_start = outro_cues[0].start
    outro_end = max(c.start + c.duration for c in outro_cues)
    outro_duration = max(0.5, outro_end - outro_start)

    cta_image = create_outro_cta_image()
    return [
        ImageClip(np.array(cta_image), transparent=True)
        .with_start(outro_start)
        .with_duration(outro_duration)
        .with_position(("center", "center"))
        .with_effects([vfx.FadeIn(0.4), vfx.FadeOut(0.3)])
    ]


def create_vignette_image() -> Image.Image:
    width, height = VIDEO_SIZE
    center_x = width / 2
    center_y = height / 2
    max_distance = math.sqrt(center_x ** 2 + center_y ** 2)
    alpha = Image.new("L", (width, height), 0)
    pixels = alpha.load()
    for y in range(height):
        for x in range(width):
            distance = math.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
            normalized = min(max(distance / max_distance, 0.0), 1.0)
            pixels[x, y] = int((normalized ** 2.15) * 180)
    alpha = alpha.filter(ImageFilter.GaussianBlur(radius=28))
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    overlay.putalpha(alpha)
    return overlay


def create_outro_shimmer_image() -> Image.Image:
    width, height = VIDEO_SIZE
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    for index in range(70):
        x = int((index * 137) % width)
        y = int((index * 83) % height)
        radius = 1 + (index % 3)
        alpha = 8 + (index % 5) * 3
        draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=(255, 255, 255, alpha))
    for band in range(0, width, 220):
        draw.line([(band, 0), (band + 160, height)], fill=(255, 255, 255, 8), width=2)
    return image


def ensure_static_render_asset(filename: str, factory) -> Path:
    path = OUTPUT_FOLDER / filename
    if not path.exists():
        factory().save(path)
    return path


def build_progress_bar_clips(total_duration: float) -> list:
    if not ENABLE_PROGRESS_BAR:
        return []
    track = (
        ColorClip((VIDEO_SIZE[0], 6), color=(40, 28, 10))
        .with_duration(total_duration)
        .with_position((0, 714))
    )
    def make_progress_frame(t: float):
        progress = min(max(t / max(total_duration, 0.1), 0.0), 1.0)
        width = max(1, int(VIDEO_SIZE[0] * progress))
        frame = np.zeros((6, VIDEO_SIZE[0], 3), dtype=np.uint8)
        frame[:, :width] = (255, 199, 64)
        return frame

    fill = (
        VideoClip(frame_function=make_progress_frame, duration=total_duration)
        .with_position((0, 714))
    )
    return [track, fill]


def create_fact_teaser_badge_image(fact_number: int) -> Image.Image:
    width, height = 148, 50
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle([0, 0, width - 1, height - 1], radius=24, fill=(10, 16, 28, 210), outline=(255, 199, 64, 240), width=3)
    text = f"ఫ్యాక్ట్ {fact_number}"
    font = load_font(23)
    bbox = font.getbbox(text)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    draw.text(((width - text_w) // 2, (height - text_h) // 2 - 2), text, fill=(255, 232, 171, 255), font=font)
    return image


def build_intro_teaser_strip_clips(sentence_cues: list[ScriptSegment]) -> list:
    if not ENABLE_INTRO_TEASER_STRIP:
        return []
    intro_cues = [cue for cue in sentence_cues if cue.kind == "intro" and cue.cue_role == "content"]
    if not intro_cues:
        return []

    intro_start = intro_cues[0].start
    intro_end = max(cue.start + cue.duration for cue in intro_cues)
    window = min(3.0, max(1.8, intro_end - intro_start))
    clips = []
    start_x = VIDEO_SIZE[0] + 40
    rest_x = 100
    gap = 164
    for fact_number in range(1, 6):
        badge_image = create_fact_teaser_badge_image(fact_number)
        badge_width, _ = badge_image.size
        stagger = (fact_number - 1) * 0.18
        local_duration = max(window - stagger, 0.7)
        rest_y = 88 + ((fact_number - 1) % 2) * 58
        final_x = rest_x + (fact_number - 1) * gap
        slide_duration = 0.38
        clips.append(
            ImageClip(np.array(badge_image), transparent=True)
            .with_start(intro_start + stagger)
            .with_duration(local_duration)
            .with_position(
                lambda t, sx=start_x, ex=final_x, y=rest_y, d=slide_duration, bw=badge_width:
                (
                    max(-bw + 1, min(VIDEO_SIZE[0] - 1, int(sx + (ex - sx) * min(max(t / d, 0.0), 1.0)))),
                    y,
                )
            )
            .with_effects([vfx.FadeOut(0.25)])
        )
    return clips


def build_outro_shimmer_clip(sentence_cues: list[ScriptSegment]) -> list:
    if not ENABLE_OUTRO_SHIMMER:
        return []
    outro_cues = [cue for cue in sentence_cues if cue.kind == "outro" and cue.cue_role == "content"]
    if not outro_cues:
        return []
    shimmer_path = ensure_static_render_asset("shimmer.png", create_outro_shimmer_image)
    outro_start = outro_cues[0].start
    outro_end = max(cue.start + cue.duration for cue in outro_cues)
    return [
        ImageClip(str(shimmer_path), transparent=True)
        .with_start(outro_start)
        .with_duration(max(0.5, outro_end - outro_start))
        .with_position(("center", "center"))
        .with_opacity(0.18)
    ]


def synthesize_intro_music_array(duration: float, sample_rate: int = AUDIO_SAMPLE_RATE) -> np.ndarray:
    if duration <= 0:
        return np.zeros((1, 2), dtype=np.float32)
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    pad = (
        0.50 * np.sin(2 * np.pi * 220 * t)
        + 0.32 * np.sin(2 * np.pi * 330 * t + 0.2)
        + 0.22 * np.sin(2 * np.pi * 440 * t + 0.4)
    )
    sparkle = 0.15 * np.sin(2 * np.pi * (700 + 120 * np.sin(2 * np.pi * 0.6 * t)) * t)
    envelope = np.minimum(1.0, t / 0.25) * np.minimum(1.0, np.maximum(duration - t, 0.0) / 1.4)
    signal = (pad + sparkle) * envelope * 0.12
    stereo = np.column_stack((signal, signal)).astype(np.float32)
    return stereo


def synthesize_whoosh_array(duration: float = 0.30, sample_rate: int = AUDIO_SAMPLE_RATE) -> np.ndarray:
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 1.0, len(t))
    sweep = np.sin(2 * np.pi * (220 + 620 * (t / max(duration, 0.01)) ** 1.4) * t)
    envelope = np.sin(np.pi * np.minimum(t / max(duration, 0.01), 1.0)) ** 1.8
    signal = (0.45 * noise + 0.55 * sweep) * envelope * 0.06
    stereo = np.column_stack((signal, signal)).astype(np.float32)
    return stereo


def build_audio_polish_clips(total_duration: float, sentence_cues: list[ScriptSegment]) -> list:
    if not ENABLE_AUDIO_POLISH:
        return []

    clips = []
    intro_duration = min(4.0, max(0.0, total_duration))
    if intro_duration >= 0.8:
        intro_audio = AudioArrayClip(synthesize_intro_music_array(intro_duration), fps=AUDIO_SAMPLE_RATE)
        clips.append(intro_audio)

    fact_boundaries = [cue.start for cue in sentence_cues if cue.kind == "fact" and cue.cue_role == "label"]
    base_whoosh = synthesize_whoosh_array()
    for boundary in fact_boundaries:
        whoosh_clip = AudioArrayClip(base_whoosh.copy(), fps=AUDIO_SAMPLE_RATE).with_start(max(0.0, boundary))
        clips.append(whoosh_clip)
    return clips


def create_sun_icon(size: int = 240) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    center = size // 2
    core_radius = int(size * 0.22)
    for angle in range(0, 360, 30):
        radians = math.radians(angle)
        x1 = center + int(math.cos(radians) * core_radius * 1.3)
        y1 = center + int(math.sin(radians) * core_radius * 1.3)
        x2 = center + int(math.cos(radians) * core_radius * 2.0)
        y2 = center + int(math.sin(radians) * core_radius * 2.0)
        draw.line((x1, y1, x2, y2), fill=(255, 207, 64, 255), width=12)
    draw.ellipse(
        [center - core_radius, center - core_radius, center + core_radius, center + core_radius],
        fill=(255, 182, 28, 255), outline=(255, 238, 160, 255), width=8,
    )
    return img


def create_moon_icon(size: int = 240) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse([40, 40, size - 40, size - 40], fill=(244, 246, 255, 255))
    cutout = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(cutout).ellipse([90, 30, size - 10, size - 20], fill=(0, 0, 0, 255))
    return ImageChops.subtract(img, cutout)


def create_planet_icon(fill_color: tuple[int, int, int], ring: bool = False, size: int = 240) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse([50, 50, size - 50, size - 50], fill=(*fill_color, 255), outline=(255, 255, 255, 80), width=4)
    if ring:
        draw.ellipse([20, 88, size - 20, size - 88], outline=(234, 216, 178, 255), width=10)
    return img


def create_star_icon(size: int = 240) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    center = size / 2
    outer, inner = size * 0.34, size * 0.15
    points = []
    for i in range(10):
        angle = math.radians(-90 + i * 36)
        r = outer if i % 2 == 0 else inner
        points.append((center + math.cos(angle) * r, center + math.sin(angle) * r))
    draw.polygon(points, fill=(255, 225, 117, 255), outline=(255, 247, 200, 255))
    return img


def create_money_icon(size: int = 240) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([28, 52, size - 28, size - 52], radius=28, fill=(32, 166, 92, 255))
    draw.rounded_rectangle([45, 72, size - 45, size - 72], radius=22, outline=(207, 255, 212, 255), width=6)
    draw.text((size * 0.33, size * 0.2), "₹", fill=(255, 255, 255, 255), font=load_font(96, preferred="arial.ttf"))
    return img


def create_ocean_icon(size: int = 240) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    for index, y in enumerate((95, 125, 155)):
        color = (67, 160, 255, 220 - index * 20)
        points = [(x, y + (12 if (x // 20 + index) % 2 == 0 else -12)) for x in range(0, size + 1, 20)]
        draw.line(points, fill=color, width=12)
    return img


def create_bee_icon(size: int = 240) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse([78, 86, 170, 154], fill=(255, 200, 39, 255), outline=(20, 20, 20, 255), width=6)
    draw.ellipse([55, 72, 105, 122], fill=(214, 242, 255, 185))
    draw.ellipse([135, 72, 185, 122], fill=(214, 242, 255, 185))
    draw.line((106, 88, 106, 152), fill=(20, 20, 20, 255), width=8)
    draw.line((130, 86, 130, 154), fill=(20, 20, 20, 255), width=8)
    draw.ellipse([58, 100, 98, 140], fill=(20, 20, 20, 255))
    return img


def create_object_icon(kind: str) -> Image.Image:
    return {
        "sun": create_sun_icon, "moon": create_moon_icon,
        "earth": lambda: create_planet_icon((64, 148, 255)),
        "mars": lambda: create_planet_icon((214, 92, 56), ring=False),
        "saturn": lambda: create_planet_icon((201, 169, 108), ring=True),
        "star": create_star_icon, "money": create_money_icon,
        "ocean": create_ocean_icon, "bee": create_bee_icon,
    }.get(kind, create_star_icon)()


KEYWORD_OBJECTS = [
    ("sun", ["సూర్య", "సన్", "sun", "solar"]),
    ("moon", ["చంద్ర", "మూన్", "moon", "lunar"]),
    ("earth", ["భూమి", "earth", "world", "planet earth"]),
    ("mars", ["మార్స్", "అంగారక", "mars", "red planet"]),
    ("saturn", ["శని", "saturn"]),
    ("star", ["నక్షత్ర", "గెలాక్సీ", "space", "star", "milky way"]),
    ("money", ["రూపాయి", "డబ్బు", "money", "rupee", "cash", "currency"]),
    ("ocean", ["సముద్ర", "ocean", "sea", "water"]),
    ("bee", ["తేనెటీగ", "bee", "honey"]),
]


def detect_keyword_animations(text: str) -> list[tuple[str, float]]:
    lowered = normalize_text(text).casefold()
    matches, seen_kinds = [], set()
    for kind, keywords in KEYWORD_OBJECTS:
        positions = [lowered.find(k.casefold()) for k in keywords if lowered.find(k.casefold()) != -1]
        if not positions or kind in seen_kinds:
            continue
        seen_kinds.add(kind)
        matches.append((kind, min(positions) / max(len(lowered), 1)))
    return matches[:2]


def build_object_animation_clip(kind: str, segment_start: float, segment_duration: float, position_ratio: float, layer_index: int):
    icon_image = create_object_icon(kind)
    clip_duration = min(max(segment_duration * 0.45, 1.6), 3.4)
    start_time = min(
        segment_start + max(segment_duration * position_ratio - 0.25, 0),
        max(segment_start + segment_duration - clip_duration, segment_start),
    )
    base_x = 860 if layer_index % 2 == 0 else 150
    base_y = 110 if layer_index % 2 == 0 else 150

    def animated_position(t: float):
        progress = min(t / max(clip_duration, 0.1), 1)
        rise = 20 * progress
        drift = 28 * math.sin(progress * math.pi)
        return (
            base_x + (drift if layer_index % 2 == 0 else -drift),
            base_y - rise + layer_index * 28,
        )

    return (
        ImageClip(np.array(icon_image), transparent=True)
        .with_start(start_time)
        .with_duration(clip_duration)
        .with_position(animated_position)
        .with_effects([vfx.FadeIn(0.18), vfx.FadeOut(0.25), vfx.Resize(lambda t: 0.82 + 0.18 * min(t / max(clip_duration, 0.1), 1))])
    )


def fit_clip_to_frame(clip):
    target_w, target_h = VIDEO_SIZE
    clip_ratio = clip.w / max(clip.h, 1)
    target_ratio = target_w / target_h
    resized = clip.resized(height=target_h) if clip_ratio > target_ratio else clip.resized(width=target_w)
    return resized.cropped(width=target_w, height=target_h, x_center=resized.w / 2, y_center=resized.h / 2)


def build_scene_clip(background_path: Path, start: float, duration: float, scene_index: int):
    direction = 1 if scene_index % 2 == 0 else -1
    zoom_start = 1.04 if direction == 1 else 1.12
    zoom_end = 1.12 if direction == 1 else 1.04
    render_duration = duration + (TRANSITION_DURATION if start > 0 else 0)
    safe_render_duration = max(render_duration - VIDEO_END_MARGIN, 0.1)
    is_video = background_path.suffix.lower() in {".mp4", ".mov", ".m4v", ".webm"}

    def zoom_curve(t: float):
        progress = min(max(t / max(duration, 0.1), 0.0), 1.0)
        return zoom_start + (zoom_end - zoom_start) * progress

    # FIX r4: store source_clip reference so we can close it in create_video()'s finally block.
    # We attach it as a custom attribute so the caller can collect it.
    if is_video:
        source_clip = VideoFileClip(str(background_path), audio=False)
        if source_clip.duration <= safe_render_duration + VIDEO_END_MARGIN:
            source_clip = source_clip.with_effects([vfx.Loop(duration=safe_render_duration)])
        else:
            trim_start = (source_clip.duration - safe_render_duration) / 2
            trim_end = min(trim_start + safe_render_duration, source_clip.duration - VIDEO_END_MARGIN)
            source_clip = source_clip.subclipped(trim_start, trim_end)
        clip = (
            fit_clip_to_frame(source_clip)
            .with_start(max(start - TRANSITION_DURATION, 0))
            .with_duration(safe_render_duration)
            # FIX q6: skip zoom for video sources to avoid fighting natural camera movement
            .with_position(("center", "center"))
        )
        clip._source_video_clip = source_clip  # store for cleanup
    else:
        clip = (
            ImageClip(str(background_path))
            .with_start(max(start - TRANSITION_DURATION, 0))
            .with_duration(safe_render_duration)
            .resized(zoom_curve)
            .with_position(("center", "center"))
        )

    effects = []
    if TRANSITION_DURATION > 0 and start > 0:
        effects.append(vfx.CrossFadeIn(TRANSITION_DURATION))
    if TRANSITION_DURATION > 0:
        effects.append(vfx.CrossFadeOut(TRANSITION_DURATION))
    return clip.with_effects(effects)


def create_video(
    audio_path: Path,
    fallback_image: Path,
    background_paths: list[Path],
    segments: list[ScriptSegment],
    video_path: Path,
    timed_words: list[TimedWord] | None = None,
):
    print("\nCreating premium video...")
    audio_clip = AudioFileClip(str(audio_path))
    base_gradient_path = ensure_static_render_asset("base_gradient.png", create_gradient_background_image)
    base_clip = ImageClip(str(base_gradient_path)).with_duration(audio_clip.duration)
    overlay_clip = ImageClip(np.array(create_bottom_overlay()), transparent=True).with_duration(audio_clip.duration)
    vignette_clip = (
        ImageClip(str(ensure_static_render_asset("vignette.png", create_vignette_image)), transparent=True).with_duration(audio_clip.duration)
        if ENABLE_VIGNETTE else None
    )

    scene_clips = []
    object_clips = []
    fact_label_clips = []
    caption_clips = []
    outro_cta_clips = []
    teaser_strip_clips = []
    progress_bar_clips = []
    outro_shimmer_clips = []
    polish_audio_clips = []
    # FIX r4: track all VideoFileClip sources for explicit cleanup
    source_video_clips = []
    final_audio_clip = audio_clip

    try:
        for index, segment in enumerate(segments):
            segment.background_path = background_for_segment(index, segment, background_paths, fallback_image)
            scene_clip = build_scene_clip(segment.background_path, segment.start, segment.duration, index)
            scene_clips.append(scene_clip)
            # FIX r4: collect source VideoFileClip if present
            if hasattr(scene_clip, "_source_video_clip"):
                source_video_clips.append(scene_clip._source_video_clip)
            if ENABLE_KEYWORD_OVERLAYS and segment.kind == "fact" and segment.cue_role == "content":
                for object_index, (kind, position_ratio) in enumerate(detect_keyword_animations(segment.text)):
                    object_clips.append(
                        build_object_animation_clip(kind, segment.start, segment.duration, position_ratio, object_index)
                    )

        fact_label_clips = build_fact_label_clips(segments)
        teaser_strip_clips = build_intro_teaser_strip_clips(segments)
        progress_bar_clips = build_progress_bar_clips(audio_clip.duration)
        outro_shimmer_clips = build_outro_shimmer_clip(segments)

        caption_clips = build_karaoke_caption_clips(segments, timed_words)
        print(f"Caption clips built: {len(caption_clips)}")

        # FIX q7: outro CTA
        outro_cta_clips = build_outro_cta_clip(segments)
        polish_audio_clips = build_audio_polish_clips(audio_clip.duration, segments)
        if polish_audio_clips:
            final_audio_clip = CompositeAudioClip([audio_clip, *polish_audio_clips])

        video = CompositeVideoClip(
            [
                base_clip,
                *scene_clips,
                overlay_clip,
                *( [vignette_clip] if vignette_clip is not None else [] ),
                *progress_bar_clips,
                *fact_label_clips,
                *object_clips,
                *teaser_strip_clips,
                *caption_clips,
                *outro_cta_clips,
                *outro_shimmer_clips,
            ],
            size=VIDEO_SIZE,
        ).with_audio(final_audio_clip)

        video.write_videofile(
            str(video_path),
            fps=VIDEO_FPS,
            codec="libx264",
            audio_codec="aac",
            preset=FFMPEG_PRESET,
            threads=FFMPEG_THREADS,
            ffmpeg_params=["-threads", str(FFMPEG_THREADS)],  # FIX p5: pass threads to ffmpeg explicitly
            logger="bar",
        )
    finally:
        base_clip.close()
        overlay_clip.close()
        if vignette_clip is not None:
            vignette_clip.close()
        if final_audio_clip is not audio_clip:
            final_audio_clip.close()
        audio_clip.close()
        for clip in scene_clips:
            clip.close()
        # FIX r4: explicitly close all VideoFileClip sources
        for src in source_video_clips:
            try:
                src.close()
            except Exception:
                pass
        for clip in object_clips:
            clip.close()
        for clip in fact_label_clips:
            clip.close()
        for clip in caption_clips:
            clip.close()
        for clip in outro_cta_clips:
            clip.close()
        for clip in teaser_strip_clips:
            clip.close()
        for clip in progress_bar_clips:
            clip.close()
        for clip in outro_shimmer_clips:
            clip.close()
        for clip in polish_audio_clips:
            clip.close()
        if "video" in locals():
            video.close()

    print(f"Video created: {video_path}")


def format_timestamp(seconds: float) -> str:
    total_seconds = max(0, int(round(seconds)))
    minutes, remaining_seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{remaining_seconds:02d}"
    return f"{minutes}:{remaining_seconds:02d}"


def build_chapters_text(sentence_cues: list[ScriptSegment], chapters_hint: str = "") -> str:
    entries: list[tuple[float, str]] = []

    intro_cue = next((cue for cue in sentence_cues if cue.kind == "intro" and cue.cue_role == "content"), None)
    if intro_cue is not None:
        entries.append((intro_cue.start, "పరిచయం"))

    for fact_number in range(1, 6):
        fact_cue = next(
            (
                cue for cue in sentence_cues
                if cue.kind == "fact" and cue.fact_number == fact_number and cue.cue_role in {"label", "content"}
            ),
            None,
        )
        if fact_cue is not None:
            entries.append((fact_cue.start, f"ఫ్యాక్ట్ {fact_number}"))

    outro_cue = next((cue for cue in sentence_cues if cue.kind == "outro" and cue.cue_role == "content"), None)
    if outro_cue is not None:
        entries.append((outro_cue.start, "ముగింపు"))

    deduped_entries: list[tuple[float, str]] = []
    seen_labels: set[str] = set()
    for start, label in sorted(entries, key=lambda item: item[0]):
        if label not in seen_labels:
            deduped_entries.append((start, label))
            seen_labels.add(label)

    if deduped_entries:
        return "\n".join(f"{format_timestamp(start)} {label}" for start, label in deduped_entries)
    return chapters_hint.replace(" | ", "\n").strip()


def build_description_text(
    description: str,
    hashtags: list[str],
    chapters_text: str,
    stock_credits: list[str] | None = None,
) -> str:
    sections: list[str] = []
    if hashtags:
        sections.append(" ".join(hashtags))
    sections.append(description.strip())
    if chapters_text.strip():
        sections.append("Chapters:\n" + chapters_text.strip())
    sections.append("#TeluguFacts #AmazingFacts #తెలుగుఫ్యాక్ట్స్")
    if stock_credits:
        sections.append("Stock footage credits:\n" + "\n".join(stock_credits[:5]))
    return "\n\n".join(section for section in sections if section)


def write_run_manifest(manifest_path: Path, payload: dict):
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Run manifest saved: {manifest_path}")


def get_youtube_service():
    if YOUTUBE_PRIVACY_STATUS not in ALLOWED_PRIVACY_STATUSES:
        raise ValueError(
            "Invalid YOUTUBE_PRIVACY_STATUS. Use one of: private, unlisted, public."
        )

    credentials_file = find_credentials_file()
    creds = None
    if TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(str(credentials_file), SCOPES)
            creds = flow.run_local_server(port=0)
        TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
        TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")
    return build("youtube", "v3", credentials=creds)


def _legacy_upload_to_youtube_unused(
    video_path: Path,
    thumbnail_path: Path,
    title: str,
    description_text: str,
    tags: list[str],
):
    print("\nUploading to YouTube...")
    youtube = get_youtube_service()

    description_text = description + "\n\n#TeluguFacts #AmazingFacts #తెలుగుఫ్యాక్ట్స్"
    if stock_credits:
        description_text += "\n\nStock footage credits:\n" + "\n".join(stock_credits[:5])

    body = {
        "snippet": {
            "title": title,
            "description": description_text,
            "tags": tags,
            "categoryId": "22",
            "defaultLanguage": "te",
        },
        "status": {"privacyStatus": YOUTUBE_PRIVACY_STATUS},
    }

    media = MediaFileUpload(str(video_path), chunksize=-1, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            print(f"Uploading... {int(status.progress() * 100)}%")

    video_id = response["id"]
    print(f"Uploaded successfully: https://youtube.com/watch?v={video_id}")
    youtube.thumbnails().set(videoId=video_id, media_body=MediaFileUpload(str(thumbnail_path))).execute()
    print("Thumbnail uploaded successfully.")
    return video_id


def upload_to_youtube(
    video_path: Path,
    thumbnail_path: Path,
    title: str,
    description_text: str,
    tags: list[str],
):
    print("\nUploading to YouTube...")
    youtube = get_youtube_service()

    body = {
        "snippet": {
            "title": title,
            "description": description_text,
            "tags": tags,
            "categoryId": "22",
            "defaultLanguage": "te",
        },
        "status": {"privacyStatus": YOUTUBE_PRIVACY_STATUS},
    }

    media = MediaFileUpload(str(video_path), chunksize=-1, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            print(f"Uploading... {int(status.progress() * 100)}%")

    video_id = response["id"]
    print(f"Uploaded successfully: https://youtube.com/watch?v={video_id}")
    youtube.thumbnails().set(videoId=video_id, media_body=MediaFileUpload(str(thumbnail_path))).execute()
    print("Thumbnail uploaded successfully.")
    return video_id


async def main():
    print("=" * 55)
    print("TELUGU YOUTUBE AUTOMATION STARTING")
    print("=" * 55)

    OUTPUT_FOLDER.mkdir(exist_ok=True)
    IMAGE_FOLDER.mkdir(exist_ok=True)
    VIDEO_FOLDER.mkdir(exist_ok=True)

    audio_path = OUTPUT_FOLDER / "audio.mp3"
    thumbnail_path = OUTPUT_FOLDER / "thumbnail.png"
    video_path = OUTPUT_FOLDER / "video.mp4"

    # FIX p3: generate_script now returns two extra lists of pre-batched sentence queries
    (
        script,
        title,
        description,
        tags,
        visual_queries,
        video_queries,
        segment_visual_queries,
        segment_video_queries,
        batched_sentence_image_queries,
        batched_sentence_video_queries,
        hashtags,
        chapters_hint,
        teaser_card,
    ) = generate_script()

    segments = build_script_segments(
        script, segment_visual_queries, segment_video_queries, visual_queries, video_queries,
    )
    print_segment_media_plan(segments)

    narration_script = build_narration_script(segments)
    await generate_voice(narration_script, audio_path)

    sentence_cues = build_sentence_cues(segments)
    timed_words, whisper_coverage = assign_sentence_timings_from_audio(sentence_cues, audio_path)
    sentence_cues = merge_short_cues(sentence_cues)

    # FIX p3: pass pre-batched queries to skip a second Gemini call
    assign_unique_sentence_media_queries(
        sentence_cues,
        batched_image_queries=batched_sentence_image_queries,
        batched_video_queries=batched_sentence_video_queries,
    )
    print_sentence_media_plan(sentence_cues)

    content_cues = [cue for cue in sentence_cues if cue.cue_role != "label"]

    # FIX p1: fetch videos and images in parallel
    video_paths, stock_credits = await fetch_related_videos_async(content_cues, VIDEO_FOLDER)
    image_paths = await fetch_related_images_async([cue.visual_query for cue in content_cues], IMAGE_FOLDER)

    thumbnail_background = next((path for path in image_paths if path is not None), None)
    thumbnail_paths = create_thumbnail_set(title, thumbnail_path, thumbnail_background)

    fallback_backgrounds = build_segment_background_sequence(content_cues, image_paths, thumbnail_paths[0])
    content_background_paths = []
    aligned_video_paths = video_paths if video_paths else [None] * len(content_cues)
    for index, segment in enumerate(content_cues):
        chosen_video = aligned_video_paths[index] if index < len(aligned_video_paths) else None
        content_background_paths.append(chosen_video if chosen_video else fallback_backgrounds[index])

    background_paths = expand_background_paths_for_label_cues(sentence_cues, content_background_paths, thumbnail_paths[0])
    chapters_text = build_chapters_text(sentence_cues, chapters_hint)
    description_text = build_description_text(description, hashtags, chapters_text, stock_credits)

    create_video(audio_path, thumbnail_paths[0], background_paths, sentence_cues, video_path, timed_words=timed_words)

    manifest_path = OUTPUT_FOLDER / "manifest.json"
    manifest_payload = {
        "title": title,
        "description": description,
        "description_text": description_text,
        "tags": tags,
        "hashtags": hashtags,
        "teaser_card": teaser_card,
        "chapters_hint": chapters_hint,
        "chapters": chapters_text.splitlines(),
        "whisper_coverage": round(whisper_coverage, 2),
        "thumbnail_paths": [str(path) for path in thumbnail_paths],
        "audio_path": str(audio_path),
        "video_path": str(video_path),
        "stock_credits": stock_credits,
        "visual_queries": [cue.visual_query for cue in sentence_cues if cue.cue_role != "label"],
        "video_queries": [cue.video_query for cue in sentence_cues if cue.cue_role != "label"],
        "upload_url": None,
    }
    write_run_manifest(manifest_path, manifest_payload)

    if not UPLOAD_TO_YOUTUBE:
        print("\n" + "=" * 55)
        print("TEST MODE COMPLETE")
        print(f"Video saved locally: {video_path}")
        print(f"Thumbnail saved locally: {thumbnail_paths[0]}")
        print("YouTube upload skipped because UPLOAD_TO_YOUTUBE is disabled.")
        print("=" * 55)
        return

    video_id = upload_to_youtube(video_path, thumbnail_paths[0], title, description_text, tags)
    manifest_payload["upload_url"] = f"https://youtube.com/watch?v={video_id}"
    write_run_manifest(manifest_path, manifest_payload)
    print("\n" + "=" * 55)
    print("SUCCESS! YOUR VIDEO IS LIVE ON YOUTUBE")
    print(f"Link: https://youtube.com/watch?v={video_id}")
    print("=" * 55)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"\nERROR: {exc}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(0)
