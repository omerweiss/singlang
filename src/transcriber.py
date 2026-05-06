"""
Speech transcription with word-level timestamps.

Engines:
  whisper  — local OpenAI Whisper model (default)
  gemini   — Google Gemini API (better Hebrew accuracy, needs GOOGLE_API_KEY)
"""
import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from typing import List


@dataclass
class WordTiming:
    word: str
    start: float   # seconds
    end: float     # seconds


# ── Audio extraction ──────────────────────────────────────────────────────────

def extract_audio(video_path: str) -> str:
    """Extract mono 16 kHz WAV to a temp file. Returns its path."""
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        tmp.name,
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed:\n{result.stderr.decode()}\n"
            "Install with: brew install ffmpeg"
        )
    return tmp.name


def _video_duration(video_path: str) -> float:
    """Return video duration in seconds via ffprobe."""
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", video_path,
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode == 0:
        info = json.loads(result.stdout)
        return float(info.get("format", {}).get("duration", 0))
    return 0.0


# ── Whisper ───────────────────────────────────────────────────────────────────

def _transcribe_whisper(video_path: str, model_size: str, language: str) -> List[WordTiming]:
    import whisper

    print(f"[transcriber] Whisper model='{model_size}' lang='{language}' …")
    model = whisper.load_model(model_size)
    audio_path = extract_audio(video_path)
    try:
        opts = dict(word_timestamps=True, verbose=False)
        if language != "auto":
            opts["language"] = language
        result = model.transcribe(audio_path, **opts)
    finally:
        os.unlink(audio_path)

    timings: List[WordTiming] = []
    for seg in result.get("segments", []):
        for w in seg.get("words", []):
            word = w["word"].strip()
            if word:
                timings.append(WordTiming(word=word, start=w["start"], end=w["end"]))
    return timings


# ── Gemini ────────────────────────────────────────────────────────────────────

def _transcribe_gemini(video_path: str, language: str) -> List[WordTiming]:
    """
    Transcribe using Gemini 1.5 Flash — excellent Hebrew accuracy.
    Returns segment-level timings (not word-level), which is fine for our use-case
    since the sign schedule maps per-word anyway.
    Requires GOOGLE_API_KEY environment variable.
    """
    from google import genai

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set.\n"
            "Get a free key at https://aistudio.google.com/app/apikey\n"
            "Then: export GOOGLE_API_KEY=your_key"
        )

    client = genai.Client(api_key=api_key)

    print("[transcriber] Uploading audio to Gemini …")
    audio_path = extract_audio(video_path)
    duration   = _video_duration(video_path)

    try:
        audio_file = client.files.upload(file=audio_path)

        lang_hint = (
            f"The spoken language is {'Hebrew' if language == 'he' else language}."
            if language != "auto" else
            "Detect the spoken language automatically."
        )

        prompt = f"""Transcribe the following audio completely and accurately.
{lang_hint}

Return a JSON array of spoken SEGMENTS (short phrases or sentences), each with:
  "text"  — the spoken text (original language/script)
  "start" — start time in seconds
  "end"   — end time in seconds

Example: [{{"text": "שלום, מה שלומך", "start": 0.2, "end": 1.8}}, ...]

Rules:
- Capture ALL spoken content, nothing omitted
- Segments should be short (2–8 words each)
- Timestamps are relative to audio start
- Return ONLY the JSON array — no markdown fences, no extra text

Audio duration ≈ {duration:.1f} seconds."""

        from google.genai import types as gtypes
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[audio_file, prompt],
            config=gtypes.GenerateContentConfig(
                max_output_tokens=8192,
                temperature=0.0,
            ),
        )
        raw = response.text.strip()

    finally:
        os.unlink(audio_path)
        try:
            client.files.delete(name=audio_file.name)
        except Exception:
            pass

    # Strip markdown code fences if present
    raw = re.sub(r"^```[a-z]*\n?", "", raw)
    raw = re.sub(r"\n?```$", "", raw)
    raw = raw.strip()

    # Parse — handle truncation gracefully by closing the array if needed
    raw = raw.strip()
    if not raw.endswith("]"):
        # Truncated: drop the last (incomplete) entry and close the array
        last_comma = raw.rfind(",")
        if last_comma > 0:
            raw = raw[:last_comma] + "]"
        elif not raw.endswith("]"):
            raw = raw + "]"

    try:
        items = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\[.*\]", raw, re.DOTALL)
        if m:
            items = json.loads(m.group())
        else:
            raise RuntimeError(f"Could not parse Gemini response as JSON:\n{raw[:400]}")

    # Each item may be a segment {"text":..., "start":..., "end":...}
    # or a word {"word":..., "start":..., "end":...}
    timings: List[WordTiming] = []
    for item in items:
        start = float(item.get("start", 0))
        end   = float(item.get("end",   start + 0.5))
        text  = str(item.get("text", item.get("word", ""))).strip()
        if not text:
            continue

        # Split segment into individual words, distributing time uniformly
        words = text.split()
        if not words:
            continue
        seg_dur   = max(0.01, end - start)
        word_dur  = seg_dur / len(words)
        for i, w in enumerate(words):
            w = re.sub(r"[^\w֐-׿]+$", "", w)   # strip trailing punctuation
            w = re.sub(r"^[^\w֐-׿]+", "", w)   # strip leading punctuation
            if w:
                timings.append(WordTiming(
                    word=w,
                    start=start + i * word_dur,
                    end=start + (i + 1) * word_dur,
                ))

    print(f"[transcriber] Gemini: {len(timings)} words across {len(items)} segments.")
    return timings


# ── Public entry point ────────────────────────────────────────────────────────

def transcribe(
    video_path: str,
    engine: str = "whisper",      # "whisper" | "gemini"
    model_size: str = "base",     # Whisper model size
    language: str = "auto",       # "he", "en", "auto"
) -> List[WordTiming]:
    """Transcribe speech from a video file."""
    if engine == "gemini":
        return _transcribe_gemini(video_path, language)
    else:
        return _transcribe_whisper(video_path, model_size, language)
