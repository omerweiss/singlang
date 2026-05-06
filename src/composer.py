"""
Composites real ISL signer video clips onto the original video.

Key design decisions:
- Each sign plays its FULL natural clip duration (not just the spoken word window).
  Signs are queued; each starts when the previous finishes (or at the spoken word
  timestamp, whichever is later).  This way a 3-second sign clip is never truncated.
- Between signs, the last frame of the previous clip is frozen — the signer is
  always visible, never replaced by a dark blank panel.
- Portrait videos (height > width) get a larger proportional overlay; landscape
  videos get a side-by-side right panel.
- Smooth 6-frame crossfade between consecutive signs.
"""
from __future__ import annotations

import subprocess
import tempfile
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from .isl_dictionary import ISLDictionary
from .sign_fetcher import fetch_sign
from .transcriber import WordTiming

# ── Colours ───────────────────────────────────────────────────────────────────
BG_COLOR    = (20, 20, 20)
ACCENT_COL  = (60, 180, 255)
TEXT_COLOR  = (255, 255, 255)
MISSING_COL = (60, 60, 60)
BORDER_COL  = (80, 80, 80)

PANEL_W_BASE = 400   # used for the right-panel layout

# Hebrew fonts bundled on macOS
_HEBREW_FONTS = [
    "/System/Library/Fonts/SFHebrew.ttf",
    "/System/Library/Fonts/SFHebrewRounded.ttf",
    "/System/Library/Fonts/ArialHB.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
]


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for p in _HEBREW_FONTS:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


def _render_label(text: str, width: int, height: int,
                  color=ACCENT_COL, bg=BG_COLOR) -> np.ndarray:
    """Render Hebrew RTL text label → numpy BGR image."""
    try:
        from bidi.algorithm import get_display
        text = get_display(text)
    except ImportError:
        pass
    img  = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)
    font = _load_font(max(16, height - 10))
    bb   = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    draw.text((max(4, (width - tw) // 2), (height - th) // 2),
              text, font=font, fill=color)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


# ── Sign video loading ────────────────────────────────────────────────────────

class SignClip:
    """A single ISL sign clip, pre-loaded as an array of resized frames."""
    __slots__ = ("word", "frames", "fps")

    def __init__(self, word: str, frames: np.ndarray, fps: float):
        self.word   = word
        self.frames = frames   # (N, H, W, 3) uint8
        self.fps    = fps

    @property
    def duration(self) -> float:
        return len(self.frames) / self.fps

    def frame_at(self, t: float) -> np.ndarray:
        """Return the frame at time t seconds within this clip (clamped to last)."""
        idx = min(int(t * self.fps), len(self.frames) - 1)
        return self.frames[idx]

    @property
    def last_frame(self) -> np.ndarray:
        return self.frames[-1]

    @property
    def first_frame(self) -> np.ndarray:
        return self.frames[0]


def _load_clip(sign_id: int, path: Path, pw: int, ph: int) -> Optional[SignClip]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ret, f = cap.read()
        if not ret:
            break
        frames.append(cv2.resize(f, (pw, ph), interpolation=cv2.INTER_AREA))
    cap.release()
    if not frames:
        return None
    return SignClip(word="", frames=np.stack(frames), fps=fps)


# ── Schedule building ─────────────────────────────────────────────────────────

def _build_playback_schedule(
    signed_timings: List[WordTiming],
    sign_clips: Dict[int, Optional[SignClip]],
    dictionary: ISLDictionary,
) -> List[Tuple[float, float, str, Optional[SignClip]]]:
    """
    Build a non-overlapping playback schedule where each sign clip plays its
    full natural duration.  The sign starts at max(spoken_word_start, prev_end).

    Returns [(play_start, play_end, word, clip_or_None), ...]
    """
    raw = []
    for wt in signed_timings:
        ids     = dictionary.lookup(wt.word)
        sign_id = ids[0] if ids else 0
        clip    = sign_clips.get(sign_id) if sign_id else None
        raw.append((wt.start, wt.end, wt.word, sign_id, clip))

    schedule = []
    prev_end = 0.0
    for spoken_start, spoken_end, word, sign_id, clip in raw:
        play_start = max(spoken_start, prev_end)
        if clip is not None:
            play_end = play_start + clip.duration
        else:
            # placeholder: show for the spoken duration, at least 0.8 s
            play_end = play_start + max(spoken_end - spoken_start, 0.8)
        schedule.append((play_start, play_end, word, clip))
        prev_end = play_end

    return schedule


# ── Panel rendering ───────────────────────────────────────────────────────────

LABEL_H   = 44    # px strip at bottom of panel for word label
FADE_FRAMES = 6   # crossfade length in frames

def _build_panel(
    video_frame: np.ndarray,   # the signer video frame (already pw × video_h)
    word: str,
    pw: int,
    ph: int,
) -> np.ndarray:
    label_h = LABEL_H
    video_h = ph - label_h
    panel   = np.empty((ph, pw, 3), dtype=np.uint8)
    panel[:video_h] = cv2.resize(video_frame, (pw, video_h), interpolation=cv2.INTER_AREA)
    panel[video_h:] = _render_label(word, pw, label_h)
    cv2.line(panel, (0, video_h), (pw, video_h), BORDER_COL, 1)
    return panel


# ── Main compose function ─────────────────────────────────────────────────────

def compose(
    input_path: str,
    output_path: str,
    signed_timings: List[WordTiming],
    dictionary: ISLDictionary,
    layout: str = "right",
) -> None:
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    is_portrait = height > width

    # ── Panel geometry ────────────────────────────────────────────────────────
    if layout == "right":
        pw    = PANEL_W_BASE
        ph    = height
        out_w = width + pw
        out_h = height
    else:
        # overlay: scale panel to a meaningful fraction of the video
        if is_portrait:
            # ~38 % of width so the signer is clearly visible
            pw = int(width * 0.38)
        else:
            pw = int(width * 0.28)
        # maintain the panel's native aspect ratio (300 × 320 → ~0.94)
        ph = int(pw * (320 / 300))
        out_w = width
        out_h = height

    # ── Download sign clips ───────────────────────────────────────────────────
    print("[composer] Fetching sign videos …")
    needed_ids: Dict[int, str] = {}
    for wt in signed_timings:
        ids = dictionary.lookup(wt.word)
        if ids:
            needed_ids.setdefault(ids[0], wt.word)

    sign_clips: Dict[int, Optional[SignClip]] = {}
    for sign_id, word in needed_ids.items():
        url  = dictionary.video_url(sign_id)
        path = fetch_sign(sign_id, url)
        if path:
            clip = _load_clip(sign_id, path, pw, ph - LABEL_H)
            if clip:
                clip.word = word
                sign_clips[sign_id] = clip
                print(f"  [{word}] {len(clip.frames)} frames @ {clip.fps:.0f}fps "
                      f"({clip.duration:.1f}s)")
            else:
                sign_clips[sign_id] = None
                print(f"  [{word}] sign {sign_id}: empty clip")
        else:
            sign_clips[sign_id] = None
            print(f"  [{word}] sign {sign_id}: download failed → placeholder")

    schedule = _build_playback_schedule(signed_timings, sign_clips, dictionary)
    print(f"[composer] Schedule: {len(schedule)} signs over "
          f"{schedule[-1][1] if schedule else 0:.1f}s")

    # ── Write frames ──────────────────────────────────────────────────────────
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (out_w, out_h))
    print(f"[composer] Writing {total} frames → {output_path}")

    # Overlay position (bottom-left for portrait to avoid subtitle conflicts,
    # bottom-right for landscape)
    if layout == "overlay":
        margin = 10
        if is_portrait:
            ox = margin
            oy = out_h - ph - margin
        else:
            ox = out_w - pw - margin
            oy = out_h - ph - margin

    # ── Frame-level state ─────────────────────────────────────────────────────
    frozen_frame: Optional[np.ndarray] = None   # last rendered sign frame
    frozen_word:  str                  = ""
    prev_panel:   Optional[np.ndarray] = None   # for crossfade
    fade_counter: int                  = 0       # >0 means mid-fade

    def _find_sign(t: float):
        for t0, t1, word, clip in schedule:
            if t0 <= t < t1:
                return t0, t1, word, clip
        return None, None, "", None

    frame_idx = 0
    with tqdm(total=total, unit="frame") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t = frame_idx / fps
            t0, t1, word, clip = _find_sign(t)

            if t0 is not None:
                # Active sign — pick frame from clip
                t_in_clip = t - t0
                if clip is not None:
                    vf = clip.frame_at(t_in_clip)
                else:
                    # Placeholder: grey with word text
                    vf = np.full((ph - LABEL_H, pw, 3), MISSING_COL, dtype=np.uint8)
                    lbl = _render_label(word, pw, 60, color=TEXT_COLOR, bg=MISSING_COL)
                    cy  = (ph - LABEL_H - 60) // 2
                    vf[cy:cy + 60] = lbl

                panel = _build_panel(vf, word, pw, ph)

                # Crossfade on sign change
                if prev_panel is not None and fade_counter == 0 and word != frozen_word:
                    fade_counter = FADE_FRAMES
                if fade_counter > 0 and prev_panel is not None:
                    alpha  = 1.0 - fade_counter / FADE_FRAMES
                    panel  = cv2.addWeighted(prev_panel, 1 - alpha, panel, alpha, 0)
                    fade_counter -= 1

                frozen_frame = vf.copy()
                frozen_word  = word
                prev_panel   = panel.copy()

            else:
                # Between signs — freeze last frame
                if frozen_frame is not None:
                    panel = _build_panel(frozen_frame, frozen_word, pw, ph)
                else:
                    panel = np.full((ph, pw, 3), BG_COLOR, dtype=np.uint8)

            # ── Composite ────────────────────────────────────────────────────
            if layout == "right":
                canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
                canvas[:, :width] = frame
                canvas[:, width:] = panel
            else:
                canvas = frame.copy()
                roi    = canvas[oy:oy + ph, ox:ox + pw]
                # Slight dark backing so signer is readable over any background
                backing = (roi.astype(np.float32) * 0.35).astype(np.uint8)
                blended = cv2.addWeighted(backing, 1.0, panel, 0.92, 0)
                canvas[oy:oy + ph, ox:ox + pw] = blended

            writer.write(canvas)
            frame_idx += 1
            pbar.update(1)

    cap.release()
    writer.release()
    _remux_audio(input_path, output_path)
    print("[composer] Done.")


def _remux_audio(original: str, composed: str) -> None:
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp.close()
    cmd = [
        "ffmpeg", "-y",
        "-i", composed, "-i", original,
        "-map", "0:v:0", "-map", "1:a?",
        "-c:v", "copy", "-c:a", "aac",
        "-shortest", tmp.name,
    ]
    if subprocess.run(cmd, capture_output=True).returncode == 0:
        os.replace(tmp.name, composed)
    else:
        os.unlink(tmp.name)
        print("[composer] Warning: could not remux audio.")
