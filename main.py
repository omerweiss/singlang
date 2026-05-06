#!/usr/bin/env python3
"""
Sign Language Video Translator — Israeli Sign Language (ISL) edition
=====================================================================
Transcribes video speech → converts to ISL gloss → overlays real human
ISL signer videos from https://files.dan.city/isl/videos/

Usage:
    python3 main.py input.mp4 output.mp4
    python3 main.py input.mp4 output.mp4 --transcriber gemini --lang he
    python3 main.py input.mp4 output.mp4 --layout overlay

Environment variables:
    GOOGLE_API_KEY      Required for --transcriber gemini (best Hebrew accuracy)
    ANTHROPIC_API_KEY   Optional — enables Claude synonym gap-fill for richer coverage
"""
import argparse
import sys

from src.isl_dictionary import ISLDictionary
from src.transcriber import transcribe
from src.translator import map_to_signs
from src.composer import compose


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add Israeli Sign Language (ISL) translation overlay to a video.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("input",  help="Input video path")
    parser.add_argument("output", help="Output video path (mp4)")
    parser.add_argument(
        "--transcriber", default="whisper", choices=["whisper", "gemini"],
        help="Speech engine (default: whisper).  'gemini' needs GOOGLE_API_KEY.",
    )
    parser.add_argument(
        "--model", default="base",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model size (ignored when --transcriber gemini).",
    )
    parser.add_argument(
        "--lang", default="auto",
        help="Language hint: 'he' for Hebrew, 'en' for English, 'auto' to detect.",
    )
    parser.add_argument(
        "--layout", default="right", choices=["right", "overlay"],
        help="'right': side-by-side panel  |  'overlay': corner (default: right)",
    )
    parser.add_argument(
        "--no-claude", action="store_true",
        help="Disable Claude synonym gap-fill (direct lookup only).",
    )
    args = parser.parse_args()

    # ── Load ISL dictionary ───────────────────────────────────────────────────
    print("[main] Loading ISL dictionary …")
    dictionary = ISLDictionary()
    print(f"[main] {len(dictionary)} signs available.")

    # ── Transcribe ────────────────────────────────────────────────────────────
    word_timings = transcribe(
        args.input,
        engine=args.transcriber,
        model_size=args.model,
        language=args.lang,
    )
    if not word_timings:
        print("No speech detected. Exiting.")
        sys.exit(1)

    print(f"[main] Transcription ({len(word_timings)} words): "
          f"{' '.join(wt.word for wt in word_timings[:20])}…")

    # ── Map each spoken word to an ISL sign ───────────────────────────────────
    signed_timings = map_to_signs(
        word_timings,
        dictionary,
        use_claude=not args.no_claude,
    )
    if not signed_timings:
        print("[main] No signs mapped. Check that the transcription language matches "
              "the dictionary (Hebrew). Try --lang he.")
        sys.exit(1)

    print(f"[main] Signs to show ({len(signed_timings)}): "
          f"{' '.join(wt.word for wt in signed_timings)}")

    # ── Compose video ─────────────────────────────────────────────────────────
    compose(
        input_path=args.input,
        output_path=args.output,
        signed_timings=signed_timings,
        dictionary=dictionary,
        layout=args.layout,
    )
    print(f"\nDone!  Output: {args.output}")


if __name__ == "__main__":
    main()
