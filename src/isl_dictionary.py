"""
ISL dictionary backed by danfishgold/isl — a community Hebrew ↔ ISL sign database.

Video URL pattern: https://files.dan.city/isl/videos/{sign_id}.mp4
Dictionary JSON:  https://raw.githubusercontent.com/danfishgold/isl/main/public/dictionary.json
Translation JSON: https://raw.githubusercontent.com/danfishgold/isl/main/public/translation.json
"""
import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

_DICT_URL  = "https://raw.githubusercontent.com/danfishgold/isl/main/public/dictionary.json"
_TRANS_URL = "https://raw.githubusercontent.com/danfishgold/isl/main/public/translation.json"
_VIDEO_URL = "https://files.dan.city/isl/videos/{}.mp4"
_CACHE_DIR = Path.home() / ".cache" / "signlang"


def _strip_nikud(s: str) -> str:
    """Remove Hebrew vowel diacritics (niqqud) for fuzzy matching."""
    return "".join(c for c in unicodedata.normalize("NFD", s)
                   if unicodedata.category(c) != "Mn")


class ISLDictionary:
    """
    Maps Hebrew words → ISL sign IDs → video URLs.

    dictionary.json layout:
      {
        "groups": { "<hebrew_word>": [<sign_id>, ...], ... },
        "words":  { "<sign_id>":    { ... metadata ... }, ... }
      }

    translation.json layout:
      { "<english_word>": "<hebrew_word>", ... }
      (or possibly {"<english>": ["<heb1>", ...]} — we handle both)
    """

    def __init__(self):
        self._groups: Dict[str, List[int]] = {}
        self._words:  Dict[str, dict]      = {}
        self._en2he:  Dict[str, List[str]] = {}
        # Normalised lookup index: stripped-lowercase → [original keys]
        self._norm_index: Dict[str, List[str]] = {}
        self._load()

    # ── data loading ──────────────────────────────────────────────────────────

    def _fetch_json(self, url: str, cache_name: str) -> dict:
        cache_file = _CACHE_DIR / cache_name
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        print(f"[isl_dict] Downloading {url} ...")
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        data = r.json()
        cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return data

    def _load(self):
        d = self._fetch_json(_DICT_URL, "isl_dictionary.json")
        self._groups = {k: [int(i) for i in v] for k, v in d.get("groups", {}).items()}
        self._words  = d.get("words", {})

        # translation.json: { "<hebrew_word>": "<english_translation>", ... }
        # We invert it to build English → [Hebrew words] for English lookups.
        t = self._fetch_json(_TRANS_URL, "isl_translation.json")
        for he, en in t.items():
            if not en:
                continue
            for part in re.split(r"[,/]", en):
                key = part.strip().lower()
                if key:
                    self._en2he.setdefault(key, []).append(he)

        # Build normalised index
        for word in self._groups:
            key = _strip_nikud(word).lower().strip()
            self._norm_index.setdefault(key, []).append(word)

    # ── lookup ────────────────────────────────────────────────────────────────

    def lookup_hebrew(self, word: str) -> List[int]:
        """Return sign IDs for a Hebrew word (exact then normalised match)."""
        if word in self._groups:
            return self._groups[word]
        key = _strip_nikud(word).lower().strip()
        for orig in self._norm_index.get(key, []):
            ids = self._groups[orig]
            if ids:
                return ids
        return []

    def lookup_english(self, word: str) -> List[int]:
        """Translate English → Hebrew then look up sign IDs."""
        for heb in self._en2he.get(word.lower(), []):
            ids = self.lookup_hebrew(heb)
            if ids:
                return ids
        return []

    def lookup(self, word: str) -> List[int]:
        """Try Hebrew first, then English."""
        ids = self.lookup_hebrew(word)
        if not ids:
            ids = self.lookup_english(word)
        return ids

    # ── helpers ───────────────────────────────────────────────────────────────

    def video_url(self, sign_id: int) -> str:
        return _VIDEO_URL.format(sign_id)

    def available_hebrew_words(self) -> List[str]:
        return list(self._groups.keys())

    def __len__(self) -> int:
        return len(self._groups)
