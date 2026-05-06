"""
Downloads and caches ISL sign videos from files.dan.city.
"""
from pathlib import Path
from typing import Optional

import requests

_SIGN_CACHE = Path.home() / ".cache" / "signlang" / "videos"


def fetch_sign(sign_id: int, url: str) -> Optional[Path]:
    """
    Download a sign video by ID.  Returns local path, or None on failure.
    Files are cached in ~/.cache/signlang/videos/ so each clip is fetched once.
    """
    _SIGN_CACHE.mkdir(parents=True, exist_ok=True)
    path = _SIGN_CACHE / f"{sign_id}.mp4"
    if path.exists() and path.stat().st_size > 0:
        return path
    try:
        r = requests.get(url, timeout=20, stream=True)
        if r.status_code == 200:
            path.write_bytes(r.content)
            return path
        print(f"[sign_fetcher] HTTP {r.status_code} for sign {sign_id}")
        return None
    except Exception as e:
        print(f"[sign_fetcher] Failed to fetch sign {sign_id}: {e}")
        return None
