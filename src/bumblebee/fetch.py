"""Download audio from an Archive.org item (e.g. public-domain old time radio)."""

import json
import random
import urllib.parse
import urllib.request
from pathlib import Path

from .db import RAW_DIR

UA = {"User-Agent": "bumblebee-tts/0.1"}


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read()


def fetch(identifier: str, limit: int = 5, seed: int = 0) -> list[Path]:
    """Download up to `limit` MP3s from an Archive.org item into data/raw/<identifier>/."""
    meta = json.loads(_get(f"https://archive.org/metadata/{identifier}"))
    mp3s = sorted(
        f["name"]
        for f in meta.get("files", [])
        if f["name"].lower().endswith(".mp3") and f.get("source") == "original"
    ) or sorted(f["name"] for f in meta.get("files", []) if f["name"].lower().endswith(".mp3"))
    random.Random(seed).shuffle(mp3s)  # spread across the run of the show, reproducibly
    out_dir = RAW_DIR / identifier
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in mp3s[:limit]:
        dest = out_dir / Path(name).name
        if not dest.exists():
            print(f"  downloading {identifier}/{name}")
            url = f"https://archive.org/download/{identifier}/{urllib.parse.quote(name)}"
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(_get(url))
            tmp.rename(dest)
        paths.append(dest)
    return paths
