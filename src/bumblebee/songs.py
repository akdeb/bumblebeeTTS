"""Songs from JamendoLyrics (Hugging Face: jamendolyrics/jamendolyrics).
Creative Commons tracks whose lyrics were word-aligned by hand, so they go
straight into the index: no vocal separation or transcription needed."""

import json
import subprocess
import urllib.parse

from .db import AUDIO_DIR, RAW_DIR, SR, add_source, connect, normalize
from .fetch import _get

BASE = "https://huggingface.co/datasets/jamendolyrics/jamendolyrics/resolve/main/subsets/en/"
SUNG_SCORE = 0.85  # hand-aligned; on par with a confident forced alignment


def add_jamendo(limit: int = 20) -> None:
    raw = RAW_DIR / "jamendolyrics"
    raw.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    con = connect()
    done = {r[0] for r in con.execute("SELECT origin FROM sources")}
    songs = [json.loads(line) for line in _get(BASE + "metadata.jsonl").decode().splitlines() if line.strip()]
    credits = []
    for song in songs[:limit]:
        origin = "jamendolyrics:" + song["name"]
        title = f"♪ {song['artist']} - {song['title']}"
        credits.append(f"{song['artist']} - {song['title']} (CC {song['license_type']}) {song['url']}")
        if origin in done:
            continue
        mp3 = raw / (song["name"] + ".mp3")
        if not mp3.exists():
            print(f"  downloading {title}")
            mp3.write_bytes(_get(BASE + urllib.parse.quote(song["file_name"])))
        flac = AUDIO_DIR / (song["name"] + ".flac")
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(mp3),
                        "-ac", "1", "-ar", str(SR), str(flac)], check=True)
        rows, pos = [], 0
        for w in song["words"]:
            pos += 1
            if w.get("line_end"):
                pos += 1  # lyric lines are separate phrases; don't match across them
            tok = normalize(w["text"])
            if tok and w["end"] > w["start"]:
                rows.append((pos - bool(w.get("line_end")), tok, w["start"], w["end"], SUNG_SCORE))
        duration = float(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(flac)],
            capture_output=True, text=True, check=True).stdout)
        add_source(con, origin, str(flac), duration, title, rows, kind="song")
        print(f"  {title}: {len(rows)} words")
    (raw / "CREDITS.txt").write_text("\n".join(credits) + "\n")


FMA_REPO = "benjamin-paine/free-music-archive-small"


def add_fma(shards: int = 1, model_name: str = "small.en") -> None:
    """English vocal tracks (30 s clips) from Free Music Archive small, one parquet
    shard (~500 MB, ~530 tracks) at a time. Audio is transcribed with Demucs + WhisperX."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    from .ingest import ingest

    raw = RAW_DIR / "fma"
    raw.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in HfApi().list_repo_files(FMA_REPO, repo_type="dataset") if f.endswith(".parquet"))
    titles, credits = {}, []
    for shard in files[:shards]:
        path = hf_hub_download(FMA_REPO, shard, repo_type="dataset")
        table = pq.read_table(path)
        hf_meta = json.loads(table.schema.metadata[b"huggingface"])
        lic_names = hf_meta["info"]["features"]["license"]["names"]
        kept = 0
        for r in table.to_pylist():
            if r["language"] != "en" or r["instrumental"] == 1 or not r["audio"] or not r["audio"].get("bytes"):
                continue
            safe = "".join(c if c.isalnum() or c in " -_" else "_" for c in f"{r['artist']} - {r['title']}")[:90]
            mp3 = raw / f"{safe}.mp3"
            if not mp3.exists():
                mp3.write_bytes(r["audio"]["bytes"])
            titles[str(mp3.resolve())] = f"♪ {r['artist']} - {r['title']}"
            lic = lic_names[r["license"]] if r["license"] is not None else "unknown licence"
            credits.append(f"{r['artist']} - {r['title']} ({lic}) {r['url']}")
            kept += 1
        print(f"{shard}: {kept} English vocal tracks of {table.num_rows}")
    (raw / "CREDITS.txt").write_text("\n".join(credits) + "\n")
    ingest([str(raw)], model_name, music=True, titles=titles, min_words=8)
