import argparse
import random
import subprocess

from .db import DATA, SR, connect


def cmd_fetch(a):
    from .fetch import fetch

    for ident in a.identifier:
        paths = fetch(ident, a.limit, a.seed)
        print(f"{ident}: {len(paths)} files in {paths[0].parent if paths else '-'}")


def cmd_ingest(a):
    from .ingest import ingest

    ingest(a.paths, a.model, a.music)


def cmd_songs(a):
    from .songs import add_fma, add_jamendo

    if a.source == "jamendo":
        add_jamendo(a.limit)
    else:
        add_fma(a.shards, a.model)


def cmd_stats(a):
    con = connect()
    n_src, dur = con.execute("SELECT count(*), coalesce(sum(duration),0) FROM sources").fetchone()
    n_words, vocab = con.execute("SELECT count(*), count(DISTINCT token) FROM words").fetchone()
    print(f"{n_src} sources, {dur / 3600:.1f} h, {n_words:,} words, {vocab:,} distinct")


def cmd_say(a):
    import soundfile as sf

    from .planner import Index
    from .stitch import render

    seed = a.seed if a.seed is not None else random.randrange(1 << 30)
    clips = Index().plan(a.text, random.Random(seed), prefer=a.prefer)
    for c in clips:
        where = f"{c.title[:45]} @ {c.start:.1f}s" if c.kind == "db" else "fallback tts"
        print(f"  [{c.kind:3}] {c.text:<32} {where}")
    real = sum(len(c.words) for c in clips if c.kind == "db")
    total = sum(len(c.words) for c in clips)
    print(f"{len(clips)} clips, {real}/{total} words from real audio (seed {seed})")
    if a.dry_run or not clips:
        return
    out = a.out or str(DATA / "out.wav")
    sf.write(out, render(clips, seed, fx=not a.no_fx, static=a.static, engine=a.tts), SR)
    print(f"wrote {out}")
    if a.play:
        subprocess.run(["afplay", out])


def cmd_chat(a):
    from .chat import chat

    chat(a.model, a.port, a.prefer, a.tts, a.static, a.plan, voice=not a.text, phrases=not a.free)


def main():
    p = argparse.ArgumentParser(prog="bee", description="Talk like Bumblebee: speech stitched from radio snippets.")
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("fetch", help="download audio from Archive.org items")
    s.add_argument("identifier", nargs="+")
    s.add_argument("--limit", type=int, default=5, help="files per item")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_fetch)

    s = sub.add_parser("ingest", help="transcribe + align audio files/folders into the index")
    s.add_argument("paths", nargs="+")
    s.add_argument("--model", default="small.en", help="Whisper model (small.en, medium.en, large-v3, ...)")
    s.add_argument("--music", action="store_true", help="isolate vocals with Demucs first (needs `uv add demucs`)")
    s.set_defaults(fn=cmd_ingest)

    s = sub.add_parser("songs", help="add CC-licensed songs from Hugging Face (JamendoLyrics or Free Music Archive)")
    s.add_argument("source", nargs="?", default="jamendo", choices=["jamendo", "fma"],
                   help="jamendo: 20 hand-aligned songs; fma: Free Music Archive English vocals, transcribed locally")
    s.add_argument("--limit", type=int, default=20, help="jamendo: number of songs")
    s.add_argument("--shards", type=int, default=1, help="fma: parquet shards (~530 tracks each, 15 total)")
    s.add_argument("--model", default="small.en")
    s.set_defaults(fn=cmd_songs)

    s = sub.add_parser("stats", help="index size")
    s.set_defaults(fn=cmd_stats)

    s = sub.add_parser("say", help="speak text as a radio collage")
    s.add_argument("text")
    s.add_argument("-o", "--out")
    s.add_argument("--seed", type=int, help="same seed = same clip choices")
    s.add_argument("--static", type=float, default=0.0,
                   help="chance of static at each cut (0 = only at punctuation, 1 = every cut)")
    s.add_argument("--prefer", default="speech", choices=["speech", "song", "any"],
                   help="speech: radio first, songs fill gaps (default); song: songs first; any: no preference")
    s.add_argument("--tts", default="phonon", choices=["phonon", "tinyvoca", "kokoro"],
                   help="fallback voice engine for words not in the index")
    s.add_argument("--play", action="store_true")
    s.add_argument("--no-fx", action="store_true", help="skip the car-radio filter")
    s.add_argument("--dry-run", action="store_true", help="print the plan only")
    s.set_defaults(fn=cmd_say)

    s = sub.add_parser("talk", aliases=["chat"], help="talk to a local LLM by voice; replies come back as a radio collage")
    s.add_argument("--model", default="mlx-community/Qwen3.5-4B-MLX-4bit", help="any mlx-lm chat model")
    s.add_argument("--port", type=int, default=8765, help="mlx_lm.server port; reused if already running")
    s.add_argument("--prefer", default="speech", choices=["speech", "song", "any"])
    s.add_argument("--tts", default="phonon", choices=["phonon", "tinyvoca", "kokoro"])
    s.add_argument("--static", type=float, default=0.0)
    s.add_argument("--plan", action="store_true", help="print which clips each reply used")
    s.add_argument("--text", action="store_true", help="type instead of speaking")
    s.add_argument("--free", action="store_true", help="don't offer the LLM recorded phrases")
    s.set_defaults(fn=cmd_chat)

    a = p.parse_args()
    a.fn(a)
