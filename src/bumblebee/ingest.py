"""Audio file -> normalised FLAC + word-level timestamps in SQLite (WhisperX).
With music=True, Demucs isolates the vocals first so instruments don't confuse
the transcriber; timestamps from the vocal stem are valid for the original mix."""

import hashlib
import subprocess
from pathlib import Path

import numpy as np

from .db import AUDIO_DIR, SR, add_source, connect, normalize

AUDIO_EXT = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".mp4", ".mkv", ".webm"}
ASR_SR = 16000


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *args], check=True)


def collect(paths: list[str]) -> list[Path]:
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in AUDIO_EXT)
        elif p.suffix.lower() in AUDIO_EXT:
            files.append(p)
    return files


class _Vocals:
    """Demucs, loaded once, on the Apple GPU when there is one."""

    def __init__(self):
        import torch
        from demucs.api import Separator

        self.torch = torch
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.sep = Separator(model="htdemucs", device=device, progress=False)

    def __call__(self, path: Path) -> np.ndarray:
        import torchaudio.functional as F

        _, stems = self.sep.separate_audio_file(str(path))
        v = stems["vocals"].mean(0, keepdim=True)  # mono
        v = F.resample(v.cpu(), self.sep.samplerate, ASR_SR)
        return v[0].numpy().astype(np.float32)


def ingest(paths: list[str], model_name: str = "small.en", music: bool = False,
           titles: dict[str, str] | None = None, min_words: int = 0) -> None:
    import whisperx  # heavy import, keep it lazy

    files = collect(paths)
    con = connect()
    done = {r[0] for r in con.execute("SELECT origin FROM sources")}
    todo = [f for f in files if str(f.resolve()) not in done]
    print(f"{len(files)} files, {len(todo)} new")
    if not todo:
        return

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    device = "cpu"  # ctranslate2 has no MPS backend; CPU int8 is fine on Apple Silicon
    asr = whisperx.load_model(model_name, device, compute_type="int8", language="en")
    aligner, meta = whisperx.load_align_model(language_code="en", device=device)
    vocals = _Vocals() if music else None

    for n, f in enumerate(todo, 1):
        origin = str(f.resolve())
        flac = AUDIO_DIR / (hashlib.sha1(origin.encode()).hexdigest()[:16] + ".flac")
        try:
            _ffmpeg("-i", origin, "-ac", "1", "-ar", str(SR), str(flac))
            audio = vocals(f) if vocals else whisperx.load_audio(origin)
            result = asr.transcribe(audio, batch_size=8)
            aligned = whisperx.align(result["segments"], aligner, meta, audio, device)
        except Exception as e:  # one bad file shouldn't sink a long batch
            print(f"[{n}/{len(todo)}] FAILED {f.name}: {e}", flush=True)
            flac.unlink(missing_ok=True)
            continue

        rows, pos = [], 0
        for seg in aligned["segments"]:
            pos += 1  # segment boundaries break phrase contiguity (lyric lines, sentences)
            for w in seg.get("words", []):
                pos += 1  # advance even when skipped, so gaps break phrase contiguity
                tok = normalize(w["word"])
                if tok and "start" in w and "end" in w and w["end"] > w["start"]:
                    rows.append((pos, tok, w["start"], w["end"], w.get("score", 0.0)))

        title = (titles or {}).get(origin, ("♪ " if music else "") + f.stem)
        if len(rows) < min_words:  # e.g. an "English" song that is really instrumental
            print(f"[{n}/{len(todo)}] {f.name}: only {len(rows)} words, skipped", flush=True)
            add_source(con, origin, "", 0.0, title, [], kind="song" if music else "speech")
            flac.unlink(missing_ok=True)
            continue
        add_source(con, origin, str(flac), len(audio) / ASR_SR, title, rows, kind="song" if music else "speech")
        print(f"[{n}/{len(todo)}] {title[:60]}: {len(rows)} words", flush=True)
