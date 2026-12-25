"""Fallback TTS for words the corpus has never said. A random voice per clip so
it blends into the collage instead of sounding like one narrator.

Engines (all CPU, all Apache-2.0):
  static   - no voice at all: a burst of radio dial-tuning noise where the word would be (default)
  radio    - Qwen3-TTS cloning a 1940s radio announcer (data/voices/radio.wav), via mlx-audio
  phonon   - Gradium phonon-31m-en, 37 English voices
  tinyvoca - n4ze3m/tiny-voca, 4.5M params, 2 voices varied by pitch
  kokoro   - hexgrad/Kokoro-82M, 12 voices used here
"""

import json
import os
import random
import struct
import subprocess
from pathlib import Path

import numpy as np

ENGINES = ("static", "radio", "phonon", "tinyvoca", "kokoro")
_cache: dict = {}


def _phonon(text: str, rng: random.Random) -> np.ndarray:
    if "phonon" not in _cache:
        import ptts
        from huggingface_hub import hf_hub_download

        tts = ptts.TTS("hf://gradium/phonon-31m-en", lang="en", quant="q8")
        catalog = hf_hub_download("gradium/phonon-voices", "voices.jsonl")
        voices = [m["name"] for m in map(json.loads, open(catalog)) if m["language"] == "en"]
        _cache["phonon"] = tts, [v for v in voices if v in set(tts.voices)] or list(tts.voices)
    tts, voices = _cache["phonon"]
    return tts.synth(text, voice=rng.choice(voices))


def _tinyvoca(text: str, rng: random.Random) -> np.ndarray:
    if "tinyvoca" not in _cache:
        from huggingface_hub import snapshot_download

        d = snapshot_download("n4ze3m/tiny-voca", allow_patterns=["config.json", "onnx/*", "phonemizer/*"])
        os.environ.setdefault("DIZIONE_DATA", os.path.join(d, "phonemizer"))
        import dizione
        import onnxruntime as ort

        _cache["tinyvoca"] = dizione, ort.InferenceSession(os.path.join(d, "onnx", "model.onnx"))
    dizione, sess = _cache["tinyvoca"]
    if text[-1] not in ".!?":
        text += "."  # without a final mark the last word breaks off
    p = dizione.phonemize(text)
    f = lambda v: np.array([v], dtype=np.float32)
    # Only two voices, so stretch them: about +/-4 semitones and some intonation range.
    audio, _ = sess.run(None, {
        "tokens": np.array([p.ids], np.int64),
        "stress": np.array([p.stress], np.int64),
        "voice": np.array([rng.randrange(2)], np.int64),
        "speed": f(rng.uniform(0.95, 1.15)),
        "pitch_shift": f(rng.uniform(-0.23, 0.23)),
        "pitch_range": f(rng.uniform(0.8, 1.4)),
    })
    return audio[0]


RADIO_PY = Path.home() / ".local/share/uv/tools/mlx-audio/bin/python"


class RadioWorkerError(RuntimeError):
    """The radio subprocess exited before returning the requested audio."""


def _radio(text: str, rng: random.Random) -> np.ndarray:
    """One voice, not random: the announcer is the robot's own voice for missing words."""
    if "radio" not in _cache:
        if not RADIO_PY.exists():
            raise SystemExit('the radio voice needs: uv tool install "mlx-audio[tts]==0.6.2" --with librosa')
        p = subprocess.Popen([str(RADIO_PY), str(Path(__file__).with_name("radio_voice.py"))],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        _read(p, 4)  # ready
        _cache["radio"] = p
    p = _cache["radio"]
    p.stdin.write((" ".join(text.split()) + "\n").encode())
    p.stdin.flush()
    (n,) = struct.unpack("<I", _read(p, 4))
    return np.frombuffer(_read(p, 4 * n), dtype="<f4").astype(np.float32)


def _read(p: subprocess.Popen, n: int) -> bytes:
    b = p.stdout.read(n)
    if len(b) < n:
        raise RadioWorkerError("the radio voice worker stopped")
    return b


KOKORO_VOICES = [
    "af_heart", "af_bella", "af_nicole", "af_sarah",
    "am_adam", "am_michael", "am_fenrir", "am_puck",
    "bf_emma", "bf_isabella", "bm_george", "bm_lewis",
]


def _kokoro(text: str, rng: random.Random) -> np.ndarray:
    from kokoro import KPipeline

    voice = rng.choice(KOKORO_VOICES)
    lang = voice[0]  # 'a' American, 'b' British
    key = "kokoro_" + lang
    if key not in _cache:
        _cache[key] = KPipeline(lang_code=lang, repo_id="hexgrad/Kokoro-82M")
    chunks = [np.asarray(a, dtype=np.float32)
              for _, _, a in _cache[key](text, voice=voice, speed=rng.uniform(0.95, 1.15))]
    return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)


def _tuning(text: str, rng: random.Random) -> np.ndarray:
    """Dial-tuning noise about as long as the missing words: hiss, crackle and a carrier
    whistle sweeping past, the sound of the radio hunting for a station that has the word."""
    sr = 24000
    n = int(sr * min(max(0.055 * len(text), 0.22), 0.7))
    g = np.random.default_rng(rng.randrange(1 << 30))
    t = np.arange(n)
    noise = g.standard_normal(n)
    wobble = np.interp(t, np.linspace(0, n, 12), g.uniform(0.25, 1.0, 12))  # crackle
    f = np.geomspace(*rng.sample([350, 700, 1200, 2000, 3000], 2), n)  # heterodyne sweep
    whistle = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.interp(t, [0, n * 0.3, n * 0.7, n], [0, 1, 1, 0])
    x = 0.5 * noise * wobble + 0.35 * whistle
    if rng.random() < 0.5:  # a blip of a far-off station
        x += 0.3 * np.sin(2 * np.pi * rng.uniform(180, 400) * t / sr) * (g.random(n) < 0.6)
    return x.astype(np.float32) * 0.4


def synth(text: str, rng: random.Random, engine: str = "static") -> np.ndarray:
    """Returns mono float32 at 24 kHz, trimmed to the speech."""
    if engine == "static":
        return _tuning(text, rng)
    audio = {"radio": _radio, "phonon": _phonon, "tinyvoca": _tinyvoca, "kokoro": _kokoro}[engine](text, rng)
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if not len(audio):
        return np.zeros(2400, np.float32)
    # Engines pad with silence; trim it so the cut feels as tight as the real clips.
    loud = np.flatnonzero(np.abs(audio) > 0.02 * max(np.abs(audio).max(), 1e-6) / 0.5)
    return audio[max(loud[0] - 240, 0) : loud[-1] + 720] if len(loud) else audio
