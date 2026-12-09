"""Fallback TTS for words the corpus has never said. A random voice per clip so
it blends into the collage instead of sounding like one narrator.

Engines (all CPU, all Apache-2.0):
  phonon   - Gradium phonon-31m-en, 37 English voices (default)
  tinyvoca - n4ze3m/tiny-voca, 4.5M params, 2 voices varied by pitch
  kokoro   - hexgrad/Kokoro-82M, 12 voices used here
"""

import json
import os
import random

import numpy as np

ENGINES = ("phonon", "tinyvoca", "kokoro")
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


def synth(text: str, rng: random.Random, engine: str = "phonon") -> np.ndarray:
    """Returns mono float32 at 24 kHz, trimmed to the speech."""
    audio = {"phonon": _phonon, "tinyvoca": _tinyvoca, "kokoro": _kokoro}[engine](text, rng)
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if not len(audio):
        return np.zeros(2400, np.float32)
    # Engines pad with silence; trim it so the cut feels as tight as the real clips.
    loud = np.flatnonzero(np.abs(audio) > 0.02 * max(np.abs(audio).max(), 1e-6) / 0.5)
    return audio[max(loud[0] - 240, 0) : loud[-1] + 720] if len(loud) else audio
