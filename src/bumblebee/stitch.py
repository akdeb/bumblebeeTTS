"""Clips -> one waveform: slice, loudness-match, radio static between cuts,
then a single dashboard-speaker filter over everything."""

import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf

from .db import SR
from .fallback import synth
from .planner import Clip

_readers = ThreadPoolExecutor(4)  # opening and seeking the recordings is the slow part
TARGET_RMS = 0.09  # about -21 dBFS


def _fade(x: np.ndarray, ms: float = 15) -> np.ndarray:
    n = min(int(SR * ms / 1000), len(x) // 2)
    if n:
        ramp = np.linspace(0, 1, n, dtype=np.float32)
        x[:n] *= ramp
        x[-n:] *= ramp[::-1]
    return x


def _level(x: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(x**2)) + 1e-9
    x = x * (TARGET_RMS / rms)
    peak = np.abs(x).max()
    return x * (0.9 / peak) if peak > 0.9 else x


def _slice(c: Clip) -> np.ndarray:
    # Aligners clip word tails, so lean into whatever silence surrounds the phrase.
    start = c.start - min(0.04, c.gap_before * 0.5)
    end = c.end + max(0.015, min(0.09, c.gap_after * 0.6))
    with sf.SoundFile(c.audio) as f:
        f.seek(max(int(start * f.samplerate), 0))
        return f.read(int((end - start) * f.samplerate), dtype="float32")


def _static(rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """A burst of between-stations noise, sometimes with a tuning whistle."""
    n = int(SR * rng.uniform(0.06, 0.18))
    noise = np_rng.standard_normal(n).astype(np.float32)
    # crackle: slow random amplitude wobble
    wobble = np.interp(np.arange(n), np.linspace(0, n, 8), np_rng.uniform(0.3, 1.0, 8))
    x = noise * wobble * 0.05
    if rng.random() < 0.4:  # heterodyne sweep as the dial passes a carrier
        f0, f1 = rng.sample([500, 900, 1600, 2600], 2)
        freq = np.geomspace(f0, f1, n)
        x += 0.03 * np.sin(2 * np.pi * np.cumsum(freq) / SR)
    return _fade(x.astype(np.float32), 5)


def _radio_fx(x: np.ndarray) -> np.ndarray:
    from pedalboard import Compressor, Distortion, Gain, HighpassFilter, Limiter, LowpassFilter, Pedalboard

    board = Pedalboard([
        HighpassFilter(300), HighpassFilter(300),  # doubled for a steeper slope
        LowpassFilter(3800), LowpassFilter(3800),
        Compressor(threshold_db=-24, ratio=4, attack_ms=3, release_ms=80),
        Distortion(drive_db=7),
        Gain(-4),
        Limiter(threshold_db=-1.5),
    ])
    return board(x.astype(np.float32), SR)


def _join(a: np.ndarray, b: np.ndarray, ms: float = 15) -> np.ndarray:
    """Overlap-add two already-faded pieces so one flows into the next."""
    n = min(int(SR * ms / 1000), len(a), len(b))
    return np.concatenate([a[:-n], a[-n:] + b[:n], b[n:]]) if n else np.concatenate([a, b])


def render(clips: list[Clip], seed: int | None = None, fx: bool = True, static: float = 0.0,
           engine: str = "static") -> np.ndarray:
    """`static` is the chance of a dial-spin at a cut that isn't a punctuation pause.
    0 keeps words flowing; 1 retunes at every cut."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    out = _static(rng, np_rng)  # tune in
    retune = False
    sliced = [None if c.kind == "tts" else _readers.submit(_slice, c) for c in clips]
    for c, cut in zip(clips, sliced):
        audio = synth(c.text, rng, engine) if c.kind == "tts" else cut.result()
        if len(audio) == 0:
            continue
        if retune:
            out = _join(out, _static(rng, np_rng))
        out = _join(out, _fade(_level(audio.copy())))
        # Spin the dial where the sentence itself pauses; elsewhere just crossfade.
        retune = c.pause_after or rng.random() < static
    out = _join(out, _static(rng, np_rng))  # tune out
    out += np_rng.standard_normal(len(out)).astype(np.float32) * 0.006  # constant hiss bed masks the cuts
    if fx:
        out = _radio_fx(out)
    return (out / (np.abs(out).max() + 1e-9) * 0.89).astype(np.float32)
