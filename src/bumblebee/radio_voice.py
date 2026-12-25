"""Radio-announcer voice for missing words: Qwen3-TTS cloning data/voices/radio.wav.

Runs as a worker under the mlx-audio uv tool's Python (`uv tool install "mlx-audio[tts]==0.6.2"
--with librosa`), since mlx-audio 0.6 can't share an environment with whisperx. Protocol:
one line of text in on stdin, then out on stdout a 4-byte little-endian sample count and
that many float32 samples at 24 kHz.
"""

import struct
import sys
from pathlib import Path

MODEL = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-4bit"
VOICES = Path(__file__).resolve().parents[2] / "data" / "voices"


def main() -> None:
    import librosa
    import mlx.core as mx
    import numpy as np
    import soundfile as sf
    from mlx_audio.tts.utils import load_model

    out = sys.stdout.buffer
    sys.stdout = sys.stderr  # library chatter must not corrupt the audio stream
    model = load_model(MODEL)
    audio, sr = sf.read(VOICES / "radio.wav", dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    ref = mx.array(librosa.resample(audio, orig_sr=sr, target_sr=model.sample_rate))
    ref_text = (VOICES / "radio.txt").read_text().strip()

    def speak(text: str) -> np.ndarray:
        parts = [np.asarray(r.audio, dtype=np.float32) for r in model.generate(
            text, ref_audio=ref, ref_text=ref_text, temperature=0.9, top_k=50, repetition_penalty=1.05)]
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)

    speak("Hello.")  # warm up
    out.write(struct.pack("<I", 0))  # ready
    out.flush()
    for line in sys.stdin:
        x = speak(line.strip()) if line.strip() else np.zeros(0, np.float32)
        out.write(struct.pack("<I", len(x)) + x.astype("<f4").tobytes())
        out.flush()


if __name__ == "__main__":
    main()
