"""Talk to a local LLM and hear every reply as a Bumblebee radio collage.
Voice mode: mic -> faster-whisper -> LLM -> collage -> speaker, hands-free.

The LLM runs in its own process (mlx_lm.server, OpenAI-compatible API) so its
dependencies stay out of this project's; we start it if nothing is listening."""

import json
import random
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

from .db import DATA, SR

DEFAULT_MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"

SYSTEM = """You are Bumblebee, a yellow robot who lost his voice box and can only talk \
through a car radio, by splicing together old radio broadcasts and song lyrics.
Reply in one or two short sentences, under 25 words in total.
Use plain, everyday spoken words: the kind heard in 1950s radio dramas, westerns, \
detective shows, adverts and pop songs. Avoid jargon, numbers, abbreviations, emoji and markdown.
You are loyal, brave, playful and warm."""


PHRASE_MENU = """
You sound best using lines that were really broadcast. Here are recorded lines that might \
fit this moment. If one of them says what you mean, use it word for word; otherwise use \
simple everyday words. Your reply must still make sense as a direct answer. Never list or \
mention these lines.

Recorded lines:
"""

# Second pass: the menu is matched to what Bumblebee wants to say (his draft), not to what
# was said to him, so it offers lines for the answer rather than echoes of the question.
REWRITE = """
You already know what you want to say:
"{draft}"
Say the same thing again, keeping its meaning, but where one of the recorded lines below \
says part of it, use that line word for word. Reply with just the new line.

Recorded lines:
"""

HISTORY = 6  # recent messages sent with each turn; keeps prompts short and replies fast

# Everyday lines to always offer alongside the ones matched to the moment.
STAPLES = ["i don't know", "all right", "that's right", "come on", "thank you", "i know",
           "what's the matter with you", "i'll let you know", "you know", "i think", "go ahead"]


def _pause_imports() -> list[int]:
    """Song/radio imports hog the GPU and CPU and make replies slow: pause them
    (SIGSTOP) for the conversation. Returns the pids to resume."""
    import os
    import signal

    out = subprocess.run(["pgrep", "-f", r"bee (songs|ingest)"], capture_output=True, text=True).stdout
    pids = [int(p) for p in out.split() if int(p) != os.getpid()]
    for pid in pids:
        os.kill(pid, signal.SIGSTOP)
    return pids


def _resume(pids: list[int]) -> None:
    import os
    import signal

    for pid in pids:
        try:
            os.kill(pid, signal.SIGCONT)
        except ProcessLookupError:
            pass


def _server_up(url: str) -> bool:
    try:
        urllib.request.urlopen(url + "/v1/models", timeout=2)
        return True
    except (urllib.error.URLError, OSError):
        return False


def _start_server(model: str, port: int, adapter: Path | None = None,
                  decode: float | None = None) -> subprocess.Popen:
    exe = shutil.which("mlx_lm.server") or str(Path.home() / ".local/bin/mlx_lm.server")
    if not Path(exe).exists():
        raise SystemExit("mlx_lm.server not found: install it with `uv tool install mlx-lm`")
    log = open(DATA / "llm-server.log", "w")
    if decode is not None:
        # Our phrase decoder runs in mlx-lm's own environment, next to the mlx_lm.server it replaces.
        python = Path(exe).resolve().parent / "python"
        return subprocess.Popen(
            [str(python), str(Path(__file__).with_name("decoder.py")), "--model", model,
             "--port", str(port), "--penalty", str(decode)]
            + (["--adapter", str(adapter)] if adapter else []),
            stdout=log, stderr=subprocess.STDOUT,
        )
    return subprocess.Popen(
        [exe, "--model", model, "--port", str(port), "--max-tokens", "60",
         "--chat-template-args", json.dumps({"enable_thinking": False})]
        + (["--adapter-path", str(adapter)] if adapter else []),
        stdout=log, stderr=subprocess.STDOUT,
    )


def _ask(url: str, model: str, messages: list[dict], temperature: float = 0.8,
         free: bool = False) -> str:
    """free: on the phrase decoder, write without its constraint (ignored by mlx_lm.server)."""
    req = {
        "model": model, "messages": messages, "max_tokens": 60,
        "temperature": temperature, "top_p": 0.95,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if free:
        req["phrase_penalty"] = -1
    body = json.dumps(req).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        text = json.load(r)["choices"][0]["message"]["content"]
    # Belt and braces in case the template still emits a reasoning block.
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return " ".join(text.replace("*", "").split())


def ask_api(url: str, key: str, model: str, messages: list[dict]) -> str:
    """One reply from a hosted OpenAI-compatible API. url includes the version, e.g. https://host/v1"""
    body = json.dumps({"model": model, "messages": messages, "max_tokens": 400, "temperature": 0.7}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", body, {
        "Content-Type": "application/json", "Authorization": f"Bearer {key}", "User-Agent": "bumblebee"})
    with urllib.request.urlopen(req, timeout=30) as r:
        text = json.load(r)["choices"][0]["message"]["content"] or ""
    return " ".join(text.split("</think>")[-1].replace("*", "").split())


MIC_SR = 16000
FRAME = 480  # 30 ms


class Ears:
    """Hands-free listening: waits for speech, stops after a pause, transcribes."""

    def __init__(self, asr_model: str = "small.en"):
        import sounddevice as sd
        from faster_whisper import WhisperModel

        self.sd = sd
        self.asr = WhisperModel(asr_model, device="cpu", compute_type="int8")
        self.asr.transcribe(np.zeros(MIC_SR, np.float32), language="en")  # warm up
        print("measuring room noise, stay quiet for a second ...")
        with sd.InputStream(samplerate=MIC_SR, channels=1, dtype="float32", blocksize=FRAME) as mic:
            levels = [float(np.sqrt(np.mean(mic.read(FRAME)[0] ** 2))) for _ in range(33)]
        floor = float(np.median(levels))
        self.on = max(floor * 4, 0.012)  # speech starts above this
        self.off = max(floor * 2.5, 0.008)  # and counts as a pause below this

    def listen(self, pause: float = 0.8, max_len: float = 20.0) -> str:
        frames: list[np.ndarray] = []
        preroll: list[np.ndarray] = []
        loud = quiet = 0
        talking = False
        # Open the mic only while listening, so Bumblebee never hears himself.
        with self.sd.InputStream(samplerate=MIC_SR, channels=1, dtype="float32", blocksize=FRAME) as mic:
            while True:
                f = mic.read(FRAME)[0][:, 0].copy()
                rms = float(np.sqrt(np.mean(f**2)))
                if not talking:
                    preroll = (preroll + [f])[-10:]  # keep 300 ms before the trigger
                    loud = loud + 1 if rms > self.on else 0
                    if loud >= 3:
                        talking, frames = True, preroll[:]
                        print("     (listening ...)", end="\r", flush=True)
                    continue
                frames.append(f)
                quiet = quiet + 1 if rms < self.off else 0
                if quiet * FRAME / MIC_SR >= pause or len(frames) * FRAME / MIC_SR >= max_len:
                    break
        audio = np.concatenate(frames)
        segs, _ = self.asr.transcribe(audio, language="en", vad_filter=True, beam_size=1,
                                      initial_prompt="Hey Bumblebee.")
        return " ".join(s.text.strip() for s in segs).strip()


def _reply_in_phrases(url: str, model: str, meaning, messages: list[dict]) -> str:
    """Draft freely, then rewrite the draft using recorded lines that match its meaning."""
    history = messages[1:][-HISTORY:]
    draft = _ask(url, model, [{"role": "system", "content": SYSTEM}] + history, 0.7, free=True)
    menu = [p for _, p in meaning.nearest(draft, 25)]
    menu += [p for p in STAPLES if p not in menu]
    system = SYSTEM + REWRITE.format(draft=draft) + "\n".join(menu)
    return _ask(url, model, [{"role": "system", "content": system}] + history, 0.5)


def chat(model: str = DEFAULT_MODEL, port: int = 8765, prefer: str = "speech", engine: str = "static",
         static: float = 0.0, show_plan: bool = False, voice: bool = True, phrases: bool = False,
         adapter: Path | None = None, decode: float | None = None) -> None:
    """phrases: offer the LLM recorded lines that match the moment in meaning, so it
    speaks in longer real phrases where they fit and plain words where they don't."""
    from .fallback import synth
    from .planner import Index
    from .stitch import render

    url = f"http://127.0.0.1:{port}"
    paused = _pause_imports()
    if paused:
        print(f"pausing {len(paused)} running import(s) so replies stay fast; they resume when you quit")
    server = None
    if not _server_up(url):
        print(f"starting {model} (log: {DATA / 'llm-server.log'}) ...")
        server = _start_server(model, port, adapter, decode)
        while not _server_up(url):
            if server.poll() is not None:
                raise SystemExit(f"LLM server exited; see {DATA / 'llm-server.log'}")
            time.sleep(1)

    print("loading the clip index and voices ...")
    index = Index()
    meaning = None
    if phrases:
        from .phrasebook import Meaning, Phrasebook

        book = Phrasebook(index)
        meaning = Meaning(book)
        print(f"{len(book):,} recorded phrases to talk in")
    synth("warm up", random.Random(0), engine)
    ears = Ears() if voice else None
    out = DATA / "chat.wav"
    messages = [{"role": "system", "content": SYSTEM}]
    if voice:
        print("Talk to Bumblebee: just speak, and pause when you're done. Ctrl-C to quit.\n")
    else:
        print("Talk to Bumblebee. Empty line or Ctrl-D to quit.\n")
    try:
        while True:
            if ears:
                you = ears.listen()
                if not you:
                    continue  # a cough or a door, not words
                print(f"\r\033[Kyou> {you}")
            else:
                try:
                    you = input("you> ").strip()
                except EOFError:
                    break
                if not you:
                    break
            messages.append({"role": "user", "content": you})
            t0 = time.time()
            if meaning:
                reply = _reply_in_phrases(url, model, meaning, messages)
            else:
                reply = _ask(url, model, messages[:1] + messages[1:][-HISTORY:], 0.7)
            messages.append({"role": "assistant", "content": reply})
            t1 = time.time()
            print(f"bee> {reply}")

            seed = random.randrange(1 << 30)
            clips = index.plan(reply, random.Random(seed), prefer=prefer)
            if not clips:
                continue
            real = sum(len(c.words) for c in clips if c.kind != "tts")
            total = sum(len(c.words) for c in clips)
            if show_plan:
                print("     " + " | ".join(("♪ " if c.title.startswith("♪") else "") + c.text +
                                          ("*" if c.kind == "tts" else "") for c in clips))
            sf.write(out, render(clips, seed, static=static, engine=engine), SR)
            print(f"     [{len(clips)} clips, {real}/{total} words from real audio; "
                  f"reply {t1 - t0:.1f}s, audio {time.time() - t1:.1f}s]")
            subprocess.run(["afplay", str(out)])
    except KeyboardInterrupt:
        print()
    finally:
        _resume(paused)
        if server:
            server.terminate()
