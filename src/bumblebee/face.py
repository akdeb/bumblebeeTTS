"""Browser UI for the conversation and radio renderer.

`serve` is loopback-only and runs everything locally. `serve_public` is for a server:
the chat model is a hosted API, and requests are limited per visitor and per day."""

import base64
import errno
import io
import json
import os
import random
import threading
import time
import traceback
import webbrowser
from collections import defaultdict, deque
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import soundfile as sf

from . import chat
from .db import SR
from .fallback import RadioWorkerError
from .planner import Index
from .stitch import render

WEB = Path(__file__).with_name("web")
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/mark.svg": ("mark.svg", "image/svg+xml"),
    "/style.css": ("style.css", "text/css"),
    **{f"/{name}.js": (f"{name}.js", "text/javascript") for name in ("app", "face", "three.min")},
}
GREETINGS = (  # said when the visitor presses Start, so no chat model is needed
    "Hey there, my friend. Where are we going tonight?",
    "Hello out there! This is your old friend on the radio. How are you?",
    "Good evening! I have been waiting for you. What do you want to talk about?",
    "Well, hello there! I'm so glad to see you. What's your name?",
)


class Voice:
    def __init__(self, model, port, engine):
        self.model, self.port, self.engine = model, port, engine
        self.url = f"http://127.0.0.1:{port}"
        self.worker = self.index = self.asr = None
        self.lock = threading.Lock()

    def close(self):
        if self.worker and self.worker.poll() is None:
            self.worker.terminate()
            self.worker.wait(timeout=10)

    def ensure_llm(self):
        if not chat._server_up(self.url):
            if self.worker is None or self.worker.poll() is not None:
                self.worker = chat._start_server(self.model, self.port)
            deadline = time.monotonic() + 120
            while not chat._server_up(self.url):
                if self.worker.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Chat model unavailable. Check data/llm-server.log.")
                time.sleep(.4)

    def messages(self, text, history):
        messages = [{"role": "system", "content": chat.SYSTEM}]
        for pair in history[-(chat.HISTORY // 2):]:
            if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(s, str) for s in pair):
                raise ValueError("Invalid conversation.")
            messages.extend({"role": role, "content": line[:500]}
                            for role, line in zip(("user", "assistant"), pair))
        messages.append({"role": "user", "content": text})
        return messages[:1] + messages[1:][-chat.HISTORY:]

    def reply(self, text, history):
        self.ensure_llm()
        return chat._ask(self.url, self.model, self.messages(text, history), .7)

    def transcribe(self, data):
        if self.asr is None:
            from faster_whisper import WhisperModel

            self.asr = WhisperModel(os.environ.get("BEE_ASR", "small.en"), device="cpu", compute_type="int8")
        segments, _ = self.asr.transcribe(io.BytesIO(data), language="en", vad_filter=True,
                                          beam_size=1, initial_prompt="Hey Bumblebee.")
        return " ".join(s.text.strip() for s in segments).strip()

    def speak(self, text):
        if self.index is None:
            self.index = Index()
        seed = random.randrange(1 << 30)
        # A slight lean to songs gives a roughly even mix: radio has 25x more words and wins otherwise.
        clips = self.index.plan(text, random.Random(seed), prefer="song", bias=0.1)
        if not clips:
            raise ValueError("No speakable words. Try another message.")
        wav = io.BytesIO()
        try:
            audio = render(clips, seed, engine=self.engine)
        except (RadioWorkerError, BrokenPipeError):
            if self.engine != "radio":
                raise
            # Keep the recorded clips. Only synthesize missing words on the CPU.
            print("Radio worker unavailable. Using TinyVoca for missing words.", flush=True)
            audio = render(clips, seed, engine="tinyvoca")
            self.engine = "tinyvoca"
        sf.write(wav, audio, SR, format="WAV", subtype="PCM_16")
        return base64.b64encode(wav.getvalue()).decode("ascii")

    def turn(self, body):
        if not isinstance(body, dict) or not isinstance(body.get("history", []), list):
            raise ValueError("Invalid conversation.")
        text = body.get("text", "")
        if not isinstance(text, str) or len(text) > 300:
            raise ValueError("Please use at most 300 characters.")
        if body.get("sample") is True:
            reply = random.choice(GREETINGS)
        elif text.strip():
            reply = self.reply(text.strip(), body.get("history", []))
        else:
            raise ValueError("Enter a message first.")
        return {"reply": reply, "audio": self.speak(reply)}


class PublicVoice(Voice):
    """Hosted chat model, so only the local audio work needs the lock."""

    def __init__(self, url, key, model, engine="tinyvoca"):
        super().__init__(model, 0, engine)
        self.url, self.key = url, key
        self.audio_lock = threading.Lock()

    def warm(self):
        self.speak("Hello zyzzogeton.")  # loads the index and the fallback voice
        self.transcribe_silence()

    def transcribe_silence(self):
        wav = io.BytesIO()
        sf.write(wav, [0.0] * SR, SR, format="WAV")
        self.transcribe(wav.getvalue())

    def reply(self, text, history):
        return chat.ask_api(self.url, self.key, self.model, self.messages(text, history))

    def transcribe(self, data):
        with self.audio_lock:
            return super().transcribe(data)

    def speak(self, text):
        with self.audio_lock:
            return super().speak(text)


class Limits:
    """Sliding per-visitor window plus a daily total, so a busy link can't run up the API bill."""

    def __init__(self, per_minute, per_day):
        self.per_minute, self.per_day = per_minute, per_day
        self.seen, self.day, self.count = defaultdict(deque), None, 0
        self.lock = threading.Lock()

    def refuse(self, visitor, now=None):
        now = time.time() if now is None else now
        with self.lock:
            if self.day != now // 86400:
                self.day, self.count = now // 86400, 0
                self.seen.clear()
            if self.count >= self.per_day:
                return "Bumblebee is out of battery for today. Come back tomorrow!"
            recent = self.seen[visitor]
            while recent and recent[0] <= now - 60:
                recent.popleft()
            if len(recent) >= self.per_minute:
                return "Easy, pal! Give me a minute to catch my breath."
            recent.append(now)
            self.count += 1


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_json(self, status, result):
        self.send_bytes(status, "application/json", json.dumps(result).encode())

    def allowed(self):
        host = self.headers.get("Host")
        port = self.server.server_port
        return (host in (f"127.0.0.1:{port}", f"localhost:{port}")
                and self.headers.get("Origin") in (None, f"http://{host}"))

    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        asset = ASSETS.get(self.path.partition("?")[0])
        if not asset:
            return self.send_error(404)
        name, mime = asset
        self.send_bytes(200, mime, (WEB / name).read_bytes())

    def run(self, voice, recording, data):
        # MLX startup, the shared TTS worker and the ASR model are single-user.
        with voice.lock:
            result = ({"text": voice.transcribe(data)} if recording
                      else voice.turn(json.loads(data)))
        self.send_json(200, result)

    def do_POST(self):
        if not self.allowed() or self.headers.get("X-Bee") != "1":
            return self.send_error(403)
        if self.path not in ("/turn", "/listen"):
            return self.send_error(404)
        recording = self.path == "/listen"
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= (2_000_000 if recording else 16384):
                return self.send_json(413, {"error": "Please try a shorter message."})
            data = self.rfile.read(size)
            voice = self.server.voice
            self.run(voice, recording, data)
        except (ValueError, UnicodeError):
            self.send_json(400, {"error": "Couldn’t read that. Try another message."})
        except (Exception, SystemExit) as exc:
            traceback.print_exc()
            detail = str(exc) if isinstance(exc, (RuntimeError, SystemExit)) else "Voice error. Check the terminal."
            self.send_json(500, {"error": detail})


class PublicHandler(Handler):
    timeout = 30  # drop stalled connections

    def allowed(self):
        origin = self.headers.get("Origin")
        return origin is None or origin.partition("://")[2] == self.headers.get("Host")

    def visitor(self):
        return self.headers.get("X-Real-IP") or self.client_address[0]

    def run(self, voice, recording, data):
        refusal = self.server.limits[recording].refuse(self.visitor())
        if refusal:
            return self.send_json(429, {"error": refusal})
        try:
            self.send_json(200, {"text": voice.transcribe(data)} if recording else voice.turn(json.loads(data)))
        except (ValueError, UnicodeError):
            raise
        except Exception:
            traceback.print_exc()
            self.send_json(502, {"error": "Lost the signal. Try that again."})


def _face_running(port):
    connection = HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        connection.request("GET", "/")
        response = connection.getresponse()
        return response.status == 200 and response.read(4096) == (WEB / "index.html").read_bytes()
    except (OSError, HTTPException):
        return False
    finally:
        connection.close()


def serve(model, port, engine, http_port, open_browser=False):
    if http_port == port:
        raise SystemExit("Use different ports for the face and the chat model.")
    try:
        server = ThreadingHTTPServer(("127.0.0.1", http_port), Handler)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        if not _face_running(http_port):
            raise SystemExit(f"Port {http_port} is busy. Choose another with --http-port.") from None
        url = f"http://127.0.0.1:{http_port}"
        print(f"Bumblebee is already running at {url}. Reusing its current settings.")
        if open_browser:
            webbrowser.open(url)
        return
    with server as http:
        http.voice = Voice(model, port, engine)
        url = f"http://127.0.0.1:{http.server_port}"
        print(f"Open {url} · Ctrl-C to quit", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            http.voice.close()


def serve_public():
    """Settings come from the environment: see deploy/README.md."""
    missing = [k for k in ("BEE_LLM_URL", "BEE_LLM_KEY", "BEE_LLM_MODEL") if not os.environ.get(k)]
    if missing:
        raise SystemExit("Set " + ", ".join(missing))
    env = os.environ
    voice = PublicVoice(env["BEE_LLM_URL"], env["BEE_LLM_KEY"], env["BEE_LLM_MODEL"], env.get("BEE_TTS", "tinyvoca"))
    voice.warm()
    port = int(env.get("PORT", 8080))
    with ThreadingHTTPServer(("0.0.0.0", port), PublicHandler) as http:
        http.voice = voice
        per_minute, per_day = int(env.get("BEE_PER_MINUTE", 10)), int(env.get("BEE_PER_DAY", 1000))
        # Indexed by "is a recording": each spoken turn is one /listen and one /turn.
        http.limits = [Limits(per_minute, per_day), Limits(per_minute * 2, per_day * 2)]
        print(f"Bumblebee is live on port {port}", flush=True)
        http.serve_forever()


if __name__ == "__main__":
    serve_public()
