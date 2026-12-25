"""Loopback-only UI for the existing conversation and radio renderer."""

import base64
import errno
import io
import json
import random
import threading
import time
import traceback
import webbrowser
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
SAMPLE = "Hey there. Are you ready to go?"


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

    def reply(self, text, history):
        if not chat._server_up(self.url):
            if self.worker is None or self.worker.poll() is not None:
                self.worker = chat._start_server(self.model, self.port)
            deadline = time.monotonic() + 120
            while not chat._server_up(self.url):
                if self.worker.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Chat model unavailable. Check data/llm-server.log.")
                time.sleep(.4)
        messages = [{"role": "system", "content": chat.SYSTEM}]
        for pair in history[-(chat.HISTORY // 2):]:
            if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(s, str) for s in pair):
                raise ValueError("Invalid conversation.")
            messages.extend({"role": role, "content": line[:500]}
                            for role, line in zip(("user", "assistant"), pair))
        messages.append({"role": "user", "content": text})
        return chat._ask(self.url, self.model, messages[:1] + messages[1:][-chat.HISTORY:], .7)

    def transcribe(self, data):
        if self.asr is None:
            from faster_whisper import WhisperModel

            self.asr = WhisperModel("small.en", device="cpu", compute_type="int8")
        segments, _ = self.asr.transcribe(io.BytesIO(data), language="en", vad_filter=True,
                                          beam_size=1, initial_prompt="Hey Bumblebee.")
        return " ".join(s.text.strip() for s in segments).strip()

    def speak(self, text):
        if self.index is None:
            self.index = Index()
        seed = random.randrange(1 << 30)
        clips = self.index.plan(text, random.Random(seed), prefer="speech")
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
            reply = SAMPLE
        elif text.strip():
            reply = self.reply(text.strip(), body.get("history", []))
        else:
            raise ValueError("Enter a message first.")
        return {"reply": reply, "audio": self.speak(reply)}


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
            # MLX startup, the shared TTS worker and the ASR model are single-user.
            with voice.lock:
                result = ({"text": voice.transcribe(data)} if recording
                          else voice.turn(json.loads(data)))
            self.send_json(200, result)
        except (ValueError, UnicodeError):
            self.send_json(400, {"error": "Couldn’t read that. Try another message."})
        except (Exception, SystemExit) as exc:
            traceback.print_exc()
            detail = str(exc) if isinstance(exc, (RuntimeError, SystemExit)) else "Voice error. Check the terminal."
            self.send_json(500, {"error": detail})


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
