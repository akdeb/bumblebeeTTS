"""Bumblebee on Hugging Face ZeroGPU.

Speech recognition runs in the visitor's browser (ears.js) and the radio voice on this CPU.
Replies come from a small Qwen on this CPU (brain.py), or a hosted chat API if BEE_LLM_URL, BEE_LLM_KEY
and BEE_LLM_MODEL are set. A bigger Qwen on the shared GPU is only the backup: visitors who aren't
logged in get just a few GPU runs a day."""

import os
import sys
import time
from pathlib import Path

import spaces  # must come before torch
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForImageTextToText, AutoTokenizer

if "BEE_DATA" not in os.environ:
    os.environ["BEE_DATA"] = snapshot_download(os.environ.get("BEE_DATASET", "akdeb/bumblebee-radio"),
                                               repo_type="dataset", local_dir="/tmp/bee")
sys.path.insert(0, str(Path(__file__).parent / "src"))

import gradio as gr
from fastapi.responses import FileResponse, HTMLResponse

import brain
from bumblebee.face import ASSETS, WEB, PublicVoice

MODEL = os.environ.get("BEE_MODEL", "Qwen/Qwen3.5-4B")
DEVICE = os.environ.get("BEE_DEVICE", "cuda")

tokenizer = AutoTokenizer.from_pretrained(MODEL)
llm = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEVICE).eval()


@spaces.GPU(duration=15)
def generate(messages):
    start = time.perf_counter()
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False,
                                           return_tensors="pt", return_dict=True).to(DEVICE)
    with torch.inference_mode():
        out = llm.generate(**inputs, max_new_tokens=60, do_sample=True, temperature=0.7, top_p=0.95)
    text = tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return text, time.perf_counter() - start


class SpaceVoice(PublicVoice):
    def __init__(self):
        super().__init__(os.environ.get("BEE_LLM_URL", "").rstrip("/"), os.environ.get("BEE_LLM_KEY", ""),
                         os.environ.get("BEE_LLM_MODEL", ""))
        if not (self.url and self.key and self.model):
            try:
                self.url, self.key, self.model = brain.start(), "local", brain.FILE
            except Exception as error:
                self.url = ""
                print(f"brain: not available, using the GPU. {error}", flush=True)

    def warm(self):
        if self.url:
            print("brain says:", self.reply("Hello!", []), flush=True)
        self.speak("Hello zyzzogeton.")  # loads the index and the fallback voice

    def reply(self, text, history):
        start, messages = time.perf_counter(), self.messages(text, history)
        if self.url and self.key and self.model:
            try:
                text = super().reply(text, history)
                print(f"reply: chat {time.perf_counter() - start:.2f}s", flush=True)
                return text
            except Exception as error:  # out of free requests, or down
                print(f"reply: chat failed, using the GPU ({type(error).__name__})", flush=True)
        text, busy = generate(messages)
        print(f"reply: gpu wait {time.perf_counter() - start - busy:.2f}s, writing {busy:.2f}s", flush=True)
        return " ".join(text.split("</think>")[-1].replace("*", "").split())

    def speak(self, text):
        start = time.perf_counter()
        audio = super().speak(text)
        print(f"voice: {time.perf_counter() - start:.2f}s", flush=True)
        return audio


voice = SpaceVoice()
voice.warm()
index = voice.index
missing = [a for a in index.audio.values() if not Path(a).exists()]
if len(index.tok) < 1000 or missing:
    raise SystemExit(f"Radio clips are missing: {len(index.tok)} words indexed, {len(missing)} files not found.")
print(f"Radio ready: {len(index.audio)} recordings, {len(index.tok)} words", flush=True)
app = gr.Server()


def checked(fn, *args):
    try:
        return fn(*args)
    except (ValueError, UnicodeError):
        raise gr.Error("Couldn’t read that. Try another message.") from None


@app.api(name="turn", concurrency_limit=4)
def turn(body: dict) -> dict:
    return checked(voice.turn, body)


@app.get("/", response_class=HTMLResponse)
def index():
    page = (WEB / "index.html").read_text()
    return page.replace('<script defer src="app.js">', '<script defer src="space.js"></script>\n  <script defer src="ears.js"></script>\n  <script defer src="app.js">')


def asset(file, mime):
    return lambda: FileResponse(file, media_type=mime)


for path, (name, mime) in ASSETS.items():
    if path != "/":
        app.get(path)(asset(WEB / name, mime))

for name, mime in {"space.js": "text/javascript", "ears.js": "text/javascript", "ears-worker.js": "text/javascript",
                   "tinyasr.wasm": "application/wasm"}.items():
    app.get(f"/{name}")(asset(Path(__file__).with_name(name), mime))

if __name__ == "__main__":
    app.launch(show_error=True)
