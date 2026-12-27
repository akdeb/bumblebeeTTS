"""Bumblebee on Hugging Face ZeroGPU: Qwen runs on the shared GPU, everything else on CPU."""

import base64
import os
import sys
from pathlib import Path

import spaces  # must come before torch
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForImageTextToText, AutoTokenizer

if "BEE_DATA" not in os.environ:
    os.environ["BEE_DATA"] = snapshot_download(os.environ.get("BEE_DATASET", "akdeb/bumblebee-radio"),
                                               repo_type="dataset", local_dir="/tmp/bee")
os.environ.setdefault("BEE_ASR", "base.en")
sys.path.insert(0, str(Path(__file__).parent / "src"))

import gradio as gr
from fastapi.responses import FileResponse, HTMLResponse

from bumblebee.face import ASSETS, WEB, PublicVoice

MODEL = os.environ.get("BEE_MODEL", "Qwen/Qwen3.5-4B")
DEVICE = os.environ.get("BEE_DEVICE", "cuda")

tokenizer = AutoTokenizer.from_pretrained(MODEL)
llm = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEVICE).eval()


@spaces.GPU(duration=15)
def generate(messages):
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False,
                                           return_tensors="pt", return_dict=True).to(DEVICE)
    with torch.inference_mode():
        out = llm.generate(**inputs, max_new_tokens=60, do_sample=True, temperature=0.7, top_p=0.95)
    return tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


class SpaceVoice(PublicVoice):
    def __init__(self):
        super().__init__("", "", MODEL)

    def reply(self, text, history):
        text = generate(self.messages(text, history))
        return " ".join(text.split("</think>")[-1].replace("*", "").split())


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


@app.api(name="listen", concurrency_limit=2)
def listen(audio: str) -> dict:
    if len(audio) > 2_700_000:
        raise gr.Error("Please try a shorter message.")
    return checked(lambda: {"text": voice.transcribe(base64.b64decode(audio))})


@app.get("/", response_class=HTMLResponse)
def index():
    page = (WEB / "index.html").read_text()
    return page.replace('<script defer src="app.js">', '<script defer src="space.js"></script>\n  <script defer src="app.js">')


@app.get("/space.js")
def space_js():
    return FileResponse(Path(__file__).with_name("space.js"), media_type="text/javascript")


def asset(name, mime):
    return lambda: FileResponse(WEB / name, media_type=mime)


for path, (name, mime) in ASSETS.items():
    if path != "/":
        app.get(path)(asset(name, mime))

if __name__ == "__main__":
    app.launch(show_error=True)
