"""Phrase-constrained decoding: the LLM may only say words the recordings contain, and pays a
penalty each time it leaves a recorded run of words to start a new clip.

Runs standalone in the mlx-lm tool environment (it must not import the rest of bumblebee):

    ~/.local/share/uv/tools/mlx-lm/bin/python src/bumblebee/decoder.py --port 8766 [--adapter DIR]

and serves the subset of the OpenAI chat API that `bee talk` uses.
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

DB = Path(__file__).resolve().parents[2] / "data" / "bee.db"
_strip = re.compile(r"[^a-z0-9']+")
WORD_CHARS = re.compile(r"[A-Za-z0-9'’]")
TOP = 64  # candidate tokens checked per step
MIN_SCORE, MAX_GAP = 0.35, 0.30  # as the planner: worse-aligned words aren't used, longer gaps split clips


def normalize(word: str) -> str:  # same as db.normalize
    return _strip.sub("", word.lower().replace("’", "'")).strip("'")


class Corpus:
    """Every recorded word in order, as one flat array with -1 between segments."""

    def __init__(self, db: Path = DB):
        con = sqlite3.connect(db)
        rows = con.execute(
            "SELECT w.source_id, w.pos, w.token, w.start, w.end, w.score FROM words w "
            "JOIN sources s ON s.id = w.source_id "
            "WHERE s.audio != '' ORDER BY w.source_id, w.pos").fetchall()
        vocab: dict[str, int] = {}
        flat, prev, prev_end = [], None, 0.0
        for sid, pos, tok, start, end, score in rows:
            tok = normalize(tok)
            if not tok or score is None or score < MIN_SCORE:
                prev = None
                continue
            if prev != (sid, pos - 1) or start - prev_end > MAX_GAP:
                flat.append(-1)  # a new segment: runs never cross this
            flat.append(vocab.setdefault(tok, len(vocab)))
            prev, prev_end = (sid, pos), end
        flat.append(-1)
        self.flat = np.array(flat, dtype=np.int32)
        self.vocab = vocab
        self.words = list(vocab)
        order = np.argsort(self.flat, kind="stable")
        bounds = np.searchsorted(self.flat[order], np.arange(len(vocab) + 1))
        self.where = [order[bounds[i]:bounds[i + 1]] for i in range(len(vocab))]
        self.prefixes = {w[:i] for w in vocab for i in range(1, len(w) + 1)}

    def next_words(self, active: np.ndarray) -> set[str]:
        nxt = self.flat[active + 1]
        return {self.words[i] for i in np.unique(nxt[nxt >= 0])}


class PhraseState:
    """Tracks the words said so far and which recorded runs they are still inside."""

    def __init__(self, corpus: Corpus):
        self.c = corpus
        self.partial = ""  # letters of the word being spelled
        self.active = np.empty(0, dtype=np.int64)  # corpus positions of the run's last word
        self.cont_prefixes: set[str] | None = None  # spellings that continue the run (None: no run yet)
        self.cont_words: set[str] = set()
        self.last = "."  # last non-space character, for sentence starts
        self.words = 0
        self.clips = 0
        self.memo: dict[str, tuple] = {}

    def advance(self, word: str) -> tuple:
        """Where the run would be after `word`:
        (positions, starts a new clip, prefixes of continuing words, continuing words)."""
        if word not in self.memo:
            w = self.c.vocab[word]
            nxt = self.active[self.c.flat[self.active + 1] == w] + 1 if len(self.active) else self.active
            new = len(nxt) == 0
            if new:
                nxt = self.c.where[w].astype(np.int64)
            cont = self.c.next_words(nxt)
            self.memo[word] = (nxt, new, {x[:i] for x in cont for i in range(1, len(x) + 1)}, cont)
        return self.memo[word]

    def cost(self, text: str, penalty: float) -> float | None:
        """Extra cost of emitting `text` now, or None if it can't be said with recorded words
        (or would be a name: a capitalised word mid-sentence)."""
        partial, cont, last, cost, committed = self.partial, self.cont_prefixes, self.last, 0.0, False
        for ch in text:
            if ch == "-":  # the planner would glue hyphenated words together
                return None
            if WORD_CHARS.match(ch):
                if not partial:
                    if ch in "'’":
                        return None
                    if ch.isupper() and ch != "I" and last not in ".!?":
                        return None
                elif ch in "'’" and partial[-1] in "'’":
                    return None
                partial += ch
                raw = partial.lower().replace("’", "'")
                if raw not in self.c.prefixes:
                    return None
                # the letter where the word stops matching any continuation starts a new clip
                if cont is not None and raw not in cont and (len(raw) == 1 or raw[:-1] in cont):
                    cost += penalty
                last = ch
            else:
                if partial:
                    w = normalize(partial)
                    if w not in self.c.vocab:
                        return None
                    # a second word inside one token is rare: don't price it
                    cont = None if committed else self.advance(w)[2]
                    committed, partial = True, ""
                if not ch.isspace():
                    last = ch
        return cost

    def feed(self, text: str) -> None:
        for ch in text:
            if WORD_CHARS.match(ch):
                self.partial += ch
                self.last = ch
            else:
                if self.partial:
                    w = normalize(self.partial)
                    self.partial = ""
                    if w in self.c.vocab:
                        self.active, new, self.cont_prefixes, self.cont_words = self.advance(w)
                        self.clips += new
                        self.words += 1
                        self.memo = {}
                if not ch.isspace():
                    self.last = ch

    def can_stop(self) -> bool:
        return self.words + bool(self.partial) >= 2 and (
            not self.partial or normalize(self.partial) in self.c.vocab)


class Processor:
    def __init__(self, corpus: Corpus, tokenizer, penalty: float):
        self.state = PhraseState(corpus)
        self.tok = tokenizer
        self.penalty = penalty
        self.n0 = None
        self.eos = set(tokenizer.eos_token_ids)
        self.cache: dict[int, str] = {}
        self.first: dict[str, tuple[int, int]] = {}  # word -> first token of " word" and " Word"

    def starts(self, words) -> set[int]:
        out = set()
        for w in list(words)[:400]:
            if w not in self.first:
                self.first[w] = (self.tok.encode(" " + w)[0], self.tok.encode(" " + w.capitalize())[0])
            out.update(self.first[w])
        return out

    def text(self, i: int) -> str:
        if i not in self.cache:
            self.cache[i] = self.tok.decode([i])
        return self.cache[i]

    def __call__(self, tokens, logits):
        import mlx.core as mx

        n = len(tokens)
        if self.n0 is None:
            self.n0 = n
        else:
            self.state.feed(self.text(int(tokens[-1])))
        row = np.array(logits[0].astype(mx.float32))
        out = np.full_like(row, -np.inf)
        for top in (TOP, 1024):
            cand = set(np.argpartition(-row, top)[:top].tolist())
            cand |= self.starts(self.state.cont_words)  # always offer the words that continue the run
            ok = False
            for i in cand:
                i = int(i)
                if i in self.eos:
                    if self.state.can_stop():
                        out[i] = row[i]
                        ok = True
                    continue
                t = self.text(i)
                if not t or "<" in t:
                    continue
                c = self.state.cost(t, self.penalty)
                if c is not None:
                    out[i] = row[i] - c
                    ok = True
            if ok:
                break
        if not np.isfinite(out).any():  # nothing fits: stop
            for e in self.eos:
                out[e] = 0.0
        return mx.array(out)[None]


class Engine:
    def __init__(self, model: str, adapter: str | None, penalty: float):
        utils = importlib.import_module("mlx_lm.utils")
        self.gen = importlib.import_module("mlx_lm.generate")
        from mlx_lm.sample_utils import make_sampler

        self.make_sampler = make_sampler
        self.model, self.tok = utils.load(model, adapter_path=adapter)
        t0 = time.time()
        self.corpus = Corpus()
        print(f"corpus: {len(self.corpus.flat):,} words, {len(self.corpus.vocab):,} distinct "
              f"({time.time() - t0:.1f}s)", flush=True)
        self.penalty = penalty
        self.lock = threading.Lock()

    def reply(self, messages, temperature=0.7, max_tokens=60, penalty=None):
        prompt = self.tok.apply_chat_template(messages, add_generation_prompt=True,
                                              enable_thinking=False)
        proc = Processor(self.corpus, self.tok, self.penalty if penalty is None else penalty)
        out = []
        with self.lock:
            for r in self.gen.stream_generate(self.model, self.tok, prompt, max_tokens=max_tokens,
                                              sampler=self.make_sampler(temp=temperature),
                                              logits_processors=[proc] if proc.penalty >= 0 else None):
                out.append(r.text)
                if r.finish_reason:
                    break
        text = "".join(out).strip()
        return text, proc.state


def serve(engine: Engine, port: int) -> None:
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, {"data": [{"id": "bumblebee-phrases"}]})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text, st = engine.reply(req["messages"], req.get("temperature", 0.7),
                                    req.get("max_tokens", 60), req.get("phrase_penalty"))
            self._send(200, {"choices": [{"message": {"role": "assistant", "content": text}}],
                             "phrase_stats": {"words": st.words, "clips": st.clips}})

    print(f"phrase decoder on http://127.0.0.1:{port}", flush=True)
    HTTPServer(("127.0.0.1", port), H).serve_forever()  # one thread: MLX streams belong to it


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3.5-4B-MLX-4bit")
    ap.add_argument("--adapter")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--penalty", type=float, default=2.0, help="cost of starting a new clip (logits)")
    a = ap.parse_args()
    serve(Engine(a.model, a.adapter, a.penalty), a.port)
