"""Teach the LLM to talk in recorded phrases, so it no longer needs a phrase menu.

  bee finetune data   - invent things people say to Bumblebee; for each, draft replies
                        WITH the phrase menu, keep the best (sensible + long real clips)
  bee finetune train  - LoRA on those (user -> reply) pairs, WITHOUT the menu in the prompt
  bee finetune eval   - held-out comparison: base+menu vs tuned vs tuned+menu

The retrieval pipeline is the teacher; the tuned model learns to produce what it
produces, from the persona prompt alone. Everything runs locally through mlx-lm."""

import json
import random
import re
import shutil
import statistics as st
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .db import DATA
from . import chat as C

FT = DATA / "ft"
ADAPTER = FT / "adapters"
BASE = C.DEFAULT_MODEL  # the model being tuned (and the one bee talk runs)
TEACHER = "mlx-community/Qwen3.8-27B-4bit"  # drafts replies with the phrase menu, and judges them

TOPICS = """saying hello or checking how he is; feeling sad, lonely or worried; feeling happy or
excited; being scared; being bored; plans for tonight or the weekend; food and being hungry;
a chase or danger, someone coming after you; a mystery, who did something; music and songs;
compliments and teasing; jokes and silly questions; questions about Bumblebee himself, his
voice, his past; chores and errands; driving, directions, a road trip; the weather; school or
work; friends and family; secrets and promises; thanking him or apologising; an argument or
being annoyed; saying goodbye or goodnight; favourite things; telling him to do something:
hurry, stop, turn, wait, be quiet; asking for advice; good news; bad news; a date or a crush;
missing someone; getting lost; the old days and memories""".replace("\n", " ").split("; ")

GEN = """Write {n} different things a person might say out loud to Bumblebee, their talking yellow \
robot car and best friend, about this: {topic}.
Casual spoken English, 2 to 15 words each, varied in tone. One per line, no numbering, no quotes."""

JUDGE = """You are grading replies from a robot who can only talk by splicing together old radio and song \
clips, so the wording is often a bit odd. That is fine. What matters: does the reply actually respond to what \
was said, with a clear meaning a listener would get?

They said: "{user}"
Robot replied: "{reply}"

Rate 1 to 5:
5 = clearly responds and makes sense
4 = responds, meaning is clear despite odd wording
3 = loosely related or hard to follow
2 = mostly nonsense
1 = nonsense or off-topic
Reply with just the number."""

NAME = re.compile(r"(?<![.!?]\s)(?<!^)\b(?!I\b|I'|Bumblebee\b)[A-Z][a-z]+")


def _server(model: str, port: int, adapter: Path | None = None) -> tuple[str, subprocess.Popen | None]:
    url = f"http://127.0.0.1:{port}"
    if C._server_up(url):
        return url, None
    exe = shutil.which("mlx_lm.server") or str(Path.home() / ".local/bin/mlx_lm.server")
    args = [exe, "--model", model, "--port", str(port), "--max-tokens", "200",
            "--chat-template-args", json.dumps({"enable_thinking": False})]
    if adapter:
        args += ["--adapter-path", str(adapter)]
    srv = subprocess.Popen(args, stdout=open(DATA / f"llm-server-{port}.log", "w"), stderr=subprocess.STDOUT)
    while not C._server_up(url):
        if srv.poll() is not None:
            raise SystemExit(f"LLM server exited; see {DATA / f'llm-server-{port}.log'}")
        time.sleep(1)
    return url, srv


def _ask(url: str, messages: list[dict], temperature: float, max_tokens: int = 60, model: str = BASE) -> str:
    import urllib.request

    body = json.dumps({"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                       "top_p": 0.95, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        text = json.load(r)["choices"][0]["message"]["content"]
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return " ".join(text.replace("*", "").split())


def judge(url: str, user: str, reply: str, model: str = TEACHER) -> int:
    m = re.search(r"[1-5]", _ask(url, [{"role": "user", "content": JUDGE.format(user=user, reply=reply)}], 0.0, 4, model))
    return int(m.group()) if m else 1


def clip_stats(index, text: str) -> tuple[float, float, int]:
    """(words per clip, share of words from real audio, words)"""
    clips = index.plan(text, random.Random(0))
    words = sum(len(c.words) for c in clips)
    if not words:
        return 0.0, 0.0, 0
    tts = sum(len(c.words) for c in clips if c.kind == "tts")
    return words / len(clips), 1 - tts / words, words


def make_prompts(url: str, n: int, workers: int) -> list[str]:
    rng = random.Random(0)
    jobs = [rng.choice(TOPICS) for _ in range(n // 12 + 20)]

    def one(topic):
        text = _ask(url, [{"role": "user", "content": GEN.format(n=15, topic=topic)}], 1.0, 400)
        lines = re.split(r"\s*(?:\n|(?<=[.!?\"])\s+(?=[A-Z]))", text)
        return [l.strip(' -•"\'0123456789.)') for l in lines]

    seen, out = set(), []
    with ThreadPoolExecutor(workers) as pool:
        for lines in pool.map(one, jobs):
            for l in lines:
                key = re.sub(r"[^a-z ]", "", l.lower()).strip()
                if 2 <= len(l.split()) <= 18 and key and key not in seen:
                    seen.add(key)
                    out.append(l)
    rng.shuffle(out)
    return out[:n]


def make_data(n_prompts: int = 900, drafts: int = 2, workers: int = 2) -> None:
    """Resumable: examples land in examples.jsonl and every finished prompt in done.txt."""
    from .phrasebook import Meaning, Phrasebook
    from .planner import Index

    FT.mkdir(parents=True, exist_ok=True)
    paused = C._pause_imports()
    if paused:
        print(f"pausing {len(paused)} import(s) while generating; they resume afterwards")
    srv = None
    try:
        index = Index()
        meaning = Meaning(Phrasebook(index))
        prompts_file = FT / "prompts.json"
        if prompts_file.exists():
            prompts = json.loads(prompts_file.read_text())
        else:
            t0 = time.time()
            url, srv = _server(BASE, 8790)  # the small model is plenty for writing prompts
            prompts = make_prompts(url, n_prompts, 8)
            prompts_file.write_text(json.dumps(prompts, indent=0))
            if srv:
                srv.terminate()
                srv.wait()
            print(f"{len(prompts)} prompts written ({time.time() - t0:.0f}s)")
        url, srv = _server(TEACHER, 8794)

        def teach(user: str) -> dict | None:
            menu = [p for _, p in meaning.nearest(user, 25)]
            menu += [p for p in C.STAPLES if p not in menu]
            msgs = [{"role": "system", "content": C.SYSTEM + C.PHRASE_MENU + "\n".join(menu)},
                    {"role": "user", "content": user}]
            for _ in range(drafts):  # a second draft only if the first falls short
                reply = _ask(url, msgs, 0.8, model=TEACHER)
                wpc, real, words = clip_stats(index, reply)
                # all real audio, not a one-liner, no names (capitalised mid-sentence words)
                if real < 1.0 or words < 3 or NAME.search(reply):
                    continue
                if judge(url, user, reply) == 5:
                    return {"user": user, "reply": reply, "wpc": round(wpc, 2)}
            return None

        out, done_file = FT / "examples.jsonl", FT / "done.txt"
        done = set(done_file.read_text().splitlines()) if done_file.exists() else set()
        todo = [p for p in prompts if p not in done]
        kept = sum(1 for _ in out.open()) if out.exists() else 0
        print(f"{len(todo)} prompts to go, {kept} examples so far (teacher and judge: {TEACHER})")
        t0 = time.time()
        with out.open("a") as f, done_file.open("a") as d, ThreadPoolExecutor(workers) as pool:
            for n, (user, ex) in enumerate(zip(todo, pool.map(teach, todo)), 1):
                if ex:
                    kept += 1
                    f.write(json.dumps(ex) + "\n")
                    f.flush()
                d.write(user + "\n")
                d.flush()
                if n % 10 == 0 or n == len(todo):
                    left = (time.time() - t0) / n * (len(todo) - n)
                    print(f"  {n}/{len(todo)} prompts, {kept} kept, ~{left / 60:.0f} min left", flush=True)
        split()
    finally:
        if srv:
            srv.terminate()
        C._resume(paused)


def split(test: int = 100, valid: int = 100) -> None:
    """examples.jsonl -> train/valid/test.jsonl in chat format, persona prompt only."""
    exs = [json.loads(l) for l in (FT / "examples.jsonl").open()]
    random.Random(0).shuffle(exs)
    parts = {"test": exs[:test], "valid": exs[test:test + valid], "train": exs[test + valid:]}
    for name, rows in parts.items():
        with (FT / f"{name}.jsonl").open("w") as f:
            for ex in rows:
                f.write(json.dumps({"messages": [
                    {"role": "system", "content": C.SYSTEM},
                    {"role": "user", "content": ex["user"]},
                    {"role": "assistant", "content": ex["reply"]},
                ]}) + "\n")
    print({k: len(v) for k, v in parts.items()}, "examples ->", FT)


def train(iters: int | None = None, lr: float = 1e-4, layers: int = 16, batch: int = 4,
          data: Path = FT, adapter: Path = ADAPTER) -> None:
    n = sum(1 for _ in (data / "train.jsonl").open())
    # About three epochs, capped: a step takes ~20 s on an M4 Pro, so 1200 steps is ~7 h.
    iters = iters or min(1200, max(200, 3 * n // batch))
    exe = shutil.which("mlx_lm.lora") or str(Path.home() / ".local/bin/mlx_lm.lora")
    paused = C._pause_imports()
    try:
        subprocess.run([exe, "--model", BASE, "--train", "--data", str(data), "--fine-tune-type", "lora",
                        "--mask-prompt", "--num-layers", str(layers), "--batch-size", str(batch),
                        "--iters", str(iters), "--learning-rate", str(lr), "--steps-per-eval", "50",
                        "--val-batches", "10", "--save-every", "100", "--max-seq-length", "512",
                        "--grad-checkpoint",  # Qwen3.5's big vocabulary runs the GPU out of memory without it
                        "--adapter-path", str(adapter)], check=True)
    finally:
        C._resume(paused)
    print(f"adapter saved to {adapter}")


def evaluate(limit: int = 100) -> None:
    from .phrasebook import Meaning, Phrasebook
    from .planner import Index

    index = Index()
    meaning = Meaning(Phrasebook(index))
    tests = [json.loads(l)["messages"][1]["content"] for l in (FT / "test.jsonl").open()][:limit]
    paused = C._pause_imports()
    results = {}
    try:
        for name, adapter, menu in [("base + menu", None, True), ("tuned", ADAPTER, False), ("tuned + menu", ADAPTER, True)]:
            url, srv = _server(BASE, 8791 if adapter else 8792, adapter)
            rows = []
            for user in tests:
                system = C.SYSTEM
                if menu:
                    m = [p for _, p in meaning.nearest(user, 25)]
                    system += C.PHRASE_MENU + "\n".join(m + [p for p in C.STAPLES if p not in m])
                t = time.time()
                reply = _ask(url, [{"role": "system", "content": system}, {"role": "user", "content": user}], 0.7)
                rows.append((user, reply, time.time() - t, *clip_stats(index, reply)))
            if srv:
                srv.terminate()
                srv.wait()
            results[name] = rows
        url, srv = _server(TEACHER, 8794)  # one independent judge for every system
        print()
        for name, rows in results.items():
            j = [judge(url, u, r) for u, r, *_ in rows]
            print(f"{name:<13} sensible {st.mean(j):.2f}/5 | words/clip {st.mean(r[3] for r in rows):.2f} | "
                  f"real {st.mean(r[4] for r in rows):.0%} | reply median {st.median(r[2] for r in rows):.2f}s")
        print("\nexamples:")
        for i in range(min(8, len(tests))):
            print(f"  {tests[i]!r}")
            for name, rows in results.items():
                print(f"    {name:<13} {rows[i][1]}")
        if srv:
            srv.terminate()
    finally:
        C._resume(paused)


# --- Teacher in the loop: an assistant (e.g. Claude) writes the replies --------------
# bee finetune batches  -> data/ft/batches/batch_NN.md: prompts with ~100 phrases each
# bee finetune check F  -> how each reply in F (jsonl: id, reply) would stitch
# bee finetune collect  -> keep the replies that stitch cleanly, then split for training

BATCHES = FT / "batches"
WRITTEN = FT / "written"


def make_batches(size: int = 75, menu: int = 100) -> None:
    from .phrasebook import Meaning, Phrasebook
    from .planner import Index

    prompts = json.loads((FT / "prompts.json").read_text())
    meaning = Meaning(Phrasebook(Index()))
    BATCHES.mkdir(parents=True, exist_ok=True)
    WRITTEN.mkdir(parents=True, exist_ok=True)
    for b in range(0, len(prompts), size):
        lines = []
        for i in range(b, min(b + size, len(prompts))):
            found = [p for _, p in meaning.nearest(prompts[i], menu)]
            found += [p for p in C.STAPLES if p not in found]
            lines += [f"### {i}", f"USER: {prompts[i]}", "PHRASES: " + " | ".join(found), ""]
        (BATCHES / f"batch_{b // size:02d}.md").write_text("\n".join(lines))
    print(f"{(len(prompts) + size - 1) // size} batches of up to {size} prompts in {BATCHES}")


def check(path: str) -> None:
    """Print how each reply stitches: clips split by |, *fallback-voice* words, names."""
    from .planner import Index

    index = Index()
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    ok = 0
    for r in rows:
        clips = index.plan(r["reply"], random.Random(0))
        words = sum(len(c.words) for c in clips) or 1
        tts = [c.text for c in clips if c.kind == "tts"]
        names = NAME.findall(r["reply"])
        good = not tts and not names and words >= 3
        ok += good
        flag = "OK " if good else "FIX"
        detail = " | ".join(f"*{c.text}*" if c.kind == "tts" else c.text for c in clips)
        extra = f"  names: {names}" if names else ""
        print(f"{flag} {r['id']:>4}  {words / len(clips):.1f} w/clip  {detail}{extra}")
    print(f"\n{ok}/{len(rows)} OK (all real audio, no names, 3+ words)")


def collect() -> None:
    from .planner import Index

    index = Index()
    prompts = json.loads((FT / "prompts.json").read_text())
    kept, seen = [], set()
    for f in sorted(WRITTEN.glob("*.jsonl")):
        for l in f.read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if r["id"] in seen:
                continue
            wpc, real, words = clip_stats(index, r["reply"])
            if real == 1.0 and words >= 3 and not NAME.search(r["reply"]):
                seen.add(r["id"])
                kept.append({"user": prompts[r["id"]], "reply": r["reply"], "wpc": round(wpc, 2)})
    with (FT / "examples.jsonl").open("w") as f:
        for ex in kept:
            f.write(json.dumps(ex) + "\n")
    print(f"{len(kept)} examples, {st.mean(e['wpc'] for e in kept):.2f} words/clip on average")
    split()


# --- Training data from the recordings themselves --------------------------------------
# Every transcript line followed by the next one is a free (said, reply) pair whose reply
# was really recorded: the model learns to answer in the corpus's own words. Replies are
# capped at MAX_REPLY words (cut at a clause), the way Bumblebee answers in short bursts.

MAX_REPLY = 10
LINE_PAUSE = 0.6  # seconds of silence that end a spoken line


def _lines(con, kind: str) -> list[list[str]]:
    """Transcript lines (whisper segments) per source, in order, as raw words."""
    rows = con.execute(
        "SELECT w.source_id, w.pos, w.token, w.start, w.end FROM words w JOIN sources s ON s.id = w.source_id "
        "WHERE s.audio != '' AND s.kind = ? ORDER BY w.source_id, w.pos", (kind,)).fetchall()
    out, cur, prev = [], [], None
    for sid, pos, tok, start, end in rows:
        # a new line: new source, a segment break, or a pause (older imports have no segment breaks)
        if prev and (sid != prev[0] or pos != prev[1] + 1 or start - prev[2] > LINE_PAUSE):
            out.append((prev[0], cur))
            cur = []
        cur.append(tok)
        prev = (sid, pos, end)
    if cur:
        out.append((prev[0], cur))
    return out


def _clip_reply(words: list[str]) -> str | None:
    if len(words) < 2:
        return None
    if len(words) > MAX_REPLY:
        cut = max((i + 1 for i, w in enumerate(words[:MAX_REPLY]) if w[-1] in ",.;:!?"), default=0)
        words = words[:cut] if cut >= 3 else words[:MAX_REPLY]
    return " ".join(words).strip(" ,;:")


def corpus_pairs(max_pairs: int = 20000, seed: int = 0) -> list[dict]:
    from .db import connect

    con = connect()
    # Transcripts are lowercase, so names can't be spotted by capitals. Drop replies with a word
    # that fewer than three shows or artists say: a character's name recurs in every episode of
    # its own show, but not elsewhere (also catches places and mishearings).
    def group(origin: str) -> str:
        p = Path(origin)
        return p.stem.split(" - ")[0] if p.parent.name == "fma" else p.parent.name

    groups = {sid: group(o) for sid, o in con.execute("SELECT id, origin FROM sources")}
    seen: dict[str, set] = {}
    for tok, sid in con.execute("SELECT DISTINCT token, source_id FROM words"):
        seen.setdefault(tok, set()).add(groups[sid])
    rare = {t for t, g in seen.items() if len(g) < 3}
    pairs = []
    for kind in ("speech", "song"):
        lines = _lines(con, kind)
        for (s1, a), (s2, b) in zip(lines, lines[1:]):
            if s1 != s2 or len(a) < 3 or NAME.search(" ".join(b[1:])):
                continue
            if (reply := _clip_reply(b)) and len(reply.split()) >= 3 and not rare & set(reply.split()):
                pairs.append({"user": " ".join(a[-25:]), "reply": reply, "kind": kind})
    random.Random(seed).shuffle(pairs)
    return pairs[:max_pairs]


def make_corpus_data(sonnet_weight: int = 2) -> None:
    """train/valid from corpus pairs plus the Sonnet-written examples (repeated, for sense).
    The Sonnet test split is kept as is, so evaluations stay comparable."""
    pairs = corpus_pairs()
    sonnet = [json.loads(l) for l in (FT / "train.jsonl").open()] if (FT / "train.jsonl").exists() else []
    out = FT / "corpus"
    out.mkdir(parents=True, exist_ok=True)

    def row(u, r):
        return {"messages": [{"role": "system", "content": C.SYSTEM},
                             {"role": "user", "content": u}, {"role": "assistant", "content": r}]}

    rows = [row(p["user"], p["reply"]) for p in pairs] + sonnet * sonnet_weight
    random.Random(1).shuffle(rows)
    n_valid = max(50, len(rows) // 50)
    for name, part in (("valid", rows[:n_valid]), ("train", rows[n_valid:])):
        with (out / f"{name}.jsonl").open("w") as f:
            f.writelines(json.dumps(r) + "\n" for r in part)
    shutil.copy(FT / "test.jsonl", out / "test.jsonl")
    kinds = {k: sum(p["kind"] == k for p in pairs) for k in ("speech", "song")}
    print(f"{len(pairs)} recorded pairs {kinds} + {len(sonnet)}x{sonnet_weight} Sonnet examples "
          f"-> {len(rows) - n_valid} train, {n_valid} valid in {out}")
