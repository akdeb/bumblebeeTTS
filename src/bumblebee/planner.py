"""Text -> sequence of clips. Longest exact phrases from the index first,
fallback TTS for anything the corpus has never said."""

import random
from collections import defaultdict
from dataclasses import dataclass

from .db import DATA, connect, normalize

MAX_PHRASE = 8
MAX_GAP = 0.30  # words further apart than this aren't one spoken phrase
MIN_DUR, MAX_DUR = 0.07, 1.2  # per-word sanity bounds on aligned duration


@dataclass
class Clip:
    words: list[str]
    kind: str  # "db" or "tts"
    audio: str = ""
    start: float = 0.0
    end: float = 0.0
    gap_before: float = 0.0  # silence available either side, for padding the cut
    gap_after: float = 0.0
    source_id: int = -1
    title: str = ""
    pause_after: bool = False  # the text had punctuation here

    @property
    def text(self) -> str:
        return " ".join(self.words)


class Index:
    def __init__(self):
        con = connect()
        # absolute paths pass through; a packed index stores them relative to DATA
        self.audio = {i: str(DATA / a) for i, a in con.execute("SELECT id, audio FROM sources") if a}
        self.title = dict(con.execute("SELECT id, coalesce(title, origin) FROM sources"))
        self.kind = dict(con.execute("SELECT id, coalesce(kind, 'speech') FROM sources"))
        rows = con.execute(
            "SELECT source_id,pos,token,start,end,score FROM words ORDER BY source_id,pos"
        ).fetchall()
        self.src = [r[0] for r in rows]
        self.pos = [r[1] for r in rows]
        self.tok = [r[2] for r in rows]
        self.start = [r[3] for r in rows]
        self.end = [r[4] for r in rows]
        self.score = [r[5] or 0.0 for r in rows]
        self.by_token = defaultdict(list)
        for i, t in enumerate(self.tok):
            self.by_token[t].append(i)

    def _adjacent(self, i: int) -> bool:
        """Is row i+1 the very next spoken word after row i?"""
        j = i + 1
        return (
            j < len(self.tok)
            and self.src[j] == self.src[i]
            and self.pos[j] == self.pos[i] + 1
            and self.start[j] - self.end[i] < MAX_GAP
        )

    def _gaps(self, first: int, last: int) -> tuple[float, float]:
        before = self.start[first] - self.end[first - 1] if first and self.src[first - 1] == self.src[first] else 1.0
        nxt = last + 1
        after = self.start[nxt] - self.end[last] if nxt < len(self.tok) and self.src[nxt] == self.src[last] else 1.0
        return max(before, 0.0), max(after, 0.0)

    def _quality(self, first: int, n: int) -> float | None:
        """Higher is better; None if any word looks mis-aligned."""
        rows = range(first, first + n)
        # Too long means mis-aligned. Too short only matters for a lone word: inside a phrase,
        # quick words like "a" or "and" (20-60 ms) are normal and the audio runs on regardless.
        if any(self.end[r] - self.start[r] > MAX_DUR for r in rows):
            return None
        if n == 1 and self.end[first] - self.start[first] < MIN_DUR:
            return None
        before, after = self._gaps(first, first + n - 1)
        # A cut lands cleanly when there's a breath of silence on both sides.
        return min(self.score[r] for r in rows) + 1.5 * (min(before, 0.25) + min(after, 0.25))

    def matches(self, tokens: list[str], i: int) -> dict[int, list[int]]:
        """{phrase_length: [row of first word, ...]} for phrases starting at tokens[i]."""
        out, cur = {}, self.by_token.get(tokens[i], [])
        for n in range(1, MAX_PHRASE + 1):
            if not cur:
                break
            out[n] = cur
            if i + n >= len(tokens):
                break
            nxt = tokens[i + n]
            cur = [r for r in cur if self._adjacent(r + n - 1) and self.tok[r + n] == nxt]
        return out

    def plan(self, text: str, rng: random.Random | None = None, min_score: float = 0.35,
             prefer: str = "speech", bias: float = 0.6) -> list[Clip]:
        """prefer: 'speech' (radio first, songs fill the gaps), 'song', or 'any'.
        bias is the extra cost of a clip of the other kind; under 1.0, so a clip
        of the other kind still wins when it saves a whole cut."""
        rng = rng or random.Random()
        tokens, breaks = [], set()
        for raw in text.split():
            if tok := normalize(raw):
                tokens.append(tok)
            if tokens and raw[-1] in ",.;:!?…—-":
                breaks.add(len(tokens))  # a pause falls before this token index
        n = len(tokens)

        # Candidate real clips for every (start, length, kind), best few kept.
        cands: dict[tuple[int, int, str], list[int]] = {}
        quality: dict[tuple[int, int, str], float] = {}
        for i in range(n):
            for length, rows in self.matches(tokens, i).items():
                by_kind: dict[str, list] = defaultdict(list)
                for r in rows:
                    if (q := self._quality(r, length)) is not None and q >= min_score:
                        by_kind[self.kind[self.src[r]]].append((q, r))
                for kind, scored in by_kind.items():
                    scored.sort(reverse=True)
                    top = scored[0][0]
                    # variety, but only among clips nearly as clean as the best one
                    cands[i, length, kind] = [r for q, r in scored[:5] if q > top - 0.15]
                    quality[i, length, kind] = top
        penalty = {k: (0.0 if prefer in ("any", k) else bias) for k in ("speech", "song")}

        # DP over the sentence: fewest clips wins, so long phrases beat word salad.
        # A TTS word always costs more than a real clip (3 vs 1), and the fixed
        # charge per TTS run keeps neighbouring unknown words in one voice.
        INF = float("inf")
        best = [INF] * n + [0.0]
        choice: list[tuple[int, str]] = [(0, "")] * n
        for i in range(n - 1, -1, -1):
            for length in range(1, n - i + 1):
                for kind in ("speech", "song"):
                    if (i, length, kind) in cands:
                        # small quality penalty: cleaner cuts break ties between equal clip counts
                        q = quality[i, length, kind]
                        cost = 1.0 + penalty[kind] + 0.3 * (1 - min(q / 1.75, 1.0)) + best[i + length]
                        if cost < best[i]:
                            best[i], choice[i] = cost, (length, kind)
                cost = 2.01 + 3 * length + best[i + length]
                if cost < best[i]:
                    best[i], choice[i] = cost, (length, "tts")

        clips, i = [], 0
        while i < n:
            length, kind = choice[i]
            words = tokens[i : i + length]
            if kind != "tts":
                first = rng.choice(cands[i, length, kind])
                last = first + length - 1
                before, after = self._gaps(first, last)
                clips.append(
                    Clip(words, "db", self.audio[self.src[first]], self.start[first], self.end[last],
                         before, after, self.src[first], self.title[self.src[first]])
                )
            else:
                clips.append(Clip(words, "tts"))
            i += length
            clips[-1].pause_after = i in breaks
        return clips
