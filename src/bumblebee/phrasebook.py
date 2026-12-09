"""The phrases the corpus can say in one clean cut: runs of 2-8 words that a
speaker or singer delivered between two pauses (or as one lyric line). These are
what make Bumblebee sound like Bumblebee, so the LLM is asked to talk in them."""

import hashlib
import json
import random
import re
from collections import Counter, defaultdict

import numpy as np

from .db import DATA

from .planner import Index

PAUSE = 0.18  # seconds of silence that marks a phrase boundary
MIN_WORDS, MAX_WORDS = 2, 8

STOP = set("""a an the and or but so of to in on at for with from by is am are was were be been
being it its it's this that these those i me my you your he him his she her we us our they them
their what who how when where why not no yes do does did don't i'm you're just very really oh
uh um well yeah""".split())


def _content(words) -> set[str]:
    return {w for w in words if w not in STOP and len(w) > 2}


class Phrasebook:
    def __init__(self, index: Index):
        self.index = index
        counts: Counter = Counter()
        sources: dict[str, set[int]] = defaultdict(set)
        ix = index
        run: list[int] = []

        def add(rows):
            if ix._quality(rows[0], len(rows)) is not None:
                key = " ".join(ix.tok[r] for r in rows)
                counts[key] += 1
                sources[key].add(ix.src[rows[0]])

        def split(rows):
            """Break a long run at its biggest breath until each piece fits."""
            if len(rows) <= MAX_WORDS:
                if len(rows) >= MIN_WORDS:
                    add(rows)
                return
            # never leave a one-word stub on either side
            cut = max(range(MIN_WORDS, len(rows) - MIN_WORDS + 1),
                      key=lambda k: ix.start[rows[k]] - ix.end[rows[k - 1]])
            split(rows[:cut])
            split(rows[cut:])

        def close():
            split(run)

        for i in range(len(ix.tok)):
            if run and not (ix._adjacent(run[-1]) and run[-1] + 1 == i and ix.start[i] - ix.end[run[-1]] < PAUSE):
                close()
                run = []
            run.append(i)
        close()

        # A word only one source ever says is usually a name or show-specific
        # ("amy", "dodge", "eggman"): phrases with one can't fit a conversation.
        word_sources: dict[str, set[int]] = defaultdict(set)
        for t, sid in zip(ix.tok, ix.src):
            word_sources[t].add(sid)
        rare = {w for w, ss in word_sources.items() if len(ss) < 3}
        # Drop fragments with no content word ("of the", "and a").
        self.phrases = {
            p: c for p, c in counts.items()
            if len(_content(p.split())) >= 1 and not any(w in rare for w in p.split())
        }
        self.by_word: dict[str, list[str]] = defaultdict(list)
        for p in self.phrases:
            for w in _content(p.split()):
                self.by_word[w].append(p)
        # Everyday conversational phrases: said by several different sources
        # (so not just one song's chorus repeated), longer ones first on ties.
        self.spread = {p: len(sources[p]) for p in self.phrases}
        self.common = sorted(
            (p for p in self.phrases if self.spread[p] >= 2),
            key=lambda p: (-self.spread[p], -len(p.split())),
        )

    def __len__(self):
        return len(self.phrases)

    def pick(self, context: str, n: int = 160, rng: random.Random | None = None) -> list[str]:
        """Phrases worth offering the LLM for a reply to `context`: ones sharing
        content words with it, plus a varied set of common conversational ones."""
        rng = rng or random.Random()
        words = _content(re.findall(r"[a-z']+", context.lower()))
        related = Counter()
        for w in words:
            for p in self.by_word.get(w, []):
                related[p] += 1 + len(p.split()) / 8 + min(self.spread[p], 4) / 4
        out = [p for p, _ in related.most_common(n // 2)]
        seen = set(out)
        out += [p for p in self.common[: n // 4] if p not in seen]
        seen = set(out)
        # Fill up with a random spread of everything else, favouring 3-6 word phrases.
        rest = [p for p in self.phrases if p not in seen and 3 <= len(p.split()) <= 6]
        out += rng.sample(rest, min(len(rest), n - len(out)))
        rng.shuffle(out)
        return out


class Meaning:
    """Phrase embeddings (all-MiniLM-L6-v2) for matching by meaning, cached on disk."""

    def __init__(self, book: Phrasebook):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        self.phrases = sorted(book.phrases)
        key = hashlib.sha1("\n".join(self.phrases).encode()).hexdigest()[:12]
        cache = DATA / f"phrase-emb-{key}.npy"
        if cache.exists():
            self.emb = np.load(cache)
        else:
            for old in DATA.glob("phrase-emb-*.npy"):
                old.unlink()
            self.emb = self._embed(self.phrases)
            np.save(cache, self.emb)

    def _embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=256, normalize_embeddings=True,
                                 convert_to_numpy=True).astype(np.float32)

    def nearest(self, text: str, k: int = 30) -> list[tuple[float, str]]:
        sims = self.emb @ self._embed([text])[0]
        top = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
        return sorted(((float(sims[i]), self.phrases[i]) for i in top), reverse=True)

    def swap(self, draft: str, threshold: float = 0.72) -> str:
        """Replace each clause of `draft` with a recorded phrase that means nearly
        the same thing; clauses with no close match are kept as written."""
        clauses = [c.strip() for c in re.split(r"(?<=[,.!?;:])\s+|\s+-+\s+", draft) if c.strip()]
        if not clauses:
            return draft
        vecs = self._embed([c.strip(",.!?;:") for c in clauses])
        sims = vecs @ self.emb.T
        out = []
        for c, row in zip(clauses, sims):
            i = int(row.argmax())
            words = len(c.split())
            # Only swap real clauses, and not for something wildly shorter or longer.
            if words >= 2 and row[i] >= threshold and 0.5 <= len(self.phrases[i].split()) / words <= 2:
                out.append(self.phrases[i] + c[-1] if c[-1] in ",.!?;:" else self.phrases[i])
            else:
                out.append(c)
        return " ".join(out)
