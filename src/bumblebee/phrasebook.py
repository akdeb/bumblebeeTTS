"""The phrases the corpus can say in one cut, and lookup by meaning.

Two kinds, both real recordings the planner can slice out whole:
  clean  - 2-8 words a speaker or singer delivered between two pauses (long runs
           are split at their biggest breaths). These cut most naturally.
  inner  - any other 3-6 word stretch of continuous speech. Many more of them;
           the cut may land mid-sentence.
Lookups prefer clean phrases when both fit."""

import hashlib
from collections import defaultdict

import numpy as np

from .db import DATA
from .planner import Index

PAUSE = 0.18  # seconds of silence that marks a phrase boundary
MIN_WORDS, MAX_WORDS = 2, 8
INNER = (3, 6)  # lengths of mid-speech sequences to include
CLEAN_BONUS = 0.04  # similarity bonus for a phrase said in one breath

STOP = set("""a an the and or but so of to in on at for with from by is am are was were be been
being it its it's this that these those i me my you your he him his she her we us our they them
their what who how when where why not no yes do does did don't i'm you're just very really oh
uh um well yeah""".split())


def _content(words) -> set[str]:
    return {w for w in words if w not in STOP and len(w) > 2}


class Phrasebook:
    def __init__(self, index: Index, inner: bool = True):
        ix = self.index = index
        clean: set[str] = set()
        found: set[str] = set()

        def add(rows, into):
            if ix._quality(rows[0], len(rows)) is not None:
                into.add(" ".join(ix.tok[r] for r in rows))

        def split(rows):
            """Break a long run at its biggest breath until each piece fits."""
            if len(rows) <= MAX_WORDS:
                if len(rows) >= MIN_WORDS:
                    add(rows, clean)
                return
            # never leave a one-word stub on either side
            cut = max(range(MIN_WORDS, len(rows) - MIN_WORDS + 1),
                      key=lambda k: ix.start[rows[k]] - ix.end[rows[k - 1]])
            split(rows[:cut])
            split(rows[cut:])

        run: list[int] = []
        for i in range(len(ix.tok)):
            if run and not (ix._adjacent(run[-1]) and ix.start[i] - ix.end[run[-1]] < PAUSE):
                split(run)
                run = []
            run.append(i)
        split(run)

        if inner:
            lo, hi = INNER
            for i in range(len(ix.tok)):
                n = 1
                while n < hi and ix._adjacent(i + n - 1):
                    n += 1
                    if n >= lo:
                        add(range(i, i + n), found)

        # A word only one source ever says is often a name or show-specific
        # ("amy", "eggman"): phrases with one rarely fit a conversation. (Source counts
        # can't tell names from vocabulary beyond that: "hurry" and "marshall" both
        # appear in two sources.)
        word_sources: dict[str, set[int]] = defaultdict(set)
        for t, sid in zip(ix.tok, ix.src):
            word_sources[t].add(sid)
        rare = {w for w, ss in word_sources.items() if len(ss) < 2}

        def keep(p):  # needs a content word ("of the" says nothing) and no rare word
            words = p.split()
            return len(_content(words)) >= 1 and not any(w in rare for w in words)

        # phrase -> said in one breath?
        self.phrases = {p: True for p in clean if keep(p)}
        self.phrases.update({p: False for p in found - clean if keep(p)})

    def __len__(self):
        return len(self.phrases)

    @property
    def n_clean(self) -> int:
        return sum(self.phrases.values())


class Meaning:
    """Phrase embeddings (all-MiniLM-L6-v2) for matching by meaning, cached on disk."""

    def __init__(self, book: Phrasebook):
        import torch
        from sentence_transformers import SentenceTransformer

        self.phrases = sorted(book.phrases)
        self.clean = np.array([book.phrases[p] for p in self.phrases])
        key = hashlib.sha1("\n".join(self.phrases).encode()).hexdigest()[:12]
        cache = DATA / f"phrase-emb-{key}.npy"
        name = "sentence-transformers/all-MiniLM-L6-v2"
        if cache.exists():
            self.model = SentenceTransformer(name, device="cpu")
            self.emb = np.load(cache)
        else:
            # A one-off job over up to ~100k phrases: use the GPU if there is one.
            device = "mps" if torch.backends.mps.is_available() else "cpu"
            self.model = SentenceTransformer(name, device=device)
            print(f"embedding {len(self.phrases):,} phrases (once; cached afterwards) ...")
            self.emb = self._embed(self.phrases)
            for old in DATA.glob("phrase-emb-*.npy"):
                old.unlink()
            np.save(cache, self.emb)
            self.model = SentenceTransformer(name, device="cpu")  # one query at a time: CPU is quicker

    def _embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=512, normalize_embeddings=True,
                                 convert_to_numpy=True).astype(np.float32)

    def nearest(self, text: str, k: int = 25) -> list[tuple[float, str]]:
        """The k phrases closest in meaning, favouring ones said in one breath.
        Near-duplicates (one phrase inside another) are collapsed to the longer."""
        sims = self.emb @ self._embed([text])[0] + CLEAN_BONUS * self.clean
        top = np.argpartition(-sims, min(4 * k, len(sims) - 1))[: 4 * k]
        ranked = sorted(((float(sims[i]), self.phrases[i]) for i in top), reverse=True)
        out: list[tuple[float, str]] = []
        for s, p in ranked:
            padded = f" {p} "
            if any(padded in f" {q} " or f" {q} " in padded for _, q in out):
                continue
            out.append((s, p))
            if len(out) == k:
                break
        return out
