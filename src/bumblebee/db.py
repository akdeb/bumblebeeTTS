"""SQLite word index: every aligned word of every ingested source."""

import os
import re
import sqlite3
from pathlib import Path

DATA = Path(os.environ.get("BEE_DATA") or Path(__file__).resolve().parents[2] / "data")
DB_PATH = DATA / "bee.db"
AUDIO_DIR = DATA / "audio"  # normalised 24 kHz mono FLAC copies we slice from
RAW_DIR = DATA / "raw"  # downloaded originals
SR = 24000

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY,
    origin TEXT UNIQUE,      -- original file path
    audio TEXT,              -- path of the FLAC we slice from
    duration REAL
);
CREATE TABLE IF NOT EXISTS words (
    id INTEGER PRIMARY KEY,
    source_id INTEGER REFERENCES sources(id),
    pos INTEGER,             -- word position within the source transcript
    token TEXT,              -- normalised word
    start REAL,
    end REAL,
    score REAL               -- forced-alignment confidence
);
CREATE INDEX IF NOT EXISTS words_token ON words(token);
CREATE INDEX IF NOT EXISTS words_source ON words(source_id, pos);
"""

_strip = re.compile(r"[^a-z0-9']+")


def normalize(word: str) -> str:
    """'Hello,' -> 'hello'. Curly apostrophes folded, edge apostrophes dropped."""
    return _strip.sub("", word.lower().replace("’", "'")).strip("'")


def add_source(con, origin: str, audio: str, duration: float, title: str, rows: list[tuple],
               kind: str = "speech") -> None:
    """rows: (pos, token, start, end, score)"""
    cur = con.execute(
        "INSERT INTO sources(origin, audio, duration, title, kind) VALUES (?,?,?,?,?)",
        (origin, audio, duration, title, kind),
    )
    con.executemany(
        "INSERT INTO words(source_id,pos,token,start,end,score) VALUES (?,?,?,?,?,?)",
        [(cur.lastrowid, *r) for r in rows],
    )
    con.commit()


def tokenize(text: str) -> list[str]:
    return [t for t in (normalize(w) for w in text.split()) if t]


def connect() -> sqlite3.Connection:
    DATA.mkdir(exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA)
    cols = {r[1] for r in con.execute("PRAGMA table_info(sources)")}
    if "title" not in cols:
        con.execute("ALTER TABLE sources ADD COLUMN title TEXT")
    if "kind" not in cols:  # 'speech' (radio etc.) or 'song'
        con.execute("ALTER TABLE sources ADD COLUMN kind TEXT DEFAULT 'speech'")
        con.execute("UPDATE sources SET kind='song' WHERE title LIKE '♪%'")
        con.commit()
    return con
