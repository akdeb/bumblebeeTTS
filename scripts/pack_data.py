"""Pack the index for a server: `uv run python scripts/pack_data.py`.

Writes data/deploy/ with Opus copies of the audio and a bee.db that uses relative
paths. The originals are only read. Rerun to resume; finished files are kept."""

import os
import sqlite3
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bumblebee.db import DATA, DB_PATH

OUT = DATA / "deploy"


def encode(job):
    src, dst = job
    if not dst.exists():
        part = dst.with_suffix(".part")
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", src, "-vn", "-c:a", "libopus",
                        "-b:a", "48k", "-f", "ogg", part], check=True)
        part.rename(dst)
    return dst.stat().st_size


def main():
    (OUT / "audio").mkdir(parents=True, exist_ok=True)
    db = OUT / "bee.db"
    db.unlink(missing_ok=True)
    con = sqlite3.connect(db)
    with sqlite3.connect(DB_PATH) as live:
        live.backup(con)
    con.execute("DELETE FROM sources WHERE id NOT IN (SELECT source_id FROM words)")
    jobs = []
    for id_, audio in con.execute("SELECT id, audio FROM sources").fetchall():
        src = DATA / audio
        dst = OUT / "audio" / f"{src.stem}.opus"
        jobs.append((src, dst))
        # origin is a path on this machine, so keep only the file name
        con.execute("UPDATE sources SET audio=?, origin=? || ':' || replace(origin, rtrim(origin, replace(origin, '/', '')), '') WHERE id=?",
                    (f"audio/{dst.name}", str(id_), id_))
    con.commit()
    con.execute("VACUUM")
    con.close()
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 4) // 2)) as pool:
        total = sum(pool.map(encode, jobs))
    print(f"{len(jobs)} recordings, {total / 1e9:.2f} GB audio, {db.stat().st_size / 1e6:.0f} MB index in {OUT}")


if __name__ == "__main__":
    main()
