"""Write data/deploy/metadata.csv, the table shown on the Hugging Face dataset page."""

import csv
import html
import re
import sqlite3
from pathlib import Path

from bumblebee.db import DATA, DB_PATH

OUT = DATA / "deploy"
SHOWS = {"OTRR_Dimension_X_Singles": "Dimension X", "OTRR_Dragnet_Singles": "Dragnet",
         "OTRR_Gunsmoke_Singles": "Gunsmoke", "OTRR_Our_Miss_Brooks_Singles": "Our Miss Brooks",
         "OTRR_Richard_Diamond_Private_Detective_Singles": "Richard Diamond, Private Detective",
         "OTRR_Suspense_Singles": "Suspense", "OTRR_X_Minus_One_Singles": "X Minus One",
         "Otrr_The_Great_Gildersleeve_Singles": "The Great Gildersleeve", "Old_Radio_Adverts_01": "Old radio adverts"}


def key(text):
    return re.sub(r"[^a-z0-9]", "", html.unescape(text).lower())


def credits():
    """{artist and title: (license, link)} from the notes saved when the songs were downloaded."""
    found = {}
    for path in (DATA / "raw").glob("*/CREDITS.txt"):
        for line in path.read_text().splitlines():
            if m := re.match(r"(.*) \(([^()]*)\) (https?://\S+)$", line):
                found[key(m[1])] = m[2], m[3]
    return found


def main():
    folder = {i: Path(o).parent.name for i, o in sqlite3.connect(DB_PATH).execute("SELECT id, origin FROM sources")}
    con, known, unmatched = sqlite3.connect(OUT / "bee.db"), credits(), []
    with open(OUT / "metadata.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["file_name", "title", "type", "show_or_artist", "words", "license", "source", "transcript"])
        for id_, audio, title, kind in con.execute("SELECT id, audio, title, kind FROM sources ORDER BY kind DESC, title"):
            words = [w for w, in con.execute("SELECT token FROM words WHERE source_id=? ORDER BY pos", (id_,))]
            title = html.unescape(title).removeprefix("♪ ")
            if kind == "song":
                artist = title.split(" - ")[0]
                license_, source = known.get(key(title), ("", ""))
                if not source:
                    unmatched.append(title)
                out.writerow([audio, title, "song", artist, len(words), license_, source, ""])
            else:
                item = folder[id_]
                out.writerow([audio, title.replace("_", " "), "radio", SHOWS[item], len(words), "",
                              f"https://archive.org/details/{item}", " ".join(words)])
    print(f"{len(unmatched)} songs without a credit line: {unmatched[:8]}")


if __name__ == "__main__":
    main()
