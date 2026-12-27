---
pretty_name: Bumblebee Radio
language:
- en
license: other
license_name: per-recording
license_link: https://huggingface.co/datasets/akdeb/bumblebee-radio#where-it-comes-from
task_categories:
- text-to-speech
- automatic-speech-recognition
tags:
- old-time-radio
- concatenative-tts
- word-timestamps
- music
size_categories:
- n<1K
---

# Bumblebee Radio

The voice of [bumblebeeTTS](https://huggingface.co/spaces/akdeb/bumblebeeTTS), a robot who can only talk by splicing together old radio shows and songs. It holds 646 recordings and an index of when every word is said, so any sentence can be rebuilt from real clips.

**[Talk to Bumblebee](https://huggingface.co/spaces/akdeb/bumblebeeTTS)** · [Code](https://github.com/akdeb/bumblebeeTTS) · [Demo video](https://youtu.be/UEKVJkHYtT4)

| | Recordings | Hours | Timed words | Distinct words |
|---|---|---|---|---|
| Radio | 146 | 66.4 | 593,241 | 19,864 |
| Songs | 500 | 5.2 | 24,196 | 3,568 |
| **Total** | **646** | **71.6** | **617,437** | **20,800** |

## What's inside

- **`audio/`**: every recording as 48 kbps Opus.
- **`metadata.csv`**: the table in the viewer above.
- **`bee.db`**: a SQLite index with the start and end time of every word.

| Column | Meaning |
|---|---|
| `title` | Episode or song title. Radio titles usually include the air date. |
| `type` | `radio` or `song` |
| `show_or_artist` | Radio show, or the artist |
| `words` | Number of timed words |
| `license`, `source` | Licence listed for each song, and where the recording came from |
| `transcript` | Automatic transcript, lower case without punctuation. Radio only. |

## Find a word

```python
import sqlite3
from huggingface_hub import hf_hub_download

db = sqlite3.connect(hf_hub_download("akdeb/bumblebee-radio", "bee.db", repo_type="dataset"))
rows = db.execute("""
    SELECT s.title, s.audio, w.start, w.end
    FROM words w JOIN sources s ON s.id = w.source_id
    WHERE w.token = 'midnight' ORDER BY w.score DESC LIMIT 5
""").fetchall()
```

`audio` is the file's path in this dataset, and `start` and `end` are in seconds. Two tables:

- **`sources`**: `id`, `origin`, `audio`, `duration`, `title`, `kind`
- **`words`**: `id`, `source_id`, `pos`, `token`, `start`, `end`, `score`. `pos` is the word's place in the recording, so consecutive values make a phrase. `score` is the aligner's confidence.

## Where it comes from

- **Radio:** 18 episodes each of Dimension X, Dragnet, The Great Gildersleeve, Gunsmoke, Our Miss Brooks, Richard Diamond, Suspense and X Minus One, plus two old adverts, from the [Internet Archive](https://archive.org/details/oldtimeradio).
- **Songs:** 480 thirty-second clips from the [Free Music Archive](https://huggingface.co/datasets/benjamin-paine/free-music-archive-small) and 20 full tracks from [JamendoLyrics](https://huggingface.co/datasets/jamendolyrics/jamendolyrics).

Each recording keeps its own terms. Song licences and links are in `metadata.csv`.

## How it was made

1. WhisperX transcribed the radio shows and timed each word.
2. Demucs separated the vocals of the Free Music Archive songs before the same step. JamendoLyrics comes with timings made by hand.
3. The recordings were converted to Opus.

The transcripts and timings are automatic apart from JamendoLyrics, so expect mistakes, mostly in singing and noisy scenes.
