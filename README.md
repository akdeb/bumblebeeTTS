# bumblebee

Text-to-speech that talks like Bumblebee: every sentence is stitched together from
snippets of real radio broadcasts and songs, with static at the pauses.

```
text ─► phrase planner ─► said on the radio? ─ yes ─► slice the radio clip
                              │ no
                              ▼
                         sung in a song? ─ yes ─► slice the song clip
                              │ no
                              ▼
                     Phonon TTS, random voice
                              │
                              ▼
   loudness match ─► crossfades, static at punctuation ─► car-speaker filter ─► wav
```

## Setup

Built for macOS on Apple Silicon. Needs [uv](https://docs.astral.sh/uv/) and `ffmpeg`
(`brew install ffmpeg`); `bee talk` also needs the `mlx-lm` tool (`uv tool install mlx-lm`).

```sh
git clone https://github.com/akdeb/bumblebee && cd bumblebee
uv sync
```

No audio ships with this repo: you build your own clip index from the sources below.
A starter index (10 radio episodes + 20 songs) takes about 30 minutes to build:

```sh
uv run bee fetch OTRR_Dragnet_Singles OTRR_Gunsmoke_Singles OTRR_X_Minus_One_Singles --limit 3
uv run bee ingest data/raw
uv run bee songs
```

## Use

```sh
uv run bee fetch OTRR_Dragnet_Singles --limit 5   # download from an Archive.org item
uv run bee ingest data/raw                        # transcribe + align into data/bee.db
uv run bee songs                                  # 20 CC songs with hand-aligned lyrics (JamendoLyrics)
uv run bee songs fma --shards 15                  # ~1,400 English CC songs (Free Music Archive), transcribed locally
uv run bee ingest ~/Music/some-album --music      # your own music: Demucs vocals, then WhisperX
uv run bee stats
uv run bee say "get in the car, we need to go now" --play
```

`say` prints the plan (which show or ♪ song each phrase came from), writes `data/out.wav`, and takes:

| Option | Meaning |
|---|---|
| `--prefer speech\|song\|any` | `speech` (default): radio first, songs fill the gaps. A clip of the non-preferred kind still wins when it saves a whole cut. |
| `--tts phonon\|tinyvoca\|kokoro` | Engine for words nobody in the corpus said. |
| `--static 0..1` | Chance of a dial-spin at a cut that isn't a punctuation pause. |
| `--seed N` | Repeatable clip and voice choices. |
| `--no-fx`, `--dry-run`, `-o`, `--play` | Raw stitch, plan only, output path, play when done. |

## Talk to it

```sh
uv run bee talk --plan
```

Hands-free voice conversation: speak, pause, and Bumblebee answers through the speakers.
Your speech is transcribed with faster-whisper (`small.en`, CPU); the reply comes from a
local LLM (default `mlx-community/Qwen3.5-4B-MLX-4bit`, run by the global `mlx_lm.server`
tool on port 8765, started and stopped automatically) told to answer in under 25 plain
words; then the reply is planned and stitched like `say`.

By default Bumblebee **talks in recorded phrases where they fit**. `phrasebook.py` collects
every 2–8 word run that a speaker or singer delivered between two pauses (long runs are split
at their biggest breaths), drops phrases with words only one or two sources ever say (names,
show-specific words), and embeds them with `all-MiniLM-L6-v2`. Each turn, the 25 phrases
closest in meaning to what you said, plus a few everyday staples, go into the system prompt,
and the LLM is told to use one word for word when it says what it means, and plain words
otherwise. On a 6-turn test this gave about 3 words per clip and 100% real audio, with
replies judged as sensible as unconstrained ones, at a median of about 1.5 s per reply.
`--free` turns it off.

While `bee talk` runs, any `bee songs` / `bee ingest` import is paused (they compete for the
GPU and made replies 2–4x slower) and resumed when you quit.

## How it works

| File | Job |
|---|---|
| `fetch.py` | Pulls MP3s from an Archive.org item into `data/raw/`. |
| `ingest.py` | ffmpeg → 24 kHz mono FLAC, WhisperX transcription + wav2vec2 forced alignment, one row per word in SQLite. With `--music`, Demucs (on the Apple GPU) isolates the vocals first. |
| `songs.py` | JamendoLyrics (human word timings, no transcription) and Free Music Archive small (filtered to English vocal tracks, run through the `--music` path). Credits and licences land in `data/raw/*/CREDITS.txt`. |
| `planner.py` | Finds every exact phrase (up to 8 words) the corpus has said, then a DP picks the fewest clips to cover the sentence, with a small cost for the non-preferred source kind. Candidates are ranked by alignment confidence and by how much silence surrounds them, since cuts in a pause sound clean. |
| `fallback.py` | Fallback TTS with a random voice per clip. |
| `phrasebook.py` | Natural recorded phrases and meaning-based lookup for `bee talk`. |
| `chat.py` | `bee talk`: mic listener with noise-calibrated start/stop detection, faster-whisper, the LLM server, and the speak loop. |
| `stitch.py` | Slices, RMS-matches, crossfades, adds static where the text pauses, then one 300 Hz–3.8 kHz band-pass + compression + saturation over everything. |

## Fallback engines

Measured on 12 out-of-corpus phrases ("deploy kubernetes", "wifi password", ...), each run
through the radio filter and transcribed back with Whisper, on an Apple Silicon CPU:

| Engine | Size | Voices | Load | Per phrase | Words heard right |
|---|---|---|---|---|---|
| `phonon` (default) | 31M | 37 English | 3.2 s | 45 ms | 19/20 |
| `tinyvoca` | 4.5M | 2, pitch-varied | 0.4 s | 6 ms | 18/20 |
| `kokoro` | 82M | 12 used | 9.7 s | 735 ms | 17/20 |

## Speed and size

- Radio drama: about 9,000 indexed words per hour of audio; indexing at roughly 6x realtime.
- FMA songs: about 6.5 s per 30-second track including vocal separation; roughly 1 in 3 "English" tracks has too few words and is skipped.

## Data and models

Nothing below is redistributed here; each is downloaded on first use.

**Audio sources**

| Source | What | Licence |
|---|---|---|
| [Archive.org Old Time Radio](https://archive.org/details/oldtimeradio) (e.g. `OTRR_Dragnet_Singles`, `OTRR_Gunsmoke_Singles`) | 1940s–60s radio drama and adverts | Generally public domain; check each item |
| [jamendolyrics/jamendolyrics](https://huggingface.co/datasets/jamendolyrics/jamendolyrics) | 20 English songs with hand-aligned word timings | Per song CC (many NC / ND) |
| [benjamin-paine/free-music-archive-small](https://huggingface.co/datasets/benjamin-paine/free-music-archive-small) | Free Music Archive tracks, filtered to English vocals | Per track CC (many NC / ND) |

`bee songs` writes every song's artist, title, licence and link to `data/raw/*/CREDITS.txt`.
Many songs are non-commercial and/or no-derivatives: fine for personal experiments, but
don't publish collages that contain them.

**Models**

| Job | Model |
|---|---|
| Transcription + word alignment | [WhisperX](https://github.com/m-bain/whisperX) with `small.en` and wav2vec2 alignment |
| Vocal separation (songs) | [Demucs](https://github.com/adefossez/demucs) `htdemucs` |
| Fallback voices | [gradium/phonon-31m-en](https://huggingface.co/gradium/phonon-31m-en), [n4ze3m/tiny-voca](https://huggingface.co/n4ze3m/tiny-voca), [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) |
| Phrase meaning | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| Conversation (`bee talk`) | [mlx-community/Qwen3.5-4B-MLX-4bit](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit) via `mlx_lm.server` |
| Speech input (`bee talk`) | faster-whisper `small.en` |

## Not built yet

- Semantic mode: a vector index of whole lyric lines / quotes so "I'm sorry" can become one iconic clip instead of literal words.
- Opus or neural-codec storage (FLAC is ~130 MB/hour; fine up to tens of hours).
