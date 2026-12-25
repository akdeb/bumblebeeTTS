# Bumblebee

Bumblebee speaks by cutting words and phrases out of old radio broadcasts and songs. It stitches the clips together, adds tuning noise at pauses and filters the result through a car-speaker effect. Give it a line to read, or talk to the animated face and let a local language model write the reply.

## Quickstart on an Apple Silicon Mac

### 1. Install the tools

The project uses Python 3.11, [uv](https://docs.astral.sh/uv/) and FFmpeg. Keep an internet connection for the initial downloads. The repository excludes audio, model weights and the SQLite index.

```sh
brew install uv ffmpeg
git clone https://github.com/akdeb/bumblebee.git
cd bumblebee
uv sync --frozen
```

### 2. Download and index one radio episode

```sh
uv run bee fetch OTRR_Dragnet_Singles --limit 1
uv run bee ingest data/raw/OTRR_Dragnet_Singles
uv run bee stats
```

`fetch` downloads MP3s from the Internet Archive. `ingest` converts them to 24 kHz mono FLAC, transcribes the speech and stores word timestamps in SQLite. Expect the first run to take longer while it downloads the models. Check for a nonzero word count before continuing.

You can also start with your own English speech recording. Replace the first two commands with `uv run bee ingest ~/Downloads/recording.wav`.

### 3. Hear the first line

```sh
uv run bee say "get in the car, we need to go now" --seed 7 --dry-run
uv run bee say "get in the car, we need to go now" --seed 7 --tts tinyvoca --play
```

Look for `[db ]` in the plan to see the recording and timestamp for each cut. `[tts]` marks missing words. One episode has a small vocabulary, so the first line may use mostly synthesized speech. TinyVoca runs on CPU and needs no reference recording. The second command writes `data/out.wav` and plays it with `afplay`.

### 4. Talk to the face

```sh
uv tool install mlx-lm
uv run bee face --tts tinyvoca --open
```

Open [localhost on port 8848](http://127.0.0.1:8848/) if the browser doesn't open automatically. Press Play to test the voice, type a message with the keyboard button, or select **Start talking** and allow microphone access. Pause after your question. The first reply loads Qwen locally. Press Escape to end the conversation or Ctrl-C in the terminal to stop the server. Drag the head to rotate it.

The browser needs WebGL 2. The repo includes Three.js 0.186.1 under the [MIT licence](src/bumblebee/web/three.LICENSE). No npm install is needed. Opening `src/bumblebee/web/index.html` directly lets you animate a local audio file. Live conversation needs the Python server.

## Build a larger index

The two Hugging Face datasets supply songs. The radio episodes and adverts come from the [Internet Archive](https://archive.org/details/oldtimeradio). The commands below add material to the same index.

### Radio

```sh
uv run bee fetch OTRR_Dragnet_Singles OTRR_Gunsmoke_Singles OTRR_X_Minus_One_Singles --limit 3
uv run bee ingest data/raw/OTRR_Dragnet_Singles data/raw/OTRR_Gunsmoke_Singles data/raw/OTRR_X_Minus_One_Singles
uv run bee stats
```

The limit is **per collection**, so this selects up to nine episodes in total, including the first one. Repeating the command with the same seed reuses existing files. Ingest skips previously indexed paths. Point it at the radio folders specifically. Ingesting all of `data/raw` after importing songs can index the music again as speech.

### Hugging Face datasets

| Dataset | What the importer uses | Indexing |
|---|---|---|
| [jamendolyrics/jamendolyrics](https://huggingface.co/datasets/jamendolyrics/jamendolyrics) | English subset in `subsets/en/`, including `metadata.jsonl` and the referenced MP3s | Uses the supplied word timings directly. No transcription or vocal separation. |
| [benjamin-paine/free-music-archive-small](https://huggingface.co/datasets/benjamin-paine/free-music-archive-small) | 30-second excerpts from Parquet shards with English language metadata, audio bytes and no instrumental flag | Demucs isolates vocals, then WhisperX transcribes and aligns them. Playback uses the original mix. Tracks with fewer than eight timed words are skipped. |

Both commands download and index in one step. Use recordings you have permission to work with. Review track-specific licences and attribution in `data/raw/jamendolyrics/CREDITS.txt` and `data/raw/fma/CREDITS.txt` before sharing any output. Check individual radio items too.

```sh
uv run bee songs jamendo --limit 20
uv run bee songs fma --shards 1
uv run bee stats
```

JamendoLyrics is the faster import. One FMA shard is roughly 500 MB and can take considerably longer to process. `--shards 15` selects the first 15 sorted shards, including the first one. The local run used all 15 at [revision d291bdb](https://huggingface.co/datasets/benjamin-paine/free-music-archive-small/tree/d291bdb4c842bd5f007c60f9d3d6ba73199cd1c0). The importer follows the current dataset by default.

To index your own music, use `uv run bee ingest ~/Music/my-album --music`. Restart an open face or chat session after adding files so it reloads the index.

### What went into the development index

| Source | Recordings with timed words | Timed words |
|---|---:|---:|
| Internet Archive radio and adverts | 146 | 593,241 |
| JamendoLyrics | 20 | 5,693 |
| FMA Small | 480 | 18,503 |
| **Total** | **646** | **617,437** |

This local snapshot has 71.6 hours of indexed audio and 20,800 distinct words. `bee stats` reports **957 sources** because it includes 311 skipped FMA entries with no timed words. The database keeps those rows to avoid processing them again. A fresh import may produce different counts.

<details>
<summary>Internet Archive collection IDs used in this snapshot</summary>

We indexed 18 episodes from each of these eight collections and two recordings from `Old_Radio_Adverts_01`.

- `OTRR_Dimension_X_Singles`
- `OTRR_Dragnet_Singles`
- `OTRR_Gunsmoke_Singles`
- `OTRR_Our_Miss_Brooks_Singles`
- `OTRR_Richard_Diamond_Private_Detective_Singles`
- `OTRR_Suspense_Singles`
- `OTRR_X_Minus_One_Singles`
- `Otrr_The_Great_Gildersleeve_Singles`

</details>

The raw files live in `data/raw/`, normalized audio in `data/audio/` and timestamps in `data/bee.db`. The index contains absolute audio paths. Keep the audio and database together at the original location or rebuild in a fresh checkout after moving.

## Try different models

### Change the chat model or input

```sh
uv run bee talk --text --plan --tts tinyvoca
uv run bee talk --plan --tts tinyvoca
uv run bee face --model mlx-community/Qwen3.5-9B-MLX-4bit --port 8767 --tts tinyvoca --open
```

The first command takes typed input and plays spoken replies. The second listens through the mic. The third tries a larger model in the browser. Run one at a time. `--port` selects the MLX server, which defaults to 8765 and is reused if available. Use a fresh port when switching models. `--http-port` changes the face's browser port.

### Compare clip selection and fallback voices

```sh
uv run bee say "get in the car" --prefer speech --seed 7 --dry-run
uv run bee say "get in the car" --prefer song --seed 7 --dry-run
uv run bee say "check the wifi password" --tts phonon --play
uv run bee say "check the wifi password" --tts kokoro --play
```

`--prefer` biases the planner toward speech or songs. A longer match can still win across categories. `--prefer any` removes the bias. The fallback voice only affects words missing from the index, so check the plan for `[tts]` when comparing voices. `--tts static` replaces gaps with tuning noise. Use `--no-fx` to hear the raw stitch or `-o` to keep separate WAVs.

### Enable the default radio announcer

`say`, `talk`, `face` and the Mac launcher default to `--tts radio`. This requires a separate MLX Audio environment and a reference voice. The reference files are local and **do not ship with the repository**.

```sh
uv tool install "mlx-audio[tts]==0.6.2" --with librosa
mkdir -p data/voices
```

Place a clean recording of a voice you have permission to use at `data/voices/radio.wav` and its exact transcript at `data/voices/radio.txt`. The development setup used about 12 seconds of speech. The worker expects the tool's Python at `~/.local/share/uv/tools/mlx-audio/bin/python`.

```sh
uv run bee say "check the wifi password" --tts radio --play
uv run bee face --open
```

You can now double-click `Bumblebee.command` in Finder. If the radio worker stops, the face switches to TinyVoca for missing words. To skip voice cloning entirely, use the explicit `--tts tinyvoca` commands above.

### Model inventory

| Stage | Model or checkpoint | When it runs |
|---|---|---|
| English transcription | [Systran/faster-whisper-small.en](https://huggingface.co/Systran/faster-whisper-small.en) | WhisperX during ingest and faster-whisper for the mic, CPU int8. Change the ingest size with `bee ingest PATH --model medium.en`. |
| English word alignment | [WhisperX](https://github.com/m-bain/whisperX) with torchaudio `WAV2VEC2_ASR_BASE_960H` | After transcription during ingest |
| Vocal separation | [Demucs](https://github.com/adefossez/demucs) `htdemucs` | FMA and `ingest --music` only, using MPS when available |
| Chat | [mlx-community/Qwen3.5-4B-MLX-4bit](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit) | Default for `talk` and `face` through `mlx_lm.server` |
| Radio voice | [mlx-community/Qwen3-TTS-12Hz-0.6B-Base-4bit](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-0.6B-Base-4bit) | Default fallback through MLX Audio |
| CPU voices | [n4ze3m/tiny-voca](https://huggingface.co/n4ze3m/tiny-voca), [gradium/phonon-31m-en](https://huggingface.co/gradium/phonon-31m-en) with [gradium/phonon-voices](https://huggingface.co/gradium/phonon-voices), [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | Optional `tinyvoca`, `phonon` and `kokoro` fallbacks |
| Phrase embeddings | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Optional phrase retrieval for `talk --rewrite` |
| Fine-tuning teacher | `mlx-community/Qwen3.8-27B-4bit` | Configured in `finetune.py` for experimental drafting and scoring. Normal conversations use the chat model above. |

### Experimental dialogue modes

By default the planner uses the model's reply as written. Try these independently in the terminal.

```sh
uv run bee talk --text --plan --tts tinyvoca --rewrite
uv run bee talk --text --plan --tts tinyvoca --decode
```

`--rewrite` retrieves recorded phrases and asks for a second draft. `--decode` uses a constrained decoder on port 8766 that favors consecutive recorded words. Both can trade meaning for fewer cuts. Finish importing first because `bee talk` pauses running imports until it exits.

## How it works

| File | Job |
|---|---|
| `fetch.py` | Pulls MP3s from an Archive.org item into `data/raw/`. |
| `ingest.py` | ffmpeg → 24 kHz mono FLAC, WhisperX transcription + wav2vec2 forced alignment, one row per word in SQLite. With `--music`, Demucs (on the Apple GPU) isolates the vocals first. |
| `songs.py` | JamendoLyrics (human word timings, no transcription) and Free Music Archive small (filtered to English vocal tracks, run through the `--music` path). Credits and licences land in `data/raw/*/CREDITS.txt`. |
| `planner.py` | Finds every exact phrase (up to 8 words) the corpus has said, then a DP picks the fewest clips to cover the sentence, with a small cost for the non-preferred source kind. Candidates are ranked by alignment confidence and by how much silence surrounds them, since cuts in a pause sound clean. |
| `fallback.py` | Sound for words no recording has: the cloned radio voice, tuning static, or another TTS. |
| `radio_voice.py` | Worker run under the mlx-audio tool: Qwen3-TTS 0.6B cloning `data/voices/radio.wav`. |
| `phrasebook.py` | Natural recorded phrases and meaning-based lookup for `bee talk`. |
| `chat.py` | Runs microphone input, the language model server and the terminal conversation loop. |
| `face.py` and `web/` | Serve the browser UI and use the playback waveform to animate the grille, jaw and eyes. |
| `stitch.py` | Slices, RMS-matches, crossfades, adds static where the text pauses, then one 300 Hz–3.8 kHz band-pass + compression + saturation over everything. |

## CPU fallback benchmarks

Measured on 12 out-of-corpus phrases ("deploy kubernetes", "wifi password", ...), each run
through the radio filter and transcribed back with Whisper, on an Apple Silicon CPU:

| Engine | Size | Voices | Load | Per phrase | Words heard right |
|---|---|---|---|---|---|
| `phonon` | 31M | 37 English | 3.2 s | 45 ms | 19/20 |
| `tinyvoca` | 4.5M | 2, pitch-varied | 0.4 s | 6 ms | 18/20 |
| `kokoro` | 82M | 12 used | 9.7 s | 735 ms | 17/20 |

## Speed and size

- Radio drama: about 9,000 indexed words per hour of audio, with indexing at roughly 6x realtime.
- FMA songs: about 6.5 s per 30-second track including vocal separation in the development run.

## Not built yet

- Semantic mode: a vector index of whole lyric lines / quotes so "I'm sorry" can become one iconic clip instead of literal words.
- Opus or neural-codec storage (FLAC is roughly 130 MB/hour).
