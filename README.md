<div align="center">

<img src="docs/assets/logo.svg" width="112" height="112" alt="Bumblebee logo">

# Bumblebee

**A voice stitched together from old radio broadcasts and songs.**

**[Talk to Bumblebee live →](https://huggingface.co/spaces/akdeb/bumblebeeTTS)** · [Watch the video](https://youtu.be/UEKVJkHYtT4)

<a href="https://youtu.be/UEKVJkHYtT4"><img src="docs/assets/demo.gif" width="560" alt="Bumblebee's face saying: Hey pal! Just a yellow robot with a broken voice box. But I'm here for ya!"></a>

</div>

Give Bumblebee a line to read, or talk to the animated face and let a local language model reply. It finds the words in real recordings, cuts them out, and plays them back through a car-speaker filter with tuning noise in the pauses.

## Quickstart

You need an Apple Silicon Mac. The first run downloads the models.

```sh
brew install uv ffmpeg
git clone https://github.com/akdeb/bumblebeeTTS.git
cd bumblebeeTTS
uv sync --frozen
```

**Index a radio episode**

```sh
uv run bee fetch OTRR_Dragnet_Singles --limit 1
uv run bee ingest data/raw/OTRR_Dragnet_Singles
```

**Say something**

```sh
uv run bee say "get in the car, we need to go now" --tts tinyvoca --play
```

Words missing from the index are synthesized, so one episode will lean on the fallback voice. [Add more recordings](docs/guide.md#build-a-larger-index) to hear more real clips.

**Talk to the face**

```sh
uv tool install mlx-lm
uv run bee face --tts tinyvoca --open
```

Select **Start** and allow microphone access. Bumblebee says hello, then listens. Drag the head to rotate it.

## How it works

1. **Ingest:** WhisperX transcribes each recording and stores a timestamp for every word in SQLite.
2. **Plan:** the planner covers your sentence with as few clips as it can, favoring long phrases and clean cuts.
3. **Stitch:** clips are level-matched, crossfaded and run through the radio filter. A small TTS model fills any gaps.

## Learn more

- [Browse the live demo’s clips](https://huggingface.co/datasets/akdeb/bumblebee-radio) on Hugging Face
- [Add radio, songs or your own music](docs/guide.md#build-a-larger-index)
- [Change the chat model or fallback voice](docs/guide.md#try-different-models)
- [Code layout](docs/guide.md#how-it-works) and [benchmarks](docs/guide.md#cpu-fallback-benchmarks)

The repo ships no audio or model weights. Check the licence of each recording before sharing output. Three.js is included under the [MIT licence](src/bumblebee/web/three.LICENSE).
