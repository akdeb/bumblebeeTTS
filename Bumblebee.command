#!/bin/zsh
cd "${0:A:h}" || exit 1
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
# Avoid network checks on repeat launches with the default models installed.
hub="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
cached=1
for model in Systran--faster-whisper-small.en mlx-community--Qwen3.5-4B-MLX-4bit mlx-community--Qwen3-TTS-12Hz-0.6B-Base-4bit n4ze3m--tiny-voca; do
  dir="$hub/models--$model"
  [[ -f "$dir/refs/main" && -d "$dir/snapshots/$(<"$dir/refs/main")" ]] || cached=0
done
if (( cached )); then
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
fi
if [[ -x .venv/bin/bee ]]; then
  exec .venv/bin/bee face --open
else
  exec uv run bee face --open
fi
