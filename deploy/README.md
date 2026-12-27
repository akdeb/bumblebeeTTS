# Put Bumblebee on a server

The server needs an LLM API key and about 2 GB of storage. It runs on CPU. These steps use Railway.

## 1. Pack the index

```sh
uv run python scripts/pack_data.py
```

This writes `data/deploy/`: Opus copies of the audio and a `bee.db` with relative paths. Your originals stay as they are.

## 2. Create the service

```sh
railway init --name bumblebee
railway add --service bumblebee
railway volume add --mount-path /data
```

In the service's **Variables** tab, set:

| Variable | Value |
|---|---|
| `BEE_LLM_URL` | Base URL of any OpenAI-compatible API, including the version, such as `https://api.example.com/v1` |
| `BEE_LLM_KEY` | API key. Set a spending limit on it. |
| `BEE_LLM_MODEL` | A small, fast chat model |
| `BEE_PER_MINUTE` | Replies per visitor per minute. Default 10. |
| `BEE_PER_DAY` | Replies per day for everyone. Default 1000. |

Then deploy and create the public link:

```sh
railway up
railway domain
```

## 3. Upload the audio

```sh
railway volume files upload --overwrite data/deploy/bee.db /bee.db
railway volume files upload data/deploy/audio /audio
railway redeploy
```

Until the upload finishes, every word uses the fallback voice.

## Run it locally

```sh
BEE_DATA=data/deploy BEE_LLM_URL=... BEE_LLM_KEY=... BEE_LLM_MODEL=... uv run python -m bumblebee.face
```

Open [localhost on port 8080](http://localhost:8080/).
