FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends git libatomic1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY deploy/requirements.txt deploy/
RUN pip install --no-cache-dir -r deploy/requirements.txt
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 HF_HOME=/models BEE_ASR=base.en BEE_DATA=/data OMP_NUM_THREADS=2
# Bake the models in so a restart doesn't download them again.
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('base.en', device='cpu', compute_type='int8')" \
 && python -c "from huggingface_hub import snapshot_download as d; d('n4ze3m/tiny-voca', allow_patterns=['config.json', 'onnx/*', 'phonemizer/*'])"
ENV HF_HUB_OFFLINE=1
COPY src src
CMD ["python", "-m", "bumblebee.face"]
