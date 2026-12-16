# Speech-to-Text API

Upload an audio file and get a timestamped transcript. Uses Whisper (through `faster-whisper`) and FastAPI. Built as a learning project with AI assistance.

## Run
```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app
```
Open http://127.0.0.1:8000 to upload or record audio and play back each timed line. API docs are at `/docs`. The first request downloads the model. Set `WHISPER_MODEL` to `tiny`, `base` (default) or `small`.

## How it works
1. The upload is size-checked (25 MB).
2. Audio is decoded and resampled to 16 kHz mono; clips over 10 minutes are rejected.
3. Whisper transcribes it, with voice activity detection to skip silence.

## Test and evaluate
```bash
pip install -r requirements-dev.txt
python -m pytest                # uses a fake model
python evaluate.py samples      # word error rate and speed on your own clips
```

## Docker
```bash
docker build -t stt-api .
docker run -p 8000:8000 stt-api
```

## Limitations
No model training or fine-tuning, no live streaming, no authentication. The normaliser is tuned for English. Accuracy has not been benchmarked yet.
