import os
from functools import lru_cache

from faster_whisper import WhisperModel, decode_audio

SAMPLE_RATE = 16_000
MAX_SECONDS = 600


@lru_cache
def get_model():
    """Load Whisper once. The first call downloads the model."""
    return WhisperModel(os.getenv("WHISPER_MODEL", "base"), device="cpu", compute_type="int8")


def load_audio(source):
    """Decode any common audio file to 16 kHz mono samples."""
    audio = decode_audio(source, sampling_rate=SAMPLE_RATE)
    seconds = len(audio) / SAMPLE_RATE
    if not 0 < seconds <= MAX_SECONDS:
        raise ValueError(f"audio must be between 0 and {MAX_SECONDS} seconds")
    return audio


def transcribe(audio, model):
    segments, info = model.transcribe(audio, vad_filter=True)
    parts = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segments]
    return {
        "language": info.language,
        "duration": len(audio) / SAMPLE_RATE,
        "text": " ".join(p["text"] for p in parts),
        "segments": parts,
    }
