import io
import os
from functools import lru_cache

import av
import numpy as np
from faster_whisper import WhisperModel

SAMPLE_RATE = 16_000
MAX_SECONDS = 600


@lru_cache
def get_model():
    """Load Whisper once. The first call downloads the model."""
    return WhisperModel(os.getenv("WHISPER_MODEL", "base"), device="cpu", compute_type="int8")


def load_audio(source):
    """Decode any common audio file to 16 kHz mono samples."""
    limit = MAX_SECONDS * SAMPLE_RATE
    samples = io.BytesIO()
    sample_bytes = np.dtype(np.float32).itemsize
    resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)

    def append(frame):
        for output in resampler.resample(frame):
            if samples.tell() // sample_bytes + output.samples > limit:
                raise ValueError(f"audio exceeds {MAX_SECONDS} seconds")
            samples.write(output.to_ndarray().tobytes())

    source_rate = None
    source_samples = 0
    with av.open(source, mode="r", metadata_errors="ignore") as container:
        for frame in container.decode(audio=0):
            # Downsampling can round an overlong clip back to the exact limit.
            if source_rate is None:
                source_rate = frame.sample_rate
            if not source_rate or frame.sample_rate != source_rate:
                raise ValueError("invalid or changing audio sample rate")
            source_samples += frame.samples
            if source_samples > MAX_SECONDS * source_rate:
                raise ValueError(f"audio exceeds {MAX_SECONDS} seconds")
            frame.pts = None
            append(frame)
        append(None)  # Flush delayed samples before accepting a boundary-length clip.

    if not samples.tell():
        raise ValueError("empty audio")
    return np.frombuffer(samples.getbuffer(), dtype=np.float32)


def transcribe(audio, model):
    segments, info = model.transcribe(audio, vad_filter=True)
    parts = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segments]
    return {
        "language": info.language,
        "duration": len(audio) / SAMPLE_RATE,
        "text": " ".join(p["text"] for p in parts),
        "segments": parts,
    }
