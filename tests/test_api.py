import io
import wave
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.transcribe import get_model
from evaluate import normalise


class FakeModel:
    """Stands in for Whisper so tests run without a download."""

    def transcribe(self, audio, **_):
        segment = SimpleNamespace(start=0.0, end=1.0, text=" hello world ")
        return [segment], SimpleNamespace(language="en")


app.dependency_overrides[get_model] = FakeModel
client = TestClient(app)


def wav(seconds, rate=8000):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"\0\0\0\0" * round(rate * seconds))
    return buffer.getvalue()


def post(data):
    return client.post("/transcribe", files={"file": ("a.wav", data)})


def test_transcribes_and_resamples():
    body = post(wav(1)).json()
    assert body["text"] == "hello world"
    assert abs(body["duration"] - 1) < 0.05


def test_rejects_bad_and_empty_audio():
    assert post(b"not audio").status_code == 400
    assert post(wav(0)).status_code == 400


def test_normalise():
    assert normalise("Hello,  World! It's") == "hello world it's"


def test_serves_page():
    assert "Speech to Text" in client.get("/").text


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 48000, 96000])
def test_resampled_duration_boundary(monkeypatch, rate):
    monkeypatch.setattr("app.transcribe.MAX_SECONDS", 1)
    assert post(wav(1, rate)).json()["duration"] == 1
    assert post(wav(1 + 1 / rate, rate)).status_code == 400


def test_stops_reading_overlong_audio(monkeypatch):
    from app.transcribe import load_audio

    monkeypatch.setattr("app.transcribe.MAX_SECONDS", 1)
    source = io.BytesIO(wav(120))
    with pytest.raises(ValueError, match="exceeds"):
        load_audio(source)
    assert source.tell() < len(source.getbuffer())
