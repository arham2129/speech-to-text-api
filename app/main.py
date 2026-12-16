import io

from fastapi import Depends, FastAPI, HTTPException, UploadFile

from app.transcribe import get_model, load_audio, transcribe

MAX_BYTES = 25 * 1024 * 1024
app = FastAPI(title="Speech-to-Text API")


@app.get("/health")
def health():
    return {"status": "ok"}


# A plain `def` runs in a thread pool, so transcription does not block the event loop.
@app.post("/transcribe")
def create_transcription(file: UploadFile, model=Depends(get_model)):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "file is larger than 25 MB")
    try:
        audio = load_audio(io.BytesIO(data))
    except Exception:
        raise HTTPException(400, "could not read audio, or it is empty or too long")
    return transcribe(audio, model)
