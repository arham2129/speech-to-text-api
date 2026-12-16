"""Measure word error rate and speed: python evaluate.py samples/

The folder holds pairs such as clip1.wav and clip1.txt (the correct words).
"""
import sys
import time
from pathlib import Path

import jiwer

from app.transcribe import get_model, load_audio, transcribe


def normalise(text):
    return " ".join("".join(c for c in text.lower() if c.isalnum() or c in " '").split())


def main(folder):
    model = get_model()
    truths, guesses, audio_time, work_time = [], [], 0.0, 0.0
    for ref in sorted(Path(folder).glob("*.txt")):
        audio = load_audio(str(ref.with_suffix(".wav")))
        start = time.perf_counter()
        result = transcribe(audio, model)
        work_time += time.perf_counter() - start
        audio_time += result["duration"]
        truths.append(normalise(ref.read_text(encoding="utf-8")))
        guesses.append(normalise(result["text"]))
    if not truths:
        sys.exit("no .txt/.wav pairs found")
    print(f"clips: {len(truths)}")
    print(f"word error rate: {jiwer.wer(truths, guesses):.1%}")
    print(f"real-time factor: {work_time / audio_time:.2f} (below 1 is faster than real time)")


if __name__ == "__main__":
    main(sys.argv[1])
