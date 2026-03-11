from faster_whisper import WhisperModel
import sounddevice as sd
import numpy as np
from scipy.signal import resample
import queue
import sys

# Configuration
MODEL_SIZE = "medium"
INPUT_SR = 48000
TARGET_SR = 16000
CHUNK = 0.5
BUFFER_SECONDS = 3

print("Loading model...")
model = WhisperModel(MODEL_SIZE, device="cuda", compute_type="float16")

print("Model loaded successfully.")
print("Start speaking Hindi... Press Ctrl+C to stop.\n")

audio_queue = queue.Queue()
buffer = np.zeros(0, dtype=np.float32)

def callback(indata, frames, time, status):
    if status:
        print(status)
    audio_queue.put(indata.copy())

try:
    with sd.InputStream(
        samplerate=INPUT_SR,
        channels=1,
        dtype="float32",
        callback=callback,
        blocksize=int(INPUT_SR * CHUNK)
    ):

        while True:

            chunk = audio_queue.get().flatten()

            buffer = np.concatenate((buffer, chunk))

            if len(buffer) < INPUT_SR * BUFFER_SECONDS:
                continue

            audio = buffer.copy()
            buffer = np.zeros(0, dtype=np.float32)

            # resample to 16k
            new_len = int(len(audio) * TARGET_SR / INPUT_SR)
            audio = resample(audio, new_len).astype(np.float32)

            segments, _ = model.transcribe(
                audio,
                language="hi",
                beam_size=5,
                vad_filter=True
            )

            for segment in segments:
                text = segment.text.strip()
                if text:
                    print(text)

except KeyboardInterrupt:
    print("\nStopped.")
    sys.exit()