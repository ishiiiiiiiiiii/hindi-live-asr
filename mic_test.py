import sounddevice as sd
import numpy as np

def callback(indata, frames, time, status):
    volume = np.linalg.norm(indata)
    print(volume)

with sd.InputStream(device=1, channels=1, samplerate=48000, callback=callback):
    print("Speak into the mic...")
    while True:
        pass