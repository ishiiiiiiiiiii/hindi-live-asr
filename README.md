# Hindi Live Speech Recognition (ASR)

This project implements a real-time Hindi speech recognition system using the faster-whisper model.
The system captures microphone audio, processes it in real time, and transcribes Hindi speech into text using GPU acceleration.

## Features
- Real-time microphone transcription
- GPU acceleration using CUDA
- Voice Activity Detection (VAD)
- Uses Faster-Whisper for efficient inference

## Tech Stack
- Python
- faster-whisper
- PyTorch
- NumPy
- SoundDevice

## How to Run

1. Clone the repository
git clone https://github.com/YOUR_USERNAME/Hindi_live_asr.git

2. Install dependencies
pip install -r requirements.txt

3. Run the script
python live_asr.py

Then start speaking Hindi into the microphone.

## Notes
The first run downloads the Whisper model automatically from HuggingFace.