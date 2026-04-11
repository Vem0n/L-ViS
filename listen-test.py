import warnings
warnings.filterwarnings("ignore", message=".*CUDAExecutionProvider.*")
import openwakeword
from openwakeword.model import Model
import sounddevice as sd
import numpy as np
import io
import wave
import urllib.request
import json
import os
import time

WAKE_MODEL = os.environ.get("WAKE_MODEL", "hey_jarvis")
MIC_DEVICE = int(os.environ["MIC_DEVICE"])
SAMPLE_RATE = 16000
CHUNK_SIZE = 1280
SILENCE_THRESHOLD = 80
SILENCE_DURATION = 1.0
THRESHOLD = 0.5

DEEPGRAM_API_KEY = os.environ["DEEPGRAM_API_KEY"]
DEEPGRAM_MODEL = os.environ.get("DEEPGRAM_MODEL", "nova-3")
DEEPGRAM_LANGUAGE = os.environ.get("DEEPGRAM_LANGUAGE", "pl")

print("Loading wake word model...")
wake = Model()

def record_speech(stream):
    frames = []
    silent_chunks = 0
    chunks_for_silence = int(SILENCE_DURATION * SAMPLE_RATE / CHUNK_SIZE)
    speech_started = False

    while True:
        data, _ = stream.read(CHUNK_SIZE)
        chunk = data.flatten().astype(np.int16)
        frames.append(chunk)
        amplitude = np.abs(chunk).mean()
        if amplitude > SILENCE_THRESHOLD:
            speech_started = True
            silent_chunks = 0
        elif speech_started:
            silent_chunks += 1
            if silent_chunks >= chunks_for_silence:
                break

    audio_data = np.concatenate(frames).astype(np.int16)
    abs_audio = np.abs(audio_data)
    above = np.where(abs_audio > SILENCE_THRESHOLD)[0]
    if len(above) > 0:
        audio_data = audio_data[:above[-1] + 1600]
    return audio_data

def transcribe_deepgram(audio_int16):
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio_int16.tobytes())
    wav_data = wav_buffer.getvalue()

    url = f"https://api.deepgram.com/v1/listen?model={DEEPGRAM_MODEL}&language={DEEPGRAM_LANGUAGE}&smart_format=true"
    req = urllib.request.Request(url, data=wav_data, method="POST")
    req.add_header("Authorization", f"Token {DEEPGRAM_API_KEY}")
    req.add_header("Content-Type", "audio/wav")
    with urllib.request.urlopen(req) as resp:  # nosec B310 - URL is hardcoded Deepgram API endpoint
        result = json.loads(resp.read())
    return result["results"]["channels"][0]["alternatives"][0]["transcript"]

print(f"Listening for '{WAKE_MODEL}'... (Ctrl+C to stop)")

try:
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", device=MIC_DEVICE, blocksize=CHUNK_SIZE) as stream:
        while True:
            audio_chunk, _ = stream.read(CHUNK_SIZE)
            audio_chunk = audio_chunk.flatten().astype(np.int16)
            prediction = wake.predict(audio_chunk)
            score = prediction[WAKE_MODEL]

            if score > 0.05:
                amp = np.abs(audio_chunk).mean()
                print(f"  wake score: {score:.3f}  amp: {amp:.0f}", flush=True)

            if score > THRESHOLD:
                print(f"Wake word detected! (score: {score:.2f})")
                print("Listening...")
                wake.reset()

                audio_data = record_speech(stream)

                print("Transcribing...")
                t0 = time.time()
                text = transcribe_deepgram(audio_data)
                t1 = time.time()
                print(f"  Deepgram ({t1 - t0:.2f}s): {text}")

                wake = Model()
                time.sleep(1.0)
                for _ in range(20):
                    stream.read(CHUNK_SIZE)
                print(f"Listening for '{WAKE_MODEL}'...")

except KeyboardInterrupt:
    print("\nStopped.")
