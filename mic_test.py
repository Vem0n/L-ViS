import sounddevice as sd
import numpy as np
import os

MIC_DEVICE = int(os.environ.get("MIC_DEVICE", 5))

with sd.InputStream(samplerate=16000, channels=1, dtype="int16", device=MIC_DEVICE, blocksize=1280) as s:
    print("Speak normally for 5 seconds...")
    for i in range(60):
        data, _ = s.read(1280)
        amp = np.abs(data.flatten()).mean()
        bar = "#" * int(amp / 100)
        print(f"Amplitude: {amp:6.0f} {bar}")
