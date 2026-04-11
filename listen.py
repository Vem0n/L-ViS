import warnings
warnings.filterwarnings("ignore", message=".*CUDAExecutionProvider.*")
import openwakeword
from openwakeword.model import Model
import sounddevice as sd
import numpy as np
import io
import wave
import urllib.request
from elevenlabs import ElevenLabs
from datetime import datetime
import subprocess  # nosec B404 - subprocess is core to this project's audio playback and LLM invocation
import os
import glob
import time
import threading
import queue
import re
import json

WAKE_MODEL = os.environ.get("WAKE_MODEL", "hey_jarvis")
MIC_DEVICE = int(os.environ["MIC_DEVICE"])
SAMPLE_RATE = 16000
CHUNK_SIZE = 1280  # 80ms chunks for openWakeWord
SILENCE_THRESHOLD = 80  # amplitude threshold for silence
SILENCE_DURATION = 1.0  # seconds of silence to stop recording
THRESHOLD = 0.4
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONVO_DIR = os.path.join(BASE_DIR, "conversations")
GOODBYE_PATTERNS = os.environ["GOODBYE_PATTERNS"].split(",")
WAKE_SOUND = os.environ.get("WAKE_SOUND")
WAKE_SOUND = WAKE_SOUND if WAKE_SOUND and os.path.exists(WAKE_SOUND) else None
THINKING_SOUND = os.path.join(BASE_DIR, "thinking.wav")

DEEPGRAM_MODEL = os.environ.get("DEEPGRAM_MODEL", "nova-3")
DEEPGRAM_LANGUAGE = os.environ.get("DEEPGRAM_LANGUAGE", "pl")

ELEVENLABS_API_KEY = os.environ["ELEVENLABS_API_KEY"]
ELEVENLABS_VOICE_ID = os.environ["ELEVENLABS_VOICE_ID"]
ELEVENLABS_MODEL = os.environ.get("ELEVENLABS_MODEL", "eleven_turbo_v2_5")
DEEPGRAM_API_KEY = os.environ["DEEPGRAM_API_KEY"]

BASE_PROMPT = f"This is a voice assistant pipeline. You are speaking out loud. Give a brief, conversational spoken response — no markdown, no lists, no formatting. Keep it under 3 sentences unless the question truly needs more. You have tools available — ALWAYS check {os.path.join(BASE_DIR, 'core.md')} first for available scripts. ONLY use those scripts for system data. NEVER use sudo. kubectl is available without sudo via KUBECONFIG."

os.makedirs(CONVO_DIR, exist_ok=True)

# Clean up old conversations on startup
for f in glob.glob(os.path.join(CONVO_DIR, "*.md")):
    os.remove(f)
    print(f"Cleaned up old conversation: {f}")

convo_file = None

def get_or_create_convo():
    global convo_file
    if convo_file is None or not os.path.exists(convo_file):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        convo_file = os.path.join(CONVO_DIR, f"conversation_{timestamp}.md")
        with open(convo_file, "w") as f:
            f.write("# Voice Assistant Conversation\n\n")
    return convo_file

def is_goodbye(text):
    lower = text.lower().strip().rstrip(".")
    return any(pattern in lower for pattern in GOODBYE_PATTERNS)

def build_prompt(text):
    cf = get_or_create_convo()
    if os.path.getsize(cf) > len("# Voice Assistant Conversation\n\n"):
        return f'{BASE_PROMPT} This is a continued conversation, the context can be found in {cf}. Answer this: {text}'
    else:
        return f'{BASE_PROMPT} Answer this: {text}'

def append_to_convo(role, text):
    cf = get_or_create_convo()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(cf, "a") as f:
        f.write(f"**{role}** [{timestamp}]: {text}\n\n")

def end_conversation():
    global convo_file
    if convo_file and os.path.exists(convo_file):
        os.remove(convo_file)
        print(f"Conversation ended, cleaned up {convo_file}")
    convo_file = None

def speak(text):
    try:
        audio = tts_client.text_to_speech.convert(
            text=text,
            voice_id=ELEVENLABS_VOICE_ID,
            model_id=ELEVENLABS_MODEL,
        )
        # Pipe audio directly to mpv for immediate playback
        mpv = subprocess.Popen(  # nosec B603 B607 - mpv with hardcoded args for audio playback
            ["mpv", "--no-terminal", "--no-cache", "-"],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for chunk in audio:
            mpv.stdin.write(chunk)
        mpv.stdin.close()
        mpv.wait()
    except Exception as e:
        print(f"TTS error: {e}")

def speak_streaming(text_queue, thinking_proc=None):
    """Speak sentences as they arrive from Claude, without waiting for full response."""
    try:
        while True:
            sentence = text_queue.get()
            if sentence is None:  # sentinel
                break
            if sentence.strip():
                # Stop thinking sound on first speech
                if thinking_proc and thinking_proc.poll() is None:
                    thinking_proc.terminate()
                    thinking_proc = None
                speak(sentence.strip())
    except Exception as e:
        print(f"TTS streaming error: {e}")

def transcribe_deepgram(audio_int16):
    """Send audio to Deepgram REST API and return transcript."""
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

print("Loading wake word model...")
wake = Model()

print("Connecting to ElevenLabs...")
tts_client = ElevenLabs(api_key=ELEVENLABS_API_KEY)

# Shared state for mic audio thread
listening_for_wake = threading.Event()
listening_for_wake.set()
wake_detected = threading.Event()
recording_mode = threading.Event()
record_queue = queue.Queue()

def mic_thread(stream):
    """Continuously read mic and feed to wake model."""
    while True:
        data, _ = stream.read(CHUNK_SIZE)
        chunk = data.flatten().astype(np.int16)

        if recording_mode.is_set():
            # During recording, send chunks to the record queue
            record_queue.put(chunk)
        elif listening_for_wake.is_set():
            # Feed to wake model continuously
            prediction = wake.predict(chunk)
            score = prediction[WAKE_MODEL]
            if score > 0.05:
                amp = np.abs(chunk).mean()
                print(f"  wake score: {score:.3f}  amp: {amp:.0f}", flush=True)
            if score > THRESHOLD:
                print(f"Wake word detected! (score: {score:.2f})")
                listening_for_wake.clear()
                wake.reset()
                if WAKE_SOUND:
                    subprocess.Popen(["mpv", "--no-terminal", WAKE_SOUND], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # nosec B603 B607 - mpv with hardcoded args for wake sound
                wake_detected.set()
        else:
            # Between states — keep feeding audio to wake model to maintain context
            wake.predict(chunk)

print(f"Listening for '{WAKE_MODEL}'... (Ctrl+C to stop)")

try:
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", device=MIC_DEVICE, blocksize=CHUNK_SIZE) as stream:
        # Start background mic reader
        mic = threading.Thread(target=mic_thread, args=(stream,), daemon=True)
        mic.start()

        while True:
            # Wait for wake word
            wake_detected.wait()
            wake_detected.clear()
            print("Listening...")

            # Switch to recording mode
            recording_mode.set()

            frames = []
            silent_chunks = 0
            chunks_for_silence = int(SILENCE_DURATION * SAMPLE_RATE / CHUNK_SIZE)
            speech_started = False

            while True:
                chunk = record_queue.get()
                frames.append(chunk)

                amplitude = np.abs(chunk).mean()

                if amplitude > SILENCE_THRESHOLD:
                    speech_started = True
                    silent_chunks = 0
                elif speech_started:
                    silent_chunks += 1
                    if silent_chunks >= chunks_for_silence:
                        break

            recording_mode.clear()

            audio_data = np.concatenate(frames).astype(np.int16)

            # Trim trailing silence
            abs_audio = np.abs(audio_data)
            above = np.where(abs_audio > SILENCE_THRESHOLD)[0]
            if len(above) > 0:
                audio_data = audio_data[:above[-1] + 1600]  # keep 100ms after last speech

            t_transcribe = time.time()
            print("Transcribing...")
            # Start thinking sound
            thinking_proc = subprocess.Popen(  # nosec B603 B607 - mpv with hardcoded args for thinking sound
                ["mpv", "--no-terminal", "--loop", THINKING_SOUND],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            text = transcribe_deepgram(audio_data)
            t_transcribe_done = time.time()

            if text and len(text.split()) >= 2:
                print(f"Transcribed: {text}")
                print(f"  [STT: {t_transcribe_done - t_transcribe:.2f}s]")
                goodbye = is_goodbye(text)

                append_to_convo("User", text)
                prompt = build_prompt(text)
                print("Sending to Claude...")

                t_claude = time.time()
                env = os.environ.copy()
                env.pop("CLAUDECODE", None)
                env["KUBECONFIG"] = os.environ.get("KUBECONFIG", os.path.expanduser("~/.kube/config"))

                proc = subprocess.Popen(  # nosec B603 B607 - claude CLI invocation with controlled args
                    ["claude", "-p", "--model", os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-6"),
                     "--effort", "medium",
                     "--output-format", "stream-json", "--verbose",
                     "--include-partial-messages",
                     "--permission-mode", "bypassPermissions",
                     prompt],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    env=env,
                )

                # Stream Claude output and send sentences to TTS as they complete
                tts_queue = queue.Queue()
                tts_thread = threading.Thread(target=speak_streaming, args=(tts_queue, thinking_proc), daemon=True)
                tts_thread.start()

                full_text = ""
                buffer = ""
                t_first_speech = None

                for line in proc.stdout:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                        # Token-level streaming via --include-partial-messages
                        if event.get("type") == "stream_event":
                            delta = event.get("event", {}).get("delta", {})
                            if delta.get("type") == "text_delta":
                                text_chunk = delta.get("text", "")
                                if text_chunk:
                                    print(text_chunk, end="", flush=True)
                                    full_text += text_chunk
                                    buffer += text_chunk
                        # Fallback: extract from assistant message content blocks
                        elif event.get("type") == "assistant":
                            msg = event.get("message", {})
                            if isinstance(msg, dict):
                                for block in msg.get("content", []):
                                    if block.get("type") == "text":
                                        text_chunk = block.get("text", "")
                                        if text_chunk and not full_text:
                                            print(text_chunk, end="", flush=True)
                                            full_text += text_chunk
                                            buffer += text_chunk
                        elif event.get("type") == "result":
                            result_text = event.get("result", "")
                            if isinstance(result_text, str) and result_text and not full_text:
                                full_text = result_text
                                buffer = result_text
                                print(result_text, end="", flush=True)
                    except json.JSONDecodeError:
                        continue

                    # Send phrases to TTS (split on sentence ends, commas, dashes)
                    while True:
                        match = re.search(r'[.!?]+(?:\s|$)|[,;:—–\-]\s', buffer)
                        if match:
                            phrase = buffer[:match.end()]
                            buffer = buffer[match.end():]
                            if phrase.strip():
                                if t_first_speech is None:
                                    t_first_speech = time.time()
                                tts_queue.put(phrase)
                        else:
                            break

                t_stream_done = time.time()
                print(f"\n  [Stream loop done: {t_stream_done - t_claude:.2f}s]")

                proc.wait()

                # Send any remaining text
                if buffer.strip():
                    if t_first_speech is None:
                        t_first_speech = time.time()
                    tts_queue.put(buffer)
                tts_queue.put(None)  # sentinel to stop TTS thread

                t_claude_done = time.time()
                print(f"  [Claude: {t_claude_done - t_claude:.2f}s]")
                if t_first_speech:
                    print(f"  [First speech: {t_first_speech - t_transcribe:.2f}s after wake]")

                append_to_convo("Claude", full_text.strip())

                # Wait for TTS to finish
                tts_thread.join()
                t_tts_done = time.time()
                print(f"  [TTS join: {t_tts_done - t_claude_done:.2f}s]")
                print(f"  [Total: {t_tts_done - t_transcribe:.2f}s]")

                if goodbye:
                    end_conversation()
            elif text:
                thinking_proc.terminate()
                print(f"Ignored short transcription (likely false wake): {text}")
            else:
                thinking_proc.terminate()
                print("No speech detected.")

            # Re-enable wake detection (mic thread has been feeding model the whole time)
            listening_for_wake.set()
            print(f"Listening for '{WAKE_MODEL}'...")

except KeyboardInterrupt:
    print("\nStopped.")
