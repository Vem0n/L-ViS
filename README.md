# L-ViS (LLM Voice Assistant)

A local voice assistant pipeline that uses wake word detection, speech-to-text, Claude for prompt processing, and text-to-speech for spoken responses. Listens continuously for a wake word, records your speech, transcribes it, sends it to Claude, and speaks the response back, all streamed for low latency.

## How It Works

1. **Wake word detection**. [OpenWakeWord](https://github.com/dscripka/openWakeWord) listens for "Hey Jarvis" (configurable)
2. **Speech-to-text**. Audio is sent to [Deepgram](https://deepgram.com/) for transcription
3. **LLM processing**. The transcription is sent to [Claude](https://docs.anthropic.com/en/docs/claude-code) via Claude Code CLI
4. **Text-to-speech**. Claude's response is streamed sentence-by-sentence to [ElevenLabs](https://elevenlabs.io/) for speech synthesis
5. **Playback**. Audio chunks are piped to `mpv` for immediate playback as they arrive

Responses are streamed at the sentence level. TTS starts speaking the first sentence while Claude is still generating the rest.

## Use Case

This runs on my homelab alongside a k3s cluster. Through the script system, I can ask for quick status reports on pods, services, and logs while cooking or doing anything else around the house without having to SSH into the box and scour through logs manually. Wake word, ask a question, get a spoken answer.

## Setup

### Requirements

- Python 3.10+
- [Claude Code CLI](https://docs.anthropic.com/en/docs/claude-code) installed and authenticated
- [mpv](https://mpv.io/) for audio playback
- A microphone (see [Caveats](#caveats) for hardware notes)

### Installation

```bash
python -m venv .
source bin/activate
pip install -r requirements.txt
```

### Configuration

Create a `.env` file and fill in the required variables (and optionally the optional ones):

```bash
nano .env
```

**Required:**

| Variable | Description |
|----------|-------------|
| `ELEVENLABS_API_KEY` | API key, see [ElevenLabs docs](https://elevenlabs.io/docs/api-reference/authentication) |
| `ELEVENLABS_VOICE_ID` | Voice to use, see [ElevenLabs voice docs](https://elevenlabs.io/docs/api-reference/get-voices) |
| `DEEPGRAM_API_KEY` | API key, see [Deepgram docs](https://developers.deepgram.com/docs/create-additional-api-keys) |
| `MIC_DEVICE` | Microphone device index (use `python -m sounddevice` to list available devices) |
| `GOODBYE_PATTERNS` | Comma-separated phrases that end a conversation |

**Optional (have defaults):**

| Variable | Description |
|----------|-------------|
| `ELEVENLABS_MODEL` | TTS model, see [ElevenLabs model docs](https://elevenlabs.io/docs/api-reference/text-to-speech) |
| `DEEPGRAM_MODEL` | STT model, see [Deepgram model docs](https://developers.deepgram.com/docs/models) |
| `DEEPGRAM_LANGUAGE` | Language code, see [Deepgram language docs](https://developers.deepgram.com/docs/languages) |
| `CLAUDE_MODEL` | Claude model, see [Anthropic model docs](https://docs.anthropic.com/en/docs/about-claude/models) |
| `WAKE_MODEL` | OpenWakeWord model name |
| `WAKE_SOUND` | Sound played on wake detection (skipped if not set or file doesn't exist) |
| `WEATHER_CITY` | City for weather script (empty = auto-detect by IP) |

### Running

```bash
source bin/activate
python listen.py
```

Or as a systemd user service:

```bash
cp jarvis.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now jarvis
```

## Extending Functionality

To expose new capabilities to the assistant, add scripts to the `scripts/` directory. The assistant runs Claude Code with `--permission-mode bypassPermissions`, so scripts placed here can be executed without interactive permission prompts.

After adding a script, briefly describe what it does in `core.md`, which is injected into every prompt by the listen script. This is how the assistant knows what tools are available to it.

### Security considerations

LLMs can be prompt injected or otherwise compromised. On Linux machines it is recommended to:

1. Create a dedicated user for the voice assistant service
2. Lock that user's permissions to the project directory only
3. Grant execute permissions on the scripts directory, not write (consider applying executable per file instead of directory so no dropped script can be ran without your explicit permission)
4. Avoid giving the service user sudo or broad filesystem access

This way, even if the LLM is manipulated into running something malicious, the blast radius is limited to the service user's permissions.

## Roadmap

### Wake word gatekeeper

The lowered wake detection threshold catches more true positives but lets through false positives. To counter this, a secondary verification layer using [faster-whisper](https://github.com/SYSTRAN/faster-whisper) will run alongside OpenWakeWord. When the wake model fires, faster-whisper saves its buffered transcription of the trigger phrase. A gatekeeper then fuzzy-matches it against accepted variations ("Hey Jarvis", "Hey Jayvis", etc.) using Levenshtein distance. Only if the match passes does the system proceed to record.

### Swappable LLM backend

Claude Code CLI will be replaced with a model-agnostic backend. The assistant will support bring-your-own-key configuration, where users point it at any compatible API endpoint or local model. This also eliminates the conversation persistence hack, as a proper conversational model handles context natively.

### STT correction layer

A small conversational model will sit between Deepgram and the main LLM to clean up garbled transcriptions. Deepgram sometimes produces phonetic approximations that lose meaning ("God of War" becomes "Golf of Warp"). The correction model reconstructs likely intent from context before the main LLM ever sees the input.

### Model hot swapping

The existing conversation log and transcript system will be repurposed as a portable context format. When switching LLM backends mid-conversation, the logs get fed to the new model to restore context, turning what was originally a persistence workaround into a model portability feature.

## Caveats

### Claude Code as the LLM layer

Claude Code is the main driver of this script because that's what I use. It is entirely possible to swap it out for another LLM as it's just the prompt processing layer. Replace the `subprocess.Popen` call to `claude` with your preferred CLI or API client.

### Conversation persistence

Claude Code with the `-p` flag does not support persistent conversations. Each prompt acts as a new conversation. This was worked around by the script creating a conversation log (markdown file) that it points Claude at with each subsequent prompt. Be mindful that this prolongs speech-to-response times, as each new instance has to read the entire log. Long conversations will degrade the wait time. When the speech-to-text layer detects the predefined conversation termination phrase or the script is restarted, the conversation log is deleted.

### Wake word detection degradation

OpenWakeWord has an issue on subsequent wakes. The first one works perfectly but subsequent detections heavily degrade the detection score. I have not confirmed if this is a hardware-specific issue or a general one. This was semi-patched by feeding constant audio to the wake model between detections, which bumps up the detection score but not enough to fully restore initial performance. The detection threshold has been lowered to compensate, which in turn can occasionally produce false positives. A full restart of the wake model post-wake was attempted but didn't help much and exponentially prolonged waiting times.

### Microphone hardware

This script was built around and tested on a Beelink GTi 13 Ultra, which contains a B1 AI microphone chip with hardware background noise cancellation. I cannot guarantee that standard cheap microphones without noise cancellation will perform well in loud environments. On my hardware, it cancelled background noise nicely (testing aided by my upstairs neighbor drilling for over an hour).

### Speech-to-text accuracy

While Deepgram's models are the best I found, you still need to speak loud and clear for reliable transcription. Mumbled or quiet speech will produce nonsensical sentences and the LLM will more likely than not misunderstand the prompt.

### Response time

In my experience the end-to-end time from speech to first spoken response is roughly 10 seconds, with the brunt of that being Claude generating the response. Locally hosted LLMs or Mistral's models could probably cut this exponentially.

### Threshold tuning

Due to not testing on other microphones, the detection and silence thresholds may need tweaking on a case-by-case basis. Use the included helper scripts to find your values:

- `mic_test.py` shows real-time microphone amplitude levels to help set `SILENCE_THRESHOLD`
- `listen-test.py` tests wake word detection and Deepgram transcription to help tune `THRESHOLD`
