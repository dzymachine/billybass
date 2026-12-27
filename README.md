# AI Billy Bass

Voice-activated, ultra-low-latency AI agent inside a Big Mouth Billy Bass powered by a Raspberry Pi 3, `openWakeWord`, **Gemini Live API** (full-duplex native speech-to-speech), streaming ElevenLabs WebSocket TTS fallback, MCP, and a TB6612FNG dual motor driver.

## Ultra-Low-Latency Voice Architecture (~250–450ms)
1. **Default Mode (`--mode live`) — Gemini Live Native Speech-to-Speech**:
   - **Zero STT hop, zero TTS hop**: streams 16kHz PCM mic frames continuously *while you speak* over a persistent WebSocket and plays 24kHz native audio straight to Billy's speaker with 40ms RMS mouth-sync.
   - **True human cadence & rapport**: natural inflection, pacing, humor, and **instant `<20ms` barge-in** (interrupt Billy mid-sentence and he stops immediately).
   - **Async tool calling**: Gmail MCP, weather, web search, deep dive, memory, and emotes run concurrently while Billy talks naturally.
   - **Automatic fallback**: if no Live model is reachable, seamlessly falls back to streaming pipeline mode.
2. **Custom Voice Mode (`--mode pipeline`) — Streaming Gemini → ElevenLabs WebSocket**:
   - Pipes `generate_content_stream()` tokens straight into ElevenLabs `stream-input` WebSocket so Billy starts speaking after the **first clause** instead of waiting for the full reply.
3. **Zero-Dead-Air Hardware & Audio Layer**:
   - **Single persistent `arecord` mic stream** + rolling pre-buffer: eliminates ~700ms post-wake-word gap and never clips your first word.
   - **Persistent `aplay` speaker worker**: zero subprocess spawn latency per utterance.
   - **Non-blocking motors (`nod_async`, `begin_speaking_async`, `end_speaking_async`)**: eliminates 220–580ms blocking motor sleeps before audio and 420ms after audio while keeping Pi 3 brownout protection.
   - **Adaptive noise-floor + 340ms VAD endpointing** (optional `webrtcvad` support).

## Files
- `billy.py` — main voice (`--mode live|pipeline`) & `--text` CLI entrypoint
- `live_agent.py` — full-duplex Gemini Live API native speech-to-speech engine + barge-in + async tools
- `agent.py` — streaming Gemini function-calling agent (`run_turn_streaming` + `run_turn`)
- `voice.py` — persistent mic/speaker streams, adaptive VAD, 40ms mouth-sync, ElevenLabs WebSocket TTS, cached acks
- `hardware.py` — non-blocking, brownout-protected, interruptible motor controller (with mock mode)
- `tools.py` — weather, web search, deep dive, memory, emote, and MCP tool bridge
- `mcp_client.py` — lightweight pure-Python MCP client (stdio & Streamable HTTP)
- `gmail_mcp_server.py` — ultra-lightweight (~20MB RAM) pure-Python Gmail MCP server
- `memory.py` — lightweight JSON persistent memory store
- `config.py` — live & pipeline models, echo/barge-in tuning, audio devices, GPIO pins, and system prompts
- `bench_latency.py` — automated latency benchmark proving exact per-stage speedups

## Usage
```bash
# Default ultra-fast Gemini Live native speech-to-speech on Pi:
python3 billy.py

# Use custom ElevenLabs voice with streaming Gemini -> WS TTS:
python3 billy.py --mode pipeline

# Echo mode tuning if room acoustics cause false barge-in:
python3 billy.py --echo-mode half_duplex   # or barge_in (default) / aec

# Test in terminal (Mac or Pi SSH, no mic/GPIO required):
python3 billy.py --text

# Run local latency benchmark suite:
python3 bench_latency.py
```

## Environment Variables
- `GEMINI_API_KEY` — Google AI Studio / Gemini API key (required for both Live and Pipeline modes)
- `ELEVENLABS_API_KEY` — ElevenLabs API key (only needed for `--mode pipeline` or cached ack clips)
- `BILLY_MODE` — `live` (default) or `pipeline`
- `BILLY_LIVE_VOICE` — Gemini Live voice (`Puck`, `Charon`, `Kore`, `Fenrir`, `Aoede`)
- `BILLY_LIVE_MODEL` — override Gemini Live model ID
- `BILLY_ECHO_MODE` — `barge_in` (default), `half_duplex`, or `aec`
- `BILLY_LOCATION` — *(optional)* default city for weather
