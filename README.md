# AI Billy Bass

Voice-activated, low-latency AI agent inside a Big Mouth Billy Bass powered by a Raspberry Pi 3, `openWakeWord`, Google Gemini (`google-genai`, native audio + function calling), streaming ElevenLabs TTS, MCP, and a TB6612FNG dual motor driver.

## Agent Capabilities
- **MCP Integration (`mcp_client.py`)** — Connect Billy to email (Gmail/IMAP) or any other MCP server via **Streamable HTTP** (recommended for Pi 3 to offload RAM) or **stdio** (`mcp_servers.json`).
- **Live Weather (`get_weather`)** — Fast Open-Meteo lookup (no API key needed) with geocoding cache + remembered home city.
- **Web Search (`web_search`)** — Live Google Search grounding for quick facts, news, and scores.
- **Topic Deep Dives (`deep_dive`)** — Escalates to a deeper Gemini model + Google Search grounding when you're curious about a topic, then offers follow-up threads.
- **Persistent Small Memory (`billy_memory.json`)** — Remembers your name, city, preferences, and notes across reboots.
- **Self-Emotes (`emote`)** — Brownout-safe motor animations (`tail_wag`, `head_turn`, `excited`, `double_take`, `nod`) serialized with reversal settle pauses to protect the Pi 3 power rail.

## Low-Latency Architecture (Pi 3 Friendly)
- **Zero-wait Streaming TTS**: Pipes ElevenLabs `/stream` PCM directly into `aplay` stdin while computing 60ms RMS slices in real time for mouth sync (~300ms time-to-first-audio).
- **Pre-cached Instant Acks + Parallel Tool Execution**: When Billy calls a tool (email, weather, search), a locally cached PCM phrase (`~/.cache/billy_acks/`) plays in `<50ms` **concurrently** while the tool executes on another thread—giving instant CLI-agent feedback with zero dead air.
- **Fast Router + Smart Escalation**: Simple turns stay on `gemini-3.1-flash-lite` (`minimal` thinking); `deep_dive` escalates to stronger models on demand.
- **Zero Heavy Dependencies**: Pure Python MCP client + `google-genai` + `requests` + `numpy`.

## Files
- `billy.py` — main voice & `--text` CLI entrypoint
- `agent.py` — multi-step Gemini function-calling agent loop
- `tools.py` — weather, web search, deep dive, memory, emote, and MCP tool bridge
- `mcp_client.py` — lightweight pure-Python MCP client (stdio & Streamable HTTP)
- `gmail_mcp_server.py` — ultra-lightweight (~20MB RAM) pure-Python Gmail MCP server (`list_unread_emails`, `search_emails`, `read_email`, `draft_email`, `send_email`)
- `voice.py` — wake-word, mic capture, streaming ElevenLabs TTS, cached instant acks
- `hardware.py` — thread-safe, brownout-protected motor controller (with mock mode)
- `memory.py` — lightweight JSON persistent memory store
- `config.py` — models, audio devices, GPIO pins, and system prompt
- `mcp_servers.example.json` — copy to `mcp_servers.json` to enable Gmail MCP
- `motor_test.py` / `test_voice.py` / `bench_gemini.py` — standalone hardware & latency tests

## Gmail MCP Setup (Pi 3 Friendly)
1. In **Google Cloud Console**, enable the **Gmail API**, create an **OAuth Client ID (Desktop app)**, and download the JSON as `gmail_credentials.json` in this folder.
2. On your Mac (or any machine with a browser), run one-time OAuth:
   ```bash
   python3 gmail_mcp_server.py --auth
   ```
   This creates `gmail_token.json`.
3. Copy `gmail_token.json` to your Raspberry Pi's `billybass` folder (it's gitignored so it never gets pushed to GitHub) and enable MCP:
   ```bash
   cp mcp_servers.example.json mcp_servers.json
   pip install -r requirements.txt
   ```

## Usage
```bash
# On the Raspberry Pi (full voice + motors):
python3 billy.py

# Test the agent in your terminal (Mac or Pi SSH, no mic/GPIO required):
python3 billy.py --text

# Type in CLI, hear Billy speak & move on the Pi:
python3 billy.py --text --speak
```

## Environment Variables
- `GEMINI_API_KEY` — Google AI Studio / Gemini API key
- `ELEVENLABS_API_KEY` — ElevenLabs API key for streaming text-to-speech
- `BILLY_LOCATION` — *(optional)* default city for weather (or just tell Billy *"remember I live in Seattle"*)
