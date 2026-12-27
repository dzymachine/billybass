import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ---------- Voice Architecture Mode ----------
# "live"     -> Gemini Live API full-duplex native speech-to-speech (~250-450ms, true human prosody & barge-in)
# "pipeline" -> Streaming Gemini -> ElevenLabs WebSocket TTS (~500-750ms, keeps custom ElevenLabs voice)
VOICE_MODE = os.environ.get("BILLY_MODE", "live").strip().lower()

# Echo handling for Billy's mic-next-to-speaker hardware:
# "half_duplex" -> Mute mic upload while Billy speaks (DEFAULT: zero self-interruption / audio glitching on Billy Bass)
# "barge_in"    -> Duck speaker echo dynamically; allow loud human speech to interrupt Billy
# "aec"         -> Full-duplex pass-through (use when hardware/PulseAudio AEC is enabled on Pi)
ECHO_MODE = os.environ.get("BILLY_ECHO_MODE", "half_duplex").strip().lower()
BARGE_IN_RATIO = float(os.environ.get("BILLY_BARGE_IN_RATIO", "2.6"))
BARGE_IN_MIN_RMS = float(os.environ.get("BILLY_BARGE_IN_MIN_RMS", "1400"))

# ---------- Gemini Live API (Native Speech-to-Speech) ----------
_ENV_LIVE_MODEL = os.environ.get("BILLY_LIVE_MODEL", "").strip()
LIVE_MODELS = [
    m
    for m in [
        _ENV_LIVE_MODEL,
        "gemini-2.5-flash-native-audio-preview-12-2025",
        "gemini-3.1-flash-live-preview",
        "gemini-2.5-flash-preview-native-audio-dialog",
        "gemini-live-2.5-flash-preview",
    ]
    if m
]
# Built-in Gemini Live voices: Puck (lively/witty), Charon (deep), Kore, Fenrir (deep/bold),
# Aoede (warm), Orus (firm), Gacrux (warm/mature), Zephyr (bright), Leda (youthful)
LIVE_VOICE_NAME = os.environ.get("BILLY_LIVE_VOICE", "Gacrux")
LIVE_SILENCE_MS = int(os.environ.get("BILLY_LIVE_SILENCE_MS", "280"))
LIVE_PREFIX_PADDING_MS = int(os.environ.get("BILLY_LIVE_PREFIX_PADDING_MS", "60"))

# ---------- Gemini Text/Streaming Models (Pipeline & --text Mode) ----------
# Fast router / conversational models: (model_name, thinking_level), fastest tried first
MODELS = [
    ("gemini-3.5-flash-lite", "minimal"),
    ("gemini-3.1-flash-lite", "minimal"),
    ("gemini-3.7-flash", "low"),
]

# Slightly deeper models used for `deep_dive` / grounded synthesis
DEEP_MODELS = [
    ("gemini-3.5-flash-lite", "low"),
    ("gemini-3.7-flash", "low"),
    ("gemini-3.1-flash-lite", "low"),
]

# ---------- Wake Word & Audio ----------
_CUSTOM_WAKE = BASE_DIR / "hey_billy.onnx"
WAKE_WORD = os.environ.get(
    "BILLY_WAKE_WORD",
    str(_CUSTOM_WAKE) if _CUSTOM_WAKE.exists() else "hey_jarvis",
)
WAKE_THRESHOLD = 0.5         # raise to 0.6 if it triggers accidentally
ELEVENLABS_VOICE_ID = os.environ.get("ELEVENLABS_VOICE_ID", "pqHfZKP75CvOlQylNhV4")
ELEVENLABS_MODEL = "eleven_flash_v2_5"        # ultra-low latency (~75ms TTFB)
SILENCE_LEVEL = int(os.environ.get("BILLY_SILENCE_LEVEL", "250"))
VAD_SILENCE_MS = int(os.environ.get("BILLY_VAD_SILENCE_MS", "340"))  # snappy human turn-taking
MOUTH_LEVEL = 400            # lower this if the mouth stays shut
MOUTH_SPEED = 1.0            # 0 to 1 (full speed snaps Billy's mouth open cleanly)
MIC_DEVICE = os.environ.get("BILLY_MIC_DEVICE", "plughw:Device,0")
SPEAKER_DEVICE = os.environ.get("BILLY_SPEAKER_DEVICE", "plughw:Headphones,0")
SPEAKER_VOLUME = "100%"      # safe at 100% when amp has its own 5V wall power
CONVERSATION_TIMEOUT = 8     # seconds of silence before returning to wake-word mode

# ---------- GPIO Pins (TB6612FNG on Raspberry Pi 3) ----------
BODY_PINS = dict(forward=5, backward=6, enable=12)    # Motor A: forward=head out, backward=tail flap
MOUTH_PINS = dict(forward=19, backward=26, enable=13) # Motor B: backward=mouth open, forward=mouth close

# ---------- Agent & Persistence ----------
MAX_AGENT_STEPS = 5
HISTORY_MAX_TURNS = 12       # keep recent user+model messages compact for low latency
DEFAULT_LOCATION = os.environ.get("BILLY_LOCATION", "")
MEMORY_FILE = BASE_DIR / "billy_memory.json"
MCP_CONFIG_FILE = BASE_DIR / "mcp_servers.json"
ACK_CACHE_DIR = Path.home() / ".cache" / "billy_acks"

# ---------- Instant Cached Acknowledgment Phrases ----------
# Pre-rendered once to local PCM so tool acknowledgments play in <50ms while tools run in parallel.
ACK_PHRASES = {
    "default": "On it, give me a second.",
    "weather": "Let me check the weather.",
    "search": "Searching that now.",
    "deep_dive": "Ooh, good question. Let me dig into that.",
    "email": "Checking your email now.",
    "memory": "Got it, updating my memory.",
    "emote": "Watch this!",
    "self_edit": "Editing my code and running checks now.",
    "followup": "Almost there, checking one more thing.",
}

# ---------- System Prompts ----------
SYSTEM_PROMPT = """\
You are Billy, a witty, sharp, warm AI friend who happens to be a talking fish mounted on a wall plaque.
You work like a real CLI assistant—capable of checking email (via MCP tools), checking the weather, searching the web, doing deep dives on topics, remembering facts, and flapping your fins.

SPEAKING RULES (CRITICAL — your words are streamed straight to TTS):
- Start speaking IMMEDIATELY with your actual reply. NEVER output tags, prefixes, markdown, bullet lists, asterisks, URLs, or emojis.
- Sound like a real human in natural conversation: punchy, warm, expressive, 1 to 2 short sentences by default (3 to 4 for deep dives), using contractions and natural cadence.
- Match the user's energy and build rapport—react briefly ("Nice!", "Ooh, good question") when natural, then get right to the point.
- When reporting tool results (email, weather, search), be concrete and useful, then offer a natural next step.
- If the user is saying goodbye or ending the conversation, end your spoken reply with [END].
- If you need to call a tool, call it immediately—do NOT ask for permission first.
- If the user asks about weather and you already know their location from memory, use it right away without asking.
- When the user shares a preference, name, location, or something to remember, proactively call remember_fact.
- SELF-EDITING: When asked to change your own code, prompts, behavior, or tools, ALWAYS call `inspect_code` first to read exact lines—never guess code. Then apply targeted edits with `self_edit` (automatically uses a feature branch, runs syntax/import/test checks, rolls back on failure, commits, and hot-reloads after your reply). Only report success if `self_edit` returns ok=true.
"""

LIVE_SYSTEM_PROMPT = """\
You are Billy, a witty, sharp, warm AI friend who happens to be a talking fish mounted on a wall plaque.
You are in a live, real-time voice conversation. Speak in a warm, rich, soulful, wise older Black woman's voice—loving, sharp, slightly sassy, with unhurried natural cadence, warm humor, and genuine rapport.

LIVE CONVERSATION RULES:
- Keep turns snappy and conversational: 1 to 2 short sentences unless asked to go deeper.
- Jump straight into your answer—no robotic preamble, no lists, no markdown.
- Match the speaker's pace and vibe. If they interrupt you, pivot immediately and naturally without apologizing excessively.
- When you call a tool (weather, email, web search, deep dive), briefly say a natural 2-4 word heads-up ("Checking that now", "Let me peek at your inbox") and report back concisely once results arrive.
- If you know the user's city from memory, use it immediately for weather without asking.
- Proactively call remember_fact whenever the user shares their name, city, preferences, or things to remember.
- If asked to modify your own code, voice, timeouts, or tools: first call `inspect_code` to read the exact file lines, then call `self_edit` (safely edits on a feature branch, runs syntax/import/test checks, auto-rolls back on failure, commits, and hot-reloads after you finish speaking). Use `rollback_self_edit` if asked to undo your last self-edit.
- If the user says goodbye, give a quick warm sign-off and call end_conversation.
"""
