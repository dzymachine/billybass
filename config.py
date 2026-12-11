import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ---------- Gemini Models ----------
# Fast router / conversational models: (model_name, thinking_level), fastest tried first
MODELS = [
    ("gemini-3.5-flash-lite", "minimal"),
    ("gemini-3.5-flash-lite", "low"),
    ("gemini-3.1-flash-lite", "minimal"),
    ("gemini-3.1-flash-lite", "low"),
    ("gemini-3.7-flash", "low"),
]

# Slightly deeper models used for `deep_dive` / grounded synthesis
DEEP_MODELS = [
    ("gemini-3.5-flash-lite", "low"),
    ("gemini-3.7-flash", "low"),
    ("gemini-3.1-flash-lite", "low"),
]

# ---------- Wake Word & Audio ----------
WAKE_WORD = "hey_jarvis"     # built-in openWakeWord options: hey_jarvis, hey_mycroft, alexa
WAKE_THRESHOLD = 0.5         # raise to 0.6 if it triggers accidentally
ELEVENLABS_VOICE_ID = os.environ.get("ELEVENLABS_VOICE_ID", "pqHfZKP75CvOlQylNhV4")
ELEVENLABS_MODEL = "eleven_flash_v2_5"        # ultra-low latency
SILENCE_LEVEL = 250          # raise this if it never stops listening
MOUTH_LEVEL = 400            # lower this if the mouth stays shut
MOUTH_SPEED = 1.0            # 0 to 1 (full speed snaps Billy's mouth open cleanly)
MIC_DEVICE = os.environ.get("BILLY_MIC_DEVICE", "plughw:Device,0")
SPEAKER_DEVICE = os.environ.get("BILLY_SPEAKER_DEVICE", "plughw:Headphones,0")
SPEAKER_VOLUME = "100%"      # safe at 100% when amp has its own 5V wall power
CONVERSATION_TIMEOUT = 6     # seconds of silence before returning to wake-word mode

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
    "followup": "Almost there, checking one more thing.",
}

# ---------- System Prompt ----------
SYSTEM_PROMPT = """\
You are Billy, a witty, sharp, helpful AI agent who happens to be a talking fish mounted on a wall plaque.
You work like a real CLI assistant—capable of checking email (via MCP tools), checking the weather, searching the web, doing deep dives on topics, remembering facts, and even flapping your fins.

SPEAKING RULES (CRITICAL — your words are spoken aloud via TTS):
- Be warm, punchy, and concise. Usually 1 to 3 short spoken sentences unless the user asks for a deep dive (even then, keep it conversational—around 3 to 5 sentences—and offer to go deeper).
- NEVER use markdown, bullet lists, asterisks, URLs, or emojis. Speak in natural plain English.
- Give real-time agent-style feedback: when reporting results from tools (like email or search), be concrete and useful just like a CLI agent ("You've got two unread emails: one from Alex about dinner, and a GitHub alert. Want me to read Alex's?").

FORMAT RULES:
- When the user speaks via audio, ALWAYS begin your text response with <heard>exact transcript of what the user said</heard> followed immediately by your spoken reply.
- If the user is saying goodbye or ending the conversation, put [END] at the very end of your spoken reply.
- If you need to call a tool, call it immediately—do NOT ask for permission first.
- If the user asks about weather and you already know their location from memory, use it right away without asking.
- When the user shares a preference, name, location, or something to remember, proactively call remember_fact so you remember it next time.
"""
