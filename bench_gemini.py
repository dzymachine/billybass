import time
import wave
from google import genai
from google.genai import types

# Uses the last recorded /tmp/billy_reply.wav (or /tmp/test_billy.wav) as a sample audio clip
for path in ["/tmp/billy_reply.wav", "/tmp/test_billy.wav"]:
    try:
        with open(path, "rb") as f:
            wav_bytes = f.read()
        print(f"Using sample audio: {path} ({len(wav_bytes) // 1024} KB)\n")
        break
    except FileNotFoundError:
        continue
else:
    raise SystemExit("No /tmp/billy_reply.wav or /tmp/test_billy.wav found!")

client = genai.Client()
audio_part = types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav")

TESTS = [
    ("gemini-2.5-flash-lite", types.ThinkingConfig(thinking_budget=0), False),
    ("gemini-2.5-flash-lite", types.ThinkingConfig(thinking_budget=0), True),
    ("gemini-3.1-flash-lite", types.ThinkingConfig(thinking_level="minimal"), False),
    ("gemini-3.1-flash-lite", types.ThinkingConfig(thinking_level="minimal"), True),
    ("gemini-3.5-flash-lite", types.ThinkingConfig(thinking_level="minimal"), False),
    ("gemini-3.5-flash-lite", types.ThinkingConfig(thinking_level="minimal"), True),
]

for model, think_cfg, use_json in TESTS:
    prompt = (
        'Reply in JSON {"heard": "...", "reply": "...", "end": false} in 1 short sentence.'
        if use_json
        else "Reply as Billy the talking fish in 1 short sentence."
    )
    cfg = dict(
        system_instruction=prompt,
        max_output_tokens=150,
        thinking_config=think_cfg,
    )
    if use_json:
        cfg["response_mime_type"] = "application/json"

    t0 = time.time()
    try:
        r = client.models.generate_content(
            model=model,
            contents=[audio_part],
            config=types.GenerateContentConfig(**cfg),
        )
        dt = time.time() - t0
        label = "JSON" if use_json else "plain"
        print(f"{model:24s} ({label:5s}): {dt:.2f}s -> {(r.text or '').strip()[:70]}")
    except Exception as e:
        print(f"{model:24s} ({'JSON' if use_json else 'plain':5s}): FAILED ({e})")
