from collections import deque
import io
import json
import os
import random
import subprocess
import time
import wave

from google import genai
from google.genai import types
import numpy as np
import openwakeword
import openwakeword.utils
from openwakeword.model import Model
import requests
from gpiozero import Motor

# ---------- settings you may need to change ----------
MODELS = [                   # (model_name, thinking_level); fastest tried first
    ("gemini-3.1-flash-lite", "minimal"),
    ("gemini-3.5-flash-lite", "minimal"),
    ("gemini-3.1-flash-lite", "low"),
    ("gemini-3.5-flash-lite", "low"),
    ("gemini-3.7-flash", "low"),
]
WAKE_WORD = "hey_jarvis"     # built-in openWakeWord options: hey_jarvis, hey_mycroft, alexa
WAKE_THRESHOLD = 0.5         # raise to 0.6 if it triggers accidentally
ELEVENLABS_VOICE_ID = "pqHfZKP75CvOlQylNhV4"  # Bill (premade voice; works on free tier)
ELEVENLABS_MODEL = "eleven_flash_v2_5"        # ultra-low latency
SILENCE_LEVEL = 250          # raise this if it never stops listening
MOUTH_LEVEL = 400            # lower this if the mouth stays shut
MOUTH_SPEED = 1.0            # 0 to 1 (full speed snaps Billy's mouth open cleanly)
MIC_DEVICE = "plughw:Device,0"      # ALSA capture device from `arecord -l`
SPEAKER_DEVICE = "plughw:Headphones,0"  # ALSA playback device from `aplay -l`
SPEAKER_VOLUME = "100%"      # safe at 100% now that the amp has its own 5V wall power
CONVERSATION_TIMEOUT = 6     # seconds of silence before returning to wake-word mode
SYSTEM = (
    "You are Billy, a talking singing fish mounted on a wall plaque. "
    "Be warm, funny and brief. Answer in one or two short spoken sentences. "
    "Never use lists, markdown or emojis, because your words are spoken aloud. "
    "Respond in JSON with exactly three keys: "
    "\"heard\" (exact transcript of what the user said in the audio), "
    "\"reply\" (your spoken answer as Billy), and "
    "\"end\" (boolean: true only if the user is saying goodbye or ending the conversation)."
)
# ------------------------------------------------------

body = Motor(forward=5, backward=6, enable=12)    # Motor A: forward=head out, backward=tail flap
mouth = Motor(forward=19, backward=26, enable=13) # Motor B: backward=mouth open, forward=mouth close
if hasattr(openwakeword.utils, "download_models"):
    openwakeword.utils.download_models([WAKE_WORD])
oww = Model(wakeword_models=[WAKE_WORD], inference_framework="onnx")
ai = genai.Client()          # reads GEMINI_API_KEY from the environment
http = requests.Session()    # reuse TLS connection to ElevenLabs for faster TTS
history = []
active_model_idx = 0


def open_mic_stream():
    return subprocess.Popen(
        ["arecord", "-D", MIC_DEVICE, "-q", "-f", "S16_LE", "-r", "16000", "-c", "1", "-t", "raw"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )


def read_frame(proc, samples):
    raw = proc.stdout.read(samples * 2)
    if len(raw) < samples * 2:
        raise RuntimeError("Microphone stream ended unexpectedly.")
    return np.frombuffer(raw, dtype=np.int16)


def wait_for_wake_word():
    oww.reset()
    proc = open_mic_stream()
    try:
        while True:
            audio = read_frame(proc, 1280)
            scores = oww.predict(audio)
            if any(score > WAKE_THRESHOLD for score in scores.values()):
                return
    finally:
        proc.terminate()
        proc.wait()


def listen(wait_seconds=CONVERSATION_TIMEOUT):
    """Wait up to `wait_seconds` for speech, then record until ~0.7s of quiet."""
    proc = open_mic_stream()
    pre_buffer = deque(maxlen=10)  # keep ~0.3s before speech starts, trim dead air
    frames, quiet_frames, speech_frames, heard_speech = [], 0, 0, False
    max_loudness = 0.0
    started = time.time()
    print(f"Listening... (up to {wait_seconds}s to start speaking)")
    try:
        # Discard the first ~0.16s in case opening the USB mic produces a click
        for _ in range(5):
            read_frame(proc, 512)
        while True:
            elapsed = time.time() - started
            if not heard_speech and elapsed >= wait_seconds:
                break
            if elapsed >= wait_seconds + 10:
                break
            frame = read_frame(proc, 512)
            loudness = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
            max_loudness = max(max_loudness, loudness)
            if not heard_speech:
                pre_buffer.append(frame)
            else:
                frames.append(frame)
            if loudness > SILENCE_LEVEL:
                speech_frames += 1
                quiet_frames = 0
                if not heard_speech and speech_frames >= 3:
                    heard_speech = True
                    frames.extend(pre_buffer)
            elif heard_speech:
                quiet_frames += 1
            else:
                speech_frames = 0
            if heard_speech and quiet_frames > 22:
                break
    finally:
        proc.terminate()
        proc.wait()

    print(f"(Recorded {len(frames) * 512 / 16000:.1f}s of speech, peak loudness: {max_loudness:.0f})")
    if not heard_speech or not frames:
        return None

    pcm = np.concatenate(frames).astype(np.float32)
    peak = float(np.max(np.abs(pcm)))
    if peak > 0:
        pcm = np.clip(pcm * min(20.0, 26000.0 / peak), -32768, 32767)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.astype(np.int16).tobytes())
    return buf.getvalue()


def ask_audio(wav_bytes):
    global active_model_idx
    t0 = time.time()
    audio_part = types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav")
    contents = history + [types.Content(role="user", parts=[audio_part])]
    reply = None
    last_error = None
    order = list(range(active_model_idx, len(MODELS))) + list(range(0, active_model_idx))
    for idx in order:
        model_name, thinking_level = MODELS[idx]
        cfg = dict(
            system_instruction=SYSTEM,
            max_output_tokens=256 if thinking_level in ("minimal", "low") else 1024,
            response_mime_type="application/json",
        )
        if thinking_level is not None:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)
        try:
            reply = ai.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(**cfg),
            )
            active_model_idx = idx
            print(f"(Gemini [{model_name}, think={thinking_level}]: {time.time() - t0:.2f}s)")
            break
        except Exception as err:
            last_error = err
            print(f"({model_name} [think={thinking_level}] failed: {err})")
    if reply is None:
        raise last_error
    data = json.loads(reply.text or "{}")
    heard = (data.get("heard") or "").strip()
    answer = (data.get("reply") or "").strip()
    end = bool(data.get("end", False))
    if heard and answer:
        history.append(types.Content(role="user", parts=[types.Part.from_text(text=heard)]))
        history.append(types.Content(role="model", parts=[types.Part.from_text(text=answer)]))
        del history[:-10]  # keep only the recent conversation
    return heard, answer, end


def speak(text):
    t0 = time.time()
    wav_path = "/tmp/billy_reply.wav"
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}?output_format=pcm_16000"
    response = http.post(
        url,
        headers={
            "xi-api-key": os.environ["ELEVENLABS_API_KEY"],
            "Content-Type": "application/json",
        },
        json={"text": text, "model_id": ELEVENLABS_MODEL},
        timeout=30,
    )
    response.raise_for_status()
    print(f"(ElevenLabs: {time.time() - t0:.2f}s)")

    raw_samples = np.frombuffer(response.content, dtype=np.int16).astype(np.float32)
    peak = float(np.max(np.abs(raw_samples))) if len(raw_samples) else 0.0
    if peak > 0:
        # Soft-compress + normalize so speech is much louder on Billy's small speaker
        norm = raw_samples / peak
        boosted = np.tanh(norm * 2.5) / np.tanh(2.5)
        play_samples = np.clip(boosted * 32000.0, -32768, 32767).astype(np.int16)
    else:
        play_samples = raw_samples.astype(np.int16)

    with wave.open(wav_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(play_samples.tobytes())

    rate = 16000
    step = int(rate * 0.06)  # 60ms slices for livelier syllable flapping
    # Use raw (uncompressed) dynamics for mouth sync so quiet/loud syllables stand out
    rms_values = [
        float(np.sqrt(np.mean(raw_samples[i : i + step] ** 2)))
        for i in range(0, len(raw_samples), step)
    ]
    avg_rms = float(np.mean(rms_values)) if rms_values else MOUTH_LEVEL
    threshold = max(MOUTH_LEVEL, avg_rms * 0.45)

    try:
        # Occasionally do a quick tail flap right before turning head out (~40% of replies)
        if random.random() < 0.4:
            body.backward(1.0)
            time.sleep(0.3)
            body.stop()
            time.sleep(0.05)

        body.forward(1.0)    # bend Billy's head/body out fully while speaking
        time.sleep(0.25)     # brief head start so Billy turns toward you as he begins talking
        player = subprocess.Popen(["aplay", "-D", SPEAKER_DEVICE, "-q", wav_path])
        start = time.time()
        open_streak = 0
        for idx, rms in enumerate(rms_values):
            if rms > threshold and open_streak < 3:
                mouth.backward(MOUTH_SPEED)  # Motor B backward opens the mouth
                open_streak += 1
            else:
                mouth.stop()
                open_streak = 0
            time.sleep(max(0, start + (idx + 1) * step / rate - time.time()))
        player.wait()

        # Occasionally finish with a playful tail wag (~40% of replies)
        if random.random() < 0.4:
            body.stop()
            time.sleep(0.1)
            body.backward(1.0)
            time.sleep(0.35)
    finally:
        mouth.stop()
        body.stop()


def nod():
    """Quick tail flap to show Billy heard the wake word."""
    body.backward(1.0)
    time.sleep(0.45)
    body.stop()


if __name__ == "__main__":
    # Set safe Pi 3.5mm output volume on startup
    subprocess.run(
        ["amixer", "-c", "1", "sset", "PCM", SPEAKER_VOLUME],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"Billy is ready (mic: {MIC_DEVICE}, speaker: {SPEAKER_DEVICE}).")
    while True:
        try:
            print("\nReady! Say 'Hey Jarvis'...")
            wait_for_wake_word()
            print("Wake word heard!")
            nod()                  # shows you it heard the wake word
            while True:
                wav_bytes = listen(CONVERSATION_TIMEOUT)
                if not wav_bytes:
                    print(f"(No speech for {CONVERSATION_TIMEOUT}s — conversation ended.)")
                    break
                heard, answer, end = ask_audio(wav_bytes)
                if not heard or not answer:
                    print("(Didn't catch any speech.)")
                    continue
                print("You:", heard)
                print("Billy:", answer)
                speak(answer)
                if end:
                    print("(Goodbye — conversation ended.)")
                    break
        except KeyboardInterrupt:
            break
        except Exception as error: # keep the fish alive if one step fails
            print("Problem:", error)
            mouth.stop()
            body.stop()
