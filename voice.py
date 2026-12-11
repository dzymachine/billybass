from collections import deque
import io
import os
from pathlib import Path
import random
import subprocess
import threading
import time
import wave

import numpy as np
import requests

from config import (
    ACK_CACHE_DIR,
    ACK_PHRASES,
    CONVERSATION_TIMEOUT,
    ELEVENLABS_MODEL,
    ELEVENLABS_VOICE_ID,
    MIC_DEVICE,
    MOUTH_LEVEL,
    SILENCE_LEVEL,
    SPEAKER_DEVICE,
    SPEAKER_VOLUME,
    WAKE_THRESHOLD,
    WAKE_WORD,
)
from hardware import MotorController

SAMPLE_RATE = 16000
FRAME_BYTES_60MS = int(SAMPLE_RATE * 0.06) * 2  # 960 samples * 2 bytes = 1920 bytes


def _compress_pcm(raw_int16: np.ndarray) -> bytes:
    """Soft-compress + boost speech so Billy's small speaker is loud and clear."""
    if len(raw_int16) == 0:
        return b""
    samples = raw_int16.astype(np.float32)
    # Fixed soft-limiter gain works smoothly on streaming chunks without pumping
    norm = samples / 16000.0
    boosted = np.tanh(norm * 1.8) / np.tanh(1.8)
    out = np.clip(boosted * 30000.0, -32768, 32767).astype(np.int16)
    return out.tobytes()


class VoiceEngine:
    """
    Low-latency voice I/O for Billy Bass:
    - openWakeWord + ALSA mic capture
    - Streaming ElevenLabs TTS -> aplay stdin with real-time 60ms RMS mouth-sync
    - Locally cached <50ms PCM acknowledgment clips for instant tool feedback
    """

    def __init__(self, motors: MotorController, audio_enabled: bool = True):
        self.motors = motors
        self.audio_enabled = audio_enabled
        self.http = requests.Session()
        self.oww = None
        self._speak_lock = threading.Lock()
        self.cache_dir = Path(ACK_CACHE_DIR)
        if self.audio_enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def init_audio(self):
        """Initialize ALSA volume, wake-word model, and background ack cache warm-up."""
        if not self.audio_enabled:
            return
        subprocess.run(
            ["amixer", "-c", "1", "sset", "PCM", SPEAKER_VOLUME],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        import inspect
        import openwakeword
        import openwakeword.utils
        from openwakeword.model import Model

        if hasattr(openwakeword.utils, "download_models") and not Path(WAKE_WORD).exists():
            openwakeword.utils.download_models([WAKE_WORD])
        params = inspect.signature(Model.__init__).parameters
        oww_kwargs = {}
        if "wakeword_models" in params:
            oww_kwargs["wakeword_models"] = [WAKE_WORD]
        elif "wakeword_model_paths" in params:
            model_path = WAKE_WORD
            if not Path(model_path).exists():
                models_meta = getattr(openwakeword, "MODELS", {})
                if WAKE_WORD in models_meta and "model_path" in models_meta[WAKE_WORD]:
                    model_path = models_meta[WAKE_WORD]["model_path"]
                    if not Path(model_path).exists() and model_path.endswith(".tflite"):
                        onnx_alt = model_path[:-7] + ".onnx"
                        if Path(onnx_alt).exists():
                            model_path = onnx_alt
                elif hasattr(openwakeword, "get_pretrained_model_paths"):
                    matches = [p for p in openwakeword.get_pretrained_model_paths() if WAKE_WORD in p]
                    if matches:
                        model_path = matches[0]
            oww_kwargs["wakeword_model_paths"] = [model_path]
        if "inference_framework" in params:
            oww_kwargs["inference_framework"] = "onnx"
        self.oww = Model(**oww_kwargs)

        # Warm up missing ack clips in background so first tool call is instant too
        threading.Thread(target=self._warm_ack_cache, daemon=True).start()

    def _warm_ack_cache(self):
        if not os.environ.get("ELEVENLABS_API_KEY"):
            return
        for key, phrase in ACK_PHRASES.items():
            path = self.cache_dir / f"{key}.pcm"
            if path.exists() and path.stat().st_size > 0:
                continue
            try:
                pcm = self._fetch_tts_full(phrase)
                if pcm:
                    path.write_bytes(pcm)
            except Exception:
                # Non-fatal; will fall back to live streaming if cache isn't ready
                return

    # ---------------- Mic & Wake Word ----------------

    def _open_mic_stream(self):
        return subprocess.Popen(
            ["arecord", "-D", MIC_DEVICE, "-q", "-f", "S16_LE", "-r", "16000", "-c", "1", "-t", "raw"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

    def _read_frame(self, proc, samples: int) -> np.ndarray:
        raw = proc.stdout.read(samples * 2)
        if len(raw) < samples * 2:
            raise RuntimeError("Microphone stream ended unexpectedly.")
        return np.frombuffer(raw, dtype=np.int16)

    def wait_for_wake_word(self):
        assert self.oww is not None, "Call init_audio() before wait_for_wake_word()."
        self.oww.reset()
        proc = self._open_mic_stream()
        try:
            while True:
                audio = self._read_frame(proc, 1280)
                scores = self.oww.predict(audio)
                if any(score > WAKE_THRESHOLD for score in scores.values()):
                    return
        finally:
            proc.terminate()
            proc.wait()

    def listen(self, wait_seconds: float = CONVERSATION_TIMEOUT) -> bytes | None:
        """Wait up to `wait_seconds` for speech, then record until ~0.7s of quiet."""
        proc = self._open_mic_stream()
        pre_buffer = deque(maxlen=10)  # keep ~0.3s before speech starts
        frames, quiet_frames, speech_frames, heard_speech = [], 0, 0, False
        max_loudness = 0.0
        started = time.time()
        print(f"Listening... (up to {wait_seconds}s to start speaking)")
        try:
            for _ in range(5):
                self._read_frame(proc, 512)
            while True:
                elapsed = time.time() - started
                if not heard_speech and elapsed >= wait_seconds:
                    break
                if elapsed >= wait_seconds + 12:
                    break
                frame = self._read_frame(proc, 512)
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
                if heard_speech and quiet_frames > 18:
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
            w.setframerate(SAMPLE_RATE)
            w.writeframes(pcm.astype(np.int16).tobytes())
        return buf.getvalue()

    # ---------------- Streaming TTS & Cached Acks ----------------

    def _fetch_tts_full(self, text: str) -> bytes:
        url = (
            f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}"
            f"?output_format=pcm_16000"
        )
        resp = self.http.post(
            url,
            headers={
                "xi-api-key": os.environ["ELEVENLABS_API_KEY"],
                "Content-Type": "application/json",
            },
            json={"text": text, "model_id": ELEVENLABS_MODEL},
            timeout=20,
        )
        resp.raise_for_status()
        return resp.content

    def _play_pcm_chunks(self, chunk_iter, playful: bool = True):
        """
        Stream raw 16kHz S16_LE PCM bytes into aplay stdin while driving Billy's
        mouth in real time from 60ms RMS slices.
        """
        pre_flap = playful and (random.random() < 0.35)
        post_wag = playful and (random.random() < 0.35)

        self.motors.begin_speaking(pre_flap=pre_flap)
        player = subprocess.Popen(
            ["aplay", "-D", SPEAKER_DEVICE, "-q", "-f", "S16_LE", "-r", "16000", "-c", "1", "-t", "raw"],
            stdin=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        pending = bytearray()
        open_streak = 0
        running_rms = float(MOUTH_LEVEL)
        start_play = None
        slices_played = 0
        try:
            assert player.stdin is not None
            for chunk in chunk_iter:
                if not chunk:
                    continue
                pending.extend(chunk)
                while len(pending) >= FRAME_BYTES_60MS:
                    slice_bytes = bytes(pending[:FRAME_BYTES_60MS])
                    del pending[:FRAME_BYTES_60MS]
                    raw_arr = np.frombuffer(slice_bytes, dtype=np.int16)
                    rms = float(np.sqrt(np.mean(raw_arr.astype(np.float32) ** 2)))
                    running_rms = 0.85 * running_rms + 0.15 * rms
                    threshold = max(MOUTH_LEVEL, running_rms * 0.55)

                    if start_play is None:
                        start_play = time.time()

                    if rms > threshold and open_streak < 3:
                        self.motors.set_mouth(True)
                        open_streak += 1
                    else:
                        self.motors.set_mouth(False)
                        open_streak = 0

                    player.stdin.write(_compress_pcm(raw_arr))
                    player.stdin.flush()
                    slices_played += 1
                    delay = start_play + slices_played * 0.06 - time.time()
                    if delay > 0:
                        time.sleep(delay)

            # Flush any trailing bytes (ensure even byte count for S16_LE)
            if len(pending) >= 2:
                even = len(pending) - (len(pending) % 2)
                raw_arr = np.frombuffer(bytes(pending[:even]), dtype=np.int16)
                player.stdin.write(_compress_pcm(raw_arr))
                player.stdin.flush()

            self.motors.set_mouth(False)
            player.stdin.close()
            player.wait()
        finally:
            if player.poll() is None:
                player.terminate()
                player.wait()
            self.motors.end_speaking(post_wag=post_wag)

    def play_ack(self, category: str = "default"):
        """
        Play a <50ms locally cached acknowledgment phrase while a tool runs in parallel.
        Falls back to a subtle tail twitch if audio is off or cache isn't ready yet.
        """
        phrase = ACK_PHRASES.get(category, ACK_PHRASES["default"])
        print(f"Billy (status): {phrase}")
        if not self.audio_enabled:
            return

        path = self.cache_dir / f"{category}.pcm"
        if path.exists() and path.stat().st_size > 0:
            raw = path.read_bytes()
            with self._speak_lock:
                def _chunks():
                    for i in range(0, len(raw), FRAME_BYTES_60MS):
                        yield raw[i : i + FRAME_BYTES_60MS]
                self._play_pcm_chunks(_chunks(), playful=False)
        else:
            # Don't block a fast tool waiting for ElevenLabs; just twitch tail & stream live if needed
            self.motors.thinking_twitch()

    def speak(self, text: str, playful: bool = True):
        """Stream TTS from ElevenLabs directly to Billy's speaker with real-time mouth sync."""
        clean = (text or "").strip()
        if not clean:
            return
        if not self.audio_enabled:
            print(f"Billy: {clean}")
            return

        t0 = time.time()
        url = (
            f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}/stream"
            f"?output_format=pcm_16000&optimize_streaming_latency=3"
        )
        with self._speak_lock:
            resp = self.http.post(
                url,
                headers={
                    "xi-api-key": os.environ["ELEVENLABS_API_KEY"],
                    "Content-Type": "application/json",
                },
                json={"text": clean, "model_id": ELEVENLABS_MODEL},
                stream=True,
                timeout=30,
            )
            resp.raise_for_status()

            first_byte_logged = False

            def _stream_chunks():
                nonlocal first_byte_logged
                for chunk in resp.iter_content(chunk_size=FRAME_BYTES_60MS):
                    if chunk:
                        if not first_byte_logged:
                            print(f"(ElevenLabs TTFB: {time.time() - t0:.2f}s)")
                            first_byte_logged = True
                        yield chunk

            try:
                self._play_pcm_chunks(_stream_chunks(), playful=playful)
            finally:
                resp.close()
