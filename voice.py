import asyncio
import base64
from collections import deque
import io
import json
import os
from pathlib import Path
import queue
import random
import subprocess
import threading
import time
from typing import Iterable, Iterator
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
    VAD_SILENCE_MS,
    WAKE_THRESHOLD,
    WAKE_WORD,
)
from hardware import MotorController

SAMPLE_RATE = 16000
LIVE_OUT_SAMPLE_RATE = 24000
MIC_FRAME_SAMPLES = 512  # 32ms at 16kHz (low-latency frame size)
MIC_FRAME_BYTES = MIC_FRAME_SAMPLES * 2
SLICE_SECONDS = 0.04  # 40ms slices -> snappier mouth-sync & faster barge-in abort

try:
    import webrtcvad  # optional ultra-fast C VAD if installed on Pi
except Exception:
    webrtcvad = None

try:
    import websockets  # pulled in by google-genai; used for ElevenLabs WS streaming
except Exception:
    websockets = None


def _compress_pcm(raw_int16: np.ndarray) -> bytes:
    """Soft-compress + boost speech so Billy's small speaker is loud and clear."""
    if len(raw_int16) == 0:
        return b""
    samples = raw_int16.astype(np.float32)
    norm = samples / 16000.0
    boosted = np.tanh(norm * 1.8) / np.tanh(1.8)
    out = np.clip(boosted * 30000.0, -32768, 32767).astype(np.int16)
    return out.tobytes()


class PersistentMicStream:
    """
    Single long-lived `arecord` process feeding a lock-free queue.
    Eliminates ~100ms process respawn + 160ms frame discard between wake-word & listening.
    """

    def __init__(self, device: str = MIC_DEVICE, sample_rate: int = SAMPLE_RATE):
        self.device = device
        self.sample_rate = sample_rate
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._q: queue.Queue[bytes] = queue.Queue(maxsize=120)
        self._recent: deque[bytes] = deque(maxlen=12)  # ~384ms rolling pre-buffer
        self._lock = threading.Lock()

    def start(self):
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._thread.start()

    def _spawn(self) -> subprocess.Popen:
        return subprocess.Popen(
            [
                "arecord",
                "-D",
                self.device,
                "-q",
                "-f",
                "S16_LE",
                "-r",
                str(self.sample_rate),
                "-c",
                "1",
                "-t",
                "raw",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

    def _reader_loop(self):
        while not self._stop.is_set():
            proc = self._spawn()
            self._proc = proc
            try:
                assert proc.stdout is not None
                while not self._stop.is_set():
                    raw = proc.stdout.read(MIC_FRAME_BYTES)
                    if len(raw) < MIC_FRAME_BYTES:
                        break
                    self._recent.append(raw)
                    try:
                        self._q.put_nowait(raw)
                    except queue.Full:
                        try:
                            self._q.get_nowait()
                        except queue.Empty:
                            pass
                        try:
                            self._q.put_nowait(raw)
                        except queue.Full:
                            pass
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
            if not self._stop.is_set():
                time.sleep(0.05)

    def drain(self):
        """Drop stale queued frames without restarting arecord."""
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def recent_frames(self) -> list[bytes]:
        return list(self._recent)

    def read_chunk(self, timeout: float = 2.0) -> bytes:
        self.start()
        return self._q.get(timeout=timeout)

    def read_samples(self, samples: int, timeout: float = 2.0) -> np.ndarray:
        """Read exactly `samples` int16 samples from the persistent stream."""
        need_bytes = samples * 2
        buf = bytearray()
        while len(buf) < need_bytes:
            buf.extend(self.read_chunk(timeout=timeout))
        return np.frombuffer(bytes(buf[:need_bytes]), dtype=np.int16)

    def close(self):
        self._stop.set()
        proc = self._proc
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        if self._thread and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.0)


class RealtimeSpeaker:
    """
    Low-latency PCM speaker with:
    - Zero-spawn persistent `aplay` worker (switches sample rate only when needed: 16kHz vs 24kHz)
    - Non-blocking parallel head turn (`begin_speaking_async`) -> 0ms motor delay before first audio
    - 40ms RMS real-time mouth-sync + soft compression
    - <20ms `interrupt()` flush for instant human-like barge-in
    """

    def __init__(self, motors: MotorController, device: str = SPEAKER_DEVICE, enabled: bool = True):
        self.motors = motors
        self.device = device
        self.enabled = enabled
        self._proc: subprocess.Popen | None = None
        self._proc_rate: int = 0
        self._lock = threading.Lock()
        self._abort_event = threading.Event()
        self.is_speaking = False
        self.last_output_rms: float = 0.0
        self._last_spoke_end: float = 0.0

        # Live streaming queue (used by Gemini Live API for async push + instant barge-in flush)
        self._live_q: queue.Queue[bytes | None] = queue.Queue()
        self._live_worker: threading.Thread | None = None
        self._live_rate = LIVE_OUT_SAMPLE_RATE
        self._turn_idle_event = threading.Event()
        self._turn_idle_event.set()

    def _ensure_player(self, sample_rate: int) -> subprocess.Popen:
        if self._proc and self._proc.poll() is None and self._proc_rate == sample_rate:
            return self._proc
        self._kill_player()
        self._proc = subprocess.Popen(
            [
                "aplay",
                "-D",
                self.device,
                "-q",
                "-f",
                "S16_LE",
                "-r",
                str(sample_rate),
                "-c",
                "1",
                "-t",
                "raw",
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._proc_rate = sample_rate
        return self._proc

    def _finish_player(self):
        """Close aplay cleanly after each utterance so Pi 3 PWM headphone jack is dead silent when idle."""
        proc = self._proc
        self._proc = None
        self._proc_rate = 0
        if proc and proc.poll() is None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=0.3)
                except subprocess.TimeoutExpired:
                    proc.kill()

    def _kill_player(self):
        proc = self._proc
        self._proc = None
        self._proc_rate = 0
        if proc and proc.poll() is None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            proc.terminate()
            try:
                proc.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                proc.kill()

    def prewarm(self, sample_rate: int = LIVE_OUT_SAMPLE_RATE):
        """No-op: keeping aplay open idle causes PWM buzz on Raspberry Pi 3's 3.5mm jack."""
        return

    def interrupt(self):
        """Abort current playback & snap mouth shut in <20ms for instant barge-in."""
        self._abort_event.set()
        self.is_speaking = False
        self.last_output_rms = 0.0
        self.motors.interrupt_speaking()
        # Drain live queue
        while True:
            try:
                self._live_q.get_nowait()
            except queue.Empty:
                break
        # Kill active aplay buffer so ALSA drops queued samples immediately
        self._kill_player()
        self._turn_idle_event.set()

    def play_chunks(
        self,
        chunk_iter: Iterable[bytes],
        sample_rate: int = SAMPLE_RATE,
        playful: bool = True,
    ):
        """
        Stream raw S16_LE PCM chunks into persistent aplay while driving Billy's mouth
        at 40ms granularity and turning head out asynchronously (0ms startup delay).
        """
        if not self.enabled:
            for _ in chunk_iter:
                pass
            return

        slice_bytes_len = int(sample_rate * SLICE_SECONDS) * 2
        pre_flap = playful and (random.random() < 0.25)
        post_wag = playful and (random.random() < 0.30)

        with self._lock:
            self._abort_event.clear()
            self.is_speaking = True
            self.motors.begin_speaking_async(pre_flap=pre_flap)
            player = self._ensure_player(sample_rate)

            pending = bytearray()
            open_streak = 0
            running_rms = float(MOUTH_LEVEL)
            start_play = None
            slices_played = 0
            try:
                assert player.stdin is not None
                for chunk in chunk_iter:
                    if self._abort_event.is_set():
                        break
                    if not chunk:
                        continue
                    pending.extend(chunk)
                    while len(pending) >= slice_bytes_len and not self._abort_event.is_set():
                        slice_bytes = bytes(pending[:slice_bytes_len])
                        del pending[:slice_bytes_len]
                        raw_arr = np.frombuffer(slice_bytes, dtype=np.int16)
                        rms = float(np.sqrt(np.mean(raw_arr.astype(np.float32) ** 2)))
                        self.last_output_rms = rms
                        running_rms = 0.85 * running_rms + 0.15 * rms
                        threshold = max(MOUTH_LEVEL, running_rms * 0.55)

                        if start_play is None:
                            start_play = time.perf_counter()

                        if rms > threshold and open_streak < 4:
                            self.motors.set_mouth(True)
                            open_streak += 1
                        else:
                            self.motors.set_mouth(False)
                            open_streak = 0

                        try:
                            player.stdin.write(_compress_pcm(raw_arr))
                            player.stdin.flush()
                        except BrokenPipeError:
                            player = self._ensure_player(sample_rate)
                            assert player.stdin is not None
                            player.stdin.write(_compress_pcm(raw_arr))
                            player.stdin.flush()

                        slices_played += 1
                        delay = start_play + slices_played * SLICE_SECONDS - time.perf_counter()
                        if delay > 0 and not self._abort_event.is_set():
                            time.sleep(min(delay, SLICE_SECONDS))

                if len(pending) >= 2 and not self._abort_event.is_set():
                    even = len(pending) - (len(pending) % 2)
                    raw_arr = np.frombuffer(bytes(pending[:even]), dtype=np.int16)
                    try:
                        player.stdin.write(_compress_pcm(raw_arr))
                        player.stdin.flush()
                    except BrokenPipeError:
                        pass
            finally:
                if self._abort_event.is_set():
                    self._kill_player()
                else:
                    self._finish_player()
                self.is_speaking = False
                self.last_output_rms = 0.0
                self._last_spoke_end = time.perf_counter()
                self.motors.end_speaking_async(post_wag=post_wag and not self._abort_event.is_set())

    # ---- Non-blocking Push API for Gemini Live ----

    def start_live_stream(self, sample_rate: int = LIVE_OUT_SAMPLE_RATE):
        """Start background audio consumer thread for continuous Gemini Live 24kHz PCM."""
        self._live_rate = sample_rate
        if not self.enabled:
            return
        if self._live_worker and self._live_worker.is_alive():
            return
        self._abort_event.clear()
        self._live_worker = threading.Thread(target=self._live_consumer_loop, daemon=True)
        self._live_worker.start()

    def push_live_pcm(self, pcm_bytes: bytes):
        if self.enabled and pcm_bytes:
            # Flip speaking flag synchronously BEFORE audio hits ALSA so mic mutes with 0ms race window
            self._turn_idle_event.clear()
            self.is_speaking = True
            self._live_q.put(pcm_bytes)

    def end_live_turn(self):
        """Signal end of a single Gemini Live turn (closes mouth cleanly, keeps worker warm)."""
        if self.enabled:
            self._live_q.put(b"__TURN_END__")
        else:
            self._turn_idle_event.set()

    def wait_until_idle(self, timeout: float = 10.0) -> bool:
        """Block until queued live audio finishes playing cleanly."""
        if not self.enabled:
            return True
        return self._turn_idle_event.wait(timeout=timeout)

    def stop_live_stream(self):
        self.interrupt()
        self._live_q.put(None)
        if self._live_worker and self._live_worker.is_alive() and threading.current_thread() is not self._live_worker:
            self._live_worker.join(timeout=1.5)
        self._turn_idle_event.set()

    def _live_consumer_loop(self):
        slice_bytes_len = int(self._live_rate * SLICE_SECONDS) * 2
        pending = bytearray()
        open_streak = 0
        running_rms = float(MOUTH_LEVEL)
        turn_active = False
        start_play = None
        slices_played = 0

        while True:
            item = self._live_q.get()
            if item is None:
                break
            if item == b"__TURN_END__":
                if len(pending) >= 2 and not self._abort_event.is_set():
                    even = len(pending) - (len(pending) % 2)
                    raw_arr = np.frombuffer(bytes(pending[:even]), dtype=np.int16)
                    try:
                        player = self._ensure_player(self._live_rate)
                        if player.stdin:
                            player.stdin.write(_compress_pcm(raw_arr))
                            player.stdin.flush()
                    except Exception:
                        pass
                pending.clear()
                if turn_active:
                    turn_active = False
                    # Close aplay cleanly so buffered audio finishes naturally and Pi 3 jack goes dead silent
                    self._finish_player()
                    self.is_speaking = False
                    self.last_output_rms = 0.0
                    self._last_spoke_end = time.perf_counter()
                    self.motors.end_speaking_async(post_wag=(random.random() < 0.25))
                start_play = None
                slices_played = 0
                self._turn_idle_event.set()
                continue

            if self._abort_event.is_set():
                self._abort_event.clear()
                pending.clear()
                turn_active = False
                start_play = None
                slices_played = 0

            if not turn_active:
                turn_active = True
                self.is_speaking = True
                self.motors.begin_speaking_async(pre_flap=False)
                start_play = None
                slices_played = 0

            pending.extend(item)
            while len(pending) >= slice_bytes_len:
                if self._abort_event.is_set():
                    pending.clear()
                    turn_active = False
                    break
                slice_bytes = bytes(pending[:slice_bytes_len])
                del pending[:slice_bytes_len]
                raw_arr = np.frombuffer(slice_bytes, dtype=np.int16)
                rms = float(np.sqrt(np.mean(raw_arr.astype(np.float32) ** 2)))
                self.last_output_rms = rms
                running_rms = 0.85 * running_rms + 0.15 * rms
                threshold = max(MOUTH_LEVEL, running_rms * 0.55)

                if start_play is None:
                    start_play = time.perf_counter()

                if rms > threshold and open_streak < 4:
                    self.motors.set_mouth(True)
                    open_streak += 1
                else:
                    self.motors.set_mouth(False)
                    open_streak = 0

                try:
                    player = self._ensure_player(self._live_rate)
                    if player.stdin:
                        player.stdin.write(_compress_pcm(raw_arr))
                        player.stdin.flush()
                except BrokenPipeError:
                    self._kill_player()

                slices_played += 1
                delay = start_play + slices_played * SLICE_SECONDS - time.perf_counter()
                if delay > 0 and not self._abort_event.is_set():
                    time.sleep(min(delay, SLICE_SECONDS))

    def close(self):
        self.stop_live_stream()
        self._kill_player()


class VoiceEngine:
    """
    Ultra-low-latency voice I/O for Billy Bass:
    - Single persistent ALSA mic stream (0ms wake-word -> listen handoff)
    - Persistent ALSA speaker with 40ms RMS mouth-sync & <20ms barge-in flush
    - Adaptive noise-floor + fast 340ms endpointing (optional webrtcvad)
    - ElevenLabs WebSocket token-level streaming TTS (`speak_stream`) + HTTP fallback
    - Locally cached <50ms PCM acknowledgment clips
    """

    def __init__(self, motors: MotorController, audio_enabled: bool = True):
        self.motors = motors
        self.audio_enabled = audio_enabled
        self.http = requests.Session()
        self.oww = None
        self.mic = PersistentMicStream(device=MIC_DEVICE, sample_rate=SAMPLE_RATE)
        self.speaker = RealtimeSpeaker(motors=motors, device=SPEAKER_DEVICE, enabled=audio_enabled)
        self._speak_lock = threading.Lock()
        self.cache_dir = Path(ACK_CACHE_DIR)
        self._vad = webrtcvad.Vad(2) if webrtcvad is not None else None
        if self.audio_enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def init_audio(self, prewarm_rate: int = LIVE_OUT_SAMPLE_RATE):
        """Initialize ALSA volume, wake-word model, persistent mic/speaker, and ack cache."""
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

        # Start persistent mic & pre-warm speaker process immediately
        self.mic.start()
        self.speaker.prewarm(sample_rate=prewarm_rate)

        # Warm up missing ack clips in background so first tool call is instant too
        threading.Thread(target=self._warm_ack_cache, daemon=True).start()

    def close(self):
        self.mic.close()
        self.speaker.close()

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
                return

    # ---------------- Mic & Wake Word ----------------

    def wait_for_wake_word(self):
        assert self.oww is not None, "Call init_audio() before wait_for_wake_word()."
        self.oww.reset()
        self.mic.drain()
        # openWakeWord expects 1280 samples (80ms) per predict call
        buf = bytearray()
        need = 1280 * 2
        while True:
            buf.extend(self.mic.read_chunk())
            while len(buf) >= need:
                frame = np.frombuffer(bytes(buf[:need]), dtype=np.int16)
                del buf[:need]
                scores = self.oww.predict(frame)
                if any(score > WAKE_THRESHOLD for score in scores.values()):
                    return

    def _is_speech_frame(self, raw_bytes: bytes, loudness: float, adaptive_thresh: float) -> bool:
        """Fast hybrid VAD: uses webrtcvad (if installed) + adaptive RMS energy floor."""
        if loudness > adaptive_thresh:
            if self._vad is not None and len(raw_bytes) >= 960:
                # webrtcvad accepts 10/20/30ms at 16kHz -> 30ms = 480 samples = 960 bytes
                try:
                    return self._vad.is_speech(raw_bytes[:960], SAMPLE_RATE)
                except Exception:
                    return True
            return True
        return False

    def listen(self, wait_seconds: float = CONVERSATION_TIMEOUT) -> tuple[bytes | None, float]:
        """
        Wait up to `wait_seconds` for speech, then record until VAD_SILENCE_MS (~340ms) of quiet.
        Returns (wav_bytes_or_none, user_speech_end_timestamp).
        Uses the persistent mic stream (0ms spawn delay, 0ms discarded startup frames).
        """
        pre_buffer: deque[np.ndarray] = deque(maxlen=8)  # ~256ms before speech starts
        frames: list[np.ndarray] = []
        quiet_frames = 0
        speech_frames = 0
        heard_speech = False
        max_loudness = 0.0
        noise_floor = float(SILENCE_LEVEL) * 0.6
        # Number of 32ms frames required for end-of-speech
        silence_frames_target = max(6, int(round(VAD_SILENCE_MS / 32.0)))

        started = time.perf_counter()
        last_speech_ts = started
        print(f"Listening... (up to {wait_seconds}s)")

        while True:
            elapsed = time.perf_counter() - started
            if not heard_speech and elapsed >= wait_seconds:
                break
            if elapsed >= wait_seconds + 12:
                break

            raw = self.mic.read_chunk()
            frame = np.frombuffer(raw, dtype=np.int16)
            loudness = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
            max_loudness = max(max_loudness, loudness)

            # Adaptive noise floor tracks room hum without drifting up during speech
            adaptive_thresh = max(float(SILENCE_LEVEL), noise_floor * 2.1)
            is_speech = self._is_speech_frame(raw, loudness, adaptive_thresh)

            if not heard_speech:
                pre_buffer.append(frame)
                if not is_speech:
                    noise_floor = 0.92 * noise_floor + 0.08 * loudness
            else:
                frames.append(frame)

            if is_speech:
                speech_frames += 1
                quiet_frames = 0
                last_speech_ts = time.perf_counter()
                if not heard_speech and speech_frames >= 2:  # 64ms confirmation (was 96ms)
                    heard_speech = True
                    frames.extend(pre_buffer)
            elif heard_speech:
                quiet_frames += 1
            else:
                speech_frames = 0

            if heard_speech and quiet_frames >= silence_frames_target:
                break

        dur = len(frames) * MIC_FRAME_SAMPLES / SAMPLE_RATE
        print(f"(Recorded {dur:.2f}s, peak={max_loudness:.0f}, floor={noise_floor:.0f}, vad_end={quiet_frames*32}ms)")
        if not heard_speech or not frames:
            return None, time.perf_counter()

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
        return buf.getvalue(), last_speech_ts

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

    def play_ack(self, category: str = "default"):
        """Play a <50ms locally cached acknowledgment clip while a tool runs in parallel."""
        phrase = ACK_PHRASES.get(category, ACK_PHRASES["default"])
        print(f"Billy (status): {phrase}")
        if not self.audio_enabled:
            return

        path = self.cache_dir / f"{category}.pcm"
        if path.exists() and path.stat().st_size > 0:
            raw = path.read_bytes()
            slice_len = int(SAMPLE_RATE * SLICE_SECONDS) * 2
            with self._speak_lock:
                def _chunks():
                    for i in range(0, len(raw), slice_len):
                        yield raw[i : i + slice_len]
                self.speaker.play_chunks(_chunks(), sample_rate=SAMPLE_RATE, playful=False)
        else:
            self.motors.thinking_twitch()

    def speak(self, text: str, playful: bool = True, user_end_ts: float | None = None):
        """Stream TTS from ElevenLabs directly to Billy's persistent speaker."""
        clean = (text or "").strip()
        if not clean:
            return
        if not self.audio_enabled:
            print(f"Billy: {clean}")
            return

        t0 = time.perf_counter()
        url = (
            f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}/stream"
            f"?output_format=pcm_16000&optimize_streaming_latency=4"
        )
        slice_len = int(SAMPLE_RATE * SLICE_SECONDS) * 2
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
                for chunk in resp.iter_content(chunk_size=slice_len):
                    if chunk:
                        if not first_byte_logged:
                            now = time.perf_counter()
                            ttfb = (now - t0) * 1000
                            e2e = f", E2E={(now - user_end_ts)*1000:.0f}ms" if user_end_ts else ""
                            print(f"  [Latency] ElevenLabs HTTP TTFB={ttfb:.0f}ms{e2e}")
                            first_byte_logged = True
                        yield chunk

            try:
                self.speaker.play_chunks(_stream_chunks(), sample_rate=SAMPLE_RATE, playful=playful)
            finally:
                resp.close()

    def speak_stream(
        self,
        text_chunks: Iterator[str],
        playful: bool = True,
        user_end_ts: float | None = None,
    ) -> str:
        """
        True token-to-audio streaming via ElevenLabs WebSocket (`stream-input`).
        Sends LLM text chunks directly as they arrive and plays returned 16kHz PCM
        concurrently — overlapping LLM generation and TTS synthesis!
        Falls back cleanly to HTTP streaming if `websockets` or API key is missing.
        Returns the full accumulated spoken text.
        """
        if not self.audio_enabled:
            full = "".join(text_chunks).strip()
            if full:
                print(f"Billy: {full}")
            return full

        api_key = os.environ.get("ELEVENLABS_API_KEY", "")
        if websockets is None or not api_key:
            full = "".join(text_chunks).strip()
            if full:
                self.speak(full, playful=playful, user_end_ts=user_end_ts)
            return full

        audio_q: queue.Queue[bytes | None] = queue.Queue()
        collected: list[str] = []
        ws_error: list[Exception] = []
        t0 = time.perf_counter()
        first_audio_logged = False

        async def _ws_pump():
            nonlocal first_audio_logged
            uri = (
                f"wss://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}/stream-input"
                f"?model_id={ELEVENLABS_MODEL}&output_format=pcm_16000&optimize_streaming_latency=4"
            )
            try:
                async with websockets.connect(uri, ping_interval=20, open_timeout=8) as ws:
                    # BOS frame with aggressive low-latency chunk schedule
                    await ws.send(
                        json.dumps(
                            {
                                "text": " ",
                                "voice_settings": {"stability": 0.5, "similarity_boost": 0.78},
                                "generation_config": {"chunk_length_schedule": [50, 90, 140, 200]},
                                "xi_api_key": api_key,
                            }
                        )
                    )

                    async def _send_tokens():
                        loop = asyncio.get_running_loop()
                        buf = ""
                        first_flush_done = False

                        def _next_chunk():
                            try:
                                return next(text_chunks)
                            except StopIteration:
                                return None

                        while True:
                            piece = await loop.run_in_executor(None, _next_chunk)
                            if piece is None:
                                break
                            if not piece:
                                continue
                            collected.append(piece)
                            buf += piece
                            # Flush early on punctuation or first ~24 chars for ultra-low TTFA
                            should_flush = (
                                any(p in buf for p in (".", "!", "?", ",", ";", ":"))
                                or (not first_flush_done and len(buf) >= 24 and buf.endswith(" "))
                                or len(buf) >= 60
                            )
                            if should_flush:
                                await ws.send(
                                    json.dumps(
                                        {
                                            "text": buf,
                                            "try_trigger_generation": True,
                                            "flush": not first_flush_done,
                                        }
                                    )
                                )
                                buf = ""
                                first_flush_done = True

                        if buf.strip():
                            await ws.send(json.dumps({"text": buf, "try_trigger_generation": True, "flush": True}))
                        await ws.send(json.dumps({"text": ""}))  # EOS

                    async def _recv_audio():
                        nonlocal first_audio_logged
                        async for msg in ws:
                            data = json.loads(msg)
                            b64 = data.get("audio")
                            if b64:
                                pcm = base64.b64decode(b64)
                                if not first_audio_logged:
                                    now = time.perf_counter()
                                    ttfa = (now - t0) * 1000
                                    e2e = f", E2E={(now - user_end_ts)*1000:.0f}ms" if user_end_ts else ""
                                    print(f"  [Latency] ElevenLabs WS TTFA={ttfa:.0f}ms{e2e}")
                                    first_audio_logged = True
                                audio_q.put(pcm)
                            if data.get("isFinal"):
                                break

                    await asyncio.gather(_send_tokens(), _recv_audio())
            except Exception as err:
                ws_error.append(err)
            finally:
                audio_q.put(None)

        def _run_ws_thread():
            asyncio.run(_ws_pump())

        with self._speak_lock:
            t = threading.Thread(target=_run_ws_thread, daemon=True)
            t.start()

            def _q_iter():
                while True:
                    chunk = audio_q.get()
                    if chunk is None:
                        break
                    yield chunk

            self.speaker.play_chunks(_q_iter(), sample_rate=SAMPLE_RATE, playful=playful)
            t.join(timeout=2.0)

        full_text = "".join(collected).strip()
        if ws_error and not first_audio_logged:
            # Drain any remaining tokens if WS failed before audio started, then fallback to HTTP
            for rest in text_chunks:
                collected.append(rest)
            full_text = "".join(collected).strip()
            if full_text:
                print(f"  (ElevenLabs WS fallback -> HTTP: {ws_error[0]})")
                self.speak(full_text, playful=playful, user_end_ts=user_end_ts)
        return full_text
