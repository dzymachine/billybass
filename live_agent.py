import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import time
from typing import Any

from google import genai
from google.genai import types
import numpy as np

from config import (
    BARGE_IN_MIN_RMS,
    BARGE_IN_RATIO,
    CONVERSATION_TIMEOUT,
    ECHO_MODE,
    LIVE_MODELS,
    LIVE_PREFIX_PADDING_MS,
    LIVE_SILENCE_MS,
    LIVE_SYSTEM_PROMPT,
    LIVE_VOICE_NAME,
    SILENCE_LEVEL,
)
from memory import BillyMemory
from self_edit import HotReloadRequested
from tools import ToolRegistry
from voice import LIVE_OUT_SAMPLE_RATE, MIC_FRAME_BYTES, VoiceEngine

_SILENCE_FRAME = b"\x00" * MIC_FRAME_BYTES


class GeminiLiveSession:
    """
    Full-duplex native speech-to-speech engine using the Gemini Live API.

    Why this is 5-10x faster & far more natural than STT -> LLM -> TTS:
    - Streams 16kHz PCM mic frames continuously *while* you speak (0ms post-speech upload wait).
    - Streams 24kHz native audio straight back to Billy's speaker + 40ms mouth-sync (0ms TTS hop).
    - True human prosody, warmth, pacing, and instant <20ms barge-in interruption.
    - Full async tool execution (weather, Gmail MCP, web search, deep dive, memory, emotes).
    """

    def __init__(
        self,
        ai: genai.Client,
        tools: ToolRegistry,
        memory: BillyMemory,
        voice: VoiceEngine,
        echo_mode: str = ECHO_MODE,
    ):
        self.ai = ai
        self.tools = tools
        self.memory = memory
        self.voice = voice
        self.echo_mode = echo_mode
        self.active_model_idx = 0
        self._tool_pool = ThreadPoolExecutor(max_workers=4)

    def _build_system_prompt(self) -> str:
        now = datetime.now().strftime("%A, %B %d, %Y %I:%M %p")
        mem_block = self.memory.format_for_prompt()
        return f"{LIVE_SYSTEM_PROMPT}\nCurrent local date/time: {now}\n{mem_block}"

    def _build_live_tools(self) -> list[types.Tool]:
        base_tools = self.tools.gemini_tools()
        decls = list(base_tools[0].function_declarations or []) if base_tools else []
        decls.append(
            types.FunctionDeclaration(
                name="end_conversation",
                description="Call this when the user says goodbye or wants to end the conversation.",
                parameters=types.Schema(type=types.Type.OBJECT, properties={}),
            )
        )
        return [types.Tool(function_declarations=decls)]

    def _build_config(self, model_name: str, resume_handle: str | None = None) -> types.LiveConnectConfig:
        kwargs: dict[str, Any] = dict(
            response_modalities=["AUDIO"],
            system_instruction=types.Content(
                parts=[types.Part.from_text(text=self._build_system_prompt())]
            ),
            tools=self._build_live_tools(),
        )

        # CRITICAL FOR SUB-500MS LATENCY: disable default thinking on Live native-audio models!
        # Without this, gemini-2.5-flash-native-audio spends 2-3s thinking before first audio byte.
        if hasattr(types, "ThinkingConfig"):
            try:
                if "2.5" in model_name:
                    kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                else:
                    kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="MINIMAL")
            except Exception:
                try:
                    kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                except Exception:
                    pass

        # Enable session resumption so any transient 1011 server drop reconnects seamlessly
        if hasattr(types, "SessionResumptionConfig"):
            kwargs["session_resumption"] = types.SessionResumptionConfig(
                handle=resume_handle
            )

        # Native voice selection
        if hasattr(types, "SpeechConfig") and hasattr(types, "VoiceConfig"):
            kwargs["speech_config"] = types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=LIVE_VOICE_NAME
                    )
                )
            )

        # Snappy server-side VAD for human-cadence turn-taking
        if hasattr(types, "RealtimeInputConfig") and hasattr(types, "AutomaticActivityDetection"):
            aad_kwargs: dict[str, Any] = dict(
                disabled=False,
                silence_duration_ms=LIVE_SILENCE_MS,
                prefix_padding_ms=LIVE_PREFIX_PADDING_MS,
            )
            if hasattr(types, "EndSensitivity"):
                aad_kwargs["end_of_speech_sensitivity"] = types.EndSensitivity.END_SENSITIVITY_HIGH
            if hasattr(types, "StartSensitivity"):
                # LOW start sensitivity prevents Billy's motor rattle/room clicks from false-triggering
                aad_kwargs["start_of_speech_sensitivity"] = types.StartSensitivity.START_SENSITIVITY_LOW
            kwargs["realtime_input_config"] = types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(**aad_kwargs)
            )

        # Optional live transcripts for terminal logging (zero latency cost)
        if hasattr(types, "AudioTranscriptionConfig"):
            kwargs["input_audio_transcription"] = types.AudioTranscriptionConfig()
            kwargs["output_audio_transcription"] = types.AudioTranscriptionConfig()

        return types.LiveConnectConfig(**kwargs)

    def _create_live_client(self) -> genai.Client:
        """Live API requires v1beta; reuse credentials cleanly."""
        try:
            return genai.Client(http_options={"api_version": "v1beta"})
        except Exception:
            return self.ai

    async def _run_session_async(
        self,
        model_name: str,
        timeout_s: float = CONVERSATION_TIMEOUT,
        resume_handle: str | None = None,
        greeting_prompt: str | None = None,
    ) -> str | None:
        client = self._create_live_client()
        config = self._build_config(model_name, resume_handle=resume_handle)

        t_conn = time.perf_counter()
        self.voice.speaker.start_live_stream(sample_rate=LIVE_OUT_SAMPLE_RATE)

        stop_event = asyncio.Event()
        goodbye_requested = False
        tool_in_flight = False
        greeting_in_flight = bool(greeting_prompt) and not bool(resume_handle)
        latest_resume_handle: str | None = resume_handle
        reconnect_needed = False
        last_activity_ts = time.perf_counter()
        last_user_speech_ts: float | None = None
        first_user_speech_ts: float | None = None
        turn_first_audio_logged = False
        user_speaking_now = False
        chunks_sent = 0
        peak_mic_rms = 0.0

        async with client.aio.live.connect(model=model_name, config=config) as session:
            tag = "Reconnected" if resume_handle else "Connected"
            print(f"  [Live] {tag} to {model_name} in {(time.perf_counter() - t_conn)*1000:.0f}ms (voice={LIVE_VOICE_NAME}, echo={self.echo_mode})")

            # Only send an explicit greeting prompt (e.g. after self-edit hot-reload).
            # On normal wake-ups, flush the mic pre-buffer so speech is heard immediately with zero VAD/tool glitching.
            t_greet = time.perf_counter()
            if greeting_in_flight and greeting_prompt:
                if "3.1" in model_name:
                    await session.send_realtime_input(text=greeting_prompt)
                else:
                    await session.send_client_content(
                        turns=[
                            types.Content(
                                role="user",
                                parts=[types.Part(text=greeting_prompt)],
                            )
                        ],
                        turn_complete=True,
                    )
                t_greet = time.perf_counter()
            elif not resume_handle:
                for pre in self.voice.mic.recent_frames()[-6:]:
                    await session.send_realtime_input(
                        audio=types.Blob(data=pre, mime_type="audio/pcm;rate=16000")
                    )

            async def _mic_sender():
                nonlocal last_activity_ts, last_user_speech_ts, first_user_speech_ts
                nonlocal user_speaking_now, chunks_sent, peak_mic_rms, greeting_in_flight
                loop = asyncio.get_running_loop()
                barge_streak = 0
                noise_floor = float(SILENCE_LEVEL) * 0.6

                while not stop_event.is_set():
                    try:
                        raw = await loop.run_in_executor(None, self.voice.mic.read_chunk, 0.5)
                    except Exception:
                        continue

                    # Pause outgoing audio while a tool call or wake greeting is in flight
                    if tool_in_flight:
                        continue
                    if greeting_in_flight:
                        if (time.perf_counter() - t_greet) > 4.0:
                            greeting_in_flight = False
                        else:
                            continue

                    frame = np.frombuffer(raw, dtype=np.int16)
                    rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
                    now = time.perf_counter()
                    speaking = self.voice.speaker.is_speaking
                    post_echo_guard = (now - self.voice.speaker._last_spoke_end) < 0.22

                    if speaking or post_echo_guard:
                        if self.echo_mode == "half_duplex":
                            # DO NOT send pure digital zeros (triggers Gemini 1011 internal error!); simply pause upload
                            barge_streak = 0
                            continue
                        elif self.echo_mode == "barge_in":
                            echo_thresh = max(
                                BARGE_IN_MIN_RMS,
                                self.voice.speaker.last_output_rms * BARGE_IN_RATIO,
                            )
                            if rms > echo_thresh:
                                barge_streak += 1
                                if barge_streak >= 2:
                                    if speaking:
                                        print("  [Live] Barge-in detected -> interrupting Billy!")
                                        self.voice.speaker.interrupt()
                                    last_activity_ts = now
                                    last_user_speech_ts = now
                                    user_speaking_now = True
                                else:
                                    continue
                            else:
                                barge_streak = 0
                                continue
                        # else "aec": pass raw full-duplex audio straight through
                    else:
                        barge_streak = 0
                        adaptive_thresh = max(float(SILENCE_LEVEL), noise_floor * 2.1)
                        if rms > adaptive_thresh:
                            if not user_speaking_now:
                                first_user_speech_ts = now
                                peak_mic_rms = rms
                            else:
                                peak_mic_rms = max(peak_mic_rms, rms)
                            last_activity_ts = now
                            last_user_speech_ts = now
                            user_speaking_now = True
                        else:
                            noise_floor = 0.94 * noise_floor + 0.06 * rms
                            user_speaking_now = False

                    try:
                        await session.send_realtime_input(
                            audio=types.Blob(data=raw, mime_type="audio/pcm;rate=16000")
                        )
                        chunks_sent += 1
                    except Exception as send_err:
                        print(f"  [Live] Mic send stopped: {send_err}")
                        stop_event.set()
                        break

            async def _handle_tool_calls(tool_call):
                nonlocal goodbye_requested, last_activity_ts, tool_in_flight
                loop = asyncio.get_running_loop()
                fcs = list(getattr(tool_call, "function_calls", None) or [])
                if not fcs:
                    return

                tool_in_flight = True
                names = [fc.name for fc in fcs]
                print(f"  [Live Tool] Calling: {', '.join(names)}")
                last_activity_ts = time.perf_counter()

                try:
                    async def _exec_one(fc):
                        nonlocal goodbye_requested
                        if fc.name == "end_conversation":
                            goodbye_requested = True
                            res = "Ending conversation cleanly after your sign-off."
                        else:
                            res = await loop.run_in_executor(
                                self._tool_pool,
                                self.tools.execute,
                                fc.name,
                                dict(fc.args or {}),
                            )
                        return types.FunctionResponse(
                            id=fc.id,
                            name=fc.name,
                            response={"result": res},
                        )

                    responses = await asyncio.gather(*(_exec_one(fc) for fc in fcs))
                    await session.send_tool_response(function_responses=list(responses))
                except Exception as err:
                    print(f"  [Live Tool] Failed to send tool response: {err}")
                finally:
                    last_activity_ts = time.perf_counter()
                    tool_in_flight = False

            async def _server_receiver():
                nonlocal last_activity_ts, turn_first_audio_logged, last_user_speech_ts
                nonlocal first_user_speech_ts, latest_resume_handle, reconnect_needed, greeting_in_flight
                in_transcript_buf: list[str] = []
                out_transcript_buf: list[str] = []

                try:
                    # CRITICAL: In google-genai, `session.receive()` ends after EVERY `turn_complete`!
                    # We MUST re-enter `session.receive()` in a while loop to hear turns 2, 3, 4...
                    while not stop_event.is_set():
                        got_any = False
                        async for resp in session.receive():
                            got_any = True
                            if stop_event.is_set():
                                break
                            now = time.perf_counter()

                            # Track session resumption token for seamless reconnects
                            res_upd = getattr(resp, "session_resumption_update", None)
                            if res_upd and getattr(res_upd, "new_handle", None):
                                latest_resume_handle = res_upd.new_handle

                            # 1. Server-initiated async tool calls
                            if getattr(resp, "tool_call", None):
                                asyncio.create_task(_handle_tool_calls(resp.tool_call))

                            sc = getattr(resp, "server_content", None)
                            if sc is None:
                                continue

                            # 2. Native server-side barge-in interruption
                            if getattr(sc, "interrupted", False):
                                if self.echo_mode != "half_duplex":
                                    print("  [Live] Server interrupted -> flushing audio!")
                                    self.voice.speaker.interrupt()
                                    turn_first_audio_logged = False
                                    out_transcript_buf.clear()
                                last_activity_ts = now
                                continue

                            # 3. Optional live transcripts for console readability
                            in_tr = getattr(sc, "input_transcription", None)
                            if in_tr and getattr(in_tr, "text", None):
                                in_transcript_buf.append(in_tr.text)

                            out_tr = getattr(sc, "output_transcription", None)
                            if out_tr and getattr(out_tr, "text", None):
                                out_transcript_buf.append(out_tr.text)

                            # 4. Native 24kHz PCM audio chunks -> push straight to speaker + mouth-sync!
                            model_turn = getattr(sc, "model_turn", None)
                            if model_turn and getattr(model_turn, "parts", None):
                                for part in model_turn.parts:
                                    inline = getattr(part, "inline_data", None)
                                    if inline and getattr(inline, "data", None):
                                        if not turn_first_audio_logged:
                                            turn_first_audio_logged = True
                                            if in_transcript_buf:
                                                print(f"You: {''.join(in_transcript_buf).strip()}")
                                                in_transcript_buf.clear()
                                            if last_user_speech_ts is not None:
                                                dt_ms = (now - last_user_speech_ts) * 1000
                                                sp_ms = (last_user_speech_ts - first_user_speech_ts) * 1000 if first_user_speech_ts else 0
                                                print(
                                                    f"  [Latency] User-Stop->First-Audio={dt_ms:.0f}ms "
                                                    f"(speech={sp_ms:.0f}ms, peak_rms={peak_mic_rms:.0f}, chunks={chunks_sent})"
                                                )
                                        self.voice.speaker.push_live_pcm(inline.data)
                                        last_activity_ts = now

                            # 5. End of model turn
                            if getattr(sc, "turn_complete", False):
                                greeting_in_flight = False
                                self.voice.speaker.end_live_turn()
                                if out_transcript_buf:
                                    print(f"Billy: {''.join(out_transcript_buf).strip()}")
                                    out_transcript_buf.clear()
                                turn_first_audio_logged = False
                                last_activity_ts = now
                                if self.tools.self_editor.reload_pending:
                                    loop = asyncio.get_running_loop()
                                    await loop.run_in_executor(
                                        None, self.voice.speaker.wait_until_idle, 10.0
                                    )
                                    stop_event.set()
                                    break
                                if goodbye_requested:
                                    await asyncio.sleep(0.4)
                                    stop_event.set()
                                    break
                                print("  [Live] Listening...")

                        if not got_any:
                            stop_event.set()
                            break
                except asyncio.CancelledError:
                    raise
                except Exception as err:
                    if not stop_event.is_set():
                        print(f"  [Live] Stream ended ({type(err).__name__}): {err}")
                    if "1011" in str(err) or "1006" in str(err):
                        reconnect_needed = True
                    stop_event.set()

            async def _idle_watchdog():
                while not stop_event.is_set():
                    await asyncio.sleep(0.4)
                    idle = time.perf_counter() - last_activity_ts
                    if (
                        not self.voice.speaker.is_speaking
                        and not user_speaking_now
                        and not tool_in_flight
                        and idle >= timeout_s
                    ):
                        print(f"(No speech for {timeout_s}s — returning to wake-word mode.)")
                        stop_event.set()
                        break

            tasks = [
                asyncio.create_task(_mic_sender()),
                asyncio.create_task(_server_receiver()),
                asyncio.create_task(_idle_watchdog()),
            ]
            try:
                await stop_event.wait()
            finally:
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                self.voice.speaker.end_live_turn()

        return latest_resume_handle if reconnect_needed and not goodbye_requested else None

    def run_conversation(
        self,
        timeout_s: float = CONVERSATION_TIMEOUT,
        greeting_prompt: str | None = None,
    ) -> bool:
        """
        Run a full multi-turn live conversation until goodbye or idle timeout.
        Auto-reconnects seamlessly if Google's Live server drops with 1011/1006.
        Returns True if the Live session ran, False if no Live model could connect.
        """
        if not LIVE_MODELS:
            return False

        order = list(range(self.active_model_idx, len(LIVE_MODELS))) + list(
            range(0, self.active_model_idx)
        )
        for idx in order:
            model_name = LIVE_MODELS[idx]
            try:
                resume_handle = None
                for attempt in range(3):
                    next_handle = asyncio.run(
                        self._run_session_async(
                            model_name,
                            timeout_s=timeout_s,
                            resume_handle=resume_handle,
                            greeting_prompt=greeting_prompt if resume_handle is None else None,
                        )
                    )
                    self.active_model_idx = idx
                    if self.tools.self_editor.reload_pending:
                        raise HotReloadRequested(self.tools.self_editor.pending_goal)
                    if next_handle is None:
                        return True
                    print(f"  [Live] Auto-reconnecting session (attempt {attempt + 2}/3)...")
                    resume_handle = next_handle
                return True
            except (KeyboardInterrupt, HotReloadRequested):
                raise
            except Exception as err:
                print(f"  [Live] {model_name} unavailable ({err})")
        return False
