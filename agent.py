from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import re
import time
from typing import Any, Iterator

from google import genai
from google.genai import types

from config import HISTORY_MAX_TURNS, MAX_AGENT_STEPS, MODELS, SYSTEM_PROMPT
from memory import BillyMemory
from tools import ToolRegistry
from voice import VoiceEngine

_HEARD_RE = re.compile(r"<heard>(.*?)</heard>", re.IGNORECASE | re.DOTALL)
_END_RE = re.compile(r"\s*\[END\]\s*$", re.IGNORECASE)


def _clean_for_speech(text: str) -> str:
    """Strip any stray markdown symbols so TTS sounds completely natural."""
    text = text.replace("**", "").replace("__", "").replace("`", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _clean_stream_chunk(chunk: str) -> str:
    """Lightweight per-chunk cleaner that preserves spacing for streaming TTS."""
    return chunk.replace("**", "").replace("__", "").replace("`", "").replace("[END]", "")


def _parse_response_tags(raw_text: str) -> tuple[str, str, bool]:
    """Extract optional <heard>...</heard> transcript and trailing [END] marker."""
    heard = ""
    text = (raw_text or "").strip()
    match = _HEARD_RE.search(text)
    if match:
        heard = match.group(1).strip()
        text = _HEARD_RE.sub("", text, count=1).strip()

    end = bool(_END_RE.search(text))
    if end:
        text = _END_RE.sub("", text).strip()

    return heard, _clean_for_speech(text), end


class BillyAgent:
    """
    Ultra-low-latency multi-step Gemini function-calling agent.

    Latency optimizations:
    - True token-streaming (`run_turn_streaming`) piping Gemini tokens straight into
      ElevenLabs WebSocket TTS so Billy starts speaking after the first clause!
    - Parallel tool execution + concurrent <50ms cached voice acks (zero dead air).
    - Text-only rolling history (raw WAV audio is never re-uploaded on subsequent turns).
    - Sticky fastest-working model selection with automatic fallback.
    """

    def __init__(
        self,
        ai: genai.Client,
        tools: ToolRegistry,
        memory: BillyMemory,
        voice: VoiceEngine,
    ):
        self.ai = ai
        self.tools = tools
        self.memory = memory
        self.voice = voice
        self.history: list[types.Content] = []
        self.active_model_idx = 0

    def _build_system_prompt(self) -> str:
        now = datetime.now().strftime("%A, %B %d, %Y %I:%M %p")
        mem_block = self.memory.format_for_prompt()
        return f"{SYSTEM_PROMPT}\nCurrent local date/time: {now}\n{mem_block}"

    def _build_gen_config(
        self,
        system_prompt: str,
        gemini_tools: list[types.Tool],
        thinking_level: str | None,
    ) -> types.GenerateContentConfig:
        cfg: dict[str, Any] = dict(
            system_instruction=system_prompt,
            tools=gemini_tools,
            max_output_tokens=320 if thinking_level == "minimal" else 640,
        )
        if thinking_level is not None:
            try:
                cfg["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)
            except Exception:
                # Older google-genai SDKs use thinking_budget=0 for minimal
                if thinking_level == "minimal":
                    cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        return types.GenerateContentConfig(**cfg)

    def _generate(self, contents: list[types.Content], gemini_tools: list[types.Tool]):
        t0 = time.perf_counter()
        last_error = None
        order = list(range(self.active_model_idx, len(MODELS))) + list(range(0, self.active_model_idx))
        system_prompt = self._build_system_prompt()

        for idx in order:
            model_name, thinking_level = MODELS[idx]
            try:
                resp = self.ai.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=self._build_gen_config(system_prompt, gemini_tools, thinking_level),
                )
                self.active_model_idx = idx
                print(f"  [Latency] Gemini [{model_name}, think={thinking_level}]: {(time.perf_counter() - t0)*1000:.0f}ms")
                return resp
            except Exception as err:
                last_error = err
                print(f"  ({model_name} [think={thinking_level}] failed: {err})")

        raise last_error or RuntimeError("All Gemini models failed.")

    def _generate_stream(self, contents: list[types.Content], gemini_tools: list[types.Tool]):
        """Open a streaming Gemini response with sticky fastest-model fallback."""
        last_error = None
        order = list(range(self.active_model_idx, len(MODELS))) + list(range(0, self.active_model_idx))
        system_prompt = self._build_system_prompt()

        for idx in order:
            model_name, thinking_level = MODELS[idx]
            try:
                stream = self.ai.models.generate_content_stream(
                    model=model_name,
                    contents=contents,
                    config=self._build_gen_config(system_prompt, gemini_tools, thinking_level),
                )
                self.active_model_idx = idx
                return stream, model_name, thinking_level
            except Exception as err:
                last_error = err
                print(f"  ({model_name} stream [think={thinking_level}] failed: {err})")

        raise last_error or RuntimeError("All Gemini models failed.")

    def _extract_calls_and_text(self, resp) -> tuple[list[Any], str, types.Content | None]:
        candidates = getattr(resp, "candidates", None) or []
        if not candidates or not candidates[0].content:
            return [], (getattr(resp, "text", None) or "").strip(), None

        content = candidates[0].content
        calls = []
        text_parts = []
        for part in content.parts or []:
            if getattr(part, "function_call", None):
                calls.append(part.function_call)
            elif getattr(part, "text", None):
                text_parts.append(part.text)
        return calls, " ".join(text_parts).strip(), content

    def _run_tools_with_ack(self, calls: list[Any], step: int) -> list[types.Part]:
        """Execute all requested tool calls in parallel while playing an instant voice ack."""
        tool_names = [c.name for c in calls]
        needs_ack = any(not self.tools.is_instant_tool(name) for name in tool_names)
        ack_category = "followup" if step > 0 else self.tools.ack_category_for(tool_names[0])

        with ThreadPoolExecutor(max_workers=min(4, len(calls))) as pool:
            futures = [
                (call, pool.submit(self.tools.execute, call.name, dict(call.args or {})))
                for call in calls
            ]

            if needs_ack:
                self.voice.play_ack(ack_category)

            response_parts = []
            for call, fut in futures:
                result_text = fut.result()
                response_parts.append(
                    types.Part.from_function_response(
                        name=call.name,
                        response={"result": result_text},
                    )
                )
        return response_parts

    def _record_history(self, user_summary: str, final_answer: str):
        if not final_answer:
            return
        self.history.append(types.Content(role="user", parts=[types.Part.from_text(text=user_summary)]))
        self.history.append(types.Content(role="model", parts=[types.Part.from_text(text=final_answer)]))
        del self.history[: -(HISTORY_MAX_TURNS * 2)]

    def run_turn(
        self,
        *,
        audio_bytes: bytes | None = None,
        text: str | None = None,
    ) -> tuple[str, str, bool]:
        """
        Non-streaming turn (used by `--text` mode without `--speak`).
        Returns (heard_transcript, final_spoken_answer, should_end_conversation).
        """
        if audio_bytes is not None:
            user_content = types.Content(
                role="user",
                parts=[types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav")],
            )
        elif text is not None:
            user_content = types.Content(
                role="user",
                parts=[types.Part.from_text(text=text)],
            )
        else:
            return "", "", False

        gemini_tools = self.tools.gemini_tools()
        working_contents = list(self.history) + [user_content]
        heard_accum = text or ""
        tools_used: list[str] = []
        final_answer = ""
        should_end = False

        for step in range(MAX_AGENT_STEPS):
            resp = self._generate(working_contents, gemini_tools)
            calls, raw_text, model_content = self._extract_calls_and_text(resp)

            if raw_text:
                parsed_heard, parsed_reply, parsed_end = _parse_response_tags(raw_text)
                if parsed_heard and not heard_accum:
                    heard_accum = parsed_heard
            else:
                parsed_reply, parsed_end = "", False

            if calls:
                if model_content is not None:
                    working_contents.append(model_content)
                names_str = ", ".join(c.name for c in calls)
                print(f"[Agent step {step + 1}] Calling: {names_str}")
                tools_used.extend(c.name for c in calls)
                if parsed_reply:
                    print(f"  Billy (thinking): {parsed_reply}")
                fn_response_parts = self._run_tools_with_ack(calls, step=step)
                working_contents.append(types.Content(role="user", parts=fn_response_parts))
                continue

            final_answer = parsed_reply
            should_end = parsed_end
            break
        else:
            final_answer = "I ran into too many steps trying to finish that, sorry! Want me to try again?"

        user_summary = heard_accum or (
            f"[Voice request using {', '.join(tools_used)}]" if tools_used else "[Voice message]"
        )
        self._record_history(user_summary, final_answer)
        return heard_accum, final_answer, should_end

    def run_turn_streaming(
        self,
        *,
        audio_bytes: bytes | None = None,
        text: str | None = None,
        user_end_ts: float | None = None,
    ) -> tuple[str, bool]:
        """
        Ultra-low-latency streaming turn:
        Pipes Gemini's streamed text tokens directly into ElevenLabs WebSocket TTS
        so Billy begins speaking after the very first clause (~350-650ms E2E).
        Returns (final_spoken_answer, should_end_conversation).
        """
        if audio_bytes is not None:
            user_content = types.Content(
                role="user",
                parts=[types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav")],
            )
        elif text is not None:
            user_content = types.Content(
                role="user",
                parts=[types.Part.from_text(text=text)],
            )
        else:
            return "", False

        gemini_tools = self.tools.gemini_tools()
        working_contents = list(self.history) + [user_content]
        tools_used: list[str] = []
        final_answer = ""
        should_end = False

        for step in range(MAX_AGENT_STEPS):
            t0 = time.perf_counter()
            stream, model_name, thinking_level = self._generate_stream(working_contents, gemini_tools)

            # Peek the stream to see if Gemini emits a function call or spoken text
            calls: list[Any] = []
            model_parts: list[types.Part] = []
            raw_accum: list[str] = []
            ttft_logged = False

            stream_iter = iter(stream)
            first_text_chunk = ""

            for chunk in stream_iter:
                cands = getattr(chunk, "candidates", None) or []
                if not cands or not cands[0].content:
                    continue
                for part in cands[0].content.parts or []:
                    if getattr(part, "function_call", None):
                        calls.append(part.function_call)
                        model_parts.append(part)
                    elif getattr(part, "text", None):
                        if not ttft_logged:
                            print(f"  [Latency] Gemini TTFT [{model_name}, think={thinking_level}]: {(time.perf_counter() - t0)*1000:.0f}ms")
                            ttft_logged = True
                        raw_accum.append(part.text)
                        model_parts.append(part)
                        if not calls:
                            first_text_chunk = part.text
                            break
                if first_text_chunk:
                    break

            # If Gemini called tools, drain remaining chunks for any parallel tool calls, run tools, loop
            if calls:
                for chunk in stream_iter:
                    cands = getattr(chunk, "candidates", None) or []
                    if not cands or not cands[0].content:
                        continue
                    for part in cands[0].content.parts or []:
                        if getattr(part, "function_call", None):
                            calls.append(part.function_call)
                            model_parts.append(part)

                working_contents.append(types.Content(role="model", parts=model_parts))
                names_str = ", ".join(c.name for c in calls)
                print(f"[Agent step {step + 1}] Calling: {names_str}")
                tools_used.extend(c.name for c in calls)
                fn_response_parts = self._run_tools_with_ack(calls, step=step)
                working_contents.append(types.Content(role="user", parts=fn_response_parts))
                continue

            # No tool call -> stream remaining text tokens directly into ElevenLabs WebSocket TTS!
            def _token_generator() -> Iterator[str]:
                nonlocal should_end
                if first_text_chunk:
                    if "[END]" in first_text_chunk.upper():
                        should_end = True
                    cleaned = _clean_stream_chunk(first_text_chunk)
                    if cleaned:
                        yield cleaned

                for chunk in stream_iter:
                    cands = getattr(chunk, "candidates", None) or []
                    if not cands or not cands[0].content:
                        continue
                    for part in cands[0].content.parts or []:
                        txt = getattr(part, "text", None)
                        if txt:
                            raw_accum.append(txt)
                            if "[END]" in txt.upper():
                                should_end = True
                            cleaned = _clean_stream_chunk(txt)
                            if cleaned:
                                yield cleaned

            spoken = self.voice.speak_stream(_token_generator(), playful=True, user_end_ts=user_end_ts)
            raw_joined = "".join(raw_accum)
            _, clean_final, parsed_end = _parse_response_tags(raw_joined)
            final_answer = clean_final or spoken
            should_end = should_end or parsed_end
            if final_answer:
                print(f"Billy: {final_answer}")
            break
        else:
            final_answer = "I ran into too many steps trying to finish that, sorry! Want me to try again?"
            self.voice.speak(final_answer)

        user_summary = text or (
            f"[Voice request using {', '.join(tools_used)}]" if tools_used else "[Voice message]"
        )
        self._record_history(user_summary, final_answer)
        return final_answer, should_end
