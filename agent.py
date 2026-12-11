from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import re
import time
from typing import Any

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
    Fast, multi-step Gemini function-calling agent with CLI-style feedback.

    Latency optimizations:
    - Single-turn fast path: simple questions answer directly with minimal thinking.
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

    def _generate(self, contents: list[types.Content], gemini_tools: list[types.Tool]):
        t0 = time.time()
        last_error = None
        order = list(range(self.active_model_idx, len(MODELS))) + list(range(0, self.active_model_idx))
        system_prompt = self._build_system_prompt()

        for idx in order:
            model_name, thinking_level = MODELS[idx]
            cfg: dict[str, Any] = dict(
                system_instruction=system_prompt,
                tools=gemini_tools,
                max_output_tokens=384 if thinking_level == "minimal" else 768,
            )
            if thinking_level is not None:
                cfg["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)
            try:
                resp = self.ai.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(**cfg),
                )
                self.active_model_idx = idx
                print(f"  (Gemini [{model_name}, think={thinking_level}]: {time.time() - t0:.2f}s)")
                return resp
            except Exception as err:
                last_error = err
                print(f"  ({model_name} [think={thinking_level}] failed: {err})")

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

            # Overlap instant <50ms cached ack with network/MCP tool execution!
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

    def run_turn(
        self,
        *,
        audio_bytes: bytes | None = None,
        text: str | None = None,
    ) -> tuple[str, str, bool]:
        """
        Run a full agentic turn (audio or text) with multi-step tool calling.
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

                # If model gave a short progress line alongside a tool call, show it
                if parsed_reply:
                    print(f"  Billy (thinking): {parsed_reply}")

                fn_response_parts = self._run_tools_with_ack(calls, step=step)
                working_contents.append(types.Content(role="user", parts=fn_response_parts))
                continue

            # Final answer reached
            final_answer = parsed_reply
            should_end = parsed_end
            break
        else:
            final_answer = "I ran into too many steps trying to finish that, sorry! Want me to try again?"

        # Store compact text-only turn in rolling history (never store raw audio blobs)
        if final_answer:
            user_summary = heard_accum or (
                f"[Voice request using {', '.join(tools_used)}]" if tools_used else "[Voice message]"
            )
            self.history.append(types.Content(role="user", parts=[types.Part.from_text(text=user_summary)]))
            self.history.append(types.Content(role="model", parts=[types.Part.from_text(text=final_answer)]))
            del self.history[: -(HISTORY_MAX_TURNS * 2)]

        return heard_accum, final_answer, should_end
