import argparse

from google import genai

from agent import BillyAgent
from config import CONVERSATION_TIMEOUT, ECHO_MODE, MIC_DEVICE, SPEAKER_DEVICE, VOICE_MODE
from hardware import MotorController
from live_agent import GeminiLiveSession
from mcp_client import MCPManager
from memory import BillyMemory
from tools import ToolRegistry
from voice import LIVE_OUT_SAMPLE_RATE, SAMPLE_RATE, VoiceEngine


def run_text_loop(agent: BillyAgent, voice: VoiceEngine):
    print("\nBilly CLI mode ready! Type a message (or 'quit' to exit).")
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            break
        try:
            if voice.audio_enabled:
                answer, end = agent.run_turn_streaming(text=user_input)
                if not answer:
                    print("(No response.)")
                    continue
            else:
                _, answer, end = agent.run_turn(text=user_input)
                if not answer:
                    print("(No response.)")
                    continue
                print("Billy:", answer)
            if end:
                print("(Goodbye — conversation ended.)")
                break
        except Exception as err:
            print("Problem:", err)


def _run_pipeline_conversation(agent: BillyAgent, voice: VoiceEngine):
    """Multi-turn streaming pipeline fallback (persistent mic -> streaming Gemini -> WS ElevenLabs)."""
    while True:
        wav_bytes, user_end_ts = voice.listen(CONVERSATION_TIMEOUT)
        if not wav_bytes:
            print(f"(No speech for {CONVERSATION_TIMEOUT}s — conversation ended.)")
            break
        answer, end = agent.run_turn_streaming(audio_bytes=wav_bytes, user_end_ts=user_end_ts)
        if not answer:
            print("(Didn't catch any speech.)")
            continue
        if end:
            print("(Goodbye — conversation ended.)")
            break


def run_voice_loop(
    agent: BillyAgent,
    live: GeminiLiveSession,
    voice: VoiceEngine,
    motors: MotorController,
    mode: str = VOICE_MODE,
):
    prewarm_rate = LIVE_OUT_SAMPLE_RATE if mode == "live" else SAMPLE_RATE
    voice.init_audio(prewarm_rate=prewarm_rate)
    print(f"\nBilly is ready (mode={mode}, echo={live.echo_mode}, mic={MIC_DEVICE}, speaker={SPEAKER_DEVICE}).")

    while True:
        try:
            print("\nReady! Say 'Hey Jarvis'...")
            voice.wait_for_wake_word()
            print("Wake word heard!")
            motors.nod_async()  # 0ms blocking — listen starts immediately!

            if mode == "live":
                ran_live = live.run_conversation(timeout_s=CONVERSATION_TIMEOUT)
                if not ran_live:
                    print("  [Live] Falling back to streaming pipeline mode for this conversation.")
                    _run_pipeline_conversation(agent, voice)
            else:
                _run_pipeline_conversation(agent, voice)
        except KeyboardInterrupt:
            break
        except Exception as err:
            print("Problem:", err)
            motors.stop_all()


def main():
    parser = argparse.ArgumentParser(description="AI Billy Bass — ultra-low-latency voice & CLI agent")
    parser.add_argument("--text", action="store_true", help="Run in interactive terminal text mode (no mic/GPIO needed)")
    parser.add_argument("--speak", action="store_true", help="With --text, still speak replies aloud through Billy's speaker")
    parser.add_argument("--no-motors", action="store_true", help="Disable GPIO motors")
    parser.add_argument(
        "--mode",
        choices=["live", "pipeline"],
        default=VOICE_MODE,
        help="Voice engine: 'live' (Gemini Live native speech-to-speech, fastest) or 'pipeline' (streaming Gemini + ElevenLabs WS)",
    )
    parser.add_argument(
        "--echo-mode",
        choices=["barge_in", "half_duplex", "aec"],
        default=ECHO_MODE,
        help="Echo handling in live mode: 'barge_in' (dynamic ducking + interrupt), 'half_duplex', or 'aec' (PulseAudio/HW AEC)",
    )
    args = parser.parse_args()

    audio_enabled = (not args.text) or args.speak
    motors_enabled = (not args.no_motors) and (not args.text or args.speak)

    motors = MotorController(enabled=motors_enabled)
    memory = BillyMemory()
    mcp = MCPManager()
    mcp.start()

    ai = genai.Client()  # reads GEMINI_API_KEY from environment
    tools = ToolRegistry(ai=ai, memory=memory, motors=motors, mcp=mcp)
    voice = VoiceEngine(motors=motors, audio_enabled=audio_enabled)
    agent = BillyAgent(ai=ai, tools=tools, memory=memory, voice=voice)
    live = GeminiLiveSession(ai=ai, tools=tools, memory=memory, voice=voice, echo_mode=args.echo_mode)

    tool_count = len(tools.gemini_tools()[0].function_declarations or [])
    print(f"Billy agent initialized ({tool_count} tools loaded, {len(mcp.servers)} MCP servers, mode={args.mode}).")

    try:
        if args.text:
            run_text_loop(agent, voice)
        else:
            run_voice_loop(agent, live, voice, motors, mode=args.mode)
    finally:
        voice.close()
        motors.stop_all()
        mcp.close()


if __name__ == "__main__":
    main()
