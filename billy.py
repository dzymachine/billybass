import argparse

from self_edit import HotReloadRequested, SelfEditor


def run_text_loop(agent, voice):
    healthy = agent.tools.self_editor.mark_reload_healthy()
    if healthy:
        print(f"[SelfEdit] Hot-reload verified healthy ({healthy.get('goal', '')}).")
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
            if agent.tools.self_editor.reload_pending:
                raise HotReloadRequested(agent.tools.self_editor.pending_goal)
            if end:
                print("(Goodbye — conversation ended.)")
                break
        except HotReloadRequested:
            raise
        except Exception as err:
            print(f"Problem ({type(err).__name__}): {err}")


def _run_pipeline_conversation(agent, voice, conversation_timeout: int):
    """Multi-turn streaming pipeline fallback (persistent mic -> streaming Gemini -> WS ElevenLabs)."""
    while True:
        wav_bytes, user_end_ts = voice.listen(conversation_timeout)
        if not wav_bytes:
            print(f"(No speech for {conversation_timeout}s — conversation ended.)")
            break
        answer, end = agent.run_turn_streaming(audio_bytes=wav_bytes, user_end_ts=user_end_ts)
        if not answer:
            print("(Didn't catch any speech.)")
            continue
        if agent.tools.self_editor.reload_pending:
            raise HotReloadRequested(agent.tools.self_editor.pending_goal)
        if end:
            print("(Goodbye — conversation ended.)")
            break


def run_voice_loop(
    agent,
    live,
    voice,
    motors,
    *,
    mode: str,
    live_out_sample_rate: int,
    sample_rate: int,
    mic_device: str,
    speaker_device: str,
    conversation_timeout: int,
):
    prewarm_rate = live_out_sample_rate if mode == "live" else sample_rate
    voice.init_audio(prewarm_rate=prewarm_rate)
    healthy = agent.tools.self_editor.mark_reload_healthy()
    post_reload_goal: str | None = None
    if healthy:
        post_reload_goal = str(healthy.get("goal") or "code update")
        print(f"[SelfEdit] Hot-reload verified healthy ({post_reload_goal}).")
    print(f"\nBilly is ready (mode={mode}, echo={live.echo_mode}, mic={mic_device}, speaker={speaker_device}).")

    while True:
        try:
            greeting_prompt = None
            if post_reload_goal is not None:
                goal = post_reload_goal
                post_reload_goal = None
                print(f"\n[SelfEdit] Auto-resuming conversation after hot-reload ({goal})...")
                greeting_prompt = (
                    f"[You just finished hot-reloading after updating your own code: {goal}. "
                    "Greet the user warmly in 4 to 8 words to confirm you're back and ask how it sounds.]"
                )
                motors.nod_async()
            else:
                print("\nReady! Say 'Hey Billy'...")
                voice.wait_for_wake_word()
                print("Wake word heard!")
                motors.nod_async()  # 0ms blocking — listen starts immediately!

            if mode == "live":
                ran_live = live.run_conversation(
                    timeout_s=conversation_timeout,
                    greeting_prompt=greeting_prompt,
                )
                if not ran_live:
                    print("  [Live] Falling back to streaming pipeline mode for this conversation.")
                    _run_pipeline_conversation(agent, voice, conversation_timeout)
            else:
                if greeting_prompt:
                    voice.speak("I'm back! Just finished updating myself. How do I sound?")
                _run_pipeline_conversation(agent, voice, conversation_timeout)
        except (KeyboardInterrupt, HotReloadRequested):
            raise
        except Exception as err:
            print(f"Problem ({type(err).__name__}): {err}")
            motors.stop_all()


def main():
    editor = SelfEditor()
    watchdog = editor.check_startup_watchdog()
    if watchdog and watchdog.get("rolled_back"):
        print(
            f"[SelfEdit Watchdog] Previous reload ({watchdog.get('failed_commit')}) failed to boot cleanly; "
            f"auto-rolled back to {watchdog.get('previous_commit')}."
        )
        editor.exec_reload()

    from config import CONVERSATION_TIMEOUT, ECHO_MODE, MIC_DEVICE, SPEAKER_DEVICE, VOICE_MODE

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

    from google import genai

    from agent import BillyAgent
    from hardware import MotorController
    from live_agent import GeminiLiveSession
    from mcp_client import MCPManager
    from memory import BillyMemory
    from tools import ToolRegistry
    from voice import LIVE_OUT_SAMPLE_RATE, SAMPLE_RATE, VoiceEngine

    audio_enabled = (not args.text) or args.speak
    motors_enabled = (not args.no_motors) and (not args.text or args.speak)

    motors = None
    mcp = None
    voice = None
    reload_requested = False

    try:
        motors = MotorController(enabled=motors_enabled)
        memory = BillyMemory()
        mcp = MCPManager()
        mcp.start()

        ai = genai.Client()  # reads GEMINI_API_KEY from environment
        tools = ToolRegistry(ai=ai, memory=memory, motors=motors, mcp=mcp, self_editor=editor)
        voice = VoiceEngine(motors=motors, audio_enabled=audio_enabled)
        agent = BillyAgent(ai=ai, tools=tools, memory=memory, voice=voice)
        live = GeminiLiveSession(ai=ai, tools=tools, memory=memory, voice=voice, echo_mode=args.echo_mode)

        tool_count = len(tools.gemini_tools()[0].function_declarations or [])
        print(f"Billy agent initialized ({tool_count} tools loaded, {len(mcp.servers)} MCP servers, mode={args.mode}).")

        if args.text:
            run_text_loop(agent, voice)
        else:
            try:
                run_voice_loop(
                    agent,
                    live,
                    voice,
                    motors,
                    mode=args.mode,
                    live_out_sample_rate=LIVE_OUT_SAMPLE_RATE,
                    sample_rate=SAMPLE_RATE,
                    mic_device=MIC_DEVICE,
                    speaker_device=SPEAKER_DEVICE,
                    conversation_timeout=CONVERSATION_TIMEOUT,
                )
            except KeyboardInterrupt:
                pass
    except HotReloadRequested as req:
        print(f"[SelfEdit] Clean shutdown for hot-reload: {req}")
        reload_requested = True
    except Exception as err:
        if editor.has_booting_reload():
            rb = editor.watchdog_rollback()
            print(
                f"[SelfEdit Watchdog] Startup crashed after reload ({err}); "
                f"rolled back to {rb.get('previous_commit') if rb else 'previous commit'}."
            )
            reload_requested = True
        else:
            raise
    finally:
        if voice is not None:
            voice.close()
        if motors is not None:
            motors.close()
        if mcp is not None:
            mcp.close()

    if reload_requested:
        editor.exec_reload()


if __name__ == "__main__":
    main()
