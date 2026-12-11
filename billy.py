import argparse

from google import genai

from agent import BillyAgent
from config import CONVERSATION_TIMEOUT, MIC_DEVICE, SPEAKER_DEVICE
from hardware import MotorController
from mcp_client import MCPManager
from memory import BillyMemory
from tools import ToolRegistry
from voice import VoiceEngine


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
            _, answer, end = agent.run_turn(text=user_input)
            if not answer:
                print("(No response.)")
                continue
            if voice.audio_enabled:
                print("Billy:", answer)
                voice.speak(answer)
            else:
                print("Billy:", answer)
            if end:
                print("(Goodbye — conversation ended.)")
                break
        except Exception as err:
            print("Problem:", err)


def run_voice_loop(agent: BillyAgent, voice: VoiceEngine, motors: MotorController):
    voice.init_audio()
    print(f"\nBilly is ready (mic: {MIC_DEVICE}, speaker: {SPEAKER_DEVICE}).")
    while True:
        try:
            print("\nReady! Say 'Hey Jarvis'...")
            voice.wait_for_wake_word()
            print("Wake word heard!")
            motors.nod()
            while True:
                wav_bytes = voice.listen(CONVERSATION_TIMEOUT)
                if not wav_bytes:
                    print(f"(No speech for {CONVERSATION_TIMEOUT}s — conversation ended.)")
                    break
                heard, answer, end = agent.run_turn(audio_bytes=wav_bytes)
                if not answer:
                    print("(Didn't catch any speech.)")
                    continue
                if heard:
                    print("You:", heard)
                print("Billy:", answer)
                voice.speak(answer)
                if end:
                    print("(Goodbye — conversation ended.)")
                    break
        except KeyboardInterrupt:
            break
        except Exception as err:
            print("Problem:", err)
            motors.stop_all()


def main():
    parser = argparse.ArgumentParser(description="AI Billy Bass — low-latency voice & CLI agent")
    parser.add_argument("--text", action="store_true", help="Run in interactive terminal text mode (no mic/GPIO needed)")
    parser.add_argument("--speak", action="store_true", help="With --text, still speak replies aloud through Billy's speaker")
    parser.add_argument("--no-motors", action="store_true", help="Disable GPIO motors")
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

    tool_count = len(tools.gemini_tools()[0].function_declarations or [])
    print(f"Billy agent initialized ({tool_count} tools loaded, {len(mcp.servers)} MCP servers).")

    try:
        if args.text:
            run_text_loop(agent, voice)
        else:
            run_voice_loop(agent, voice, motors)
    finally:
        motors.stop_all()
        mcp.close()


if __name__ == "__main__":
    main()
