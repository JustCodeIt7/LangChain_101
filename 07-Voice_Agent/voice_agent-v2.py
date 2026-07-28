"""
07 - Voice Agent
================
A minimal voice agent built with LangChain + LangGraph.

Architecture ("the sandwich"):
    microphone -> STT (gpt-4o-mini-transcribe)
                -> LangChain agent (gpt-4o-mini + tools + memory)
                -> TTS (gpt-4o-mini-tts) -> speakers

Setup:
    pip install langchain langchain-openai langgraph openai sounddevice numpy python-dotenv
    echo "OPENAI_API_KEY=sk-..." > .env

Run:
    python voice_agent.py
"""

from __future__ import annotations

import io
import threading
import wave
from datetime import datetime

import numpy as np
import sounddevice as sd
from dotenv import load_dotenv
from openai import OpenAI

from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from rich import print
from langchain.agents import create_agent
# try:  # LangChain v1

# except ImportError:  # fall back to the LangGraph prebuilt
# from langgraph.prebuilt import create_react_agent as create_agent

load_dotenv()

MIC_SAMPLE_RATE = 16_000  # what we record from the microphone
TTS_SAMPLE_RATE = 24_000  # OpenAI PCM audio output rate
CHAT_MODEL = "openai:gpt-4o-mini"
STT_MODEL = "gpt-4o-mini-transcribe"
TTS_MODEL = "gpt-4o-mini-tts"
VOICE = "alloy"
THREAD_ID = "voice-demo-1"  # keeps memory across turns

SYSTEM_PROMPT = (
    "You are a friendly voice assistant. You are speaking out loud, so keep "
    "answers to 1-3 short sentences. Never use markdown, lists, or emoji. "
    "Spell out numbers and units naturally. Use your tools when relevant."
)

client = OpenAI()


# --------------------------------------------------------------------------- #
# 1. Tools
# --------------------------------------------------------------------------- #
@tool
def get_weather(city: str) -> str:
    """Get the current weather for a given city."""
    # Replace with a real API call (e.g. Open-Meteo) in production.
    return f"It is 72 degrees Fahrenheit and sunny in {city}."


@tool
def get_current_time() -> str:
    """Get the current local date and time."""
    return datetime.now().strftime("%A, %B %d at %I:%M %p")


TOOLS = [get_weather, get_current_time]


# --------------------------------------------------------------------------- #
# 2. Agent
# --------------------------------------------------------------------------- #
def build_agent():
    """Create a tool-calling agent with short-term memory."""
    shared = {"tools": TOOLS, "checkpointer": InMemorySaver()}
    try:  # LangChain v1 uses `system_prompt`
        return create_agent(CHAT_MODEL, system_prompt=SYSTEM_PROMPT, **shared)
    except TypeError:  # langgraph.prebuilt uses `prompt`
        return create_agent(CHAT_MODEL, prompt=SYSTEM_PROMPT, **shared)


def ask_agent(agent, text: str) -> str:
    """Send one user turn to the agent and return the spoken reply."""
    result = agent.invoke(
        {"messages": [{"role": "user", "content": text}]},
        config={"configurable": {"thread_id": THREAD_ID}},
    )
    return result["messages"][-1].content


# --------------------------------------------------------------------------- #
# 3. Audio in  (record -> WAV bytes -> transcript)
# --------------------------------------------------------------------------- #
def record_until_enter() -> np.ndarray:
    """Push-to-talk recording: records until the user presses Enter again."""
    frames: list[np.ndarray] = []
    stop = threading.Event()

    def on_audio(indata, _frames, _time, _status):
        frames.append(indata.copy())

    threading.Thread(target=lambda: (input(), stop.set()), daemon=True).start()
    with sd.InputStream(samplerate=MIC_SAMPLE_RATE, channels=1, dtype="int16", callback=on_audio):
        while not stop.is_set():
            sd.sleep(100)

    if not frames:
        return np.zeros((0, 1), dtype=np.int16)
    return np.concatenate(frames, axis=0)


def to_wav_bytes(audio: np.ndarray) -> io.BytesIO:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)  # int16
        wav.setframerate(MIC_SAMPLE_RATE)
        wav.writeframes(audio.tobytes())
    buffer.seek(0)
    buffer.name = "speech.wav"  # the SDK infers the format from the filename
    return buffer


def transcribe(audio: np.ndarray) -> str:
    if audio.shape[0] < MIC_SAMPLE_RATE // 2:  # shorter than ~0.5s
        return ""
    result = client.audio.transcriptions.create(model=STT_MODEL, file=to_wav_bytes(audio))
    return result.text.strip()


# --------------------------------------------------------------------------- #
# 4. Audio out (streamed TTS playback)
# --------------------------------------------------------------------------- #
def speak(text: str) -> None:
    """Stream TTS audio straight to the speakers for low latency."""
    with sd.RawOutputStream(samplerate=TTS_SAMPLE_RATE, channels=1, dtype="int16") as speaker:
        with client.audio.speech.with_streaming_response.create(
            model=TTS_MODEL,
            voice=VOICE,
            input=text,
            response_format="pcm",  # raw 24kHz 16-bit mono
        ) as response:
            for chunk in response.iter_bytes(chunk_size=2048):
                speaker.write(chunk)


# --------------------------------------------------------------------------- #
# 5. Conversation loop
# --------------------------------------------------------------------------- #
def main() -> None:
    agent = build_agent()
    print("Voice agent ready. Ctrl+C to quit.\n")
    speak("Hi! I'm your voice assistant. What can I do for you?")

    while True:
        input("Press Enter to start talking... ")
        print("Listening... (press Enter when you're done)")
        transcript = transcribe(record_until_enter())

        if not transcript:
            print("I didn't catch that.\n")
            continue

        print(f"You:   {transcript}")
        if transcript.lower().rstrip(".!").split()[-1] in {"goodbye", "bye", "quit"}:
            speak("Goodbye!")
            break

        reply = ask_agent(agent, transcript)
        print(f"Agent: {reply}\n")
        speak(reply)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExiting...")
