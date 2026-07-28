"""
07 - Voice Agent (100% local, no API keys)
=========================================
Same "sandwich" architecture as voice_agent.py, but nothing leaves your machine.

    microphone -> faster-whisper (STT)
                -> LangChain agent on Ollama (LLM + tools + memory)
                -> Piper (TTS) -> speakers

One-time setup:
    1. Install Ollama (https://ollama.com), then pull a tool-calling model:
           ollama pull qwen3:8b
    2. pip install langchain langchain-ollama langgraph faster-whisper \
                   piper-tts sounddevice numpy
    3. Download a Piper voice into this folder:
           python -m piper.download_voices en_US-lessac-medium

Run:
    python voice_agent_local.py
"""

from __future__ import annotations

import re
import threading
from datetime import datetime

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from piper import PiperVoice

from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
from rich import print
# try:  # LangChain v1

# except ImportError:  # fall back to the LangGraph prebuilt
#     from langgraph.prebuilt import create_react_agent as create_agent

MIC_SAMPLE_RATE = 16_000  # what Whisper expects
WHISPER_SIZE = "base.en"  # tiny.en / base.en / small.en / medium.en
WHISPER_DEVICE = "cpu"  # "cuda" if you have an NVIDIA GPU
WHISPER_COMPUTE = "int8"  # "float16" on GPU
OLLAMA_MODEL = "qwen3.5:4b"  # any tool-calling model: llama3.1:8b, mistral-nemo...
CHAT_MODEL = f"ollama:{OLLAMA_MODEL}"  # any chat model: gpt-4o-mini, llama3.2, etc.
PIPER_VOICE = "en_US-lessac-medium.onnx"
THREAD_ID = "local-voice-demo"  # keeps memory across turns

SYSTEM_PROMPT = (
    "You are a friendly offline voice assistant. You are speaking out loud, so "
    "keep answers to 1-3 short sentences. Never use markdown, lists, or emoji. "
    "Use your tools when relevant."
)

print(f"Loading Whisper ({WHISPER_SIZE})...")
stt = WhisperModel(WHISPER_SIZE, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE)
print(f"Loading Piper voice ({PIPER_VOICE})...")
tts = PiperVoice.load(PIPER_VOICE)


# --------------------------------------------------------------------------- #
# 1. Tools (all offline)
# --------------------------------------------------------------------------- #
@tool
def get_current_time() -> str:
    """Get the current local date and time."""
    return datetime.now().strftime("%A, %B %d at %I:%M %p")


@tool
def calculate(expression: str) -> str:
    """Evaluate a simple arithmetic expression, e.g. '47 * 83'."""
    if not re.fullmatch(r"[\d\s+\-*/().]+", expression):
        return "I can only do basic arithmetic."
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception:
        return "That expression didn't parse."


@tool
def remember_note(note: str) -> str:
    """Save a short note to a local notes.txt file."""
    with open("notes.txt", "a", encoding="utf-8") as handle:
        handle.write(f"{datetime.now():%Y-%m-%d %H:%M} - {note}\n")
    return f"Saved: {note}"


TOOLS = [get_current_time, calculate, remember_note]


# --------------------------------------------------------------------------- #
# 2. Agent (local LLM via Ollama)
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
# 3. Audio in (record -> float32 array -> transcript)
# --------------------------------------------------------------------------- #
def record_until_enter() -> np.ndarray:
    """Push-to-talk recording: records until the user presses Enter again."""
    frames: list[np.ndarray] = []
    stop = threading.Event()

    def on_audio(indata, _frames, _time, _status):
        frames.append(indata.copy())

    threading.Thread(target=lambda: (input(), stop.set()), daemon=True).start()
    with sd.InputStream(samplerate=MIC_SAMPLE_RATE, channels=1, dtype="float32", callback=on_audio):
        while not stop.is_set():
            sd.sleep(100)

    if not frames:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(frames, axis=0).flatten()


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Sanitize NaN/Inf and peak-normalize to [-1, 1] to prevent mel-spectrogram overflow."""
    audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = (audio / peak * 0.95).astype(np.float32)
    return audio


def transcribe(audio: np.ndarray) -> str:
    """Transcribe a 16 kHz mono float32 array with faster-whisper."""
    if audio.shape[0] < MIC_SAMPLE_RATE // 2:  # shorter than ~0.5s
        return ""
    audio = normalize_audio(audio)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        segments, _info = stt.transcribe(audio, language="en", vad_filter=True)
    return " ".join(segment.text for segment in segments).strip()


# --------------------------------------------------------------------------- #
# 4. Audio out (streamed Piper playback)
# --------------------------------------------------------------------------- #
def speak(text: str) -> None:
    """Synthesize with Piper and stream each chunk straight to the speakers."""
    with sd.RawOutputStream(samplerate=tts.config.sample_rate, channels=1, dtype="int16") as speaker:
        for chunk in tts.synthesize(text):
            speaker.write(chunk.audio_int16_bytes)


# --------------------------------------------------------------------------- #
# 5. Conversation loop
# --------------------------------------------------------------------------- #
def main() -> None:
    agent = build_agent()
    print("Local voice agent ready. Ctrl+C to quit.\n")
    speak("Hi! I'm running entirely on your machine. What can I do for you?")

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
