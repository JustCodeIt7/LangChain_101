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

################################ Configuration ################################

MIC_SAMPLE_RATE = 16_000  # what Whisper expects
WHISPER_SIZE = "base.en"  # tiny.en / base.en / small.en / medium.en
WHISPER_DEVICE = "cpu"  # "cuda" if you have an NVIDIA GPU
WHISPER_COMPUTE = "int8"  # "float16" on GPU
OLLAMA_MODEL = "qwen3.5:4b"  # any tool-calling model: llama3.1:8b, mistral-nemo...
CHAT_MODEL = f"ollama:{OLLAMA_MODEL}"  # any chat model: gpt-4o-mini, llama3.2, etc.
PIPER_VOICE = "en_US-lessac-medium.onnx"
THREAD_ID = "local-voice-demo"  # keeps memory across turns

# Constrain the model to speech-friendly output: no markdown, short sentences.
SYSTEM_PROMPT = (
    "You are a friendly offline voice assistant. You are speaking out loud, so "
    "keep answers to 1-3 short sentences. Never use markdown, lists, or emoji. "
    "Use your tools when relevant."
)

################################ Model Loading ################################

# Load both models once at import time so each turn stays fast.
print(f"Loading Whisper ({WHISPER_SIZE})...")
stt = WhisperModel(WHISPER_SIZE, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE)
print(f"Loading Piper voice ({PIPER_VOICE})...")
tts = PiperVoice.load(PIPER_VOICE)


# --------------------------------------------------------------------------- #
# 1. Tools (all offline)
# --------------------------------------------------------------------------- #
################################ Agent Tools ################################


@tool
def get_current_time() -> str:
    """Get the current local date and time."""
    # Return a human-readable string since the answer will be spoken aloud.
    return datetime.now().strftime("%A, %B %d at %I:%M %p")


@tool
def calculate(expression: str) -> str:
    """Evaluate a simple arithmetic expression, e.g. '47 * 83'."""
    # Whitelist characters first so eval() can never see names or attributes.
    if not re.fullmatch(r"[\d\s+\-*/().]+", expression):
        return "I can only do basic arithmetic."
    # Guard against malformed expressions (unbalanced parens, divide by zero...).
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))  # Strip builtins for safety
    except Exception:
        return "That expression didn't parse."


@tool
def remember_note(note: str) -> str:
    """Save a short note to a local notes.txt file."""
    # Append in text mode so notes accumulate across sessions.
    with open("notes.txt", "a", encoding="utf-8") as handle:
        handle.write(f"{datetime.now():%Y-%m-%d %H:%M} - {note}\n")  # Timestamp each entry
    return f"Saved: {note}"


TOOLS = [get_current_time, calculate, remember_note]


# --------------------------------------------------------------------------- #
# 2. Agent (local LLM via Ollama)
# --------------------------------------------------------------------------- #
################################ Agent Construction ################################


def build_agent():
    """Create a tool-calling agent with short-term memory."""
    shared = {"tools": TOOLS, "checkpointer": InMemorySaver()}  # Checkpointer stores turn history
    # Support both APIs: the prompt keyword differs between versions.
    try:  # LangChain v1 uses `system_prompt`
        return create_agent(CHAT_MODEL, system_prompt=SYSTEM_PROMPT, **shared)
    except TypeError:  # langgraph.prebuilt uses `prompt`
        return create_agent(CHAT_MODEL, prompt=SYSTEM_PROMPT, **shared)


def ask_agent(agent, text: str) -> str:
    """Send one user turn to the agent and return the spoken reply."""
    result = agent.invoke(
        {"messages": [{"role": "user", "content": text}]},
        config={"configurable": {"thread_id": THREAD_ID}},  # Same thread_id = same conversation memory
    )
    return result["messages"][-1].content  # Last message holds the final assistant answer


# --------------------------------------------------------------------------- #
# 3. Audio in (record -> float32 array -> transcript)
# --------------------------------------------------------------------------- #
################################ Speech Input ################################


def record_until_enter() -> np.ndarray:
    """Push-to-talk recording: records until the user presses Enter again."""
    frames: list[np.ndarray] = []
    stop = threading.Event()

    def on_audio(indata, _frames, _time, _status):
        """Collect each mic callback buffer (copy, since the buffer is reused)."""
        frames.append(indata.copy())

    # Watch for Enter on a daemon thread so the audio callback keeps running.
    threading.Thread(target=lambda: (input(), stop.set()), daemon=True).start()
    # Stream mic audio at Whisper's expected rate/format until Enter is pressed.
    with sd.InputStream(samplerate=MIC_SAMPLE_RATE, channels=1, dtype="float32", callback=on_audio):
        while not stop.is_set():
            sd.sleep(100)  # Yield to the audio thread instead of busy-waiting

    # Handle the case where no audio arrived (e.g. instant Enter press).
    if not frames:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(frames, axis=0).flatten()  # Flatten to mono 1-D for Whisper


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Sanitize NaN/Inf and peak-normalize to [-1, 1] to prevent mel-spectrogram overflow."""
    audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
    peak = np.max(np.abs(audio))
    # Scale only when there is signal, avoiding a divide-by-zero on silence.
    if peak > 0:
        audio = (audio / peak * 0.95).astype(np.float32)  # Leave 5% headroom
    return audio


def transcribe(audio: np.ndarray) -> str:
    """Transcribe a 16 kHz mono float32 array with faster-whisper."""
    # Skip clips too short to contain speech, which often hallucinate text.
    if audio.shape[0] < MIC_SAMPLE_RATE // 2:  # shorter than ~0.5s
        return ""
    audio = normalize_audio(audio)
    # Silence numpy warnings raised inside Whisper's log-mel computation.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        segments, _info = stt.transcribe(audio, language="en", vad_filter=True)  # vad_filter drops silence
    return " ".join(segment.text for segment in segments).strip()  # Segments are a lazy generator


# --------------------------------------------------------------------------- #
# 4. Audio out (streamed Piper playback)
# --------------------------------------------------------------------------- #
################################ Speech Output ################################


def speak(text: str) -> None:
    """Synthesize with Piper and stream each chunk straight to the speakers."""
    # Open a raw int16 stream matching the voice's native rate for zero conversion.
    with sd.RawOutputStream(samplerate=tts.config.sample_rate, channels=1, dtype="int16") as speaker:
        # Write chunks as they are generated so playback starts before synthesis finishes.
        for chunk in tts.synthesize(text):
            speaker.write(chunk.audio_int16_bytes)


# --------------------------------------------------------------------------- #
# 5. Conversation loop
# --------------------------------------------------------------------------- #
################################ Conversation Loop ################################


def main() -> None:
    """Run the record -> transcribe -> reason -> speak loop until the user exits."""
    agent = build_agent()
    print("Local voice agent ready. Ctrl+C to quit.\n")
    speak("Hi! I'm running entirely on your machine. What can I do for you?")

    # One iteration equals one full conversational turn.
    while True:
        input("Press Enter to start talking... ")
        print("Listening... (press Enter when you're done)")
        transcript = transcribe(record_until_enter())

        # Restart the turn when nothing intelligible was captured.
        if not transcript:
            print("I didn't catch that.\n")
            continue

        print(f"You:   {transcript}")
        # Exit on a spoken farewell; strip trailing punctuation Whisper adds.
        if transcript.lower().rstrip(".!").split()[-1] in {"goodbye", "bye", "quit"}:
            speak("Goodbye!")
            break

        reply = ask_agent(agent, transcript)
        print(f"Agent: {reply}\n")
        speak(reply)


# Only run the loop when executed directly, and exit cleanly on Ctrl+C.
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExiting...")
