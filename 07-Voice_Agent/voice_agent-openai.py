"""Voice Agent: a push-to-talk assistant that listens, thinks, and speaks.

Demonstrates:
- microphone capture with sounddevice and push-to-talk control
- OpenAI speech-to-text and streaming text-to-speech
- a LangChain tool-calling agent with short-term conversational memory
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

# Load API key and any other vars defined in the .env file
load_dotenv()

################################ Configuration ################################

MIC_SAMPLE_RATE = 16_000  # 16 kHz matches OpenAI's expected transcription input rate
TTS_SAMPLE_RATE = 24_000  # OpenAI PCM audio output rate (must match TTS stream)
CHAT_MODEL = "openai:gpt-4o-mini"  # "openai:" prefix lets LangChain route to the OpenAI provider
STT_MODEL = "gpt-4o-mini-transcribe"  # speech-to-text model
TTS_MODEL = "gpt-4o-mini-tts"  # text-to-speech model
VOICE = "alloy"  # one of OpenAI's built-in TTS voices
THREAD_ID = "voice-demo-1"  # checkpoint key; same ID resumes the same conversation thread
# Guide the agent's tone and length so responses sound natural when spoken aloud
SYSTEM_PROMPT = (
    "You are a friendly voice assistant. You are speaking out loud, so keep "
    "answers to 1-3 short sentences. Never use markdown, lists, or emoji. "
    "Spell out numbers and units naturally. Use your tools when relevant."
)

# Shared OpenAI client reused for both transcription and speech synthesis
client = OpenAI()


#################################### Tools ####################################


@tool  # LangChain decorator: wraps the function so the agent can call it and read its docstring
def get_weather(city: str) -> str:
    """Get the current weather for a given city."""
    # Replace with a real API call (e.g. Open-Meteo) in production.
    return f"It is 72 degrees Fahrenheit and sunny in {city}."


@tool
def get_current_time() -> str:
    """Get the current local date and time."""
    # Format as a spoken-friendly string rather than an ISO timestamp
    return datetime.now().strftime("%A, %B %d at %I:%M %p")


# Aggregate all tools so they can be injected into the agent in one pass
TOOLS = [get_weather, get_current_time]


#################################### Agent ####################################


def build_agent():
    """Create a tool-calling agent with short-term memory."""
    # Bundle shared dependencies once; both factory signatures accept them
    # InMemorySaver stores checkpoints in RAM so conversation history survives across turns
    shared = {"tools": TOOLS, "checkpointer": InMemorySaver()}
    # Support both agent factories, since the prompt keyword name differs between them
    try:  # LangChain v1 uses `system_prompt`
        return create_agent(CHAT_MODEL, system_prompt=SYSTEM_PROMPT, **shared)
    except TypeError:  # langgraph.prebuilt uses `prompt`
        return create_agent(CHAT_MODEL, prompt=SYSTEM_PROMPT, **shared)


def ask_agent(agent, text: str) -> str:
    """Send one user turn to the agent and return the spoken reply."""
    # Wrap the user's text as a chat message and invoke the agent graph
    result = agent.invoke(
        {"messages": [{"role": "user", "content": text}]},
        config={"configurable": {"thread_id": THREAD_ID}},  # thread ID preserves memory across turns
    )
    # The last message is the agent's final reply for this turn
    return result["messages"][-1].content


################################## Audio In ###################################


def record_until_enter() -> np.ndarray:
    """Capture microphone audio until the user presses Enter, returning PCM samples."""
    frames: list[np.ndarray] = []
    stop = threading.Event()  # signals the capture loop to shut down

    def on_audio(indata, _frames, _time, _status):
        # sounddevice invokes this callback for each captured audio chunk
        frames.append(indata.copy())  # copy because the buffer is reused by the driver

    # Run the blocking input() call in a daemon thread so it doesn't freeze recording
    threading.Thread(target=lambda: (input(), stop.set()), daemon=True).start()
    # Keep the input stream open while the callback accumulates audio chunks
    with sd.InputStream(samplerate=MIC_SAMPLE_RATE, channels=1, dtype="int16", callback=on_audio):
        while not stop.is_set():
            sd.sleep(100)  # yield control to the audio thread

    if not frames:
        return np.zeros((0, 1), dtype=np.int16)  # guard against empty recordings
    return np.concatenate(frames, axis=0)  # stitch chunks into one continuous signal


def to_wav_bytes(audio: np.ndarray) -> io.BytesIO:
    """Wrap raw PCM samples in an in-memory WAV container for the OpenAI API."""
    buffer = io.BytesIO()
    # Write WAV headers plus samples so the API can decode the audio
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)  # mono microphone input
        wav.setsampwidth(2)  # int16 -> 2 bytes per sample
        wav.setframerate(MIC_SAMPLE_RATE)
        wav.writeframes(audio.tobytes())
    buffer.seek(0)  # rewind so the SDK reads from the start
    buffer.name = "speech.wav"  # the SDK infers the format from the filename
    return buffer


def transcribe(audio: np.ndarray) -> str:
    """Convert recorded PCM audio into text via OpenAI's transcription API."""
    if audio.shape[0] < MIC_SAMPLE_RATE // 2:  # shorter than ~0.5s is likely silence
        return ""
    # Send the WAV buffer to OpenAI's transcription endpoint
    result = client.audio.transcriptions.create(model=STT_MODEL, file=to_wav_bytes(audio))
    return result.text.strip()


################################## Audio Out ##################################


def speak(text: str) -> None:
    """Synthesize the text and stream it straight to the speakers for low latency."""
    # Open a raw PCM stream to the speakers at the TTS sample rate
    with sd.RawOutputStream(samplerate=TTS_SAMPLE_RATE, channels=1, dtype="int16") as speaker:
        # Stream chunks directly so playback begins before synthesis finishes
        with client.audio.speech.with_streaming_response.create(
            model=TTS_MODEL,
            voice=VOICE,
            input=text,
            response_format="pcm",  # raw 24kHz 16-bit mono
        ) as response:
            # Push each chunk to the speaker as soon as it arrives
            for chunk in response.iter_bytes(chunk_size=2048):
                speaker.write(chunk)


############################## Conversation Loop ##############################


def main() -> None:
    """Run the interactive push-to-talk voice conversation loop."""
    agent = build_agent()
    print("Voice agent ready. Ctrl+C to quit.\n")
    # Greet the user out loud so they know the agent is live
    speak("Hi! I'm your voice assistant. What can I do for you?")

    # Main turn loop: each iteration is one push-to-talk exchange
    while True:
        input("Press Enter to start talking... ")
        print("Listening... (press Enter when you're done)")
        # Record audio, then convert speech to text in one pipeline step
        transcript = transcribe(record_until_enter())

        if not transcript:
            # Skip the turn entirely if nothing intelligible was captured
            print("I didn't catch that.\n")
            continue

        print(f"You:   {transcript}")
        # Detect exit keywords by checking the last word of the utterance
        if transcript.lower().rstrip(".!").split()[-1] in {"goodbye", "bye", "quit"}:
            speak("Goodbye!")
            break
        # Send the transcript to the agent and get a spoken-friendly reply
        reply = ask_agent(agent, transcript)
        print(f"Agent: {reply}\n")
        # Speak the reply aloud to complete the voice turn
        speak(reply)


# Entry point: run the conversation loop, exit gracefully on Ctrl+C
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExiting...")
