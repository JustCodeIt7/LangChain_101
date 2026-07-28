# LangChain Voice Agent Tutorial
# For YouTube Educational Content
# %%

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from rich import print as pp

# Voice libraries (install with: uv pip install speechrecognition pyttsx3 pyaudio)
import speech_recognition as sr
import pyttsx3

# %%
# Load environment variables
load_dotenv()

# Initialize the LLM
llm = ChatOllama(model="llama3.2", temperature=0.7)

# Initialize text-to-speech engine (offline, works without internet)
tts_engine = pyttsx3.init()
tts_engine.setProperty("rate", 180)  # Words per minute

# %%
# ###############################################################
# SECTION 1: Speech Recognition Setup
# ###############################################################
print("-" * 50, "\n", "Voice Agent - Listening...", "\n", "-" * 50)


def listen_for_speech(timeout=5):
    """Capture audio from microphone and convert to text using Google Web Speech API."""
    recognizer = sr.Recognizer()

    with sr.Microphone() as source:
        pp("[bold cyan]Listening...[/]")
        # Adjust for ambient noise (optional but improves accuracy)
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        audio = recognizer.listen(source, timeout=timeout, phrase_time_limit=10)

    try:
        text = recognizer.recognize_google(audio)
        pp(f"[green]You said:[/] {text}")
        return text
    except sr.UnknownValueError:
        pp("[yellow]Could not understand audio[/]")
        return ""
    except sr.RequestError as e:
        pp(f"[red]Speech recognition error: {e}[/]")
        return ""


# %%
# ###############################################################
# SECTION 2: LangChain Agent Chain (LLM Processing)
# ###############################################################

# Create a prompt template for the voice agent
prompt = ChatPromptTemplate.from_template(
    """You are a helpful AI assistant that responds to voice queries.
Keep your responses concise and conversational, suitable for text-to-speech output.
Avoid using markdown formatting or special characters in your response.

User query: {query}"""
)

# Build the chain using LCEL (LangChain Expression Language)
agent_chain = prompt | llm | StrOutputParser()


def process_query(query):
    """Process a text query through the LangChain agent and return the response."""
    if not query.strip():
        return "I didn't catch that. Could you please repeat?"

    try:
        response = agent_chain.invoke({"query": query})
        # Clean up any markdown or special characters for TTS
        response = response.replace("*", "").replace("#", "")
        return response
    except Exception as e:
        pp(f"[red]Error processing query: {e}[/]")
        return "Sorry, I encountered an error. Please try again."


# %%
# ###############################################################
# SECTION 3: Text-to-Speech Output
# ###############################################################


def speak(text):
    """Convert text to speech and play it aloud."""
    pp(f"[bold green]Agent:[/] {text}")
    tts_engine.say(text)
    tts_engine.runAndWait()


# %%
# ###############################################################
# SECTION 4: Main Voice Agent Loop
# ###############################################################

print("-" * 50, "\n", "Voice Agent Ready!", "\n", "-" * 50)
pp("[bold]Say 'quit' or 'exit' to stop the agent.[/]")


def run_voice_agent():
    """Main loop: listen -> process -> speak."""
    while True:
        try:
            # Step 1: Listen for speech input
            user_input = listen_for_speech()

            if not user_input:
                continue

            # Check for exit commands
            if user_input.lower() in ("quit", "exit", "stop"):
                speak("Goodbye!")
                break

            # Step 2: Process through LangChain agent
            response = process_query(user_input)

            # Step 3: Speak the response aloud
            speak(response)

        except KeyboardInterrupt:
            pp("\n[yellow]Voice agent stopped by user.[/]")
            break
        except Exception as e:
            pp(f"[red]Unexpected error: {e}[/]")


# %%
if __name__ == "__main__":
    run_voice_agent()

# %%
# ###############################################################
# NOTES FOR TUTORIAL VIDEO:
# - Install dependencies: uv pip install speechrecognition pyttsx3 pyaudio
# - On macOS, you may need: brew install portaudio && uv pip install pyaudio
# - For better STT quality, use OpenAI Whisper API instead of Google Web Speech
# - The agent uses ChatOllama locally (no cloud LLM costs)
# - TTS is fully offline using pyttsx3
# %%
