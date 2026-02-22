# LangChain 101 - YouTube Tutorial Series

Code and examples for the YouTube series on LangChain.

This repository contains Jupyter notebooks, Python scripts, and other resources related to learning and experimenting with the LangChain library. Each section covers a specific aspect of building applications with LangChain.

## Project Structure

The repository is organized into the following main directories:

### 01-Models - Language Models & Components
Explores different aspects of Language Models (LLMs) in LangChain:
- **[`01-LLMs/`](01-Models/01-LLMs/)**: Basic usage of LLMs including OpenAI, Ollama, and OpenRouter integration
- **[`02_Prompt_Templates/`](01-Models/02_Prompt_Templates/)**: Working with prompt templates for structured inputs
- **[`03_Output_Parsing/`](01-Models/03_Output_Parsing/)**: Parsing and validating output from LLMs using Pydantic models
- **[`04-Serialization/`](01-Models/04-Serialization/)**: Saving, loading, and serializing LangChain objects

### 02-Data-Connections - Data Integration
Focuses on connecting LangChain to various data sources:
- **Built-in Data Loaders**: Loading documents from various formats (PDF, CSV, HTML, Markdown, etc.)
- **Text Splitters**: Breaking documents into manageable chunks for processing
- **Embeddings**: Converting text into vector representations
- **Vector Stores**: Storing and searching embeddings (Chroma, FAISS)
- **Retrievers**: Advanced retrieval strategies including multi-vector retrievers
- **Context Compression**: Reducing context size while preserving relevant information

### 03-LCEL - LangChain Expression Language
Demonstrates LCEL for building chains with composable components:
- Sequential chains
- Parallel execution
- Routing and branching
- Streaming support
- Integration with tools and memory

### 04-Indexing - Data Indexing
Covers indexing strategies in LangChain including record management and caching.

### 04-Memory - Conversation Memory
Explores adding memory to LangChain applications for maintaining conversation context.

### 05-Tools - Tool Integration
Tools that extend LLM capabilities (currently under development).

### 06-Middleware - Agent Middleware
Control and customize agent execution at every step:
- **13-Summarization**: Token counting and summarization middleware
- **14-Human-in-the-Loop**: Human feedback integration in agent workflows
- **15-ToDo_Lists**: Task management and validation middleware
- **16-File_Search**: File search tool implementation
- **17-Shell_Tool**: Shell command execution tool for agents

### LangChain_Apps - Example Applications
Complete applications built with LangChain:
- **[`LangChain_Doc_Summerization/`](LangChain_Apps/LangChain_Doc_Summerization/)**: Document summarization application using various LLM providers

## Getting Started

1. Install dependencies:
```bash
pip install -r requirements.txt  # or use uv
uv sync
```

2. Set up environment variables for API keys:
- `OPENAI_API_KEY` - For OpenAI models
- `OPENROUTER_API_KEY` - For alternative LLM providers

3. Explore the notebooks and scripts in each section to learn about different LangChain features.

## Usage

Each directory contains Jupyter notebooks (`.ipynb`) or Python scripts (`.py`) that demonstrate specific LangChain functionalities:
- **Notebooks** provide step-by-step tutorials with explanations
- **Python files** contain reusable code examples

## License

This project is licensed under the [MIT License](LICENSE).
