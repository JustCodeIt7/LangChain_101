# LangChain Models Module

This module covers the core components of working with Language Models in LangChain, including LLM integration, prompt engineering, output parsing, and serialization.

## Overview

The Models module is divided into four main sections:

### 1. LLMs (`01-LLMs/`)

This section demonstrates how to integrate and use various Large Language Model providers with LangChain.

**Key Concepts:**
- **ChatOllama**: Local LLM inference using Ollama
  - Supports running models like Llama2, Mistral, Qwen locally
  - No API calls needed for local execution
  
- **ChatOpenAI**: OpenAI's GPT models integration
  - Supports GPT-3.5-turbo, GPT-4, and other models
  - Configurable temperature, max tokens, and other parameters

- **OpenRouter**: Access to multiple LLM providers through a unified API
  - Includes models from Anthropic, Meta, Mistral, and others
  - Free tier available for testing

**Files:**
- [`01_LLM.py`](01-Models/01-LLMs/01_LLM.py) - Python script demonstrating all three LLM integrations
- [`01-LLMs.ipynb`](01-Models/01-LLMs/01-LLMs.ipynb) - Jupyter notebook with detailed examples

### 2. Prompt Templates (`02_Prompt_Templates/`)

Prompt templates allow you to create reusable prompt structures with variable inputs.

**Key Concepts:**
- **ChatPromptTemplate**: Create structured prompts for chat models
- **PromptTemplate**: Create text prompts with placeholders
- **Partial prompting**: Pre-fill partial variables
- **Composition**: Combine multiple prompts

**Features Demonstrated:**
- Basic template creation and invocation
- Message templates (System, Human, AI messages)
- Dynamic prompt generation based on user input
- Prompt serialization to JSON for reuse

### 3. Output Parsing (`03_Output_Parsing/`)

Output parsers transform LLM responses into structured formats.

**Key Concepts:**
- **Pydantic Output Parser**: Validate and parse outputs using Pydantic models
- **JSON Output Parser**: Extract JSON from model responses
- **CommaSeparatedList**: Parse comma-separated outputs
- **Structured Output**: Create type-safe output validation

**Features Demonstrated:**
- Defining output schemas with Pydantic
- Handling parsing errors gracefully
- Streaming parsed outputs
- Custom output validators

### 4. Serialization (`04-Serialization/`)

Save and load LangChain objects for reuse across sessions.

**Key Concepts:**
- **JSON Serialization**: Save prompts, chains, and configs as JSON
- **Pickle Serialization**: Serialize entire LangChain objects
- **Ollama Templates**: Export prompt templates in Ollama-compatible format

**Files:**
- [`04-Serialization.ipynb`](01-Models/04-Serialization/04-Serialization.ipynb) - Tutorial notebook
- [`ollama_template.json`](01-Models/04-Serialization/ollama_template.json) - Example template for Ollama

## Usage Examples

### Using ChatOpenAI:
```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.5)
response = llm.invoke("Hello!")
```

### Creating a Prompt Template:
```python
from langchain.prompts import PromptTemplate

prompt = PromptTemplate(
    input_variables=["question"],
    template="Question: {question}\nAnswer: Think step by step."
)
```

### Parsing Output with Pydantic:
```python
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel

class Response(BaseModel):
    answer: str
    confidence: float

parser = PydanticOutputParser(pydantic_object=Response)
```

## Dependencies

- `langchain-core`
- `langchain-openai` - OpenAI integration
- `langchain-ollama` - Ollama local models
- `pydantic` - For output validation

## Related Documentation

- [LangChain Prompt Templates](https://python.langchain.com/docs/concepts/prompt_templates/)
- [LangChain Output Parsers](https://python.langchain.com/docs/concepts/output_parsers/)
- [LCEL Serialization](https://python.langchain.com/docs/concepts/serialization/)