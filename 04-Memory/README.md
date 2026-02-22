# LangChain Memory Module

This module covers adding and managing conversation memory in LangChain applications.

## Overview

Memory allows LangChain applications to maintain context across multiple interactions. This is essential for building conversational AI systems that can remember previous messages and use them in future responses.

## Types of Memory

### 1. Conversation Buffer Memory
Stores the full conversation history:

```python
from langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory()
memory.save_context({"input": "Hi"}, {"output": "Hello!"})
history = memory.load_memory_variables({})
```

### 2. Conversation Window Memory
Limits memory to a specific number of recent messages:

```python
from langchain.memory import ConversationWindowMemory

# Keep last k messages
memory = ConversationWindowMemory(k=5)
```

### 3. Entity Memory
Extracts and stores key entities from conversations:

```python
from langchain.memory import EntityMemory

memory = EntityMemory()
```

### 4. Summary Memory
Creates a summary of the conversation:

```python
from langchain.memory import ConversationSummaryMemory

memory = ConversationSummaryMemory(llm=ChatOpenAI())
```

## Files in This Module

| File | Description |
|------|-------------|
| [`01_memory.ipynb`](04-Memory/01_memory.ipynb) | Comprehensive memory tutorial with examples |
| [`03_langchain_conversational_memory.py`](04-Memory/03_langchain_conversational_memory.py) | Python script examples |

## Usage Patterns

### Adding Memory to Chains:
```python
from langchain.chains import ConversationChain
from langchain_openai import ChatOpenAI

memory = ConversationBufferMemory()
chain = ConversationChain(
    llm=ChatOpenAI(),
    memory=memory,
    verbose=True
)

response = chain.predict(input="Hi, I'm Bob")
# Memory now stores this interaction
```

### Custom Memory:
```python
from langchain.memory import BaseMemory

class CustomMemory(BaseMemory):
    def load_memory_variables(self, inputs):
        return {"history": self.chat_memory.messages}
    
    def save_context(self, inputs, outputs):
        # Save to custom storage
        pass
```

## Key Concepts

| Concept | Description |
|---------|-------------|
| **Chat History** | Stores message objects (HumanMessage, AIMessage) |
| **Memory Variables** | Data loaded from memory for chain input |
| **Context Window** | Limits how much history is retained |

## Dependencies

```bash
pip install langchain langchain-openai
```

## Related Documentation

- [LangChain Memory](https://python.langchain.com/docs/modules/memory/)
- [Memory Concepts](https://python.langchain.com/docs/concepts/#memory)