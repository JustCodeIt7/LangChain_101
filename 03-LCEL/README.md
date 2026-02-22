# LangChain Expression Language (LCEL)

This module covers LCEL - the LangChain Expression Language - a declarative way to compose chains with support for streaming, parallel execution, and automatic retries.

## What is LCEL?

LCEL (LangChain Expression Language) is a powerful composition layer that allows you to chain LangChain components together in a flexible, efficient manner. It provides:

- **Composability**: Easily combine multiple components
- **Streaming Support**: Stream outputs token-by-token
- **Parallel Execution**: Run independent steps concurrently
- **Automatic Retries**: Built-in retry logic for failed operations
- **Batching**: Process multiple inputs efficiently

## Key Concepts

### 1. The Pipe Operator (`|`)

LCEL uses the pipe operator to chain components together:

```python
chain = prompt | model | output_parser
```

This creates a pipeline where:
1. Input flows into the first component (prompt)
2. Output of each component becomes input to the next
3. Final output is returned

### 2. Runnable Interface

All LCEL components implement the `Runnable` interface with methods:

| Method | Description |
|--------|-------------|
| `.invoke()` | Synchronous execution |
| `.stream()` | Stream outputs token-by-token |
| `.batch()` | Process multiple inputs in parallel |
| `.ainvoke()`, `.astream()`, `.abatch()` | Async variants |

### 3. Sequential Chains

Run steps one after another:

```python
chain = RunnableSequence.from_steps(step1, step2, step3)
# Or using pipe syntax:
chain = step1 | step2 | step3
```

### 4. Parallel Execution

Run independent steps concurrently:

```python
from langchain_core.runnables import parallel

parallel_chain = prompt1 | model | {
    "answer": parser,
    "metadata": metadata_extractor
}
```

## Files in This Module

| File | Description |
|------|-------------|
| [`LCEL.ipynb`](03-LCEL/LCEL.ipynb) | Main tutorial notebook with comprehensive examples |
| [`lcel_tutorial.ipynb`](03-LCEL/lcel_tutorial.ipynb) | Additional tutorial content |
| [`LCEL.py`](03-LCEL/LCEL.py) | Python script version of key examples |
| [`xx_langchain_chunking.py`](03-LCEL/xx_langchain_chunking.py) | Example showing chunking with LCEL |

## Common Patterns

### Pattern 1: Simple LLM Chain
```python
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template("Tell me a joke about {topic}")
model = ChatOpenAI()
output_parser = StrOutputParser()

chain = prompt | model | output_parser
result = chain.invoke({"topic": "cats"})
```

### Pattern 2: Chain with Multiple Inputs
```python
chain = {
    "topic": itemgetter("topic"),
    "style": lambda x: x["style"]
} | prompt | model | output_parser
```

### Pattern 3: Adding Fallbacks
```python
from langchain_core.runnables import RunnableWithFallbacks

chain_with_fallback = chain.with_fallbacks([fallback_chain])
```

### Pattern 4: Streaming Response
```python
for token in chain.stream({"topic": "cats"}):
    print(token, end="", flush=True)
```

## Advanced Features

### Batch Processing
Process multiple inputs efficiently:
```python
results = chain.batch(["topic1", "topic2", "topic3"])
```

### Configuration at Runtime
Pass configuration to components:
```python
chain.invoke(
    {"question": "..."},
    config={"configurable": {"temperature": 0.5}}
)
```

## Why Use LCEL?

1. **Uniform Interface**: All components work the same way
2. **Automatic Parallelization**: Independent steps run in parallel
3. **Streaming**: Get outputs as they're generated
4. **Logging & Tracing**: Built-in observability
5. **Error Handling**: Automatic retries and fallbacks

## Dependencies

```bash
pip install langchain langchain-core langchain-openai
```

## Related Documentation

- [LCEL Documentation](https://python.langchain.com/docs/expression_language/)
- [Runnable Interface](https://api.python.langchain.dev/en/latest/core/runnables/langchain_core.runnables.Runnable.html)
- [How-to Guides](https://python.langchain.com/docs/how_to/#lcelfeatures)