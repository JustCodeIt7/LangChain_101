# LangChain Indexing Module

This module covers indexing strategies in LangChain, including record management and caching mechanisms.

## Overview

The Indexing module provides tools for managing document indexes in production RAG applications. It handles:

- **Record Management**: Track which documents have been indexed
- **Incremental Updates**: Update indexes without full re-processing
- **Caching**: Cache indexing operations to speed up development

## Key Concepts

### 1. Record Manager

The `RecordManager` tracks which source documents have been indexed and when they were last updated.

```python
from langchain.indexes import RecordManager

record_manager = RecordManager(
    namespace="my_index",
    collection_name="doc_store"
)
```

**Features:**
- Tracks document state (hash-based)
- Handles deletions when source documents are removed
- Supports various storage backends

### 2. Indexing API

LangChain's indexing API provides a unified interface for managing vector stores:

```python
from langchain.indexes import VectorstoreIndexCreator

index = VectorstoreIndexCreator(
    vectorstore_cls=Chroma,
    embedding=OpenAIEmbeddings()
).from_documents(documents)
```

### 3. Caching

The module includes caching mechanisms to speed up indexing operations:

- **SQLite-based cache**: Local file storage for development
- **Redis cache**: For production deployments (requires additional setup)

## Files in This Module

| File | Description |
|------|-------------|
| [`01-indexing.ipynb`](04-Indexing/01-indexing.ipynb) | Main tutorial notebook covering indexing concepts |
| [`01-indexing.py`](04-Indexing/01-indexing.py) | Python script version of the examples |
| `record_manager_cache.sql` | SQLite cache file for record management |

## How It Works

### Indexing Pipeline:

1. **Source Documents** → Load documents from various sources
2. **Transform** → Split into chunks, create embeddings  
3. **Index** → Store in vector store with metadata
4. **Track** → RecordManager tracks indexed content

### Incremental Updates:

The system detects changes and only updates modified documents:
- Compare source document hash with indexed version
- Skip unchanged documents
- Remove deleted documents from index

## Usage Example

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.indexes import RecordManager

# Initialize components
splitter = RecursiveCharacterTextSplitter(chunk_size=500)
vectorstore = Chroma()
record_manager = RecordManager.from_langchain_format(
    vectorstore, 
    "doc_index"
)

# Index documents with tracking
def index_documents(docs):
    # Split documents
    chunks = splitter.split_documents(docs)
    
    # Add to vector store and track
    vectorstore.add_documents(chunks)
    record_manager.update()

# Check what needs updating
needs_update = record_manager.get_pending_updates()
```

## Dependencies

```bash
pip install langchain langchain-community chromadb sqlalchemy
```

## Related Documentation

- [LangChain Indexing](https://python.langchain.com/docs/modules/data_connection/indexing/)
- [Record Manager API](https://api.python.langchain.dev/en/latest/indexes/langchain.indexes.RecordManager.html)