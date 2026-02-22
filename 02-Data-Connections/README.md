# LangChain Data Connections Module

This module covers connecting LangChain applications to various data sources, processing documents, and implementing retrieval-augmented generation (RAG) patterns.

## Overview

The Data Connections module is essential for building RAG (Retrieval-Augmented Generation) applications. It covers the complete pipeline from loading documents to storing and retrieving relevant information.

### Contents

1. **Data Loaders** - Loading documents from various sources
2. **Text Splitters** - Breaking documents into manageable chunks
3. **Embeddings** - Converting text to vector representations
4. **Vector Stores** - Storing and searching embeddings
5. **Retrievers** - Advanced retrieval strategies
6. **Multi-Vector Retrievers** - Using multiple vectors per document
7. **Context Compression** - Reducing context while preserving relevance

## 1. Built-in Data Loaders (`06-Builtin-Data-Loaders.ipynb`)

LangChain provides built-in loaders for various document formats:

| Loader | Description |
|--------|-------------|
| `TextLoader` | Plain text files |
| `CSVLoader` | CSV files with column mapping |
| `HTMLLoader` | HTML documents |
| `MarkdownLoader` | Markdown files |
| `PyPDFLoader` | PDF documents |
| `DocxLoader` | Microsoft Word documents |

**Key Features:**
- Automatic metadata extraction
- Support for various file formats
- Lazy loading for large documents

## 2. Text Splitters (`07-Text-Splitter.ipynb`)

Splitting documents into chunks is crucial for effective retrieval.

### Splitting Strategies:

| Method | Description |
|--------|-------------|
| `RecursiveCharacterTextSplitter` | Splits on multiple characters, tries to keep paragraphs together |
| `CharacterTextSplitter` | Splits on specific character count |
| `MarkdownHeaderTextSplitter` | Splits based on Markdown headers |
| `TokenTextSplitter` | Splits by token count |

**Key Parameters:**
- `chunk_size`: Maximum size of each chunk
- `chunk_overlap`: Overlap between chunks to maintain context

## 3. Text Embeddings (`08-Text-Embeddings.ipynb`)

Convert text into vector representations for semantic search.

### Supported Providers:
- **OpenAI Embeddings** - `text-embedding-ada-002`, `text-embedding-3-small`
- **Ollama Embeddings** - Local embedding models
- **HuggingFace Embeddings** - Various transformer models

**Usage:**
```python
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
vector = embeddings.embed_query("Hello world")
```

## 4. Vector Stores (`09-Vector-Stores.ipynb`)

Store and search embedding vectors efficiently.

### Supported Vector Stores:

| Store | Description |
|-------|-------------|
| **Chroma** | Persistent vector store with metadata filtering |
| **FAISS** | Facebook AI Similarity Search - in-memory |
| **Pinecone** | Managed vector database (external) |
| **Weaviate** | Vector search engine (external) |

### Basic Usage:
```python
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=OpenAIEmbeddings()
)
```

## 5. Retrievers (`10-Retrievers.ipynb`)

Retrievers are the interface for fetching relevant documents based on a query.

### Retriever Types:

| Type | Description |
|------|-------------|
| `VectorStoreRetriever` | Standard similarity search |
| `ContextualCompressionRetriever` | Compresses retrieved docs |
| `EnsembleRetriever` | Combines multiple retrievers |
| `ParentDocumentRetriever` | Retrieves parent documents |

## 6. Multi-Vector Retrievers (`11-Multi-Vector-Retrievers.py`, `11-MVR-Notes.md`)

Store multiple vectors per document for better retrieval.

**Use Cases:**
- Store both full document and chunk-level embeddings
- Use different embedding models for the same content
- Include summaries alongside raw text

## 7. Context Compression (`12-Context-Compression.ipynb`)

Reduce context size while preserving relevant information.

### Techniques:
- **LLMChainExtractor**: Extract only relevant content using LLM
- `DocumentCompressorPipeline`: Chain multiple compressors
- **EmbeddingsFilter**: Remove irrelevant documents based on relevance

## Sample Data Files

The [`data/`](02-Data-Connections/data/) directory contains sample files used in the tutorials:
- `constitution.md` - Sample markdown document
- `langchain.md`, `langchain2.md` - Documentation samples
- `sample.csv`, `sample.docx`, `sample.html`, `sample.txt` - Various format examples

## Dependencies

Key packages required for this module:

```bash
pip install langchain langchain-community langchain-openai pypdf python-docx chromadb faiss-cpu
```

## Related Documentation

- [LangChain Data Loading](https://python.langchain.com/docs/modules/data_connection/)
- [Vector Store Concepts](https://python.langchain.com/docs/modules/data_connection/vectorstores/)
- [Retrievers](https://python.langchain.com/docs/modules/data_connection/retrievers/)