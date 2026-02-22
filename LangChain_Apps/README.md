# LangChain Applications

This module contains complete example applications built with LangChain.

## Overview

The applications in this directory demonstrate real-world use cases and production-ready patterns for building LLM-powered applications.

---

## LangChain Document Summarization (`LangChain_Doc_Summerization/`)

A document summarization application that processes PDF documents and generates concise summaries using LLMs.

### Files Structure

| File | Description |
|------|-------------|
| `sum_docs.ipynb` | Quick start notebook |
| `sum-pdf.py` | Basic PDF summarization script |
| `sum-pdf-re.py` | Refactored version with improved structure |

### Professional Version (`summerizer_pro/`)

A production-ready implementation with modular architecture:

| File | Description |
|------|-------------|
| [`config.py`](LangChain_Apps/LangChain_Doc_Summerization/summerizer_pro/config.py) | Configuration settings |
| [`pdf_loader.py`](LangChain_Apps/LangChain_Doc_Summerization/summerizer_pro/pdf_loader.py) | PDF loading and parsing |
| [`text_splitter.py`](LangChain_Apps/LangChain_Doc_Summerization/summerizer_pro/text_splitter.py) | Text chunking logic |
| [`summarizer.py`](LangChain_Apps/LangChain_Doc_Summerization/summerizer_pro/summarizer.py) | Core summarization logic |
| [`key_points_extractor.py`](LangChain_Apps/LangChain_Doc_Summerization/summerizer_pro/key_points_extractor.py) | Extract key points from documents |
| [`output_handler.py`](LangChain_Apps/LangChain_Doc_Summerization/summerizer_pro/output_handler.py) | Output formatting and storage |
| `main.py` | Application entry point |

### Sample Documents

The `docs/` directory contains sample PDFs for testing:
- `attention-is-all-you-need.pdf` - Transformer paper
- `somatosensory.pdf` - Scientific article

### Usage Example

```python
from summerizer_pro.summarizer import Summarizer
from summerizer_pro.config import Config

config = Config()
summarizer = Summarizer(config)

# Summarize a PDF document
result = summarizer.summarize("path/to/document.pdf")
print(result.summary)
```

## Dependencies

```bash
pip install langchain pypdf python-dotenv
```

## Related Documentation

- [LangChain Document Loaders](https://python.langchain.com/docs/modules/data_connection/document_loaders/)
- [Summarization Chains](https://python.langchain.com/docs/modules/chains/index/loaders)