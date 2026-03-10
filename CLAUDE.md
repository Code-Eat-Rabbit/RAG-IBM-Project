# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is the winning solution for the RAG Challenge competition - a Retrieval-Augmented Generation system for answering questions about company annual reports. The system combines custom PDF parsing, vector search, LLM reranking, and structured output prompting.

## Common Development Commands

### Setup
```bash
# Install dependencies
pip install -e . -r requirements.txt

# Rename env to .env and add API keys
cp env .env
```

### Running Pipeline Stages
```bash
# Must run from dataset directory (data/test_set/ or data/erc2_set/)
cd data/test_set/

# Download docling models
python ../../main.py download-models

# Parse PDFs (parallel/sequential)
python ../../main.py parse-pdfs --parallel --max-workers 10

# Serialize tables (for configs with use_serialized_tables=True)
python ../../main.py serialize-tables --max-workers 10

# Process parsed reports through pipeline
python ../../main.py process-reports --config ser_tab  # or no_ser_tab

# Process questions with specific config
python ../../main.py process-questions --config max_nst_o3m
```

### Alternative: Direct Python Execution
```bash
# Edit src/pipeline.py and uncomment methods to run
python src/pipeline.py
```

## Architecture

### Pipeline Flow
1. **PDF Parsing** (`pdf_parsing.py`) - Docling-based parsing, outputs to `debug_data/01_parsed_reports/`
2. **Table Serialization** (`tables_serialization.py`) - Optional, adds serialized tables to parsed reports
3. **Report Merging** (`parsed_reports_merging.py`) - Simplifies JSON structure to page list with markdown text
4. **Text Splitting** (`text_splitter.py`) - Chunks reports for vectorization, outputs to `databases/chunked_reports/`
5. **Vector DB Creation** (`ingestion.py`) - FAISS vector databases, outputs to `databases/vector_dbs/`
6. **Question Processing** (`questions_processing.py`) - Retrieval, reranking, answer generation

### Key Configuration Options (in `pipeline.py`)

| Config | Features | Model | Use Case |
|--------|----------|-------|----------|
| `max_nst_o3m` | Parent doc retrieval, LLM reranking | o3-mini | Best performing |
| `ibm_llama70b` | Parent doc retrieval, no reranking | llama-3.3-70b | **Won't work** - IBM API contest-only |
| `ibm_llama8b` | Parent doc retrieval, no reranking | llama-3.1-8b | **Won't work** - IBM API contest-only |
| `gemini_thinking` | Full context (not RAG) | gemini-2.0-flash-thinking | Alternative approach |
| `base` | Basic vector DB | gpt-4o-mini | Simple baseline |
| `pdr` | Parent document retrieval | gpt-4o | With parent doc retrieval |
| `max` | Serialized tables + reranking | gpt-4o | Full features |
| `max_no_ser_tab` | Reranking, no table serialization | gpt-4o | Full features without tables |

### RunConfig Fields
- `use_serialized_tables` - Use serialized tables in reports
- `parent_document_retrieval` - Enable parent document retrieval
- `llm_reranking` - Enable LLM-based reranking
- `llm_reranking_sample_size` - Documents to consider for reranking (default 30)
- `top_n_retrieval` - Final documents passed to LLM (default 10)
- `parallel_requests` - Parallel API requests (default 10)
- `api_provider` - "openai", "ibm", or "gemini"
- `answering_model` - Model identifier
- `full_context` - Skip retrieval, use full document
- `submission_file` - Format for competition submission

### Directory Structure by Dataset
Each dataset directory (`data/test_set/`, `data/erc2_set/`) contains:
- `subset.csv` - Report metadata (or `subset.json`)
- `questions.json` - Questions to process
- `pdf_reports/` - Source PDFs
- `answers*.json` - Generated answers
- `debug_data/` - Pipeline stage outputs
- `databases{,_ser_tab}/` - Vector DBs and chunked reports

## Important Notes

1. **Working Directory**: CLI commands must be run from dataset directory, not project root
2. **Path Suffix**: When `use_serialized_tables=True`, paths get `_ser_tab` suffix
3. **File Conflicts**: Output files use numbered suffixes when conflicts exist (answers.json → answers_01.json)
4. **IBM API**: Configs with `api_provider="ibm"` won't work outside competition
5. **No Tests**: This is competition code with minimal error handling
6. **GPU**: PDF parsing benefits significantly from GPU acceleration
7. **Docling Models**: Automatically downloaded from HuggingFace on first use

## API Keys Required

- `OPENAI_API_KEY` - For OpenAI configs
- `GEMINI_API_KEY` - For Gemini configs
- `JINA_API_KEY` - Optional, for Jina reranker

## Source File Overview

- `pipeline.py` - Pipeline orchestration and configuration
- `pdf_parsing.py` - Docling PDF parsing with parallel processing
- `tables_serialization.py` - Table serialization for better extraction
- `parsed_reports_merging.py` - Report preprocessing and markdown export
- `text_splitter.py` - Text chunking for vectorization
- `ingestion.py` - Vector DB (FAISS) and BM25 ingestion
- `retrieval.py` - Document retrieval and parent document retrieval
- `reranking.py` - LLM-based reranking
- `questions_processing.py` - Question answering with structured output
- `prompts.py` - Prompt templates for different stages
- `api_requests.py` - API request handling for OpenAI/Gemini/IBM
- `api_request_parallel_processor.py` - Parallel API request processing
