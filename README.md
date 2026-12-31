# Advanced RAG Application (LangChain + LangGraph)

## Overview
This project implements a multi-step Retrieval-Augmented Generation (RAG) pipeline supporting **PDF** and **TXT** files, semantic retrieval with **ChromaDB** (default) or **FAISS**, query rewriting, document relevance grading, grounded citations, conversational memory, and explicit error handling.

## Workflow Diagram
## Workflow Diagram

```text
User Query + thread_id
        │
        ▼
rewrite_query_node
        │
        ▼
retrieve_node
        │
        ▼
grade_documents_node
   ├── No match & retries left ──► rewrite_query_node
   ├── Relevant docs found ──────► generate_node
   └── Irrelevant / out-of-scope ► reject_irrelevant_node
                                         │
                                         ▼
                             Response + Sources + History
```

## Role of LangChain & LangGraph
- **LangChain**: Document loaders (`PyPDFLoader`, `TextLoader`), `RecursiveCharacterTextSplitter`, `HuggingFaceEmbeddings`, vector store wrappers (`Chroma`, `FAISS`), prompt templates, and structured output parsers (`Pydantic`).
- **LangGraph**: Explicit `StateGraph` orchestration with conditional routing (`rewrite_query -> retrieve -> grade_documents -> generate | reject_irrelevant`) and `MemorySaver` checkpointing keyed by `thread_id` for multi-turn follow-ups.

## Setup & Run
1. `pip install -r requirements.txt`
2. Export `GOOGLE_API_KEY` (or set `RAG_PROVIDER=groq` with `GROQ_API_KEY`).
3. Run `python cli.py chroma` (or `python cli.py faiss`).
