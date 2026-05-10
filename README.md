# Syllabus Reader — RAG Pipeline

A local RAG (Retrieval-Augmented Generation) pipeline that lets you ask natural language questions about your university course syllabi.

## How it works

1. **Load** — reads PDF syllabi from the `syllabi/` folder
2. **Chunk** — splits text into overlapping windows
3. **Embed** — converts chunks to vectors using `nomic-embed-text` via Ollama
4. **Store** — persists vectors in ChromaDB
5. **Retrieve** — embeds your question, finds the most relevant chunks, auto-routes to the correct course if a course code is detected (e.g. ELG2136)
6. **Generate** — feeds retrieved context to `llama3` to produce a grounded answer

## Requirements

- [Ollama](https://ollama.com) with `nomic-embed-text` and `llama3` pulled
- Python 3.10+

## Setup

```bash
pip install chromadb ollama pypdf
```

Add your syllabus PDFs to a `syllabi/` folder in the project root.

## Usage

```bash
python rag_notes.py
```

Then ask questions like:
- `What is the grading scheme for ELG2136?`
- `When is the midterm for PHY2323?`
- `What is the late assignment policy for SEG2105?`

## Models used

| Model | Purpose |
|---|---|
| `nomic-embed-text` | Embedding chunks and queries |
| `llama3` | Answer generation |