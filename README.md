# 📄 Document Q&A with RAG

![Tests](https://github.com/Vamsikrishna-101/document-qa-rag/actions/workflows/tests.yml/badge.svg)

Upload a PDF or text file, ask questions, and get answers with page-level sources.

![Screenshot](docs/screenshot.png)

## How it works
```mermaid
flowchart LR
  A[PDF or text] --> B[Split into chunks] --> C[Gemini embeddings] --> D[(Vector store)]
  Q[Question] --> D --> E[Top 4 chunks] --> F[Gemini] --> G[Answer with sources]
```

## Tech stack
Python, FastAPI, LangChain, Gemini API, pytest, HTML/JavaScript

## Run it
```bash
pip install -r requirements.txt
cp .env.example .env    # add your Gemini API key
uvicorn app:app --reload
```
Open http://127.0.0.1:8000

## Test it
`pytest` uses fake models, so it needs no API key.

## Limitations
Documents are held in memory, so they clear on restart and are shared by everyone using the server. Run it locally.

## Quick start on Windows
Double-click `run.bat`.
