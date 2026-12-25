"""FastAPI server for the document Q&A app."""
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag import RagPipeline

load_dotenv()
MAX_BYTES = 10 * 1024 * 1024
app = FastAPI(title="Document Q&A (RAG)")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@lru_cache
def get_pipeline() -> RagPipeline:
    if not os.getenv("GOOGLE_API_KEY"):
        raise HTTPException(500, "Set GOOGLE_API_KEY in your .env file.")
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
    return RagPipeline(
        GoogleGenerativeAIEmbeddings(model=os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")),
        ChatGoogleGenerativeAI(model=os.getenv("CHAT_MODEL", "gemini-3.8-flash"), temperature=0.2),
    )


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.post("/documents")
def upload(file: UploadFile, rag: RagPipeline = Depends(get_pipeline)):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 10 MB.")
    try:
        chunks = rag.add_document(file.filename, data)
    except ValueError as error:
        raise HTTPException(400, str(error))
    return {"file": file.filename, "chunks": chunks}


@app.post("/ask")
def ask(body: Question, rag: RagPipeline = Depends(get_pipeline)):
    try:
        return rag.ask(body.question)
    except ValueError as error:
        raise HTTPException(400, str(error))
