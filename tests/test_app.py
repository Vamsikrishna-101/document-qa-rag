"""Tests use fake models, so no API key or network is needed."""
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel

from app import app, get_pipeline
from rag import RagPipeline


def make_client():
    pipeline = RagPipeline(DeterministicFakeEmbedding(size=64), FakeListChatModel(responses=["Paris [1]"]))
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    return TestClient(app)


def test_upload_then_ask():
    client = make_client()
    upload = client.post("/documents", files={"file": ("facts.txt", b"The capital of France is Paris.")})
    assert upload.status_code == 200 and upload.json()["chunks"] == 1
    reply = client.post("/ask", json={"question": "Capital of France?"}).json()
    assert reply["answer"] == "Paris [1]"
    assert reply["sources"][0]["file"] == "facts.txt"


def test_ask_before_upload():
    assert make_client().post("/ask", json={"question": "Hi"}).status_code == 400


def test_rejects_unsupported_file():
    assert make_client().post("/documents", files={"file": ("a.exe", b"x")}).status_code == 400
