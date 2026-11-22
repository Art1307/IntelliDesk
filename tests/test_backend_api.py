"""Integration tests for IntelliDesk FastAPI Backend Endpoints."""

import pytest
from fastapi.testclient import TestClient
from backend.app import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_api_health(client: TestClient):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["offline"] is True
    assert data["model_loaded"] is True
    assert "total_documents" in data


def test_api_model_info(client: TestClient):
    response = client.get("/api/model/info")
    assert response.status_code == 200
    data = response.json()
    assert data["architecture"] == "Autoregressive Pre-LN Transformer with Weight Tying"
    assert data["vocab_size"] > 0
    assert data["d_model"] > 0
    assert data["num_layers"] > 0


def test_api_settings_get_and_update(client: TestClient):
    res_get = client.get("/api/settings")
    assert res_get.status_code == 200
    settings = res_get.json()
    assert "retrieval" in settings
    assert "generation" in settings

    res_post = client.post("/api/settings", json={"top_k": 4, "strategy": "bm25"})
    assert res_post.status_code == 200
    updated = res_post.json()["settings"]
    assert updated["retrieval"]["top_k"] == 4
    assert updated["retrieval"]["strategy"] == "bm25"


def test_api_document_lifecycle(client: TestClient):
    # 1. Upload a test document
    content = b"Local AI assistants run on consumer hardware.\nOffline privacy ensures no external data leaks."
    files = {"files": ("test_doc.txt", content, "text/plain")}
    res_upload = client.post("/api/upload", files=files)
    assert res_upload.status_code == 200
    upload_data = res_upload.json()
    assert upload_data["count"] == 1
    doc_id = upload_data["uploaded"][0]["id"]
    assert upload_data["uploaded"][0]["status"] == "indexed"

    # 2. Retrieve document details
    res_doc = client.get(f"/api/documents/{doc_id}")
    assert res_doc.status_code == 200
    assert res_doc.json()["filename"] == "test_doc.txt"

    # 3. Preview document
    res_prev = client.get(f"/api/documents/{doc_id}/preview")
    assert res_prev.status_code == 200
    assert "Local AI assistants" in res_prev.json()["preview"]

    # 4. Reindex document
    res_reindex = client.post(f"/api/documents/{doc_id}/reindex")
    assert res_reindex.status_code == 200
    assert res_reindex.json()["status"] == "indexed"

    # 5. Ask question targeting this document in grounded mode
    res_ask = client.post(
        "/api/ask",
        json={
            "query": "What does offline privacy ensure?",
            "mode": "grounded",
            "top_k": 2,
        },
    )
    assert res_ask.status_code == 200
    ask_data = res_ask.json()
    assert ask_data["grounded_answer"] is not None
    assert ask_data["grounded_answer"]["found"] is True
    assert "offline privacy" in ask_data["grounded_answer"]["text"].lower()
    assert len(ask_data["grounded_answer"]["citations"]) > 0

    # 6. Test raw retrieval endpoint
    res_ret = client.post(
        "/api/retrieval/test",
        json={"query": "consumer hardware", "top_k": 2},
    )
    assert res_ret.status_code == 200
    assert res_ret.json()["count"] > 0

    # 7. Delete document
    res_del = client.delete(f"/api/documents/{doc_id}")
    assert res_del.status_code == 200
    assert res_del.json()["id"] == doc_id

    # 8. Verify deletion
    res_after = client.get(f"/api/documents/{doc_id}")
    assert res_after.status_code == 404


def test_api_conversations_flow(client: TestClient):
    # Create conversation
    res_create = client.post("/api/conversations?title=AuditTest")
    assert res_create.status_code == 200
    cid = res_create.json()["id"]

    # List conversations
    res_list = client.get("/api/conversations")
    assert res_list.status_code == 200
    conv_ids = [c["id"] for c in res_list.json()["conversations"]]
    assert cid in conv_ids

    # Ask question attaching conversation_id
    res_ask = client.post(
        "/api/ask",
        json={
            "query": "What is artificial intelligence?",
            "conversation_id": cid,
            "mode": "both",
        },
    )
    assert res_ask.status_code == 200

    # Retrieve conversation messages
    res_conv = client.get(f"/api/conversations/{cid}")
    assert res_conv.status_code == 200
    messages = res_conv.json()["messages"]
    assert len(messages) >= 2  # user + assistant

    # Delete conversation
    res_del = client.delete(f"/api/conversations/{cid}")
    assert res_del.status_code == 200
