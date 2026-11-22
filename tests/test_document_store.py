"""Unit tests for DocumentStore."""

from pathlib import Path
from backend.document_store import DocumentStore


def test_document_store_crud(tmp_path: Path):
    storage_dir = tmp_path / "docs"
    index_file = tmp_path / "index.json"
    store = DocumentStore(storage_dir=storage_dir, index_file=index_file)

    # 1. Add document
    content = b"Offline intelligence allows local document QA without cloud dependencies."
    rec = store.add_document("local_qa.txt", content)
    assert rec.status == "indexed"
    assert rec.chunk_count >= 1
    assert store.get_document(rec.id) is not None

    # 2. Preview
    preview = store.get_preview(rec.id)
    assert "Offline intelligence" in preview["preview"]

    # 3. Reload from index file
    reloaded_store = DocumentStore(storage_dir=storage_dir, index_file=index_file)
    assert rec.id in reloaded_store.documents
    assert len(reloaded_store.retriever.documents) >= 1

    # 4. Delete document
    deleted = store.delete_document(rec.id)
    assert deleted is True
    assert store.get_document(rec.id) is None
    assert len(store.retriever.documents) == 0


def test_document_store_empty_and_corrupt(tmp_path: Path):
    store = DocumentStore(storage_dir=tmp_path / "docs", index_file=tmp_path / "index.json")

    # Empty file
    rec_empty = store.add_document("empty.txt", b"")
    assert rec_empty.status == "empty"
    assert rec_empty.chunk_count == 0

    # Path traversal attempt
    rec_traversal = store.add_document("../../dangerous.txt", b"content")
    assert "../" not in rec_traversal.stored_path
    assert rec_traversal.filename == "dangerous.txt"
