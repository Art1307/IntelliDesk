"""Offline safety, PDF extraction, and privacy verification tests for IntelliDesk."""

import io
import socket
from pathlib import Path
import pytest
from pypdf import PdfWriter

from src.data.document_loader import load_document, load_documents
from src.inference.rag_pipeline import RAGPipeline
from src.inference.retriever import DocumentRetriever
from src.model.transformer import TransformerLM
from src.data.tokenizer import Tokenizer


def test_no_external_cloud_llm_imports():
    """Verify that no cloud LLM packages (openai, anthropic, google.generativeai) exist in codebase."""
    codebase_py_files = [
        p for p in Path("src").rglob("*.py")
    ] + [p for p in Path("backend").rglob("*.py")]

    banned_terms = ["import openai", "from openai", "import anthropic", "from anthropic", "google.generativeai"]

    for py_file in codebase_py_files:
        content = py_file.read_text(encoding="utf-8")
        for term in banned_terms:
            assert term not in content, f"Found banned cloud LLM dependency '{term}' in {py_file}!"


def test_pdf_extraction_and_metadata(tmp_path: Path):
    """Generate a minimal real PDF and test extraction, chunking, and page numbers."""
    pdf_path = tmp_path / "sample_doc.pdf"
    writer = PdfWriter()

    # Add page 1
    page1 = writer.add_blank_page(width=300, height=300)
    # Add page 2 with text
    # In pypdf, we can write an actual PDF with content
    # For a synthetic PDF with text, write minimal valid PDF stream:
    pdf_content = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        b"4 0 obj << /Length 55 >> stream\n"
        b"BT /F1 12 Tf 50 250 Td (Offline PDF understanding in IntelliDesk) Tj ET\n"
        b"endstream\nendobj\n"
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
        b"xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n0000000234 00000 n \n0000000340 00000 n \n"
        b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n419\n%%EOF\n"
    )
    pdf_path.write_bytes(pdf_content)

    chunks = load_document(pdf_path)
    assert len(chunks) >= 1
    assert "Offline PDF understanding" in chunks[0].text
    assert chunks[0].page_number == 1
    assert chunks[0].source == str(pdf_path.resolve())


def test_network_isolation_safety(monkeypatch):
    """Confirm that the RAG pipeline answers queries even when network sockets are blocked."""
    def guarded_connect(*args, **kwargs):
        raise RuntimeError("Network socket call blocked! Application must remain 100% offline.")

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)

    corpus = [
        "IntelliDesk is an offline AI document understanding system.",
        "Decoder-only Transformer operates with causal attention.",
    ]
    tok = Tokenizer.from_text(" ".join(corpus) + " What is IntelliDesk? Context: Query: Answer:")
    model = TransformerLM(vocab_size=tok.vocab_size, d_model=16, num_heads=2, num_layers=1, max_seq_len=64)
    retriever = DocumentRetriever(corpus)
    pipeline = RAGPipeline(model, tok, retriever)

    # Must execute completely locally without throwing socket runtime error
    res = pipeline.answer_query("What is IntelliDesk?", mode="both", max_new_tokens=4)
    assert res["grounded_answer"]["found"] is True
    assert "offline AI document understanding" in res["grounded_answer"]["text"]
