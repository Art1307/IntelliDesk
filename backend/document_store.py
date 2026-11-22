"""Local persistent document management and indexing store for IntelliDesk."""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import CONFIG
from src.data.document_loader import load_document, DocumentChunk
from src.inference.retriever import DocumentRetriever


@dataclass
class DocumentRecord:
    """Metadata record for a locally stored and indexed document."""
    id: str
    filename: str
    stored_path: str
    file_type: str
    file_size: int
    uploaded_at: str
    status: str  # "indexed", "error", "empty"
    chunk_count: int = 0
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DocumentRecord":
        return cls(
            id=data["id"],
            filename=data["filename"],
            stored_path=data["stored_path"],
            file_type=data["file_type"],
            file_size=data["file_size"],
            uploaded_at=data["uploaded_at"],
            status=data["status"],
            chunk_count=data.get("chunk_count", 0),
            error_message=data.get("error_message"),
        )


class DocumentStore:
    """Thread-safe persistent document registry and index manager."""

    def __init__(
        self,
        storage_dir: Path | str | None = None,
        index_file: Path | str | None = None,
        retriever: DocumentRetriever | None = None,
    ):
        self.storage_dir = Path(storage_dir or CONFIG.storage.documents_dir).resolve()
        self.index_file = Path(index_file or CONFIG.storage.index_file).resolve()
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.index_file.parent.mkdir(parents=True, exist_ok=True)

        self.documents: dict[str, DocumentRecord] = {}
        self.doc_chunks: dict[str, list[DocumentChunk]] = {}
        self.retriever = retriever or DocumentRetriever(
            default_strategy=CONFIG.retrieval.strategy,
            bm25_k1=CONFIG.retrieval.bm25_k1,
            bm25_b=CONFIG.retrieval.bm25_b,
        )

        self._load_index()

    def _sanitize_filename(self, filename: str) -> str:
        """Strip directory traversal elements and non-alphanumeric characters."""
        base = os.path.basename(filename)
        # Remove any path separators and unsafe characters
        safe = re.sub(r"[^A-Za-z0-9_.\- ]", "_", base).strip(" .")
        return safe or "document.txt"

    def _load_index(self) -> None:
        """Load persisted index from JSON file and rebuild active retriever."""
        if self.index_file.exists():
            try:
                with open(self.index_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for item in data.get("documents", []):
                        rec = DocumentRecord.from_dict(item)
                        # Verify file exists on disk
                        if Path(rec.stored_path).is_file():
                            self.documents[rec.id] = rec
            except Exception:
                self.documents = {}

        self.rebuild_retriever_index()

    def _save_index(self) -> None:
        """Atomically persist active document registry to JSON file."""
        data = {
            "version": 1,
            "last_updated": datetime.now(timezone.utc).isoformat(),
            "documents": [rec.to_dict() for rec in self.documents.values()],
        }
        temp_file = self.index_file.with_suffix(".tmp")
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        temp_file.replace(self.index_file)

    def rebuild_retriever_index(self) -> None:
        """Re-extract chunks from all active indexed documents and update retriever."""
        all_texts: list[str] = []
        all_metas: list[dict[str, Any]] = []
        self.doc_chunks.clear()

        for doc_id, rec in list(self.documents.items()):
            if rec.status != "indexed":
                continue
            path = Path(rec.stored_path)
            if not path.is_file():
                rec.status = "error"
                rec.error_message = "File missing from disk"
                continue

            try:
                chunks = load_document(
                    path,
                    chunk_size=CONFIG.retrieval.chunk_size,
                    overlap=CONFIG.retrieval.chunk_overlap,
                )
                self.doc_chunks[doc_id] = chunks
                rec.chunk_count = len(chunks)

                for chunk in chunks:
                    all_texts.append(chunk.text)
                    all_metas.append(
                        {
                            "doc_id": doc_id,
                            "filename": rec.filename,
                            "source": chunk.source,
                            "page_number": chunk.page_number,
                            "line_number": chunk.line_number,
                            "chunk_index": chunk.chunk_index,
                        }
                    )
            except Exception as e:
                rec.status = "error"
                rec.error_message = str(e)
                rec.chunk_count = 0

        self.retriever.index_documents(all_texts, metadata=all_metas)

    def add_document(self, filename: str, content: bytes) -> DocumentRecord:
        """
        Securely save uploaded file, extract chunks, and update the retrieval index.
        """
        safe_name = self._sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()

        if ext not in CONFIG.storage.allowed_extensions:
            raise ValueError(
                f"Unsupported file format '{ext}'. Allowed: {', '.join(CONFIG.storage.allowed_extensions)}"
            )

        if len(content) > CONFIG.storage.max_upload_size_bytes:
            raise ValueError(
                f"File size ({len(content)} bytes) exceeds limit ({CONFIG.storage.max_upload_size_bytes} bytes)."
            )

        doc_id = uuid.uuid4().hex[:12]
        stored_filename = f"{doc_id}_{safe_name}"
        stored_path = (self.storage_dir / stored_filename).resolve()

        # Prevent directory escape
        if self.storage_dir not in stored_path.parents and stored_path.parent != self.storage_dir:
            raise ValueError("Invalid target path.")

        # Write file content
        stored_path.write_bytes(content)

        # Handle empty files
        if len(content) == 0:
            rec = DocumentRecord(
                id=doc_id,
                filename=safe_name,
                stored_path=str(stored_path),
                file_type=ext,
                file_size=0,
                uploaded_at=datetime.now(timezone.utc).isoformat(),
                status="empty",
                chunk_count=0,
                error_message="Uploaded file is empty (0 bytes).",
            )
            self.documents[doc_id] = rec
            self._save_index()
            return rec

        # Attempt extraction and chunking
        status = "indexed"
        error_msg = None
        chunk_count = 0

        try:
            chunks = load_document(
                stored_path,
                chunk_size=CONFIG.retrieval.chunk_size,
                overlap=CONFIG.retrieval.chunk_overlap,
            )
            self.doc_chunks[doc_id] = chunks
            chunk_count = len(chunks)
        except Exception as e:
            status = "error"
            error_msg = str(e)

        rec = DocumentRecord(
            id=doc_id,
            filename=safe_name,
            stored_path=str(stored_path),
            file_type=ext,
            file_size=len(content),
            uploaded_at=datetime.now(timezone.utc).isoformat(),
            status=status,
            chunk_count=chunk_count,
            error_message=error_msg,
        )

        self.documents[doc_id] = rec
        self._save_index()

        # Synchronize retriever
        self.rebuild_retriever_index()
        return rec

    def delete_document(self, doc_id: str) -> bool:
        """Remove document file, metadata, and indexed chunks."""
        rec = self.documents.get(doc_id)
        if not rec:
            return False

        path = Path(rec.stored_path)
        if path.is_file():
            try:
                path.unlink()
            except OSError:
                pass

        del self.documents[doc_id]
        if doc_id in self.doc_chunks:
            del self.doc_chunks[doc_id]

        self._save_index()
        self.rebuild_retriever_index()
        return True

    def reindex_document(self, doc_id: str) -> DocumentRecord | None:
        """Re-extract text and chunks for a single document."""
        rec = self.documents.get(doc_id)
        if not rec:
            return None

        path = Path(rec.stored_path)
        if not path.is_file():
            rec.status = "error"
            rec.error_message = "File does not exist on disk"
            self._save_index()
            return rec

        try:
            chunks = load_document(
                path,
                chunk_size=CONFIG.retrieval.chunk_size,
                overlap=CONFIG.retrieval.chunk_overlap,
            )
            self.doc_chunks[doc_id] = chunks
            rec.chunk_count = len(chunks)
            rec.status = "indexed"
            rec.error_message = None
        except Exception as e:
            rec.status = "error"
            rec.error_message = str(e)
            rec.chunk_count = 0

        self._save_index()
        self.rebuild_retriever_index()
        return rec

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        return self.documents.get(doc_id)

    def list_documents(self) -> list[DocumentRecord]:
        return sorted(self.documents.values(), key=lambda r: r.uploaded_at, reverse=True)

    def get_preview(self, doc_id: str, max_chars: int = 4000) -> dict[str, Any]:
        """Return excerpt or preview of the document."""
        rec = self.get_document(doc_id)
        if not rec:
            raise FileNotFoundError(f"Document {doc_id} not found.")

        path = Path(rec.stored_path)
        if not path.is_file():
            raise FileNotFoundError(f"File {rec.filename} is missing on disk.")

        preview_text = ""
        if rec.file_type in {".txt", ".py", ".java", ".cpp", ".c", ".js", ".ts", ".md"}:
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
                preview_text = content[:max_chars]
            except Exception as e:
                preview_text = f"Error reading file: {e}"
        elif rec.file_type == ".pdf":
            try:
                from pypdf import PdfReader
                reader = PdfReader(str(path))
                pages = []
                for idx, page in enumerate(reader.pages[:3]):
                    t = page.extract_text() or ""
                    pages.append(f"--- Page {idx + 1} ---\n{t}")
                preview_text = "\n\n".join(pages)[:max_chars]
            except Exception as e:
                preview_text = f"Error reading PDF: {e}"

        return {
            "id": rec.id,
            "filename": rec.filename,
            "file_type": rec.file_type,
            "file_size": rec.file_size,
            "chunk_count": rec.chunk_count,
            "status": rec.status,
            "preview": preview_text,
        }
