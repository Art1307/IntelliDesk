"""Production FastAPI Backend for IntelliDesk Offline Document Understanding Assistant."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.config import CONFIG, AppConfig
from src.data.tokenizer import Tokenizer
from src.inference.rag_pipeline import RAGPipeline
from src.inference.retriever import DocumentRetriever
from src.model.transformer import TransformerLM
from backend.conversation_store import ConversationStore
from backend.document_store import DocumentStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("intellidesk")

# Application State Holders
pipeline: RAGPipeline | None = None
doc_store: DocumentStore | None = None
conv_store: ConversationStore | None = None
model_instance: TransformerLM | None = None
tokenizer_instance: Tokenizer | None = None


def load_local_engine() -> None:
    """Load model checkpoint, tokenizer, and document index once on startup."""
    global pipeline, doc_store, conv_store, model_instance, tokenizer_instance
    logger.info("Initializing IntelliDesk Offline Engine...")

    # 1. Initialize Document and Conversation Stores
    doc_store = DocumentStore()
    conv_store = ConversationStore()

    # 2. Check if default corpus needs initial indexing if documents dir is empty
    if len(doc_store.documents) == 0 and Path("data/training.txt").is_file():
        logger.info("Empty document store detected; indexing reference corpus data/training.txt...")
        training_bytes = Path("data/training.txt").read_bytes()
        try:
            doc_store.add_document("training_reference.txt", training_bytes)
        except Exception as e:
            logger.warning(f"Could not index initial training corpus: {e}")

    # 3. Load Tokenizer & Model Checkpoint
    ckpt_path = CONFIG.model.checkpoint_path
    tok_path = CONFIG.model.tokenizer_path
    device = CONFIG.model.device

    if not tok_path.is_file():
        logger.warning(f"Tokenizer not found at {tok_path}. Creating fallback character tokenizer.")
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        sample = "IntelliDesk Offline AI Assistant Transformer RAG PyTorch."
        tokenizer_instance = Tokenizer.from_text(sample)
        tokenizer_instance.save(tok_path)
    else:
        tokenizer_instance = Tokenizer.load(tok_path)

    if ckpt_path.is_file():
        logger.info(f"Loading checkpoint from {ckpt_path} on {device}...")
        ckpt = torch.load(ckpt_path, map_location=device)
        model_config = ckpt.get("model_config") or ckpt.get("config")
        model_instance = TransformerLM(**model_config)
        model_instance.load_state_dict(ckpt["model_state_dict"])
        model_instance.to(device)
        model_instance.eval()
    else:
        logger.warning(f"Model checkpoint not found at {ckpt_path}. Initializing fresh TransformerLM.")
        model_instance = TransformerLM(
            vocab_size=tokenizer_instance.vocab_size,
            d_model=CONFIG.model.d_model,
            num_heads=CONFIG.model.num_heads,
            num_layers=CONFIG.model.num_layers,
            max_seq_len=CONFIG.model.max_seq_len,
            tie_weights=CONFIG.model.tie_weights,
        ).to(device)
        model_instance.eval()

    # 4. Construct RAGPipeline sharing the DocumentStore's active retriever
    pipeline = RAGPipeline(
        model=model_instance,
        tokenizer=tokenizer_instance,
        retriever=doc_store.retriever,
    )
    logger.info("IntelliDesk Offline Engine loaded successfully.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown."""
    load_local_engine()
    yield
    logger.info("Shutting down IntelliDesk backend.")


app = FastAPI(
    title="IntelliDesk API",
    description="Offline AI Assistant for Document Understanding & RAG",
    version=CONFIG.version,
    lifespan=lifespan,
)

# Enable CORS for local web interfaces
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# Pydantic Request & Response Schemas
# ==========================================


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    offline: bool
    model_loaded: bool
    device: str
    total_documents: int
    total_indexed_chunks: int


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question")
    conversation_id: str | None = Field(None, description="Optional conversation ID")
    mode: Literal["both", "grounded", "generative"] = "both"
    top_k: int = Field(3, ge=1, le=10)
    strategy: Literal["tfidf", "bm25"] = "tfidf"
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    max_new_tokens: int = Field(50, ge=1, le=128)
    min_score: float = Field(0.05, ge=0.0, le=1.0)


class Citation(BaseModel):
    source_file: str
    source_path: str
    page_number: int | None = None
    line_number: int | None = None
    chunk_index: int | None = None
    relevance_score: float


class GroundedAnswer(BaseModel):
    text: str
    found: bool
    confidence: float
    citations: list[Citation]


class AskResponse(BaseModel):
    query: str
    mode: str
    grounded_answer: GroundedAnswer | None = None
    generated_text: str | None = None
    experimental_note: str
    sources: list[dict[str, Any]]
    conversation_id: str
    prompt: str


class DocumentMetadata(BaseModel):
    id: str
    filename: str
    file_type: str
    file_size: int
    uploaded_at: str
    status: str
    chunk_count: int
    error_message: str | None = None


class DocumentListResponse(BaseModel):
    documents: list[DocumentMetadata]
    total_documents: int
    total_indexed_chunks: int


class ModelInfoResponse(BaseModel):
    model_name: str
    architecture: str
    vocab_size: int
    d_model: int
    num_heads: int
    num_layers: int
    max_seq_len: int
    tie_weights: bool
    checkpoint_path: str
    tokenizer_type: str
    device: str
    status: str


class SettingsUpdateRequest(BaseModel):
    top_k: int | None = Field(None, ge=1, le=10)
    strategy: Literal["tfidf", "bm25"] | None = None
    min_score_threshold: float | None = Field(None, ge=0.0, le=1.0)
    chunk_size: int | None = Field(None, ge=50, le=2000)
    chunk_overlap: int | None = Field(None, ge=0, le=500)
    temperature: float | None = Field(None, ge=0.0, le=2.0)
    max_new_tokens: int | None = Field(None, ge=1, le=128)


class RetrievalTestRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(3, ge=1, le=10)
    strategy: Literal["tfidf", "bm25"] = "tfidf"
    min_score: float = Field(0.0, ge=0.0, le=1.0)


# ==========================================
# REST API Endpoints
# ==========================================


@app.get("/api/health", response_model=HealthResponse)
def get_health():
    """Verify backend health, model readiness, and local indexing counts."""
    total_chunks = sum(len(chunks) for chunks in doc_store.doc_chunks.values()) if doc_store else 0
    return HealthResponse(
        status="healthy",
        app_name=CONFIG.app_name,
        version=CONFIG.version,
        offline=True,
        model_loaded=model_instance is not None,
        device=CONFIG.model.device,
        total_documents=len(doc_store.documents) if doc_store else 0,
        total_indexed_chunks=total_chunks,
    )


@app.get("/api/documents", response_model=DocumentListResponse)
def list_documents():
    """Return all locally uploaded and indexed documents."""
    if not doc_store:
        raise HTTPException(status_code=500, detail="Document store not initialized.")
    docs = doc_store.list_documents()
    total_chunks = sum(d.chunk_count for d in docs)
    return DocumentListResponse(
        documents=[DocumentMetadata(**d.to_dict()) for d in docs],
        total_documents=len(docs),
        total_indexed_chunks=total_chunks,
    )


@app.post("/api/upload")
def upload_documents(files: list[UploadFile] = File(...)):
    """Upload one or more local PDF, TXT, or code documents for indexing."""
    if not doc_store:
        raise HTTPException(status_code=500, detail="Document store not initialized.")

    results = []
    for file in files:
        try:
            content = file.file.read()
            rec = doc_store.add_document(file.filename or "unknown.txt", content)
            results.append(rec.to_dict())
        except Exception as e:
            results.append(
                {
                    "filename": file.filename,
                    "status": "error",
                    "error_message": str(e),
                }
            )

    return {"uploaded": results, "count": len(results)}


@app.get("/api/documents/{doc_id}", response_model=DocumentMetadata)
def get_document(doc_id: str):
    """Retrieve metadata for a single indexed document."""
    if not doc_store:
        raise HTTPException(status_code=500, detail="Document store not initialized.")
    rec = doc_store.get_document(doc_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Document {doc_id} not found.")
    return DocumentMetadata(**rec.to_dict())


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    """Delete document file and remove its passages from the retrieval index."""
    if not doc_store:
        raise HTTPException(status_code=500, detail="Document store not initialized.")
    success = doc_store.delete_document(doc_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Document {doc_id} not found.")
    return {"message": f"Document {doc_id} deleted successfully.", "id": doc_id}


@app.post("/api/documents/{doc_id}/reindex", response_model=DocumentMetadata)
def reindex_document(doc_id: str):
    """Re-extract and re-index a single document."""
    if not doc_store:
        raise HTTPException(status_code=500, detail="Document store not initialized.")
    rec = doc_store.reindex_document(doc_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Document {doc_id} not found.")
    return DocumentMetadata(**rec.to_dict())


@app.get("/api/documents/{doc_id}/preview")
def preview_document(doc_id: str):
    """Retrieve raw text or page preview of an indexed document."""
    if not doc_store:
        raise HTTPException(status_code=500, detail="Document store not initialized.")
    try:
        return doc_store.get_preview(doc_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ask", response_model=AskResponse)
def ask_question(req: AskRequest):
    """
    Query the offline RAG system using Grounded Extractive and/or Custom Transformer generation.
    """
    if not pipeline:
        raise HTTPException(status_code=500, detail="RAG Pipeline not ready.")

    cid = req.conversation_id
    if not cid:
        conv = conv_store.create_conversation(title=req.query[:30])
        cid = conv.id

    # Record user message in conversation
    conv_store.add_message(cid=cid, role="user", content=req.query, mode=req.mode)

    try:
        result = pipeline.answer_query(
            query=req.query,
            top_k=req.top_k,
            strategy=req.strategy,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_k_sampling=CONFIG.generation.top_k,
            top_p=CONFIG.generation.top_p,
            mode=req.mode,
            min_score=req.min_score,
        )

        grounded = None
        if result.get("grounded_answer"):
            g_data = result["grounded_answer"]
            grounded = GroundedAnswer(
                text=g_data["text"],
                found=g_data["found"],
                confidence=g_data["confidence"],
                citations=[Citation(**c) for c in g_data.get("citations", [])],
            )

        # Store assistant response in conversation
        assistant_content = ""
        if req.mode == "grounded" and grounded:
            assistant_content = grounded.text
        elif req.mode == "generative":
            assistant_content = result.get("generated_text", "")
        else:
            g_text = grounded.text if grounded else ""
            gen_text = result.get("generated_text", "")
            assistant_content = f"{g_text}\n\n[Experimental Generated]: {gen_text}".strip()

        conv_store.add_message(
            cid=cid,
            role="assistant",
            content=assistant_content,
            mode=req.mode,
            grounded_answer=grounded.model_dump() if grounded else None,
            citations=[c.model_dump() for c in grounded.citations] if grounded else [],
        )

        return AskResponse(
            query=req.query,
            mode=req.mode,
            grounded_answer=grounded,
            generated_text=result.get("generated_text"),
            experimental_note=result.get("experimental_note", ""),
            sources=result.get("retrieved_sources", []),
            conversation_id=cid,
            prompt=result.get("prompt", ""),
        )

    except Exception as e:
        logger.exception("Error answering question")
        raise HTTPException(status_code=500, detail=f"Inference failure: {e}")


@app.get("/api/conversations")
def list_conversations():
    """Retrieve list of saved chat sessions."""
    if not conv_store:
        raise HTTPException(status_code=500, detail="Conversation store not initialized.")
    return {"conversations": conv_store.list_conversations()}


@app.post("/api/conversations")
def create_conversation(title: str = "New Conversation"):
    """Create a new chat conversation."""
    if not conv_store:
        raise HTTPException(status_code=500, detail="Conversation store not initialized.")
    conv = conv_store.create_conversation(title=title)
    return conv.to_dict()


@app.get("/api/conversations/{conv_id}")
def get_conversation(conv_id: str):
    """Retrieve chat history for a specific conversation."""
    if not conv_store:
        raise HTTPException(status_code=500, detail="Conversation store not initialized.")
    conv = conv_store.get_conversation(conv_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conv.to_dict()


@app.delete("/api/conversations/{conv_id}")
def delete_conversation(conv_id: str):
    """Delete a conversation history."""
    if not conv_store:
        raise HTTPException(status_code=500, detail="Conversation store not initialized.")
    success = conv_store.delete_conversation(conv_id)
    if not success:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"message": "Conversation deleted.", "id": conv_id}


@app.get("/api/model/info", response_model=ModelInfoResponse)
def get_model_info():
    """Inspect parameters and architecture of the custom decoder-only Transformer."""
    if not model_instance:
        raise HTTPException(status_code=500, detail="Model instance not loaded.")

    return ModelInfoResponse(
        model_name="Custom Decoder-Only Transformer LM",
        architecture="Autoregressive Pre-LN Transformer with Weight Tying",
        vocab_size=model_instance.vocab_size,
        d_model=model_instance.d_model,
        num_heads=model_instance.num_heads,
        num_layers=model_instance.num_layers,
        max_seq_len=model_instance.max_seq_len,
        tie_weights=model_instance.tie_weights,
        checkpoint_path=str(CONFIG.model.checkpoint_path),
        tokenizer_type=CONFIG.model.tokenizer_type,
        device=str(next(model_instance.parameters()).device),
        status="active",
    )


@app.get("/api/settings")
def get_settings():
    """Get active RAG and model inference settings."""
    return {
        "retrieval": {
            "strategy": CONFIG.retrieval.strategy,
            "top_k": CONFIG.retrieval.top_k,
            "min_score_threshold": CONFIG.retrieval.min_score_threshold,
            "chunk_size": CONFIG.retrieval.chunk_size,
            "chunk_overlap": CONFIG.retrieval.chunk_overlap,
        },
        "generation": {
            "temperature": CONFIG.generation.temperature,
            "max_new_tokens": CONFIG.generation.max_new_tokens,
            "top_k": CONFIG.generation.top_k,
            "top_p": CONFIG.generation.top_p,
        },
        "storage": {
            "documents_dir": str(CONFIG.storage.documents_dir),
            "max_upload_size_bytes": CONFIG.storage.max_upload_size_bytes,
            "allowed_extensions": list(CONFIG.storage.allowed_extensions),
        },
        "device": CONFIG.model.device,
    }


@app.post("/api/settings")
def update_settings(req: SettingsUpdateRequest):
    """Dynamically update RAG and inference hyper-parameters."""
    if req.top_k is not None:
        CONFIG.retrieval.top_k = req.top_k
    if req.strategy is not None:
        CONFIG.retrieval.strategy = req.strategy
        if doc_store and doc_store.retriever:
            doc_store.retriever.default_strategy = req.strategy
    if req.min_score_threshold is not None:
        CONFIG.retrieval.min_score_threshold = req.min_score_threshold
    if req.chunk_size is not None:
        CONFIG.retrieval.chunk_size = req.chunk_size
    if req.chunk_overlap is not None:
        CONFIG.retrieval.chunk_overlap = req.chunk_overlap
    if req.temperature is not None:
        CONFIG.generation.temperature = req.temperature
    if req.max_new_tokens is not None:
        CONFIG.generation.max_new_tokens = req.max_new_tokens

    return {"message": "Settings updated successfully.", "settings": get_settings()}


@app.post("/api/retrieval/test")
def test_retrieval(req: RetrievalTestRequest):
    """Inspect raw retrieval rankings and similarity scores for a given query."""
    if not doc_store or not doc_store.retriever:
        raise HTTPException(status_code=500, detail="Retriever not ready.")

    results = doc_store.retriever.retrieve_with_metadata(
        query=req.query,
        top_k=req.top_k,
        strategy=req.strategy,
        min_score=req.min_score,
    )
    return {
        "query": req.query,
        "strategy": req.strategy,
        "results": results,
        "count": len(results),
    }


# Mount static production frontend if built
frontend_dist = Path("frontend/dist")
if frontend_dist.is_dir():
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app:app", host="127.0.0.1", port=8000, reload=True)
