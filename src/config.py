"""Centralized configuration for IntelliDesk."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
import torch


@dataclass
class ModelConfig:
    """Transformer model and tokenizer settings."""
    checkpoint_path: Path = field(default_factory=lambda: Path("checkpoints/model.pt"))
    tokenizer_path: Path = field(default_factory=lambda: Path("checkpoints/tokenizer.json"))
    tokenizer_type: Literal["char", "bpe"] = "char"
    vocab_size: int = 86
    d_model: int = 64
    num_heads: int = 4
    num_layers: int = 3
    max_seq_len: int = 64
    tie_weights: bool = True
    dropout: float = 0.1
    device: str = field(
        default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu"
    )


@dataclass
class GenerationConfig:
    """Autoregressive text generation parameters."""
    max_new_tokens: int = 50
    temperature: float = 0.7
    top_k: int = 5
    top_p: float = 0.95


@dataclass
class RetrievalConfig:
    """Document retrieval and chunking parameters."""
    strategy: Literal["tfidf", "bm25"] = "tfidf"
    top_k: int = 3
    min_score_threshold: float = 0.05
    chunk_size: int = 500
    chunk_overlap: int = 80
    bm25_k1: float = 1.5
    bm25_b: float = 0.75


@dataclass
class StorageConfig:
    """Local offline storage paths."""
    base_dir: Path = field(default_factory=lambda: Path(".").resolve())
    data_dir: Path = field(default_factory=lambda: Path("data").resolve())
    documents_dir: Path = field(default_factory=lambda: Path("documents").resolve())
    index_file: Path = field(default_factory=lambda: Path("documents/index.json").resolve())
    max_upload_size_bytes: int = 50 * 1024 * 1024  # 50 MB
    allowed_extensions: tuple[str, ...] = (
        ".txt", ".pdf", ".py", ".java", ".cpp", ".c", ".js", ".ts", ".md"
    )


@dataclass
class AppConfig:
    """Global unified application configuration."""
    model: ModelConfig = field(default_factory=ModelConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    app_name: str = "IntelliDesk"
    version: str = "2.0.0"
    debug: bool = False

    @classmethod
    def load(cls) -> "AppConfig":
        """Instantiate configuration with optional environment variable overrides."""
        cfg = cls()
        device_env = os.environ.get("INTELLIDESK_DEVICE")
        if device_env:
            cfg.model.device = device_env

        ckpt_env = os.environ.get("INTELLIDESK_CHECKPOINT")
        if ckpt_env:
            cfg.model.checkpoint_path = Path(ckpt_env)

        tok_env = os.environ.get("INTELLIDESK_TOKENIZER")
        if tok_env:
            cfg.model.tokenizer_path = Path(tok_env)

        return cfg


# Global singleton configuration instance
CONFIG = AppConfig.load()
