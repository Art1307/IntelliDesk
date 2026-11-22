from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal
import torch

from src.model.transformer import TransformerLM
from src.data.tokenizer import Tokenizer
from src.inference.retriever import DocumentRetriever


class RAGPipeline:
    """
    End-to-End Retrieval-Augmented Generation (RAG) Inference Pipeline.

    Supports two distinct answer modes:
    - Mode 1: Grounded Extractive Answering (Prioritizes factual reliability, traceable citations).
    - Mode 2: Custom Transformer Generative Answering (Autoregressive language modeling with
      retrieved context conditioning, clearly labeled as experimental).
    """

    EXPERIMENTAL_NOTE = (
        "Note: This output was generated autoregressively by the custom local Transformer model "
        "and is experimental."
    )
    NO_EVIDENCE_MESSAGE = (
        "No sufficiently relevant evidence found in the indexed documents to answer this question."
    )

    def __init__(
        self,
        model: TransformerLM,
        tokenizer: Tokenizer,
        retriever: DocumentRetriever,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.retriever = retriever
        self.model.eval()

    @classmethod
    def from_checkpoints(
        cls,
        model_path: str | Path = "checkpoints/model.pt",
        tokenizer_path: str | Path = "checkpoints/tokenizer.json",
        data_path: str | Path | None = "data/training.txt",
        device: str = "cpu",
    ) -> "RAGPipeline":
        """
        Instantiate pipeline directly from saved model, tokenizer, and document files.
        """
        tokenizer = Tokenizer.load(tokenizer_path)

        ckpt = torch.load(model_path, map_location=device)
        model_config = ckpt.get("model_config") or ckpt.get("config")
        model = TransformerLM(**model_config)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)

        if data_path and Path(data_path).exists():
            source_path = Path(data_path)
            if source_path.is_dir() or source_path.suffix.lower() in {".pdf", ".txt", ".py", ".md"}:
                retriever = DocumentRetriever.from_paths([source_path])
            else:
                raise ValueError(
                    f"Unsupported retrieval source: {source_path}. Provide a PDF, TXT file, or directory."
                )
        else:
            retriever = DocumentRetriever()

        return cls(model=model, tokenizer=tokenizer, retriever=retriever)

    def retrieve_context(
        self, query: str, top_k: int = 2, strategy: str = "tfidf"
    ) -> list[tuple[str, float]]:
        """Retrieve top-k relevant document passages for a query."""
        return self.retriever.retrieve(query, top_k=top_k, strategy=strategy)

    def format_prompt(
        self, query: str, retrieved_passages: list[tuple[str, float]]
    ) -> str:
        """
        Construct augmented context prompt combining retrieved passages and user query.
        """
        if not retrieved_passages:
            return f"Query: {query}\nAnswer:"

        context_str = " ".join([passage for passage, _ in retrieved_passages])
        return f"Context: {context_str}\nQuery: {query}\nAnswer:"

    def _fit_prompt_to_context(
        self, query: str, retrieved_passages: list[tuple[str, float]]
    ) -> str:
        """Keep the question and answer marker inside the model's context window."""
        prompt = self.format_prompt(query, retrieved_passages)
        max_tokens = self.model.max_seq_len
        if len(self.tokenizer.encode(prompt, add_special_tokens=False)) <= max_tokens:
            return prompt

        # Keep the query at the end because the model conditions on the final context
        # window. Allocate only the remaining characters to retrieved context.
        suffix = f"\nQuery: {query}\nAnswer:"
        prefix = "Context: "
        suffix_ids = self.tokenizer.encode(suffix, add_special_tokens=False)
        prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)

        if len(suffix_ids) >= max_tokens:
            suffix = suffix[-max_tokens:]
            return suffix

        context_budget = max_tokens - len(prefix_ids) - len(suffix_ids)
        if context_budget <= 0:
            return suffix[-max_tokens:]

        context_text = " ".join(passage for passage, _ in retrieved_passages)
        context_text = context_text[:context_budget].rstrip()
        fitted_prompt = f"{prefix}{context_text}{suffix}"

        fitted_ids = self.tokenizer.encode(fitted_prompt, add_special_tokens=False)
        if len(fitted_ids) > max_tokens:
            fitted_prompt = self.tokenizer.decode(fitted_ids[-max_tokens:])
        return fitted_prompt

    def extract_grounded_answer(
        self,
        query: str,
        retrieved_sources: list[dict[str, Any]],
        min_score: float = 0.05,
    ) -> dict[str, Any]:
        """
        Extract deterministic, factual answers directly from retrieved document passages.
        Never fabricates facts or citations; reports if evidence is insufficient.
        """
        if not retrieved_sources:
            return {
                "text": self.NO_EVIDENCE_MESSAGE,
                "found": False,
                "citations": [],
                "confidence": 0.0,
            }

        # Check maximum score among retrieved passages
        max_score = max((float(item.get("score", 0.0)) for item in retrieved_sources), default=0.0)
        if max_score < min_score:
            return {
                "text": self.NO_EVIDENCE_MESSAGE,
                "found": False,
                "citations": [],
                "confidence": max_score,
            }

        query_tokens = set(re.findall(r"\b[a-zA-Z0-9_-]+\b", query.lower()))
        from src.inference.retriever import STOP_WORDS
        content_query_tokens = query_tokens - STOP_WORDS
        if not content_query_tokens:
            content_query_tokens = query_tokens

        candidate_sentences: list[tuple[str, float, dict[str, Any]]] = []

        for item in retrieved_sources:
            passage = str(item.get("text", ""))
            meta = item.get("metadata", {})
            passage_score = float(item.get("score", 0.0))

            # Split passage into candidate sentences
            raw_sentences = re.split(r"(?<=[.!?])\s+", passage)
            for sentence in raw_sentences:
                clean_s = sentence.strip()
                if not clean_s or len(clean_s) < 15:
                    continue
                s_tokens = set(re.findall(r"\b[a-zA-Z0-9_-]+\b", clean_s.lower()))
                if not s_tokens:
                    continue

                overlap = len(content_query_tokens & s_tokens)
                if overlap == 0:
                    continue
                if len(content_query_tokens) >= 3 and overlap < 2:
                    continue

                overlap_ratio = overlap / max(len(content_query_tokens), 1)

                # Combined sentence rank = passage similarity + query term overlap bonus
                sentence_rank = passage_score * 0.4 + overlap_ratio * 0.6
                if sentence_rank < 0.20:
                    continue
                candidate_sentences.append((clean_s, sentence_rank, meta))

        if not candidate_sentences:
            return {
                "text": self.NO_EVIDENCE_MESSAGE,
                "found": False,
                "citations": [],
                "confidence": 0.0,
            }

        candidate_sentences.sort(key=lambda x: x[1], reverse=True)
        top_sentence, top_rank, top_meta = candidate_sentences[0]

        # Gather citations for top matching passages
        citations = []
        seen_meta = set()
        for _, _, meta in candidate_sentences[:2]:
            meta_key = (meta.get("source"), meta.get("page_number"), meta.get("line_number"))
            if meta_key not in seen_meta:
                seen_meta.add(meta_key)
                citations.append(self._format_citation(meta, top_rank))

        return {
            "text": top_sentence,
            "found": True,
            "citations": citations,
            "confidence": round(top_rank, 4),
        }

    def _format_citation(self, meta: dict[str, Any], score: float) -> dict[str, Any]:
        """Format metadata into a clean citation dictionary."""
        source_path = meta.get("source", "Unknown Document")
        source_name = Path(source_path).name if source_path != "Unknown Document" else "Unknown Document"
        page = meta.get("page_number")
        line = meta.get("line_number")
        chunk = meta.get("chunk_index")

        return {
            "source_file": source_name,
            "source_path": str(source_path),
            "page_number": page,
            "line_number": line,
            "chunk_index": chunk,
            "relevance_score": round(score, 4),
        }

    @torch.no_grad()
    def answer_query(
        self,
        query: str,
        top_k: int = 2,
        strategy: str = "tfidf",
        max_new_tokens: int = 60,
        temperature: float = 0.7,
        top_k_sampling: int | None = None,
        top_p: float | None = 0.95,
        mode: Literal["both", "grounded", "generative"] = "both",
        min_score: float = 0.0,
    ) -> dict[str, Any]:
        """
        Execute full RAG pipeline supporting Grounded Extractive and Custom Generative modes.

        Args:
            query: User input query string.
            top_k: Number of document passages to retrieve.
            strategy: 'tfidf' or 'bm25'.
            max_new_tokens: Maximum tokens to generate autoregressively.
            temperature: Sampling temperature for text generation.
            top_k_sampling: Optional top-k candidate truncation for sampling.
            top_p: Optional nucleus sampling parameter.
            mode: 'grounded' (extractive), 'generative' (autoregressive), or 'both'.
            min_score: Minimum relevance score threshold for retrieval filtering.

        Returns:
            Dict containing query, grounded_answer, generated_text, retrieved_sources, and prompt.
        """
        retrieved_sources = self.retriever.retrieve_with_metadata(
            query, top_k=top_k, strategy=strategy, min_score=min_score
        )
        passages = [
            (str(item["text"]), float(item["score"]))
            for item in retrieved_sources
        ]
        prompt = self._fit_prompt_to_context(query, passages)

        # 1. Mode 1: Grounded Extractive Answering
        grounded_answer = None
        if mode in ("grounded", "both"):
            grounded_answer = self.extract_grounded_answer(
                query, retrieved_sources, min_score=max(min_score, 0.05)
            )

        # 2. Mode 2: Custom Transformer Generative Answering
        generated_text = ""
        full_output = ""
        if mode in ("generative", "both"):
            encoded_tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
            device = next(self.model.parameters()).device
            input_ids = torch.tensor([encoded_tokens], device=device)

            generated_ids = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k_sampling,
                top_p=top_p,
            )

            prompt_len = input_ids.shape[1]
            new_token_ids = generated_ids[0, prompt_len:].tolist()
            generated_text = self.tokenizer.decode(new_token_ids, skip_special_tokens=True)
            full_output = self.tokenizer.decode(generated_ids[0].tolist(), skip_special_tokens=True)

        return {
            "query": query,
            "mode": mode,
            "grounded_answer": grounded_answer,
            "generated_text": generated_text,
            "full_output": full_output,
            "experimental_note": self.EXPERIMENTAL_NOTE,
            "retrieved_passages": passages,
            "retrieved_sources": retrieved_sources,
            "prompt": prompt,
        }
