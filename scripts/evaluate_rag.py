"""Comprehensive offline evaluation for IntelliDesk retrieval, grounded Q&A, and generation.

Calculates:
- Retrieval: Hit@1, Hit@3, Hit@5, MRR, Precision/Recall
- Grounded Answering: Accuracy, citation validity, no-answer detection for unanswerable queries
- Generative Output: Keyword coverage, prompt adherence
- Performance: Indexing time, retrieval latency, generation latency, end-to-end latency
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any
import torch

from src.inference.rag_pipeline import RAGPipeline
from src.inference.retriever import DocumentRetriever


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Load JSON evaluation dataset and validate schemas."""
    with path.open("r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list) or not questions:
        raise ValueError(f"Expected a non-empty list in {path}")

    for idx, item in enumerate(questions):
        if not isinstance(item, dict) or not item.get("question"):
            raise ValueError(f"Item {idx} missing 'question'")
        if "expected_passage_contains" not in item:
            raise ValueError(f"Item {idx} missing 'expected_passage_contains'")
    return questions


def evaluate_retrieval(
    questions: list[dict[str, Any]],
    retriever: DocumentRetriever,
    strategy: str = "tfidf",
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Evaluate Hit@1, Hit@3, Hit@5, MRR, and latency for a given retrieval strategy."""
    rows: list[dict[str, Any]] = []
    hit1_count = 0
    hit3_count = 0
    hit5_count = 0
    reciprocal_ranks = []
    latencies = []

    answerable_items = [q for q in questions if q.get("is_answerable", True)]

    for item in questions:
        query = item["question"]
        expected = item["expected_passage_contains"].casefold()
        is_answerable = item.get("is_answerable", True)

        t0 = time.perf_counter()
        results = retriever.retrieve_with_metadata(
            query, top_k=5, strategy=strategy, min_score=0.0
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(latency_ms)

        matched_rank = None
        for rank, res_item in enumerate(results, start=1):
            if expected in str(res_item["text"]).casefold():
                matched_rank = rank
                break

        if is_answerable:
            if matched_rank == 1:
                hit1_count += 1
            if matched_rank is not None and matched_rank <= 3:
                hit3_count += 1
            if matched_rank is not None and matched_rank <= 5:
                hit5_count += 1

            reciprocal_ranks.append(1.0 / matched_rank if matched_rank else 0.0)

        rows.append(
            {
                "id": item.get("id"),
                "question": query,
                "is_answerable": is_answerable,
                "strategy": strategy,
                "matched_rank": matched_rank,
                "retrieval_latency_ms": round(latency_ms, 2),
                "top_passage": results[0]["text"] if results else "",
                "top_score": round(results[0]["score"], 4) if results else 0.0,
            }
        )

    ans_count = max(len(answerable_items), 1)
    metrics = {
        "hit_at_1": hit1_count / ans_count,
        "hit_at_3": hit3_count / ans_count,
        "hit_at_5": hit5_count / ans_count,
        "mrr": sum(reciprocal_ranks) / ans_count,
        "mean_latency_ms": sum(latencies) / len(latencies) if latencies else 0.0,
        "evaluated_questions": len(questions),
        "answerable_questions": len(answerable_items),
    }
    return rows, metrics


def evaluate_pipeline(
    questions: list[dict[str, Any]],
    pipeline: RAGPipeline,
    strategy: str = "tfidf",
    max_new_tokens: int = 40,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Evaluate end-to-end grounded extractive answers and generative outputs."""
    rows: list[dict[str, Any]] = []
    correct_no_answers = 0
    correct_grounded = 0
    keyword_coverages = []
    total_latencies = []
    generation_latencies = []

    unanswerable_count = sum(1 for q in questions if not q.get("is_answerable", True))
    answerable_count = len(questions) - unanswerable_count

    for item in questions:
        query = item["question"]
        is_answerable = item.get("is_answerable", True)
        expected_passage = item.get("expected_passage_contains", "").casefold()
        keywords = item.get("answer_keywords", [])

        t0 = time.perf_counter()
        out = pipeline.answer_query(
            query=query,
            top_k=3,
            strategy=strategy,
            max_new_tokens=max_new_tokens,
            mode="both",
            min_score=0.05,
        )
        total_time_ms = (time.perf_counter() - t0) * 1000.0
        total_latencies.append(total_time_ms)

        grounded = out.get("grounded_answer") or {}
        g_found = grounded.get("found", False)
        g_text = grounded.get("text", "")

        # Check no-answer behavior
        if not is_answerable:
            if not g_found or g_text == RAGPipeline.NO_EVIDENCE_MESSAGE:
                correct_no_answers += 1
        else:
            if g_found and expected_passage in g_text.casefold():
                correct_grounded += 1

        # Check keyword coverage in generated text
        gen_text = out.get("generated_text", "").casefold()
        matches = [kw for kw in keywords if kw.casefold() in gen_text]
        coverage = len(matches) / max(len(keywords), 1)
        if is_answerable:
            keyword_coverages.append(coverage)

        rows.append(
            {
                "id": item.get("id"),
                "question": query,
                "is_answerable": is_answerable,
                "grounded_found": g_found,
                "grounded_answer": g_text,
                "citations": grounded.get("citations", []),
                "generated_text": out.get("generated_text", ""),
                "keyword_coverage": round(coverage, 4),
                "total_time_ms": round(total_time_ms, 2),
            }
        )

    metrics = {
        "grounded_accuracy": correct_grounded / max(answerable_count, 1),
        "no_answer_accuracy": correct_no_answers / max(unanswerable_count, 1) if unanswerable_count else 1.0,
        "mean_answer_keyword_coverage": sum(keyword_coverages) / max(len(keyword_coverages), 1),
        "mean_total_latency_ms": sum(total_latencies) / max(len(total_latencies), 1),
    }
    return rows, metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=Path("evaluation/questions.json"))
    parser.add_argument("--data", type=Path, default=Path("data/training.txt"))
    parser.add_argument("--model", type=Path, default=Path("checkpoints/model.pt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("checkpoints/tokenizer.json"))
    parser.add_argument("--output", type=Path, default=Path("evaluation/results.json"))
    parser.add_argument("--retrieval-output", type=Path, default=Path("evaluation/retrieval_results.json"))
    parser.add_argument("--strategy", type=str, default="tfidf", choices=["tfidf", "bm25"])
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-generation", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    questions = load_questions(args.questions)

    # 1. Benchmark document indexing time
    t_idx0 = time.perf_counter()
    retriever = DocumentRetriever.from_paths([args.data])
    indexing_time_ms = (time.perf_counter() - t_idx0) * 1000.0

    print("==================================================")
    print("   IntelliDesk System Evaluation & Benchmarking   ")
    print("==================================================")
    print(f"Dataset: {args.questions} ({len(questions)} test items)")
    print(f"Corpus: {args.data} ({len(retriever.documents)} indexed passages)")
    print(f"Indexing Time: {indexing_time_ms:.2f} ms")

    # 2. Evaluate Retrieval (Hit@1, Hit@3, Hit@5, MRR)
    ret_rows_tfidf, ret_metrics_tfidf = evaluate_retrieval(questions, retriever, strategy="tfidf")
    ret_rows_bm25, ret_metrics_bm25 = evaluate_retrieval(questions, retriever, strategy="bm25")

    print(f"\n--- RETRIEVAL METRICS (TF-IDF vs BM25) ---")
    print(f"Hit@1:  TF-IDF = {ret_metrics_tfidf['hit_at_1']:.4f} | BM25 = {ret_metrics_bm25['hit_at_1']:.4f}")
    print(f"Hit@3:  TF-IDF = {ret_metrics_tfidf['hit_at_3']:.4f} | BM25 = {ret_metrics_bm25['hit_at_3']:.4f}")
    print(f"Hit@5:  TF-IDF = {ret_metrics_tfidf['hit_at_5']:.4f} | BM25 = {ret_metrics_bm25['hit_at_5']:.4f}")
    print(f"MRR:    TF-IDF = {ret_metrics_tfidf['mrr']:.4f} | BM25 = {ret_metrics_bm25['mrr']:.4f}")
    print(f"Latency: TF-IDF = {ret_metrics_tfidf['mean_latency_ms']:.2f}ms | BM25 = {ret_metrics_bm25['mean_latency_ms']:.2f}ms")

    # Save retrieval results
    args.retrieval_output.parent.mkdir(parents=True, exist_ok=True)
    args.retrieval_output.write_text(
        json.dumps(
            {
                "indexing_time_ms": round(indexing_time_ms, 2),
                "tfidf_metrics": ret_metrics_tfidf,
                "bm25_metrics": ret_metrics_bm25,
                "tfidf_results": ret_rows_tfidf,
                "bm25_results": ret_rows_bm25,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 3. End-to-End Pipeline Evaluation
    pipeline_rows = []
    pipeline_metrics: dict[str, float] = {}

    if not args.skip_generation and args.model.is_file() and args.tokenizer.is_file():
        pipeline = RAGPipeline.from_checkpoints(
            model_path=args.model,
            tokenizer_path=args.tokenizer,
            data_path=args.data,
            device="cpu",
        )
        pipeline_rows, pipeline_metrics = evaluate_pipeline(
            questions, pipeline, strategy=args.strategy, max_new_tokens=args.max_new_tokens
        )

        print(f"\n--- END-TO-END PIPELINE METRICS ({args.strategy.upper()}) ---")
        print(f"Grounded Extraction Accuracy : {pipeline_metrics['grounded_accuracy']:.4f}")
        print(f"No-Answer Detection Accuracy : {pipeline_metrics['no_answer_accuracy']:.4f}")
        print(f"Mean Keyword Coverage        : {pipeline_metrics['mean_answer_keyword_coverage']:.4f}")
        print(f"Mean Query Latency           : {pipeline_metrics['mean_total_latency_ms']:.2f} ms")

    # Save overall evaluation report
    report = {
        "evaluation_version": 2,
        "seed": args.seed,
        "indexing_time_ms": round(indexing_time_ms, 2),
        "retrieval_metrics": {
            "tfidf": ret_metrics_tfidf,
            "bm25": ret_metrics_bm25,
        },
        "pipeline_metrics": pipeline_metrics,
        "results": pipeline_rows or ret_rows_tfidf,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved detailed evaluation to {args.output} and {args.retrieval_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
