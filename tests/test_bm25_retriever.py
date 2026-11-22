"""Unit tests for BM25 retrieval and minimum relevance thresholding."""

from src.inference.retriever import DocumentRetriever


def test_bm25_retrieval_ranking():
    docs = [
        "Attention mechanisms in Transformer networks allow dynamic token interactions.",
        "Convolutional layers apply spatial filters over image matrices.",
        "BM25 probabilistic relevance model estimates query-document relevance.",
    ]
    retriever = DocumentRetriever(documents=docs, default_strategy="bm25")

    results = retriever.retrieve("probabilistic relevance BM25", top_k=1, strategy="bm25")
    assert len(results) == 1
    assert "BM25 probabilistic" in results[0][0]
    assert results[0][1] > 0.0


def test_retriever_min_score_thresholding():
    docs = [
        "Python is a general-purpose programming language.",
        "PyTorch provides tensor computation and deep neural networks.",
    ]
    retriever = DocumentRetriever(documents=docs)

    # Query matching nothing with high min_score should return empty list
    results = retriever.retrieve("galaxy telescope astronomy", top_k=2, min_score=0.1)
    assert len(results) == 0


def test_retriever_deduplication():
    docs = [
        "Offline document assistant ensures full data privacy.",
        "Offline document assistant ensures full data privacy.",  # Duplicate
        "Transformer decoder blocks use Pre-Layer Normalization.",
    ]
    retriever = DocumentRetriever(documents=docs)

    results = retriever.retrieve("offline privacy", top_k=3, deduplicate=True)
    texts = [r[0] for r in results]
    assert len(texts) == len(set(texts))
