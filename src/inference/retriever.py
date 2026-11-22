import math
import re
from pathlib import Path
from typing import Literal

from src.data.document_loader import load_documents


STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does",
    "doesn't", "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had",
    "hadn't", "has", "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her",
    "here", "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd",
    "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself",
    "let's", "me", "more", "most", "mustn't", "my", "myself", "no", "nor", "not", "of", "off",
    "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over",
    "own", "same", "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so",
    "some", "such", "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're", "they've",
    "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "wasn't",
    "we", "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when",
    "when's", "where", "where's", "which", "while", "who", "who's", "whom", "why", "why's",
    "with", "won't", "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your",
    "yours", "yourself", "yourselves"
}


class DocumentRetriever:
    """
    Hybrid Document Retriever with TF-IDF Cosine Similarity and Okapi BM25 Ranking for Offline RAG.

    Academic / Viva Reference:
    - What it does: Indexes unstructured document passages into vector spaces and inverted indices,
      retrieving the most semantically and lexically relevant passages for an input query.
    - Retrieval Algorithms:
      1. TF-IDF + Cosine Similarity: Sparse vector-space retrieval with smoothed IDF weighting.
      2. Okapi BM25: Probabilistic relevance ranking with document length normalization (k1=1.5, b=0.75).
    - Features:
      - Configurable retrieval strategy ('tfidf' or 'bm25').
      - Stop words handling and punctuation normalization.
      - Unknown vocabulary robustness.
      - Minimum relevance thresholding (avoids returning noise).
      - Passage deduplication.
    """

    def __init__(
        self,
        documents: list[str] | None = None,
        default_strategy: Literal["tfidf", "bm25"] = "tfidf",
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ):
        self.documents: list[str] = []
        self.vocabulary: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.bm25_idf: dict[str, float] = {}
        self.doc_vectors: list[dict[str, float]] = []
        self.doc_norms: list[float] = []
        self.doc_term_freqs: list[dict[str, int]] = []
        self.doc_lengths: list[int] = []
        self.avg_doc_len: float = 0.0
        self.source_metadata: list[dict[str, object]] = []
        self.default_strategy = default_strategy
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b

        if documents:
            self.index_documents(documents)

    def _tokenize(self, text: str, filter_stopwords: bool = False) -> list[str]:
        """Convert text into normalized lowercase alphanumeric tokens."""
        tokens = re.findall(r"\b[a-zA-Z0-9_-]+\b", text.lower())
        if filter_stopwords:
            tokens = [t for t in tokens if t not in STOP_WORDS]
        return tokens

    def index_documents(
        self,
        documents: list[str],
        metadata: list[dict[str, object]] | None = None,
    ) -> None:
        """
        Build TF-IDF and BM25 inverted indices from document passages.

        Args:
            documents: List of text passages or document chunks.
            metadata: Optional list of metadata dicts corresponding to passages.
        """
        indexed_pairs = [
            (doc.strip(), metadata[index] if metadata and index < len(metadata) else {})
            for index, doc in enumerate(documents)
            if doc.strip()
        ]
        self.documents = [doc for doc, _ in indexed_pairs]
        self.source_metadata = [source for _, source in indexed_pairs]
        num_docs = len(self.documents)
        if num_docs == 0:
            self.vocabulary = {}
            self.idf = {}
            self.bm25_idf = {}
            self.doc_vectors = []
            self.doc_norms = []
            self.doc_term_freqs = []
            self.doc_lengths = []
            self.avg_doc_len = 0.0
            return

        # 1. Tokenize all documents and track document frequencies (DF)
        doc_tokens = [self._tokenize(doc) for doc in self.documents]
        self.doc_lengths = [len(tokens) for tokens in doc_tokens]
        self.avg_doc_len = sum(self.doc_lengths) / max(num_docs, 1)

        doc_freqs: dict[str, int] = {}
        vocab_set = set()

        for tokens in doc_tokens:
            unique_tokens = set(tokens)
            vocab_set.update(unique_tokens)
            for token in unique_tokens:
                doc_freqs[token] = doc_freqs.get(token, 0) + 1

        self.vocabulary = {term: idx for idx, term in enumerate(sorted(vocab_set))}

        # 2. Smooth IDF for TF-IDF: ln((1 + N) / (1 + DF)) + 1
        self.idf = {
            term: math.log((1 + num_docs) / (1 + doc_freqs[term])) + 1.0
            for term in self.vocabulary
        }

        # BM25 IDF: ln((N - DF + 0.5) / (DF + 0.5) + 1)
        self.bm25_idf = {
            term: math.log((num_docs - doc_freqs[term] + 0.5) / (doc_freqs[term] + 0.5) + 1.0)
            for term in self.vocabulary
        }

        # 3. Compute TF-IDF vectors, norms, and term counts
        self.doc_vectors = []
        self.doc_norms = []
        self.doc_term_freqs = []

        for tokens in doc_tokens:
            if not tokens:
                self.doc_vectors.append({})
                self.doc_norms.append(0.0)
                self.doc_term_freqs.append({})
                continue

            tf_counts: dict[str, int] = {}
            for token in tokens:
                tf_counts[token] = tf_counts.get(token, 0) + 1

            self.doc_term_freqs.append(tf_counts)

            total_tokens = len(tokens)
            vec: dict[str, float] = {}
            sq_sum = 0.0

            for token, count in tf_counts.items():
                if token in self.idf:
                    weight = (count / total_tokens) * self.idf[token]
                    vec[token] = weight
                    sq_sum += weight * weight

            norm = math.sqrt(sq_sum)
            self.doc_vectors.append(vec)
            self.doc_norms.append(norm)

    @classmethod
    def from_file(cls, filepath: str | Path) -> "DocumentRetriever":
        """Load text file, split into non-empty line chunks, and index."""
        with open(filepath, "r", encoding="utf-8") as file:
            lines_with_numbers = [
                (line.strip(), line_number)
                for line_number, line in enumerate(file, start=1)
                if line.strip()
            ]
        instance = cls()
        instance.index_documents(
            [line for line, _ in lines_with_numbers],
            metadata=[
                {"source": str(Path(filepath).resolve()), "line_number": line_number}
                for _, line_number in lines_with_numbers
            ],
        )
        return instance

    @classmethod
    def from_paths(
        cls,
        paths: list[str | Path],
        chunk_size: int = 700,
        overlap: int = 100,
    ) -> "DocumentRetriever":
        """Load PDF/TXT files or directories, chunk them, and preserve source metadata."""
        chunks = load_documents(paths, chunk_size=chunk_size, overlap=overlap)
        instance = cls()
        instance.index_documents(
            [chunk.text for chunk in chunks],
            metadata=[
                {
                    "source": chunk.source,
                    "page_number": chunk.page_number,
                    "line_number": chunk.line_number,
                    "chunk_index": chunk.chunk_index,
                }
                for chunk in chunks
            ],
        )
        return instance

    def _retrieve_tfidf(
        self, query_tokens: list[str]
    ) -> list[tuple[int, float]]:
        """Compute TF-IDF Cosine Similarity for query tokens against all documents."""
        q_counts: dict[str, int] = {}
        for token in query_tokens:
            q_counts[token] = q_counts.get(token, 0) + 1

        total_q = len(query_tokens)
        q_vec: dict[str, float] = {}
        q_sq_sum = 0.0

        for token, count in q_counts.items():
            if token in self.idf:
                weight = (count / total_q) * self.idf[token]
                q_vec[token] = weight
                q_sq_sum += weight * weight

        q_norm = math.sqrt(q_sq_sum)
        if q_norm == 0.0:
            return [(i, 0.0) for i in range(len(self.documents))]

        scores: list[tuple[int, float]] = []
        for idx, (doc_vec, doc_norm) in enumerate(zip(self.doc_vectors, self.doc_norms)):
            if doc_norm == 0.0:
                scores.append((idx, 0.0))
                continue

            dot_product = sum(
                weight * doc_vec.get(token, 0.0)
                for token, weight in q_vec.items()
            )
            cosine_sim = dot_product / (q_norm * doc_norm)
            scores.append((idx, float(cosine_sim)))

        return scores

    def _retrieve_bm25(
        self, query_tokens: list[str]
    ) -> list[tuple[int, float]]:
        """Compute Okapi BM25 scores for query tokens against all documents."""
        if not self.documents:
            return []

        scores: list[tuple[int, float]] = []
        k1 = self.bm25_k1
        b = self.bm25_b
        avgdl = max(self.avg_doc_len, 1.0)

        for idx, (tf_dict, doc_len) in enumerate(zip(self.doc_term_freqs, self.doc_lengths)):
            doc_score = 0.0
            len_norm = 1.0 - b + b * (doc_len / avgdl)

            for token in set(query_tokens):
                if token in tf_dict and token in self.bm25_idf:
                    tf = tf_dict[token]
                    idf = self.bm25_idf[token]
                    num = tf * (k1 + 1.0)
                    denom = tf + k1 * len_norm
                    doc_score += idf * (num / denom)

            scores.append((idx, float(doc_score)))

        return scores

    def retrieve(
        self,
        query: str,
        top_k: int = 2,
        strategy: Literal["tfidf", "bm25"] | None = None,
        min_score: float = 0.0,
        filter_stopwords: bool = False,
        deduplicate: bool = True,
    ) -> list[tuple[str, float]]:
        """
        Search document collection for passages with highest relevance to query.

        Args:
            query: User search query string.
            top_k: Number of highest-ranking passages to return.
            strategy: 'tfidf' or 'bm25' (defaults to instance default_strategy).
            min_score: Minimum relevance score required (passages below this are excluded).
            filter_stopwords: If True, filters out standard English stop words from query.
            deduplicate: If True, omits duplicate passages from top-k results.

        Returns:
            List of tuples: (document_passage, relevance_score).
        """
        if not self.documents:
            return []

        active_strategy = strategy or self.default_strategy
        query_tokens = self._tokenize(query, filter_stopwords=filter_stopwords)

        if not query_tokens:
            return [(self.documents[i], 0.0) for i in range(min(top_k, len(self.documents)))]

        if active_strategy == "bm25":
            indexed_scores = self._retrieve_bm25(query_tokens)
        else:
            indexed_scores = self._retrieve_tfidf(query_tokens)

        # Sort descending by score
        indexed_scores.sort(key=lambda item: item[1], reverse=True)

        results: list[tuple[str, float]] = []
        seen_texts: set[str] = set()

        for doc_idx, score in indexed_scores:
            if min_score > 0.0 and score < min_score:
                continue

            doc_text = self.documents[doc_idx]
            normalized_key = " ".join(doc_text.split()).lower()

            if deduplicate and normalized_key in seen_texts:
                continue

            seen_texts.add(normalized_key)
            results.append((doc_text, score))

            if len(results) >= top_k:
                break

        # If min_score was 0.0 and query matched nothing in vocabulary, return top_k zero-score docs
        if not results and min_score <= 0.0:
            return [(self.documents[i], 0.0) for i in range(min(top_k, len(self.documents)))]

        return results

    def retrieve_with_metadata(
        self,
        query: str,
        top_k: int = 2,
        strategy: Literal["tfidf", "bm25"] | None = None,
        min_score: float = 0.0,
        filter_stopwords: bool = False,
        deduplicate: bool = True,
    ) -> list[dict[str, object]]:
        """Retrieve passages along with scores and source/page/chunk metadata."""
        ranked = self.retrieve(
            query,
            top_k=top_k,
            strategy=strategy,
            min_score=min_score,
            filter_stopwords=filter_stopwords,
            deduplicate=deduplicate,
        )
        results: list[dict[str, object]] = []
        used_indices: set[int] = set()

        for passage, score in ranked:
            index = next(
                (
                    i for i, doc in enumerate(self.documents)
                    if i not in used_indices and doc == passage
                ),
                None,
            )
            if index is not None:
                used_indices.add(index)
            metadata = (
                self.source_metadata[index]
                if index is not None and index < len(self.source_metadata)
                else {}
            )
            results.append({"text": passage, "score": score, "metadata": metadata})

        return results
