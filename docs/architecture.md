# IntelliDesk System Architecture

**IntelliDesk** is an offline, privacy-first Retrieval-Augmented Generation (RAG) assistant powered by a custom-built, decoder-only Transformer Language Model implemented from scratch in PyTorch.

---

## 1. High-Level System Architecture

The following diagram illustrates the decoupled layers of the IntelliDesk application:

```mermaid
graph TD
    subgraph Client["Presentation Layer (Client)"]
        UI["React 18 + Vite + Tailwind Web App<br/>(Dashboard, Document Library, AI Chat, Model Info, Settings)"]
    end

    subgraph BackendLayer["Application Layer (FastAPI)"]
        API["FastAPI REST API Server<br/>(backend/app.py)"]
        DocStore["DocumentStore & Index Registry<br/>(backend/document_store.py)"]
        ConvStore["ConversationStore<br/>(backend/conversation_store.py)"]
    end

    subgraph EngineLayer["Core Offline Engine (src/)"]
        Parser["Document & Code Loaders<br/>(PDF, TXT, Multi-Language Code)"]
        Retriever["Hybrid Document Retriever<br/>(TF-IDF Cosine & Okapi BM25)"]
        RAG["RAG Pipeline<br/>(Dual Answering: Grounded Extractive + Generative)"]
        Model["Custom TransformerLM<br/>(Pre-LN, Causal MHA, Weight Tying)"]
        Tokenizer["Character / BPE Tokenizer"]
    end

    subgraph StorageLayer["Local Storage (Air-Gapped)"]
        DiskDocs["documents/<br/>(Local Files & index.json)"]
        Ckpts["checkpoints/<br/>(model.pt & tokenizer.json)"]
        Corpus["data/<br/>(training.txt)"]
    end

    UI <-->|HTTP / REST JSON| API
    API --> DocStore
    API --> ConvStore
    API --> RAG
    DocStore --> Parser
    DocStore --> Retriever
    DocStore <--> DiskDocs
    ConvStore <--> DiskDocs
    RAG --> Retriever
    RAG --> Model
    RAG --> Tokenizer
    Model <--> Ckpts
    Tokenizer <--> Ckpts
    Parser <--> Corpus
```

---

## 2. Custom Transformer Neural Network Architecture

The neural model is a custom decoder-only autoregressive language model implemented in `src/model/transformer.py`.

```mermaid
graph TD
    InputTokens["Input Token Indices (B, S)"] --> TokEmb["Token Embedding Layer<br/>W_E in R^(vocab x d_model)"]
    InputTokens --> PosEmb["Learned Positional Embedding<br/>W_pos in R^(max_seq_len x d_model)"]
    TokEmb & PosEmb --> SumEmb["Elementwise Sum + Dropout"]
    SumEmb --> Block0["Transformer Block 1 (Pre-LN)"]
    Block0 --> Block1["Transformer Block 2 (Pre-LN)"]
    Block1 --> BlockN["Transformer Block N (Pre-LN)"]
    BlockN --> FinalLN["Final LayerNorm (d_model)"]
    FinalLN --> LMHead["LM Head Projection<br/>(Weight-Tied with Token Embedding)"]
    LMHead --> Logits["Vocabulary Logits (B, S, vocab_size)"]
    Logits --> Softmax["Softmax & Sampling / Greedy Argmax"]
    Softmax --> NextToken["Next Token ID"]

    subgraph TransformerBlockDetails["Transformer Decoder Block Internals"]
        BlockIn["Block Input x"] --> LN1["LayerNorm 1"]
        LN1 --> MHA["Causal Multi-Head Self-Attention<br/>(Scaled Dot-Product + Causal Mask)"]
        MHA --> Drop1["Dropout"]
        BlockIn & Drop1 --> Res1["Residual Add (+)"]
        Res1 --> LN2["LayerNorm 2"]
        LN2 --> FFN["Position-Wise FeedForward<br/>(Linear -> GELU -> Linear -> Dropout)"]
        Res1 & FFN --> Res2["Residual Add (+) -> Block Output"]
    end
```

### Key Architectural Characteristics
1. **Pre-Layer Normalization (Pre-LN)**: Normalization is applied prior to self-attention and feedforward layers, preserving an identity residual highway from step 0.
2. **Causal Masking**: Upper-triangular mask with $-\infty$ ensures position $i$ attends only to positions $j \le i$.
3. **Weight Tying (Press & Wolf, 2017)**: The input token embedding matrix and the output projection matrix share identical physical memory pointers (`emb_weight.data_ptr() == lm_weight.data_ptr()`).
4. **Decoupled Weight Decay (AdamW)**: 2D linear weight matrices receive weight decay regularization ($0.01$); 1D biases and LayerNorm parameters are exempt.

---

## 3. RAG Ingestion & Dual Answering Pipeline

IntelliDesk enforces strict factual grounding through two complementary answering modes:

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Web as React Web UI
    participant API as FastAPI Backend
    participant Store as DocumentStore
    participant Retriever as Hybrid Retriever
    participant RAG as RAG Pipeline
    participant Model as Custom Transformer

    User->>Web: Submits Query ("What is causal masking?")
    Web->>API: POST /api/ask { query, mode: "both", strategy: "bm25" }
    API->>Store: Get active retriever
    API->>RAG: answer_query(query, mode="both")
    RAG->>Retriever: retrieve_with_metadata(query, top_k=3)
    Retriever-->>RAG: Ranked passages with similarity scores & metadata

    alt Mode 1: Grounded Extractive Answering
        RAG->>RAG: Extract best-matching sentences with query overlap
        RAG->>RAG: Validate relevance score >= threshold (0.05)
        alt Sufficient Evidence Found
            RAG->>RAG: Format exact citation (file, page, line)
        else No Evidence
            RAG->>RAG: Return honest no-answer message
        end
    end

    alt Mode 2: Custom Transformer Generative Answering
        RAG->>RAG: Fit context + query within max_seq_len (64 tokens)
        RAG->>Model: generate(prompt_ids, max_new_tokens=40, temp=0.7)
        Model-->>RAG: Autoregressive token sequence
        RAG->>RAG: Attach experimental disclaimer banner
    end

    RAG-->>API: AskResponse (Grounded Answer + Citations + Generated Output)
    API-->>Web: JSON payload
    Web-->>User: Displays Verified Grounded Card and Experimental Card
```

---

## 4. Multi-Language Code Intelligence

```mermaid
graph LR
    SourceFile["Source Code File<br/>(.py, .java, .cpp, .c, .js, .ts)"] --> CodeParser["CodeParser (src/data/code_parser.py)"]
    CodeParser --> AST["AST Analysis (Python)<br/>or Regex Symbol Matching (Java/C++/JS/TS)"]
    AST --> Symbols["Extract Classes, Functions, Signatures, Docstrings"]
    Symbols --> ChunkBuilder["Structural Chunk Builder<br/>(Bound to Class / Function limits)"]
    ChunkBuilder --> DocChunks["DocumentChunk with Source, Line #, and Summary"]
    DocChunks --> InvertedIndex["Retriever Index (TF-IDF / BM25)"]
```

---

## 5. Offline and Privacy Guarantee

1. **Zero External API Calls**: IntelliDesk does not import or call OpenAI, Gemini, Claude, or any remote service.
2. **Local Storage**: All files are stored in `documents/` inside the workspace; indices are saved in `documents/index.json`.
3. **Local Compute**: PyTorch executes exclusively on local CPU or local CUDA GPU.
