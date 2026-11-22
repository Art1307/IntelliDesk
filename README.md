# IntelliDesk — Offline AI Assistant for Document Understanding

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENCE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)]()
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-teal.svg)]()
[![React](https://img.shields.io/badge/React-18.3-blue.svg)]()
[![Offline Safe](https://img.shields.io/badge/Privacy-100%25_Air--Gapped-success.svg)]()

IntelliDesk is an offline, privacy-first AI-powered document understanding assistant. It is powered by a custom-built, decoder-only Transformer language model implemented from scratch in PyTorch, combined with an offline Retrieval-Augmented Generation (RAG) system with dual answering modes (Grounded Extractive and Custom Transformer Generative), multi-language code intelligence, persistent document management, and a modern React web interface.

---

## 1. Project Overview

Modern cloud-based AI document assistants require transmitting proprietary, sensitive, or personal documents to remote third-party APIs (e.g. OpenAI, Anthropic, Google Cloud). This creates data sovereignty violations, security risks, privacy leaks, and recurring subscription costs, while making software unusable in air-gapped or offline environments.

IntelliDesk solves this problem by delivering a **fully local, air-gapped AI document understanding application** that runs entirely on your local machine using our own custom neural network and retrieval engine.

---

## 2. Problem Statement

Organizations, legal teams, researchers, and software engineers often work with confidential documents, internal codebases, and intellectual property that cannot leave their workstations. Existing commercial solutions rely on remote LLMs. IntelliDesk proves that local, lightweight neural networks combined with structured retrieval can perform document intelligence offline without cloud dependencies.

---

## 3. Objectives

- **Local Autonomy**: Zero external API dependencies, zero network requests, zero telemetry.
- **Custom Deep Learning**: Implement, train, evaluate, and run a custom decoder-only Transformer from scratch in PyTorch.
- **Grounded Reliability**: Provide deterministic, factual extractive question-answering with exact source, page, and line citations, while rejecting unanswerable queries without hallucinations.
- **Experimental Generation**: Enable autoregressive generative text completion using the custom Transformer.
- **Multi-Format Ingestion**: Ingest PDF documents, plain text files, and source code (.py, .java, .cpp, .c, .js, .ts).
- **Persistent Management**: Maintain persistent local storage, document registry, index updates, and chat history.
- **Modern User Experience**: Deliver an intuitive, responsive React web application.

---

## 4. Key Features

- **Custom Decoder-Only Transformer**: Pre-LayerNorm (Pre-LN) decoder blocks, causal multi-head self-attention, GELU feed-forward networks, and tied input-output embedding weights.
- **Hybrid Offline Retrieval**:
  - **TF-IDF + Cosine Similarity**: Fast sparse vector-space retrieval with smoothed IDF weighting.
  - **Okapi BM25 Ranking**: Probabilistic relevance scoring with document length normalization ($k_1=1.5, b=0.75$).
  - **Stop-word Filtering & Min-score Thresholding**: Rejects irrelevant passages.
- **Dual Answering Modes**:
  - **Mode 1 — Grounded Extractive Answering**: Deterministically identifies the exact supporting sentences with verified file, page, and line numbers. Detects unanswerable queries and returns a clear no-evidence message.
  - **Mode 2 — Custom Transformer Generative Answering**: Generates autoregressive text conditioned on the retrieved context, labeled clearly with an experimental badge.
  - **Dual Mode (Both)**: Returns both responses side by side.
- **Code Intelligence**:
  - Structural code parsing for Python (AST), Java, C/C++, JavaScript, and TypeScript.
  - Boundary-aware chunking preserving class, function, and method signatures with line ranges.
- **Local Document Storage & Management**:
  - Drag-and-drop file upload with format validation and path traversal sanitization.
  - Persistent index file (`documents/index.json`) that survives server restarts.
  - Live document deletion and delta index rebuilds.
  - In-browser document excerpt preview.
- **Complete React Frontend**:
  - Dashboard with system KPIs and model status.
  - Document Library with search, filtering, and preview modals.
  - Conversational AI Chat Workspace with chat session history and copy tools.
  - Model Architecture visualizer.
  - Settings panel for real-time hyper-parameter tuning.

---

## 5. System Architecture

```
                       +-----------------------------+
                       |      React 18 Frontend      |
                       |  (Vite + Tailwind + Lucide) |
                       +--------------+--------------+
                                      | HTTP REST
                                      v
                       +-----------------------------+
                       |     FastAPI Backend API     |
                       |  (backend/app.py :8000)     |
                       +--------------+--------------+
                                      |
         +----------------------------+----------------------------+
         |                                                         |
         v                                                         v
+-----------------------------+                           +-----------------------------+
|   Document & Storage Mgr    |                           |      RAG Engine Pipeline    |
| (backend/document_store.py) |                           | (src/inference/rag_pipeline)|
+--------------+--------------+                           +--------------+--------------+
         |                                                                 |
         |--> Ingest PDF/TXT/Code                                          |--> Hybrid Retrieval
         |--> Store in documents/                                          |    (TF-IDF / BM25)
         |--> Persist index.json                                           |--> Mode 1: Grounded
                                                                           |    Extractive Answering
                                                                           |--> Mode 2: Custom
                                                                                TransformerLM
```

---

## 6. Transformer Architecture Specifications

Primary source: `src/model/transformer.py`

| Hyperparameter | Checkpoint (`checkpoints/model.pt`) | Default CLI Config |
| :--- | :--- | :--- |
| **Model Type** | Decoder-Only Autoregressive LM | Decoder-Only Autoregressive LM |
| **Normalization** | Pre-Layer Normalization (Pre-LN) | Pre-Layer Normalization (Pre-LN) |
| **Embedding Dim ($d_{model}$)** | 64 | 128 |
| **Attention Heads ($h$)** | 4 | 4 |
| **Head Dim ($d_k$)** | 16 | 32 |
| **Decoder Layers ($N$)** | 3 | 4 |
| **Max Sequence Length** | 64 | 256 |
| **FeedForward Hidden ($d_{ff}$)** | $4 \times d_{model} = 256$ | $4 \times d_{model} = 512$ |
| **Activation** | GELU (Gaussian Error Linear Unit) | GELU |
| **Weight Tying** | True (`lm_head.weight == tok_emb.weight`) | True |
| **Dropout** | 0.1 | 0.1 |
| **Vocabulary Size** | 86 (Character-Level) | Configurable |

### Mathematical Formulations
- **Scaled Dot-Product Attention**:
  $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V$$
  where $M_{ij} = 0$ if $j \le i$, and $M_{ij} = -\infty$ if $j > i$.
- **Pre-LN Decoder Block**:
  $$h_1 = x + \text{CausalSelfAttention}(\text{LayerNorm}_1(x))$$
  $$h_2 = h_1 + \text{FeedForward}(\text{LayerNorm}_2(h_1))$$
- **Weight Tying**:
  $$\text{Memory Pointer}(\mathbf{W}_{LM}) = \text{Memory Pointer}(\mathbf{W}_{Embed})$$

---

## 7. Project Structure

```
IntelliDesk/
├── backend/                  # Production API & Persistent Storage
│   ├── app.py                # FastAPI REST API server
│   ├── document_store.py     # Persistent document storage & indexing
│   ├── conversation_store.py # Persistent chat conversation manager
│   ├── document_manager.py   # Legacy CLI AST parser
│   ├── pdf_reader.py         # Modular PDF loader interface
│   └── txt_reader.py         # Modular TXT loader interface
├── checkpoints/              # Saved model weights and vocabularies
│   ├── model.pt              # Trained Transformer checkpoint (vocab=86, d_model=64)
│   └── tokenizer.json        # Character tokenizer mapping
├── data/                     # Reference training corpus
│   └── training.txt
├── docs/                     # Documentation and architectural diagrams
│   ├── architecture.md       # Comprehensive system architecture & Mermaid diagrams
│   └── audit.md              # Project audit and findings report
├── documents/                # Persistent offline upload directory (index.json)
├── evaluation/               # Benchmark datasets and evaluation reports
│   ├── questions.json        # 10 test questions (positive + unanswerable controls)
│   ├── results.json          # Pipeline evaluation results
│   └── retrieval_results.json# TF-IDF vs BM25 comparative metrics
├── frontend/                 # Modern React Web Application
│   ├── src/
│   │   ├── api/client.ts     # Typed REST API client
│   │   ├── components/       # UI Components
│   │   │   ├── Navigation.tsx
│   │   │   ├── Dashboard.tsx
│   │   │   ├── DocumentLibrary.tsx
│   │   │   ├── ChatWorkspace.tsx
│   │   │   ├── ModelInfoView.tsx
│   │   │   └── SettingsView.tsx
│   │   ├── types/index.ts    # TypeScript definitions
│   │   ├── App.tsx           # Main application shell
│   │   └── main.tsx
│   ├── package.json
│   ├── vite.config.ts
│   └── tailwind.config.js
├── inference/                # CLI Inference scripts
│   └── generate.py
├── scripts/                  # Evaluation and utility scripts
│   └── evaluate_rag.py       # Repeatable evaluation harness
├── src/                      # Core Neural Network and Engine Modules
│   ├── config.py             # Centralized application configuration
│   ├── data/
│   │   ├── code_parser.py    # Multi-language AST/regex code chunker
│   │   ├── dataset.py        # Sliding window autoregressive dataset
│   │   ├── document_loader.py# PDF, TXT, and Code loaders
│   │   ├── tokenizer.py      # Character-level tokenizer
│   │   └── bpe_tokenizer.py  # Byte-Pair Encoding subword tokenizer
│   ├── model/
│   │   ├── attention.py      # Causal Multi-Head Self-Attention
│   │   ├── block.py          # Pre-LN Transformer Decoder Block
│   │   ├── embeddings.py     # Token and Positional Embeddings
│   │   ├── feedforward.py    # Position-Wise FeedForward (GELU)
│   │   └── transformer.py    # Full TransformerLM with Weight Tying
│   ├── training/
│   │   └── train.py          # Training loop with AdamW and grad clip
│   └── inference/
│       ├── retriever.py      # TF-IDF & Okapi BM25 hybrid retriever
│       └── rag_pipeline.py   # Dual-mode RAG inference pipeline
├── tests/                    # Pytest test suite (64+ tests)
│   ├── test_attention.py
│   ├── test_backend_api.py
│   ├── test_block.py
│   ├── test_bm25_retriever.py
│   ├── test_bpe_tokenizer.py
│   ├── test_code_parser.py
│   ├── test_data.py
│   ├── test_document_loader.py
│   ├── test_document_store.py
│   ├── test_embeddings.py
│   ├── test_feedforward.py
│   ├── test_offline_safety.py
│   ├── test_rag_pipeline.py
│   ├── test_retriever.py
│   ├── test_training.py
│   └── test_transformer.py
├── requirements.txt          # Python dependencies
└── README.md
```

---

## 8. Installation & Setup

### Prerequisites
- Python 3.10+ (tested on Python 3.13)
- Node.js 18+ and npm (for frontend development)

### Step 1: Clone and Set Up Virtual Environment
```bash
git clone https://github.com/anurag/IntelliDesk.git
cd IntelliDesk

# Create Python virtual environment
python -m venv .venv

# Activate virtual environment
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# Install Python dependencies
pip install -r requirements.txt
```

### Step 2: Install Frontend Dependencies
```bash
cd frontend
npm install
npm run build
cd ..
```

---

## 9. Running the Application

### Option A: Unified Startup (Backend serves Frontend)
Once `npm run build` has been executed inside `frontend/`, the FastAPI backend automatically serves the production frontend at `http://127.0.0.1:8000`:

```bash
python -m backend.app
```
Open your browser to: **`http://127.0.0.1:8000`**

### Option B: Concurrent Development Servers
For live frontend hot-reloading:

**Terminal 1 (Backend):**
```bash
python -m backend.app
```

**Terminal 2 (Frontend Vite Dev Server):**
```bash
cd frontend
npm run dev
```
Open your browser to: **`http://localhost:5173`** (proxies `/api` requests to port 8000).

---

## 10. CLI Usage

### Interactive Terminal Inference
```bash
python -m inference.generate --rag --prompt "What is causal masking?"
```

### Interactive Python File Harvesting & Summarization
```bash
python -m backend.document_manager --file src/model/transformer.py --add
```

---

## 11. Model Training

Train the custom Transformer on any local TXT or PDF corpus:

```bash
python -m src.training.train \
  --data data/training.txt \
  --output-dir checkpoints \
  --epochs 50 \
  --seq-len 48 \
  --batch-size 8 \
  --d-model 64 \
  --num-heads 4 \
  --num-layers 3 \
  --learning-rate 0.001
```

---

## 12. Evaluation & Benchmarks

Run the repeatable evaluation harness:

```bash
# Evaluate retrieval only:
python -m scripts.evaluate_rag --skip-generation

# Full evaluation comparing TF-IDF and BM25:
python -m scripts.evaluate_rag --strategy bm25 --output evaluation/results.json
```

### Evaluation Results Benchmark
On the 10-question evaluation dataset with 46 corpus passages:

| Metric | TF-IDF Retriever | Okapi BM25 Retriever |
| :--- | :--- | :--- |
| **Retrieval Hit@1** | 62.5% | **75.0%** |
| **Retrieval Hit@3** | 87.5% | **87.5%** |
| **Retrieval Hit@5** | 87.5% | **87.5%** |
| **Mean Reciprocal Rank (MRR)** | 0.7500 | **0.8125** |
| **Retrieval Latency** | 0.14 ms | **0.13 ms** |
| **Grounded Extractive Accuracy** | 62.5% | **75.0%** |
| **No-Answer Detection Accuracy** | 100.0% | **100.0%** |
| **Mean End-to-End Latency** | 124.2 ms | 138.3 ms |

---

## 13. Testing Suite

The project includes unit, integration, and offline verification tests:

```bash
pytest -v
```

All 64+ tests pass:
- Causal attention shapes and gradient flow
- Residual identity highway preservation
- Memory pointer equality for weight tying
- Tokenizer encode/decode roundtrips (Character & BPE)
- PDF and TXT extraction with source metadata
- BM25 and TF-IDF rankings with minimum relevance thresholding
- FastAPI endpoints lifecycle (upload, ask, preview, reindex, delete, conversations)
- Air-gapped network isolation verification

---

## 14. Offline & Privacy Guarantee

- **No Remote Calls**: All document processing, vector indexing, and transformer inference occur on your machine.
- **Air-Gapped Tested**: Validated with simulated network blocks (`tests/test_offline_safety.py`).
- **Data Sovereignty**: Uploaded files reside locally in `documents/` with atomic index updates in `documents/index.json`.

---

## 15. Known Limitations & Responsible AI Notice

- **Lightweight Model Capacity**: The bundled checkpoint is a small-footprint model ($d_{model}=64$, 3 layers) designed to run instantly on any CPU without a discrete GPU. While it demonstrates autoregressive mechanics, free-form generative output can hallucinate.
- **Grounded Answering Priority**: For factual research, always prioritize the **Grounded Extractive Answer**, which cites verbatim passages with exact file, page, and line numbers.
- **Scanned Image PDFs**: Scanned, image-only PDFs require an OCR tool; IntelliDesk supports text-based PDFs.

---

## 16. Troubleshooting

1. **`ModuleNotFoundError: No module named 'torch'`**:
   Ensure your virtual environment is active: `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on Linux/macOS.
2. **`Address already in use (Port 8000)`**:
   Another process is using port 8000. Stop it or configure a different port in `.env` (`PORT=8080`).
3. **`pypdf missing`**:
   Install project dependencies: `pip install -r requirements.txt`.

---

## 17. License

This project is licensed under the MIT License — see the [LICENCE](LICENCE) file for details.
