export interface DocumentRecord {
  id: string;
  filename: string;
  file_type: string;
  file_size: number;
  uploaded_at: string;
  status: "indexed" | "error" | "empty";
  chunk_count: number;
  error_message?: string | null;
}

export interface DocumentListResponse {
  documents: DocumentRecord[];
  total_documents: number;
  total_indexed_chunks: number;
}

export interface Citation {
  source_file: string;
  source_path: string;
  page_number?: number | null;
  line_number?: number | null;
  chunk_index?: number | null;
  relevance_score: number;
}

export interface GroundedAnswer {
  text: string;
  found: boolean;
  confidence: number;
  citations: Citation[];
}

export interface AskResponse {
  query: string;
  mode: "both" | "grounded" | "generative";
  grounded_answer?: GroundedAnswer | null;
  generated_text?: string | null;
  experimental_note: string;
  sources: Array<{
    text: string;
    score: number;
    metadata: Record<string, any>;
  }>;
  conversation_id: string;
  prompt: string;
}

export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  offline: boolean;
  model_loaded: boolean;
  device: string;
  total_documents: number;
  total_indexed_chunks: number;
}

export interface ModelInfo {
  model_name: string;
  architecture: string;
  vocab_size: number;
  d_model: number;
  num_heads: number;
  num_layers: number;
  max_seq_len: number;
  tie_weights: boolean;
  checkpoint_path: string;
  tokenizer_type: string;
  device: string;
  status: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  mode?: "both" | "grounded" | "generative";
  grounded_answer?: GroundedAnswer | null;
  citations?: Citation[];
  timestamp: string;
}

export interface Conversation {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  messages: ChatMessage[];
}

export interface Settings {
  retrieval: {
    strategy: "tfidf" | "bm25";
    top_k: number;
    min_score_threshold: number;
    chunk_size: number;
    chunk_overlap: number;
  };
  generation: {
    temperature: number;
    max_new_tokens: number;
    top_k: number;
    top_p: number;
  };
  storage: {
    documents_dir: string;
    max_upload_size_bytes: number;
    allowed_extensions: string[];
  };
  device: string;
}
