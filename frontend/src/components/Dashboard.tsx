import React from "react";
import {
  FileText,
  HardDrive,
  Cpu,
  ArrowRight,
  Upload,
  MessageSquare,
  CheckCircle2,
  Clock,
  Sparkles,
  Shield,
} from "lucide-react";
import { DocumentRecord, HealthResponse } from "../types";

interface DashboardProps {
  health: HealthResponse | null;
  documents: DocumentRecord[];
  conversations: any[];
  onNavigate: (tab: string) => void;
  onOpenConversation: (id: string) => void;
}

export const Dashboard: React.FC<DashboardProps> = ({
  health,
  documents,
  conversations,
  onNavigate,
  onOpenConversation,
}) => {
  const totalChunks = documents.reduce((acc, d) => acc + (d.chunk_count || 0), 0);
  const activeDocs = documents.filter((d) => d.status === "indexed");

  return (
    <div className="p-8 space-y-8 max-w-7xl mx-auto">
      {/* Welcome Banner */}
      <div className="flex items-center justify-between border-b border-[#1f293d] pb-6">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-white">System Dashboard</h2>
          <p className="text-slate-400 text-sm mt-1">
            IntelliDesk Offline RAG & Custom Transformer Intelligence Workspace.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
            <Shield className="w-3.5 h-3.5" /> Air-Gapped / Privacy Guaranteed
          </span>
          <button
            onClick={() => onNavigate("chat")}
            className="flex items-center gap-2 px-4 py-2 bg-indigo-600 hover:bg-indigo-500 text-white rounded-lg text-sm font-medium transition shadow-lg shadow-indigo-500/20"
          >
            <MessageSquare className="w-4 h-4" /> Start AI Chat
          </button>
        </div>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <div className="bg-[#111827] border border-[#1f293d] rounded-xl p-5 space-y-2">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-xs font-medium">Uploaded Documents</span>
            <FileText className="w-4 h-4 text-indigo-400" />
          </div>
          <div className="text-2xl font-bold text-white">{documents.length}</div>
          <div className="text-xs text-emerald-400 font-medium">
            {activeDocs.length} indexed & searchable
          </div>
        </div>

        <div className="bg-[#111827] border border-[#1f293d] rounded-xl p-5 space-y-2">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-xs font-medium">Indexed Chunks</span>
            <HardDrive className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="text-2xl font-bold text-white">{totalChunks}</div>
          <div className="text-xs text-slate-400">Vector space searchable passages</div>
        </div>

        <div className="bg-[#111827] border border-[#1f293d] rounded-xl p-5 space-y-2">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-xs font-medium">Custom Transformer</span>
            <Cpu className="w-4 h-4 text-purple-400" />
          </div>
          <div className="text-2xl font-bold text-white">
            {health?.model_loaded ? "Loaded" : "Standby"}
          </div>
          <div className="text-xs text-purple-400 font-mono">
            Pre-LN Decoder-Only ({health?.device || "CPU"})
          </div>
        </div>

        <div className="bg-[#111827] border border-[#1f293d] rounded-xl p-5 space-y-2">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-xs font-medium">Active Conversations</span>
            <MessageSquare className="w-4 h-4 text-amber-400" />
          </div>
          <div className="text-2xl font-bold text-white">{conversations.length}</div>
          <div className="text-xs text-amber-400">Persistent local chat sessions</div>
        </div>
      </div>

      {/* Quick Action Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div
          onClick={() => onNavigate("documents")}
          className="bg-gradient-to-br from-[#111827] to-[#151e33] border border-[#1f293d] hover:border-indigo-500/40 rounded-xl p-5 cursor-pointer transition group"
        >
          <div className="flex items-center justify-between mb-3">
            <div className="w-10 h-10 rounded-lg bg-indigo-500/10 flex items-center justify-center text-indigo-400">
              <Upload className="w-5 h-5" />
            </div>
            <ArrowRight className="w-4 h-4 text-slate-500 group-hover:text-indigo-400 transition transform group-hover:translate-x-1" />
          </div>
          <h3 className="font-semibold text-white text-base">Upload & Index Documents</h3>
          <p className="text-xs text-slate-400 mt-1">
            Drag and drop PDF, TXT, or code files (.py, .java, .cpp, .js, .ts) for offline retrieval.
          </p>
        </div>

        <div
          onClick={() => onNavigate("chat")}
          className="bg-gradient-to-br from-[#111827] to-[#151e33] border border-[#1f293d] hover:border-emerald-500/40 rounded-xl p-5 cursor-pointer transition group"
        >
          <div className="flex items-center justify-between mb-3">
            <div className="w-10 h-10 rounded-lg bg-emerald-500/10 flex items-center justify-center text-emerald-400">
              <Sparkles className="w-5 h-5" />
            </div>
            <ArrowRight className="w-4 h-4 text-slate-500 group-hover:text-emerald-400 transition transform group-hover:translate-x-1" />
          </div>
          <h3 className="font-semibold text-white text-base">Grounded Q&A</h3>
          <p className="text-xs text-slate-400 mt-1">
            Query your indexed files with traceable citations, page numbers, and exact quotes.
          </p>
        </div>

        <div
          onClick={() => onNavigate("model")}
          className="bg-gradient-to-br from-[#111827] to-[#151e33] border border-[#1f293d] hover:border-purple-500/40 rounded-xl p-5 cursor-pointer transition group"
        >
          <div className="flex items-center justify-between mb-3">
            <div className="w-10 h-10 rounded-lg bg-purple-500/10 flex items-center justify-center text-purple-400">
              <Cpu className="w-5 h-5" />
            </div>
            <ArrowRight className="w-4 h-4 text-slate-500 group-hover:text-purple-400 transition transform group-hover:translate-x-1" />
          </div>
          <h3 className="font-semibold text-white text-base">Inspect Neural Network</h3>
          <p className="text-xs text-slate-400 mt-1">
            Explore the custom decoder-only Transformer weights, attention heads, and embeddings.
          </p>
        </div>
      </div>

      {/* Two-Column Detail Grids */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Recent Documents */}
        <div className="bg-[#111827] border border-[#1f293d] rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="font-semibold text-white text-sm flex items-center gap-2">
              <FileText className="w-4 h-4 text-indigo-400" /> Recent Documents
            </h3>
            <button
              onClick={() => onNavigate("documents")}
              className="text-xs text-indigo-400 hover:underline"
            >
              View all ({documents.length})
            </button>
          </div>

          {documents.length === 0 ? (
            <div className="py-8 text-center text-slate-500 text-sm">
              No documents uploaded yet. Upload a PDF, TXT, or code file to start.
            </div>
          ) : (
            <div className="space-y-2">
              {documents.slice(0, 5).map((doc) => (
                <div
                  key={doc.id}
                  className="flex items-center justify-between p-3 rounded-lg bg-[#0b0f17] border border-[#1f293d]/60 text-xs"
                >
                  <div className="flex items-center gap-3 overflow-hidden">
                    <span className="px-1.5 py-0.5 rounded uppercase font-mono font-bold text-[10px] bg-slate-800 text-slate-300">
                      {doc.file_type.replace(".", "")}
                    </span>
                    <span className="font-medium text-slate-200 truncate max-w-[200px]">
                      {doc.filename}
                    </span>
                  </div>
                  <div className="flex items-center gap-4 text-slate-400">
                    <span>{doc.chunk_count} chunks</span>
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10px] font-medium ${
                        doc.status === "indexed"
                          ? "bg-emerald-500/10 text-emerald-400 border border-emerald-500/20"
                          : "bg-red-500/10 text-red-400"
                      }`}
                    >
                      {doc.status}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Recent Conversations */}
        <div className="bg-[#111827] border border-[#1f293d] rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="font-semibold text-white text-sm flex items-center gap-2">
              <MessageSquare className="w-4 h-4 text-amber-400" /> Recent Chat Sessions
            </h3>
            <button
              onClick={() => onNavigate("chat")}
              className="text-xs text-indigo-400 hover:underline"
            >
              New chat
            </button>
          </div>

          {conversations.length === 0 ? (
            <div className="py-8 text-center text-slate-500 text-sm">
              No chat history yet. Ask a question to begin.
            </div>
          ) : (
            <div className="space-y-2">
              {conversations.slice(0, 5).map((conv) => (
                <div
                  key={conv.id}
                  onClick={() => {
                    onOpenConversation(conv.id);
                    onNavigate("chat");
                  }}
                  className="flex items-center justify-between p-3 rounded-lg bg-[#0b0f17] border border-[#1f293d]/60 hover:border-indigo-500/40 text-xs cursor-pointer transition"
                >
                  <div className="flex items-center gap-2 truncate">
                    <MessageSquare className="w-3.5 h-3.5 text-slate-500" />
                    <span className="font-medium text-slate-200 truncate max-w-[250px]">
                      {conv.title}
                    </span>
                  </div>
                  <div className="flex items-center gap-2 text-slate-500">
                    <Clock className="w-3 h-3" />
                    <span>{conv.message_count} msgs</span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
