import React, { useState, useEffect, useRef } from "react";
import {
  Send,
  Plus,
  Trash2,
  Copy,
  Check,
  Sparkles,
  BookOpen,
  ChevronDown,
  ChevronUp,
  AlertTriangle,
  FileText,
  ShieldAlert,
} from "lucide-react";
import { Conversation, GroundedAnswer, Citation } from "../types";
import {
  askQuestion,
  fetchConversations,
  fetchConversation,
  deleteConversation,
} from "../api/client";

interface ChatWorkspaceProps {
  initialConversationId?: string | null;
}

export const ChatWorkspace: React.FC<ChatWorkspaceProps> = ({
  initialConversationId,
}) => {
  const [conversations, setConversations] = useState<any[]>([]);
  const [activeConv, setActiveConv] = useState<Conversation | null>(null);
  const [inputQuery, setInputQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [answerMode, setAnswerMode] = useState<"both" | "grounded" | "generative">("both");
  const [expandedSources, setExpandedSources] = useState<Record<string, boolean>>({});
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const loadConversationsList = async () => {
    try {
      const data = await fetchConversations();
      setConversations(data.conversations || []);
    } catch (e) {
      console.error(e);
    }
  };

  const selectConversation = async (id: string) => {
    try {
      const conv = await fetchConversation(id);
      setActiveConv(conv);
    } catch (e) {
      console.error(e);
    }
  };

  useEffect(() => {
    loadConversationsList();
  }, []);

  useEffect(() => {
    if (initialConversationId) {
      selectConversation(initialConversationId);
    }
  }, [initialConversationId]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeConv?.messages, loading]);

  const handleNewConversation = () => {
    setActiveConv(null);
    setInputQuery("");
  };

  const handleDeleteConversation = async (e: React.MouseEvent, cid: string) => {
    e.stopPropagation();
    if (!window.confirm("Delete this conversation?")) return;
    try {
      await deleteConversation(cid);
      if (activeConv?.id === cid) {
        setActiveConv(null);
      }
      loadConversationsList();
    } catch (err: any) {
      alert(`Error: ${err.message}`);
    }
  };

  const handleSend = async (queryText?: string) => {
    const q = queryText || inputQuery;
    if (!q.trim() || loading) return;

    setInputQuery("");
    setLoading(true);

    try {
      const resp = await askQuestion({
        query: q,
        conversation_id: activeConv?.id,
        mode: answerMode,
      });

      // Reload active conversation to reflect newly appended messages
      await selectConversation(resp.conversation_id);
      loadConversationsList();
    } catch (err: any) {
      alert(`Query failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const handleCopy = (text: string, id: string) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  const toggleSourceExpand = (key: string) => {
    setExpandedSources((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const suggestedQuestions = [
    "What is an offline document assistant?",
    "How does causal masking work in a decoder?",
    "How does TF-IDF and BM25 retrieve relevant documents?",
    "What is weight tying in a Transformer?",
  ];

  return (
    <div className="flex h-full max-h-screen overflow-hidden">
      {/* Conversations Sidebar */}
      <div className="w-64 border-r border-[#1f293d] bg-[#0d131f] flex flex-col p-3 space-y-3 shrink-0">
        <button
          onClick={handleNewConversation}
          className="flex items-center justify-center gap-2 w-full py-2.5 px-3 bg-indigo-600 hover:bg-indigo-500 text-white rounded-lg text-xs font-semibold transition shadow-md shadow-indigo-600/20"
        >
          <Plus className="w-4 h-4" /> New Chat
        </button>

        <div className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider px-2 pt-2">
          Chat History
        </div>

        <div className="flex-1 overflow-y-auto space-y-1">
          {conversations.length === 0 ? (
            <div className="text-center py-6 text-xs text-slate-500">No previous chats.</div>
          ) : (
            conversations.map((c) => {
              const active = activeConv?.id === c.id;
              return (
                <div
                  key={c.id}
                  onClick={() => selectConversation(c.id)}
                  className={`group flex items-center justify-between px-3 py-2 rounded-lg text-xs cursor-pointer transition ${
                    active
                      ? "bg-[#1f293d] text-white font-medium"
                      : "text-slate-400 hover:bg-[#161f30] hover:text-slate-200"
                  }`}
                >
                  <span className="truncate max-w-[150px]">{c.title}</span>
                  <button
                    onClick={(e) => handleDeleteConversation(e, c.id)}
                    className="opacity-0 group-hover:opacity-100 p-1 hover:text-red-400 text-slate-500 transition"
                    title="Delete Chat"
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                </div>
              );
            })
          )}
        </div>
      </div>

      {/* Main Chat Workspace */}
      <div className="flex-1 flex flex-col bg-[#0b0f17] h-full overflow-hidden">
        {/* Workspace Sub-header */}
        <div className="border-b border-[#1f293d] px-6 py-3 flex items-center justify-between bg-[#0d131f]">
          <div className="flex items-center gap-2">
            <h2 className="font-semibold text-sm text-white">
              {activeConv ? activeConv.title : "New Conversation"}
            </h2>
          </div>

          {/* Mode Switcher */}
          <div className="flex items-center gap-1 bg-[#111827] border border-[#1f293d] p-0.5 rounded-lg text-xs">
            <button
              onClick={() => setAnswerMode("grounded")}
              className={`px-3 py-1 rounded-md font-medium transition ${
                answerMode === "grounded"
                  ? "bg-emerald-600 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Grounded Extractive
            </button>
            <button
              onClick={() => setAnswerMode("both")}
              className={`px-3 py-1 rounded-md font-medium transition ${
                answerMode === "both"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Dual Mode (Both)
            </button>
            <button
              onClick={() => setAnswerMode("generative")}
              className={`px-3 py-1 rounded-md font-medium transition ${
                answerMode === "generative"
                  ? "bg-purple-600 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Transformer Generative
            </button>
          </div>
        </div>

        {/* Messages Stream */}
        <div className="flex-1 overflow-y-auto p-6 space-y-6">
          {!activeConv || activeConv.messages.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center max-w-xl mx-auto text-center space-y-6 my-auto py-12">
              <div className="w-14 h-14 rounded-2xl bg-indigo-500/10 border border-indigo-500/20 flex items-center justify-center text-indigo-400">
                <Sparkles className="w-7 h-7" />
              </div>
              <div className="space-y-2">
                <h3 className="text-xl font-bold text-white">IntelliDesk AI Document Assistant</h3>
                <p className="text-slate-400 text-xs leading-relaxed">
                  Query your local indexed documents. Grounded mode extracts factual answers with exact
                  page and line citations, while Generative mode synthesizes text with our custom Transformer.
                </p>
              </div>

              {/* Starter questions */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 w-full text-left">
                {suggestedQuestions.map((q, idx) => (
                  <button
                    key={idx}
                    onClick={() => handleSend(q)}
                    className="p-3 bg-[#111827] border border-[#1f293d] hover:border-indigo-500/40 rounded-xl text-xs text-slate-300 hover:text-white transition text-left space-y-1"
                  >
                    <div className="text-[10px] text-indigo-400 font-semibold uppercase">Example</div>
                    <div>{q}</div>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            activeConv.messages.map((msg, index) => {
              const isUser = msg.role === "user";
              return (
                <div
                  key={msg.id || index}
                  className={`flex flex-col ${isUser ? "items-end" : "items-start"}`}
                >
                  <div className="text-[11px] text-slate-500 mb-1 px-1">
                    {isUser ? "You" : "IntelliDesk Offline Assistant"}
                  </div>

                  <div
                    className={`max-w-3xl rounded-2xl p-4 text-sm leading-relaxed ${
                      isUser
                        ? "bg-indigo-600 text-white rounded-tr-sm"
                        : "bg-[#111827] border border-[#1f293d] text-slate-200 rounded-tl-sm space-y-3"
                    }`}
                  >
                    {isUser ? (
                      <p>{msg.content}</p>
                    ) : (
                      <div className="space-y-4">
                        {/* Mode 1: Grounded Answer Card */}
                        {msg.grounded_answer && (
                          <div className="p-3.5 rounded-xl bg-emerald-950/20 border border-emerald-500/20 space-y-2">
                            <div className="flex items-center justify-between text-xs font-semibold text-emerald-400">
                              <span className="flex items-center gap-1.5">
                                <BookOpen className="w-4 h-4 text-emerald-400" /> Grounded Factual Answer
                              </span>
                              <span className="text-[10px] bg-emerald-500/10 px-2 py-0.5 rounded text-emerald-300">
                                Confidence: {(msg.grounded_answer.confidence * 100).toFixed(0)}%
                              </span>
                            </div>
                            <p className="text-slate-200 text-xs leading-relaxed">
                              {msg.grounded_answer.text}
                            </p>

                            {/* Citations List */}
                            {msg.grounded_answer.citations && msg.grounded_answer.citations.length > 0 && (
                              <div className="pt-2 border-t border-emerald-500/15 space-y-1">
                                <div className="text-[10px] font-semibold text-slate-400 uppercase tracking-wide">
                                  Supporting Sources:
                                </div>
                                <div className="flex flex-wrap gap-2">
                                  {msg.grounded_answer.citations.map((c: Citation, cIdx: number) => (
                                    <div
                                      key={cIdx}
                                      className="flex items-center gap-1.5 px-2.5 py-1 rounded bg-[#0b0f17] border border-[#1f293d] text-[11px] text-slate-300"
                                    >
                                      <FileText className="w-3 h-3 text-emerald-400" />
                                      <span className="font-medium text-white">{c.source_file}</span>
                                      {c.page_number && <span className="text-slate-400">p.{c.page_number}</span>}
                                      {c.line_number && <span className="text-slate-400">L.{c.line_number}</span>}
                                    </div>
                                  ))}
                                </div>
                              </div>
                            )}
                          </div>
                        )}

                        {/* Mode 2: Custom Transformer Generative Output */}
                        {(!msg.grounded_answer || msg.mode === "both" || msg.mode === "generative") && (
                          <div className="space-y-2 pt-1">
                            <div className="flex items-center gap-2 text-xs font-semibold text-purple-400">
                              <Sparkles className="w-3.5 h-3.5" />
                              <span>Custom Transformer Autoregressive Generation</span>
                            </div>

                            <div className="p-3 bg-[#0b0f17] rounded-xl border border-[#1f293d] text-xs font-mono text-slate-300 leading-relaxed">
                              {msg.content.replace(/^.*?\[Experimental Generated\]:\s*/s, "")}
                            </div>

                            <div className="flex items-center gap-1.5 text-[11px] text-amber-400/90 bg-amber-500/10 px-2.5 py-1 rounded-lg border border-amber-500/20">
                              <AlertTriangle className="w-3 h-3 shrink-0" />
                              <span>
                                Experimental output generated token-by-token by the local neural network.
                              </span>
                            </div>
                          </div>
                        )}

                        {/* Message Actions */}
                        <div className="flex items-center justify-end gap-2 pt-1 border-t border-[#1f293d]/50">
                          <button
                            onClick={() => handleCopy(msg.content, msg.id)}
                            className="flex items-center gap-1 text-[11px] text-slate-400 hover:text-white transition"
                          >
                            {copiedId === msg.id ? (
                              <>
                                <Check className="w-3 h-3 text-emerald-400" /> Copied
                              </>
                            ) : (
                              <>
                                <Copy className="w-3 h-3" /> Copy
                              </>
                            )}
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              );
            })
          )}

          {loading && (
            <div className="flex flex-col items-start space-y-2">
              <div className="text-[11px] text-slate-500 px-1">IntelliDesk</div>
              <div className="bg-[#111827] border border-[#1f293d] rounded-2xl rounded-tl-sm p-4 flex items-center gap-3 text-xs text-slate-300">
                <div className="w-4 h-4 rounded-full border-2 border-indigo-500 border-t-transparent animate-spin" />
                <span>Retrieving document passages and evaluating neural network...</span>
              </div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>

        {/* Input Bar */}
        <div className="p-4 border-t border-[#1f293d] bg-[#0d131f]">
          <div className="max-w-4xl mx-auto flex items-end gap-2 bg-[#111827] border border-[#1f293d] rounded-2xl p-2 focus-within:border-indigo-500 transition shadow-lg">
            <textarea
              rows={2}
              value={inputQuery}
              onChange={(e) => setInputQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  handleSend();
                }
              }}
              placeholder="Ask a question about your uploaded documents or code... (Press Enter to send)"
              className="flex-1 bg-transparent px-3 py-1.5 text-xs text-white placeholder-slate-500 focus:outline-none resize-none"
            />
            <button
              onClick={() => handleSend()}
              disabled={!inputQuery.trim() || loading}
              className={`p-2.5 rounded-xl transition ${
                inputQuery.trim() && !loading
                  ? "bg-indigo-600 hover:bg-indigo-500 text-white shadow-md shadow-indigo-600/30"
                  : "bg-slate-800 text-slate-600 cursor-not-allowed"
              }`}
            >
              <Send className="w-4 h-4" />
            </button>
          </div>
          <div className="text-center text-[11px] text-slate-500 mt-2">
            Air-gapped local intelligence: no data leaves your machine.
          </div>
        </div>
      </div>
    </div>
  );
};
