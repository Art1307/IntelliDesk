import React, { useState, useEffect } from "react";
import { Settings, Save, CheckCircle2, Sliders, Shield } from "lucide-react";
import { Settings as SettingsType } from "../types";
import { fetchSettings, updateSettings } from "../api/client";

export const SettingsView: React.FC = () => {
  const [settings, setSettings] = useState<SettingsType | null>(null);
  const [loading, setLoading] = useState(true);
  const [savedSuccess, setSavedSuccess] = useState(false);

  useEffect(() => {
    fetchSettings()
      .then((data) => setSettings(data))
      .catch((e) => console.error(e))
      .finally(() => setLoading(false));
  }, []);

  const handleSave = async () => {
    if (!settings) return;
    try {
      await updateSettings({
        top_k: settings.retrieval.top_k,
        strategy: settings.retrieval.strategy,
        min_score_threshold: settings.retrieval.min_score_threshold,
        chunk_size: settings.retrieval.chunk_size,
        chunk_overlap: settings.retrieval.chunk_overlap,
        temperature: settings.generation.temperature,
        max_new_tokens: settings.generation.max_new_tokens,
      });
      setSavedSuccess(true);
      setTimeout(() => setSavedSuccess(false), 3000);
    } catch (err: any) {
      alert(`Failed to save settings: ${err.message}`);
    }
  };

  if (loading || !settings) {
    return <div className="p-8 text-center text-slate-500 text-sm">Loading application configuration...</div>;
  }

  return (
    <div className="p-8 space-y-8 max-w-4xl mx-auto">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-[#1f293d] pb-6">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-white flex items-center gap-3">
            <Settings className="w-6 h-6 text-indigo-400" /> Application Settings
          </h2>
          <p className="text-slate-400 text-sm mt-1">
            Configure RAG retrieval algorithms, thresholds, and text generation parameters.
          </p>
        </div>
        <button
          onClick={handleSave}
          className="flex items-center gap-2 px-4 py-2 bg-indigo-600 hover:bg-indigo-500 text-white rounded-lg text-sm font-medium transition shadow-lg shadow-indigo-600/20"
        >
          {savedSuccess ? <CheckCircle2 className="w-4 h-4 text-emerald-400" /> : <Save className="w-4 h-4" />}
          {savedSuccess ? "Saved!" : "Save Changes"}
        </button>
      </div>

      {/* Retrieval Configuration */}
      <div className="bg-[#111827] border border-[#1f293d] rounded-xl p-6 space-y-6">
        <h3 className="font-semibold text-white text-base flex items-center gap-2">
          <Sliders className="w-4 h-4 text-indigo-400" /> Retrieval Engine Settings
        </h3>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {/* Strategy Selection */}
          <div className="space-y-2">
            <label className="text-xs font-medium text-slate-300">Retrieval Strategy</label>
            <div className="flex gap-2">
              <button
                onClick={() =>
                  setSettings({
                    ...settings,
                    retrieval: { ...settings.retrieval, strategy: "tfidf" },
                  })
                }
                className={`flex-1 py-2 px-3 rounded-lg text-xs font-semibold border transition ${
                  settings.retrieval.strategy === "tfidf"
                    ? "bg-indigo-600/20 border-indigo-500 text-indigo-300"
                    : "bg-[#0b0f17] border-[#1f293d] text-slate-400"
                }`}
              >
                TF-IDF + Cosine
              </button>
              <button
                onClick={() =>
                  setSettings({
                    ...settings,
                    retrieval: { ...settings.retrieval, strategy: "bm25" },
                  })
                }
                className={`flex-1 py-2 px-3 rounded-lg text-xs font-semibold border transition ${
                  settings.retrieval.strategy === "bm25"
                    ? "bg-indigo-600/20 border-indigo-500 text-indigo-300"
                    : "bg-[#0b0f17] border-[#1f293d] text-slate-400"
                }`}
              >
                Okapi BM25
              </button>
            </div>
            <p className="text-[11px] text-slate-500">
              BM25 offers probabilistic document length normalization; TF-IDF uses smooth cosine similarity.
            </p>
          </div>

          {/* Top-K passages */}
          <div className="space-y-2">
            <div className="flex justify-between text-xs">
              <label className="font-medium text-slate-300">Top-K Retrieved Passages</label>
              <span className="font-mono text-indigo-400 font-bold">{settings.retrieval.top_k}</span>
            </div>
            <input
              type="range"
              min={1}
              max={8}
              value={settings.retrieval.top_k}
              onChange={(e) =>
                setSettings({
                  ...settings,
                  retrieval: { ...settings.retrieval, top_k: parseInt(e.target.value) },
                })
              }
              className="w-full accent-indigo-500"
            />
          </div>

          {/* Relevance Threshold */}
          <div className="space-y-2">
            <div className="flex justify-between text-xs">
              <label className="font-medium text-slate-300">Minimum Relevance Threshold</label>
              <span className="font-mono text-indigo-400 font-bold">
                {settings.retrieval.min_score_threshold.toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min={0.0}
              max={0.5}
              step={0.01}
              value={settings.retrieval.min_score_threshold}
              onChange={(e) =>
                setSettings({
                  ...settings,
                  retrieval: {
                    ...settings.retrieval,
                    min_score_threshold: parseFloat(e.target.value),
                  },
                })
              }
              className="w-full accent-indigo-500"
            />
            <p className="text-[11px] text-slate-500">
              Passages scoring below this threshold are rejected to avoid returning noise.
            </p>
          </div>

          {/* Chunk Size */}
          <div className="space-y-2">
            <label className="text-xs font-medium text-slate-300">Chunk Size (characters)</label>
            <input
              type="number"
              value={settings.retrieval.chunk_size}
              onChange={(e) =>
                setSettings({
                  ...settings,
                  retrieval: {
                    ...settings.retrieval,
                    chunk_size: parseInt(e.target.value) || 500,
                  },
                })
              }
              className="w-full bg-[#0b0f17] border border-[#1f293d] rounded-lg px-3 py-2 text-xs text-white"
            />
          </div>
        </div>
      </div>

      {/* Generation Configuration */}
      <div className="bg-[#111827] border border-[#1f293d] rounded-xl p-6 space-y-6">
        <h3 className="font-semibold text-white text-base flex items-center gap-2">
          <Sliders className="w-4 h-4 text-purple-400" /> Model Generation Parameters
        </h3>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div className="space-y-2">
            <div className="flex justify-between text-xs">
              <label className="font-medium text-slate-300">Temperature</label>
              <span className="font-mono text-purple-400 font-bold">
                {settings.generation.temperature.toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min={0.0}
              max={1.5}
              step={0.05}
              value={settings.generation.temperature}
              onChange={(e) =>
                setSettings({
                  ...settings,
                  generation: {
                    ...settings.generation,
                    temperature: parseFloat(e.target.value),
                  },
                })
              }
              className="w-full accent-purple-500"
            />
            <p className="text-[11px] text-slate-500">
              Lower values (e.g. 0.2) generate deterministic text; higher values encourage diversity.
            </p>
          </div>

          <div className="space-y-2">
            <div className="flex justify-between text-xs">
              <label className="font-medium text-slate-300">Max Generated Tokens</label>
              <span className="font-mono text-purple-400 font-bold">
                {settings.generation.max_new_tokens}
              </span>
            </div>
            <input
              type="range"
              min={10}
              max={100}
              step={5}
              value={settings.generation.max_new_tokens}
              onChange={(e) =>
                setSettings({
                  ...settings,
                  generation: {
                    ...settings.generation,
                    max_new_tokens: parseInt(e.target.value),
                  },
                })
              }
              className="w-full accent-purple-500"
            />
          </div>
        </div>
      </div>

      {/* Local Privacy & Storage Info */}
      <div className="bg-[#111827] border border-[#1f293d] rounded-xl p-6 space-y-3">
        <h3 className="font-semibold text-white text-base flex items-center gap-2 text-emerald-400">
          <Shield className="w-4 h-4" /> Privacy & Local Storage
        </h3>
        <p className="text-xs text-slate-400 leading-relaxed">
          IntelliDesk runs 100% locally. All uploaded documents, persistent index files, and neural network
          weights are saved strictly inside your local workspace. Zero external cloud APIs, telemetry, or remote
          servers are called.
        </p>
        <div className="text-xs font-mono text-slate-300 pt-2 border-t border-[#1f293d]">
          Storage Directory: <span className="text-slate-400">{settings.storage.documents_dir}</span>
        </div>
      </div>
    </div>
  );
};
