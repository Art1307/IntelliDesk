import React, { useEffect, useState } from "react";
import { Cpu, Layers, GitCommit, ShieldCheck, Box, HardDrive } from "lucide-react";
import { ModelInfo } from "../types";
import { fetchModelInfo } from "../api/client";

export const ModelInfoView: React.FC = () => {
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchModelInfo()
      .then((data) => setInfo(data))
      .catch((e) => console.error(e))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return <div className="p-8 text-center text-slate-500 text-sm">Loading model architecture parameters...</div>;
  }

  return (
    <div className="p-8 space-y-8 max-w-6xl mx-auto">
      {/* Header */}
      <div className="border-b border-[#1f293d] pb-6">
        <h2 className="text-2xl font-bold tracking-tight text-white flex items-center gap-3">
          <Cpu className="w-6 h-6 text-indigo-400" /> Custom Neural Network Architecture
        </h2>
        <p className="text-slate-400 text-sm mt-1">
          Detailed inspection of the custom decoder-only Transformer built from scratch in PyTorch.
        </p>
      </div>

      {/* Model Specs Grid */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="bg-[#111827] border border-[#1f293d] rounded-xl p-4 space-y-1">
          <div className="text-xs text-slate-400">Embedding Dim (d_model)</div>
          <div className="text-2xl font-bold text-white font-mono">{info?.d_model ?? 64}</div>
          <div className="text-[11px] text-indigo-400">Hidden vector representation</div>
        </div>

        <div className="bg-[#111827] border border-[#1f293d] rounded-xl p-4 space-y-1">
          <div className="text-xs text-slate-400">Attention Heads</div>
          <div className="text-2xl font-bold text-white font-mono">{info?.num_heads ?? 4}</div>
          <div className="text-[11px] text-emerald-400">Head dim: {(info?.d_model ?? 64) / (info?.num_heads ?? 4)}</div>
        </div>

        <div className="bg-[#111827] border border-[#1f293d] rounded-xl p-4 space-y-1">
          <div className="text-xs text-slate-400">Transformer Layers</div>
          <div className="text-2xl font-bold text-white font-mono">{info?.num_layers ?? 3}</div>
          <div className="text-[11px] text-purple-400">Pre-LN Decoder Blocks</div>
        </div>

        <div className="bg-[#111827] border border-[#1f293d] rounded-xl p-4 space-y-1">
          <div className="text-xs text-slate-400">Vocabulary Size</div>
          <div className="text-2xl font-bold text-white font-mono">{info?.vocab_size ?? 86}</div>
          <div className="text-[11px] text-amber-400">Discrete token space</div>
        </div>
      </div>

      {/* Deep Architectural Features */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="bg-[#111827] border border-[#1f293d] rounded-xl p-6 space-y-4">
          <h3 className="font-semibold text-white text-base flex items-center gap-2">
            <Layers className="w-4 h-4 text-indigo-400" /> Architectural Highlights
          </h3>
          <div className="space-y-3 text-xs text-slate-300">
            <div className="p-3 bg-[#0b0f17] rounded-lg border border-[#1f293d] space-y-1">
              <div className="font-semibold text-white">Pre-Layer Normalization (Pre-LN)</div>
              <p className="text-slate-400">
                LayerNorm is applied to inputs before multi-head attention and feedforward sublayers,
                maintaining an unimpeded residual identity highway for stable training.
              </p>
            </div>

            <div className="p-3 bg-[#0b0f17] rounded-lg border border-[#1f293d] space-y-1">
              <div className="font-semibold text-white">Weight Tying (Press & Wolf, 2017)</div>
              <p className="text-slate-400">
                The input token embedding matrix and final output projection LM head share identical
                underlying memory pointers, halving parameter count and improving generalization.
              </p>
            </div>

            <div className="p-3 bg-[#0b0f17] rounded-lg border border-[#1f293d] space-y-1">
              <div className="font-semibold text-white">Causal Self-Attention Masking</div>
              <p className="text-slate-400">
                Lower triangular masking with negative infinity fills strictly prevents future token
                information leakage during autoregressive generation.
              </p>
            </div>
          </div>
        </div>

        <div className="bg-[#111827] border border-[#1f293d] rounded-xl p-6 space-y-4">
          <h3 className="font-semibold text-white text-base flex items-center gap-2">
            <HardDrive className="w-4 h-4 text-emerald-400" /> Checkpoint & Runtime Status
          </h3>
          <div className="space-y-3 text-xs text-slate-300">
            <div className="flex justify-between py-2 border-b border-[#1f293d]">
              <span className="text-slate-400">Checkpoint Path</span>
              <span className="font-mono text-slate-200">{info?.checkpoint_path}</span>
            </div>
            <div className="flex justify-between py-2 border-b border-[#1f293d]">
              <span className="text-slate-400">Compute Device</span>
              <span className="font-mono text-emerald-400 uppercase">{info?.device}</span>
            </div>
            <div className="flex justify-between py-2 border-b border-[#1f293d]">
              <span className="text-slate-400">Max Sequence Context</span>
              <span className="font-mono text-slate-200">{info?.max_seq_len} tokens</span>
            </div>
            <div className="flex justify-between py-2 border-b border-[#1f293d]">
              <span className="text-slate-400">Tokenizer Format</span>
              <span className="font-mono text-slate-200">{"Character-Level (<pad>, <unk>, <bos>, <eos>)"}</span>
            </div>
            <div className="flex justify-between py-2">
              <span className="text-slate-400">Engine State</span>
              <span className="text-emerald-400 font-semibold flex items-center gap-1.5">
                <ShieldCheck className="w-3.5 h-3.5" /> Fully Offline / Local Inference
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
