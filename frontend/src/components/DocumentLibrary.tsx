import React, { useState, useRef } from "react";
import {
  Upload,
  FileText,
  Trash2,
  RefreshCw,
  Eye,
  AlertCircle,
  CheckCircle2,
  FileCode,
  File,
  X,
  Search,
} from "lucide-react";
import { DocumentRecord } from "../types";
import {
  uploadFiles,
  deleteDocument,
  reindexDocument,
  previewDocument,
} from "../api/client";

interface DocumentLibraryProps {
  documents: DocumentRecord[];
  onRefresh: () => void;
}

export const DocumentLibrary: React.FC<DocumentLibraryProps> = ({
  documents,
  onRefresh,
}) => {
  const [dragActive, setDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [searchTerm, setSearchTerm] = useState("");
  const [previewData, setPreviewData] = useState<any | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };

  const handleDrop = async (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      await handleUpload(Array.from(e.dataTransfer.files));
    }
  };

  const handleUpload = async (files: File[]) => {
    setUploading(true);
    setErrorMsg(null);
    try {
      await uploadFiles(files);
      onRefresh();
    } catch (err: any) {
      setErrorMsg(err.message || "Failed to upload file(s)");
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (docId: string, filename: string) => {
    if (!window.confirm(`Delete ${filename}? This removes its indexed passages.`)) return;
    try {
      await deleteDocument(docId);
      onRefresh();
    } catch (err: any) {
      alert(`Error deleting document: ${err.message}`);
    }
  };

  const handleReindex = async (docId: string) => {
    try {
      await reindexDocument(docId);
      onRefresh();
    } catch (err: any) {
      alert(`Error re-indexing: ${err.message}`);
    }
  };

  const handlePreview = async (docId: string) => {
    setPreviewLoading(true);
    try {
      const data = await previewDocument(docId);
      setPreviewData(data);
    } catch (err: any) {
      alert(`Could not load preview: ${err.message}`);
    } finally {
      setPreviewLoading(false);
    }
  };

  const filteredDocs = documents.filter((d) =>
    d.filename.toLowerCase().includes(searchTerm.toLowerCase())
  );

  const getFileIcon = (ext: string) => {
    const clean = ext.toLowerCase();
    if (clean === ".pdf") return <FileText className="w-4 h-4 text-rose-400" />;
    if (clean === ".py" || clean === ".js" || clean === ".ts" || clean === ".java" || clean === ".cpp" || clean === ".c")
      return <FileCode className="w-4 h-4 text-emerald-400" />;
    return <File className="w-4 h-4 text-indigo-400" />;
  };

  return (
    <div className="p-8 space-y-6 max-w-7xl mx-auto">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 border-b border-[#1f293d] pb-6">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-white">Document Management</h2>
          <p className="text-slate-400 text-sm mt-1">
            Upload, preview, index, and organize local documents and source code offline.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <button
            onClick={() => onRefresh()}
            className="flex items-center gap-2 px-3 py-2 bg-[#111827] hover:bg-[#1a2336] text-slate-300 border border-[#1f293d] rounded-lg text-xs font-medium transition"
          >
            <RefreshCw className="w-3.5 h-3.5" /> Refresh List
          </button>
          <button
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center gap-2 px-4 py-2 bg-indigo-600 hover:bg-indigo-500 text-white rounded-lg text-sm font-medium transition shadow-lg shadow-indigo-500/20"
          >
            <Upload className="w-4 h-4" /> Upload Files
          </button>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".txt,.pdf,.py,.java,.cpp,.c,.js,.ts,.md"
            className="hidden"
            onChange={(e) => {
              if (e.target.files) handleUpload(Array.from(e.target.files));
            }}
          />
        </div>
      </div>

      {/* Error alert */}
      {errorMsg && (
        <div className="flex items-center gap-3 p-4 rounded-xl bg-red-500/10 border border-red-500/20 text-red-400 text-sm">
          <AlertCircle className="w-5 h-5 shrink-0" />
          <span>{errorMsg}</span>
          <button onClick={() => setErrorMsg(null)} className="ml-auto text-red-400 hover:text-red-200">
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* Drag & Drop Area */}
      <div
        onDragEnter={handleDrag}
        onDragLeave={handleDrag}
        onDragOver={handleDrag}
        onDrop={handleDrop}
        onClick={() => fileInputRef.current?.click()}
        className={`border-2 border-dashed rounded-2xl p-8 text-center cursor-pointer transition flex flex-col items-center justify-center gap-3 ${
          dragActive
            ? "border-indigo-500 bg-indigo-500/10"
            : "border-[#1f293d] hover:border-indigo-500/40 bg-[#111827]/40"
        }`}
      >
        <div className="w-12 h-12 rounded-xl bg-indigo-600/10 flex items-center justify-center text-indigo-400">
          <Upload className="w-6 h-6" />
        </div>
        <div>
          <p className="text-sm font-medium text-slate-200">
            {uploading ? "Extracting and indexing chunks..." : "Drag and drop local files here, or click to browse"}
          </p>
          <p className="text-xs text-slate-400 mt-1">
            Supported formats: PDF, TXT, Python (.py), Java, C/C++, JavaScript, TypeScript, Markdown (Max 50MB)
          </p>
        </div>
      </div>

      {/* Search & Stats Bar */}
      <div className="flex items-center justify-between gap-4">
        <div className="relative w-72">
          <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-slate-500" />
          <input
            type="text"
            placeholder="Search documents..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            className="w-full pl-9 pr-4 py-2 bg-[#111827] border border-[#1f293d] rounded-lg text-xs text-slate-200 placeholder-slate-500 focus:outline-none focus:border-indigo-500"
          />
        </div>
        <div className="text-xs text-slate-400">
          Showing <span className="text-white font-medium">{filteredDocs.length}</span> of{" "}
          <span className="text-white font-medium">{documents.length}</span> files
        </div>
      </div>

      {/* Documents Table */}
      <div className="bg-[#111827] border border-[#1f293d] rounded-xl overflow-hidden shadow-sm">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#0d131f] border-b border-[#1f293d] text-slate-400 uppercase tracking-wider text-[11px]">
              <tr>
                <th className="py-3 px-4">Document</th>
                <th className="py-3 px-4">Type</th>
                <th className="py-3 px-4">Size</th>
                <th className="py-3 px-4">Status</th>
                <th className="py-3 px-4">Chunks</th>
                <th className="py-3 px-4">Uploaded</th>
                <th className="py-3 px-4 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1f293d]/50 text-slate-300">
              {filteredDocs.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-8 text-center text-slate-500">
                    No matching documents found.
                  </td>
                </tr>
              ) : (
                filteredDocs.map((doc) => (
                  <tr key={doc.id} className="hover:bg-[#161f30] transition">
                    <td className="py-3 px-4 font-medium text-slate-200 flex items-center gap-2.5">
                      {getFileIcon(doc.file_type)}
                      <span className="truncate max-w-[280px]">{doc.filename}</span>
                    </td>
                    <td className="py-3 px-4 uppercase font-mono text-[10px] text-slate-400">
                      {doc.file_type.replace(".", "")}
                    </td>
                    <td className="py-3 px-4 font-mono text-slate-400">
                      {(doc.file_size / 1024).toFixed(1)} KB
                    </td>
                    <td className="py-3 px-4">
                      <span
                        className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium ${
                          doc.status === "indexed"
                            ? "bg-emerald-500/10 text-emerald-400 border border-emerald-500/20"
                            : doc.status === "empty"
                            ? "bg-amber-500/10 text-amber-400 border border-amber-500/20"
                            : "bg-red-500/10 text-red-400 border border-red-500/20"
                        }`}
                      >
                        {doc.status === "indexed" && <CheckCircle2 className="w-2.5 h-2.5" />}
                        {doc.status}
                      </span>
                    </td>
                    <td className="py-3 px-4 font-mono font-medium text-slate-200">
                      {doc.chunk_count}
                    </td>
                    <td className="py-3 px-4 text-slate-400">
                      {new Date(doc.uploaded_at).toLocaleDateString()}
                    </td>
                    <td className="py-3 px-4 text-right space-x-1 whitespace-nowrap">
                      <button
                        onClick={() => handlePreview(doc.id)}
                        title="Preview Document"
                        className="p-1.5 hover:bg-slate-700/50 text-slate-400 hover:text-slate-200 rounded transition"
                      >
                        <Eye className="w-3.5 h-3.5" />
                      </button>
                      <button
                        onClick={() => handleReindex(doc.id)}
                        title="Re-index Document"
                        className="p-1.5 hover:bg-slate-700/50 text-slate-400 hover:text-slate-200 rounded transition"
                      >
                        <RefreshCw className="w-3.5 h-3.5" />
                      </button>
                      <button
                        onClick={() => handleDelete(doc.id, doc.filename)}
                        title="Delete Document"
                        className="p-1.5 hover:bg-red-500/20 text-slate-400 hover:text-red-400 rounded transition"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Document Preview Modal */}
      {previewData && (
        <div className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-[#111827] border border-[#1f293d] rounded-2xl w-full max-w-3xl max-h-[85vh] flex flex-col shadow-2xl overflow-hidden">
            <div className="flex items-center justify-between p-4 border-b border-[#1f293d]">
              <div className="flex items-center gap-2">
                <FileText className="w-4 h-4 text-indigo-400" />
                <h3 className="font-semibold text-white text-sm">{previewData.filename}</h3>
                <span className="text-xs text-slate-400">
                  ({previewData.chunk_count} chunks indexed)
                </span>
              </div>
              <button
                onClick={() => setPreviewData(null)}
                className="p-1 text-slate-400 hover:text-white rounded-lg hover:bg-slate-800 transition"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-6 overflow-y-auto flex-1 font-mono text-xs text-slate-300 whitespace-pre-wrap bg-[#0b0f17]">
              {previewData.preview || "No text available."}
            </div>
            <div className="p-3 border-t border-[#1f293d] flex justify-end">
              <button
                onClick={() => setPreviewData(null)}
                className="px-4 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-200 rounded-lg text-xs font-medium transition"
              >
                Close Preview
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
