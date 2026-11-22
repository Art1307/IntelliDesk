import React from "react";
import {
  LayoutDashboard,
  FileText,
  MessageSquare,
  Cpu,
  Settings,
  ShieldCheck,
  HardDrive,
} from "lucide-react";
import { HealthResponse } from "../types";

interface NavigationProps {
  currentTab: string;
  setCurrentTab: (tab: string) => void;
  health: HealthResponse | null;
}

export const Navigation: React.FC<NavigationProps> = ({
  currentTab,
  setCurrentTab,
  health,
}) => {
  const navItems = [
    { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
    { id: "documents", label: "Document Library", icon: FileText },
    { id: "chat", label: "AI Chat Workspace", icon: MessageSquare },
    { id: "model", label: "Model Architecture", icon: Cpu },
    { id: "settings", label: "Settings", icon: Settings },
  ];

  return (
    <aside className="w-64 border-r border-[#1f293d] bg-[#0d131f] flex flex-col justify-between p-4 select-none shrink-0">
      <div>
        {/* Brand Header */}
        <div className="flex items-center space-x-3 px-2 py-3 mb-6">
          <div className="w-9 h-9 rounded-xl bg-gradient-to-tr from-indigo-600 to-indigo-400 flex items-center justify-center shadow-lg shadow-indigo-500/20">
            <Cpu className="w-5 h-5 text-white" />
          </div>
          <div>
            <h1 className="font-bold text-base tracking-tight text-white">IntelliDesk</h1>
            <p className="text-xs text-indigo-400 font-medium flex items-center gap-1">
              <ShieldCheck className="w-3 h-3 text-emerald-400 inline" /> 100% Offline AI
            </p>
          </div>
        </div>

        {/* Navigation Links */}
        <nav className="space-y-1">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = currentTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setCurrentTab(item.id)}
                className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-lg text-sm font-medium transition-colors ${
                  active
                    ? "bg-indigo-600/15 text-indigo-400 border border-indigo-500/20"
                    : "text-slate-400 hover:text-slate-200 hover:bg-[#161f30]"
                }`}
              >
                <Icon className={`w-4 h-4 ${active ? "text-indigo-400" : "text-slate-400"}`} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      {/* System Status Pill */}
      <div className="bg-[#111827] rounded-xl p-3 border border-[#1f293d] space-y-2 text-xs">
        <div className="flex items-center justify-between">
          <span className="text-slate-400">System Engine</span>
          <span className="inline-flex items-center gap-1.5 text-emerald-400 font-medium">
            <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
            {health?.status === "healthy" ? "Active" : "Connecting..."}
          </span>
        </div>
        <div className="flex items-center justify-between text-slate-400">
          <span className="flex items-center gap-1">
            <HardDrive className="w-3 h-3" /> Indexed Chunks
          </span>
          <span className="text-slate-200 font-semibold">{health?.total_indexed_chunks ?? 0}</span>
        </div>
        <div className="flex items-center justify-between text-slate-400">
          <span>Device</span>
          <span className="text-slate-200 uppercase font-mono">{health?.device ?? "CPU"}</span>
        </div>
      </div>
    </aside>
  );
};
