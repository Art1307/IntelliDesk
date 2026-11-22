import React, { useState, useEffect } from "react";
import { Navigation } from "./components/Navigation";
import { Dashboard } from "./components/Dashboard";
import { DocumentLibrary } from "./components/DocumentLibrary";
import { ChatWorkspace } from "./components/ChatWorkspace";
import { ModelInfoView } from "./components/ModelInfoView";
import { SettingsView } from "./components/SettingsView";
import { DocumentRecord, HealthResponse } from "./types";
import { fetchDocuments, fetchHealth, fetchConversations } from "./api/client";

export const App: React.FC = () => {
  const [currentTab, setCurrentTab] = useState<string>("dashboard");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [conversations, setConversations] = useState<any[]>([]);
  const [selectedConversationId, setSelectedConversationId] = useState<string | null>(null);

  const loadData = async () => {
    try {
      const [hData, dData, cData] = await Promise.all([
        fetchHealth().catch(() => null),
        fetchDocuments().catch(() => ({ documents: [] })),
        fetchConversations().catch(() => ({ conversations: [] })),
      ]);
      setHealth(hData);
      setDocuments(dData.documents || []);
      setConversations(cData.conversations || []);
    } catch (e) {
      console.error("Error loading app data:", e);
    }
  };

  useEffect(() => {
    loadData();
    const interval = setInterval(loadData, 10000); // 10s auto refresh
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#0b0f17] text-slate-100 font-sans">
      <Navigation
        currentTab={currentTab}
        setCurrentTab={setCurrentTab}
        health={health}
      />

      <main className="flex-1 overflow-y-auto bg-[#0b0f17] relative">
        {currentTab === "dashboard" && (
          <Dashboard
            health={health}
            documents={documents}
            conversations={conversations}
            onNavigate={(tab) => setCurrentTab(tab)}
            onOpenConversation={(id) => {
              setSelectedConversationId(id);
              setCurrentTab("chat");
            }}
          />
        )}

        {currentTab === "documents" && (
          <DocumentLibrary
            documents={documents}
            onRefresh={loadData}
          />
        )}

        {currentTab === "chat" && (
          <ChatWorkspace
            initialConversationId={selectedConversationId}
          />
        )}

        {currentTab === "model" && <ModelInfoView />}

        {currentTab === "settings" && <SettingsView />}
      </main>
    </div>
  );
};
