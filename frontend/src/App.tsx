import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Activity, FileSearch, LogOut, User as UserIcon } from "lucide-react";
import { ApiError, apiClient } from "./api/client";
import { useAuth } from "./auth/AuthContext";
import { AuthScreen } from "./components/AuthScreen";
import { DocumentSidebar } from "./components/DocumentSidebar";
import { RagChatPanel } from "./components/RagChatPanel";
import { ResumeDashboard } from "./components/ResumeDashboard";
import type {
  ChatMessage,
  ChatSessionSummary,
  DocumentItem,
  DocumentType,
  HealthResponse,
  ResumeAnalysisResponse,
} from "./types/api";
import {
  abortController,
  isAbortError,
  replaceAbortController,
} from "./utils/requestLifecycle";

export function App() {
  const { user, initializing, logout } = useAuth();

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [loadingWorkspace, setLoadingWorkspace] = useState(false);

  // Resume analysis state
  const [selectedJdId, setSelectedJdId] = useState<string>("");
  const [analysis, setAnalysis] = useState<ResumeAnalysisResponse | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);

  // RAG chat state
  const [sessions, setSessions] = useState<ChatSessionSummary[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [loadingSession, setLoadingSession] = useState(false);
  const [sendingChat, setSendingChat] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);

  const selectedDocIdRef = useRef<string | null>(selectedDocId);
  selectedDocIdRef.current = selectedDocId;
  const activeUserIdRef = useRef<string | null>(user?.id ?? null);
  activeUserIdRef.current = user?.id ?? null;
  const activeSessionIdRef = useRef<string | null>(activeSessionId);
  activeSessionIdRef.current = activeSessionId;

  const workspaceControllerRef = useRef<AbortController | null>(null);
  const jdControllerRef = useRef<AbortController | null>(null);
  const sessionControllerRef = useRef<AbortController | null>(null);
  const analyzeControllerRef = useRef<AbortController | null>(null);
  const chatSendControllerRef = useRef<AbortController | null>(null);
  const sendingChatRef = useRef(false);

  const abortAllWorkspaceRequests = useCallback(() => {
    abortController(workspaceControllerRef);
    abortController(jdControllerRef);
    abortController(sessionControllerRef);
    abortController(analyzeControllerRef);
    abortController(chatSendControllerRef);
    sendingChatRef.current = false;
  }, []);

  const selectedDoc = useMemo(
    () => documents.find((doc) => doc.id === selectedDocId) ?? null,
    [documents, selectedDocId]
  );

  const readyJobDescriptions = useMemo(
    () =>
      documents.filter(
        (doc) => doc.document_type === "job_description" && doc.status === "ready"
      ),
    [documents]
  );

  useEffect(() => {
    const controller = new AbortController();
    apiClient
      .getHealth({ signal: controller.signal })
      .then((h) => {
        if (controller.signal.aborted) return;
        setHealth(h);
        setHealthError(null);
      })
      .catch((err) => {
        if (controller.signal.aborted || isAbortError(err)) return;
        setHealth(null);
        setHealthError(err instanceof Error ? err.message : "Backend unreachable");
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    abortAllWorkspaceRequests();
    setDocuments([]);
    setSelectedDocId(null);
    setUploadError(null);
    setLoadingWorkspace(false);
    setSelectedJdId("");
    setAnalysis(null);
    setAnalyzing(false);
    setAnalysisError(null);
    setSessions([]);
    setActiveSessionId(null);
    setMessages([]);
    setLoadingSession(false);
    setSendingChat(false);
    setChatError(null);

    if (initializing || !user) {
      return;
    }

    const controller = new AbortController();
    const targetUserId = user.id;
    apiClient
      .listDocuments({ signal: controller.signal })
      .then((list) => {
        if (controller.signal.aborted || activeUserIdRef.current !== targetUserId) {
          return;
        }
        setDocuments(list.items);
        if (list.items.length > 0) {
          setSelectedDocId((prev) => prev ?? list.items[0].id);
        }
      })
      .catch((err) => {
        if (
          controller.signal.aborted ||
          isAbortError(err) ||
          activeUserIdRef.current !== targetUserId
        ) {
          return;
        }
        if (err instanceof ApiError && err.status === 401) {
          return;
        }
        setUploadError(err instanceof Error ? err.message : "Failed to load documents.");
      });

    return () => controller.abort();
  }, [initializing, user?.id, abortAllWorkspaceRequests]);

  const loadDocumentWorkspace = useCallback(
    async (doc: DocumentItem) => {
      abortAllWorkspaceRequests();
      setAnalysis(null);
      setAnalyzing(false);
      setAnalysisError(null);
      setSelectedJdId("");
      setSessions([]);
      setActiveSessionId(null);
      setMessages([]);
      setLoadingSession(false);
      setSendingChat(false);
      setChatError(null);

      if (doc.status !== "ready") {
        setLoadingWorkspace(false);
        return;
      }

      const controller = replaceAbortController(workspaceControllerRef);
      const targetDocId = doc.id;
      const targetUserId = activeUserIdRef.current;
      setLoadingWorkspace(true);

      const isStale = () =>
        controller.signal.aborted ||
        selectedDocIdRef.current !== targetDocId ||
        activeUserIdRef.current !== targetUserId;

      try {
        if (doc.document_type === "resume") {
          try {
            const existing = await apiClient.getLatestResumeAnalysis(doc.id, undefined, {
              signal: controller.signal,
            });
            if (isStale()) return;
            setAnalysis(existing);
            setSelectedJdId(existing.job_description_id ?? "");
          } catch (err) {
            if (isStale() || isAbortError(err)) return;
            if (!(err instanceof ApiError && err.status === 404)) {
              setAnalysisError(
                err instanceof Error ? err.message : "Failed to load saved analysis."
              );
            }
          }
        }

        if (isStale()) return;

        try {
          const sessionList = await apiClient.listChatSessions(doc.id, {
            signal: controller.signal,
          });
          if (isStale()) return;
          setSessions(sessionList.items);
          if (sessionList.items.length > 0) {
            const latest = sessionList.items[0];
            const detail = await apiClient.getChatSession(latest.id, {
              signal: controller.signal,
            });
            if (isStale()) return;
            setActiveSessionId(detail.id);
            setMessages(detail.messages);
          }
        } catch (err) {
          if (isStale() || isAbortError(err)) return;
          setChatError(err instanceof Error ? err.message : "Failed to load chat history.");
        }
      } finally {
        if (workspaceControllerRef.current === controller) {
          workspaceControllerRef.current = null;
          setLoadingWorkspace(false);
        }
      }
    },
    [abortAllWorkspaceRequests]
  );

  useEffect(() => {
    if (selectedDoc) {
      void loadDocumentWorkspace(selectedDoc);
    } else {
      abortAllWorkspaceRequests();
      setLoadingWorkspace(false);
    }
    return () => {
      abortAllWorkspaceRequests();
    };
  }, [selectedDoc?.id, loadDocumentWorkspace, abortAllWorkspaceRequests]);

  async function handleUpload(file: File, docType: DocumentType) {
    const targetUserId = activeUserIdRef.current;
    setUploading(true);
    setUploadError(null);
    try {
      const created = await apiClient.uploadDocument(file, docType);
      if (activeUserIdRef.current !== targetUserId) return;
      setDocuments((prev) => [created, ...prev]);
      setSelectedDocId(created.id);
    } catch (err) {
      if (activeUserIdRef.current !== targetUserId) return;
      setUploadError(err instanceof Error ? err.message : "Upload failed.");
      // Refresh list in case a needs_ocr/failed document record was persisted
      try {
        const list = await apiClient.listDocuments();
        if (activeUserIdRef.current !== targetUserId) return;
        setDocuments(list.items);
      } catch {
        // ignore secondary refresh error
      }
    } finally {
      if (activeUserIdRef.current === targetUserId) {
        setUploading(false);
      }
    }
  }

  async function handleDeleteDocument(docId: string) {
    const targetUserId = activeUserIdRef.current;
    try {
      await apiClient.deleteDocument(docId);
      if (activeUserIdRef.current !== targetUserId) return;
      setDocuments((prev) => {
        const remaining = prev.filter((d) => d.id !== docId);
        if (selectedDocIdRef.current === docId) {
          setSelectedDocId(remaining[0]?.id ?? null);
        }
        return remaining;
      });
    } catch (err) {
      if (activeUserIdRef.current !== targetUserId) return;
      setUploadError(err instanceof Error ? err.message : "Failed to delete document.");
    }
  }

  async function handleSelectJd(jdId: string) {
    setSelectedJdId(jdId);
    if (!selectedDoc) return;
    setAnalysisError(null);

    const controller = replaceAbortController(jdControllerRef);
    const targetDocId = selectedDoc.id;
    const targetUserId = activeUserIdRef.current;

    try {
      const existing = await apiClient.getLatestResumeAnalysis(
        targetDocId,
        jdId || null,
        { signal: controller.signal }
      );
      if (
        controller.signal.aborted ||
        selectedDocIdRef.current !== targetDocId ||
        activeUserIdRef.current !== targetUserId
      ) {
        return;
      }
      if ((existing.job_description_id ?? "") === jdId) {
        setAnalysis(existing);
      } else {
        setAnalysis(null);
      }
    } catch (err) {
      if (
        controller.signal.aborted ||
        isAbortError(err) ||
        selectedDocIdRef.current !== targetDocId ||
        activeUserIdRef.current !== targetUserId
      ) {
        return;
      }
      if (err instanceof ApiError && err.status === 404) {
        setAnalysis(null);
      } else {
        setAnalysisError(
          err instanceof Error ? err.message : "Failed to check saved analysis for job description."
        );
      }
    } finally {
      if (jdControllerRef.current === controller) {
        jdControllerRef.current = null;
      }
    }
  }

  async function handleAnalyze(forceRefresh: boolean) {
    if (!selectedDoc || analyzing) return;
    const controller = replaceAbortController(analyzeControllerRef);
    const targetDocId = selectedDoc.id;
    const targetUserId = activeUserIdRef.current;

    setAnalyzing(true);
    setAnalysisError(null);
    try {
      const result = await apiClient.analyzeResume(targetDocId, {
        jobDescriptionId: selectedJdId || null,
        forceRefresh,
        signal: controller.signal,
      });
      if (
        controller.signal.aborted ||
        selectedDocIdRef.current !== targetDocId ||
        activeUserIdRef.current !== targetUserId
      ) {
        return;
      }
      setAnalysis(result);
    } catch (err) {
      if (
        controller.signal.aborted ||
        isAbortError(err) ||
        selectedDocIdRef.current !== targetDocId ||
        activeUserIdRef.current !== targetUserId
      ) {
        return;
      }
      setAnalysisError(err instanceof Error ? err.message : "Resume analysis failed.");
    } finally {
      if (analyzeControllerRef.current === controller) {
        analyzeControllerRef.current = null;
        setAnalyzing(false);
      }
    }
  }

  async function handleSelectSession(sessionId: string | null) {
    abortController(chatSendControllerRef);
    if (sendingChatRef.current) {
      sendingChatRef.current = false;
      setSendingChat(false);
    }
    setChatError(null);

    if (sessionId === null) {
      abortController(sessionControllerRef);
      setLoadingSession(false);
      setActiveSessionId(null);
      setMessages([]);
      return;
    }

    const controller = replaceAbortController(sessionControllerRef);
    const targetDocId = selectedDocIdRef.current;
    const targetUserId = activeUserIdRef.current;
    setLoadingSession(true);

    try {
      const detail = await apiClient.getChatSession(sessionId, {
        signal: controller.signal,
      });
      if (
        controller.signal.aborted ||
        selectedDocIdRef.current !== targetDocId ||
        activeUserIdRef.current !== targetUserId
      ) {
        return;
      }
      setActiveSessionId(detail.id);
      setMessages(detail.messages);
    } catch (err) {
      if (
        controller.signal.aborted ||
        isAbortError(err) ||
        selectedDocIdRef.current !== targetDocId ||
        activeUserIdRef.current !== targetUserId
      ) {
        return;
      }
      setChatError(err instanceof Error ? err.message : "Failed to load chat session.");
    } finally {
      if (sessionControllerRef.current === controller) {
        sessionControllerRef.current = null;
        setLoadingSession(false);
      }
    }
  }

  async function handleDeleteSession(sessionId: string) {
    const targetDocId = selectedDocIdRef.current;
    const targetUserId = activeUserIdRef.current;
    if (activeSessionIdRef.current === sessionId) {
      abortController(sessionControllerRef);
      abortController(chatSendControllerRef);
    }
    try {
      await apiClient.deleteChatSession(sessionId);
      if (
        selectedDocIdRef.current !== targetDocId ||
        activeUserIdRef.current !== targetUserId
      ) {
        return;
      }
      setSessions((prev) => prev.filter((s) => s.id !== sessionId));
      if (activeSessionIdRef.current === sessionId) {
        setActiveSessionId(null);
        setMessages([]);
      }
    } catch (err) {
      if (
        selectedDocIdRef.current !== targetDocId ||
        activeUserIdRef.current !== targetUserId
      ) {
        return;
      }
      setChatError(err instanceof Error ? err.message : "Failed to delete session.");
    }
  }

  async function handleSendQuestion(question: string): Promise<boolean> {
    if (!selectedDoc || sendingChatRef.current) {
      return false;
    }
    const controller = replaceAbortController(chatSendControllerRef);
    const targetDocId = selectedDoc.id;
    const targetSessionId = activeSessionIdRef.current;
    const targetUserId = activeUserIdRef.current;

    sendingChatRef.current = true;
    setSendingChat(true);
    setChatError(null);

    try {
      const turn = await apiClient.sendChatMessage(
        targetDocId,
        question,
        targetSessionId,
        { signal: controller.signal }
      );
      if (
        controller.signal.aborted ||
        selectedDocIdRef.current !== targetDocId ||
        activeUserIdRef.current !== targetUserId
      ) {
        return false;
      }
      setActiveSessionId(turn.session_id);
      setMessages((prev) => [...prev, turn.user_message, turn.assistant_message]);

      try {
        const sessionList = await apiClient.listChatSessions(targetDocId, {
          signal: controller.signal,
        });
        if (
          !controller.signal.aborted &&
          selectedDocIdRef.current === targetDocId &&
          activeUserIdRef.current === targetUserId
        ) {
          setSessions(sessionList.items);
        }
      } catch (listErr) {
        if (!isAbortError(listErr)) {
          // Non-fatal: the chat turn already succeeded and is rendered in messages
        }
      }
      return true;
    } catch (err) {
      if (
        controller.signal.aborted ||
        isAbortError(err) ||
        selectedDocIdRef.current !== targetDocId ||
        activeUserIdRef.current !== targetUserId
      ) {
        return false;
      }
      setChatError(err instanceof Error ? err.message : "Chat request failed.");
      return false;
    } finally {
      if (chatSendControllerRef.current === controller) {
        chatSendControllerRef.current = null;
        sendingChatRef.current = false;
        setSendingChat(false);
      }
    }
  }

  const isResume = selectedDoc?.document_type === "resume";

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <FileSearch size={22} />
          <div>
            <h1>AI Resume Analyzer &amp; Document RAG</h1>
            <p>FastAPI • LangChain • OpenAI • PostgreSQL + pgvector</p>
          </div>
        </div>

        <div className="topbar-right">
          <div className="health-pill">
            <Activity size={15} />
            {health ? (
              <>
                <span className={health.status === "ok" ? "status-ok" : "status-bad"}>
                  API {health.status} • DB {health.database} • pgvector{" "}
                  {health.pgvector_enabled ? "on" : "off"}
                </span>
                {health.mock_ai && (
                  <span className="badge badge-mock">MOCK AI</span>
                )}
              </>
            ) : (
              <span className="status-bad">
                {healthError ?? "Connecting to backend..."}
              </span>
            )}
          </div>

          {user && (
            <div className="user-pill">
              <UserIcon size={14} />
              <span>{user.full_name || user.email}</span>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={logout}
                aria-label="Sign out"
              >
                <LogOut size={14} />
                Sign Out
              </button>
            </div>
          )}
        </div>
      </header>

      {initializing ? (
        <main className="auth-stage">
          <div className="panel empty-workspace">
            <h2>Restoring session...</h2>
            <p className="muted">Verifying your authentication status.</p>
          </div>
        </main>
      ) : !user ? (
        <AuthScreen />
      ) : (
        <main className="layout">
          <DocumentSidebar
            documents={documents}
            selectedDocId={selectedDocId}
            uploading={uploading}
            uploadError={uploadError}
            onSelect={setSelectedDocId}
            onUpload={handleUpload}
            onDelete={handleDeleteDocument}
          />

          <div className="workspace">
            {!selectedDoc ? (
              <div className="panel empty-workspace">
                <h2>Welcome</h2>
                <p className="muted">
                  Upload a <strong>Resume</strong> to unlock the KPI Dashboard &amp;
                  Rubric Analyzer, or upload any PDF / DOCX / TXT document to ask
                  grounded questions with the <strong>pgvector RAG Chatbot</strong>.
                </p>
              </div>
            ) : (
              <div className={isResume ? "workspace-split" : "workspace-single"}>
                {isResume && (
                  <ResumeDashboard
                    resumeDoc={selectedDoc}
                    jobDescriptions={readyJobDescriptions}
                    selectedJdId={selectedJdId}
                    analysis={analysis}
                    loading={analyzing || loadingWorkspace}
                    error={analysisError}
                    mockAi={Boolean(health?.mock_ai)}
                    onSelectJd={handleSelectJd}
                    onAnalyze={handleAnalyze}
                  />
                )}

                <RagChatPanel
                  document={selectedDoc}
                  sessions={sessions}
                  activeSessionId={activeSessionId}
                  messages={messages}
                  loadingHistory={loadingWorkspace || loadingSession}
                  sending={sendingChat}
                  error={chatError}
                  mockAi={Boolean(health?.mock_ai)}
                  onSelectSession={handleSelectSession}
                  onDeleteSession={handleDeleteSession}
                  onSendQuestion={handleSendQuestion}
                />
              </div>
            )}
          </div>
        </main>
      )}
    </div>
  );
}

export default App;
