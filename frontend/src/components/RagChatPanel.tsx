import { useEffect, useRef, useState, type FormEvent } from "react";
import { MessageSquare, Plus, Send, Trash2 } from "lucide-react";
import type { ChatMessage, ChatSessionSummary, CitedChunk, DocumentItem } from "../types/api";
import { partitionMessageCitations } from "./chatCitations";

interface RagChatPanelProps {
  document: DocumentItem;
  sessions: ChatSessionSummary[];
  activeSessionId: string | null;
  messages: ChatMessage[];
  loadingHistory?: boolean;
  sending: boolean;
  error: string | null;
  mockAi: boolean;
  onSelectSession: (sessionId: string | null) => Promise<void>;
  onDeleteSession: (sessionId: string) => Promise<void>;
  onSendQuestion: (question: string) => Promise<boolean>;
}

const MAX_QUESTION_CHARS = 4000;

const SUGGESTED_QUESTIONS: Record<string, string[]> = {
  resume: [
    "Summarize the candidate's backend and AI projects.",
    "What databases and cloud tools are mentioned?",
    "Which bullets include measurable metrics?",
  ],
  default: [
    "Summarize the main points of this document.",
    "What technologies or methods are described?",
    "Are there any limitations or risks mentioned?",
  ],
};

function CitationList({
  chunks,
  badgeLabel,
  badgeClass,
}: {
  chunks: CitedChunk[];
  badgeLabel: string;
  badgeClass: string;
}) {
  return (
    <ul className="citations-list">
      {chunks.map((cite) => (
        <li key={cite.chunk_id} className="citation-item">
          <div className="cite-meta">
            <span>
              Page {cite.page_number ?? "N/A"} • Chunk {cite.chunk_index} • Similarity{" "}
              {(cite.similarity * 100).toFixed(0)}%
            </span>
            <span className={`cite-badge ${badgeClass}`}>{badgeLabel}</span>
          </div>
          <p className="cite-snippet">{cite.snippet}</p>
        </li>
      ))}
    </ul>
  );
}

export function RagChatPanel({
  document,
  sessions,
  activeSessionId,
  messages,
  loadingHistory = false,
  sending,
  error,
  mockAi,
  onSelectSession,
  onDeleteSession,
  onSendQuestion,
}: RagChatPanelProps) {
  const [question, setQuestion] = useState("");
  const submittingRef = useRef(false);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  const isReady = document.status === "ready";
  const suggestions =
    document.document_type === "resume"
      ? SUGGESTED_QUESTIONS.resume
      : SUGGESTED_QUESTIONS.default;

  useEffect(() => {
    if (messagesEndRef.current && typeof messagesEndRef.current.scrollIntoView === "function") {
      messagesEndRef.current.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }, [messages.length, sending]);

  async function dispatchQuestion(text: string, clearInputOnSuccess: boolean) {
    const trimmed = text.trim();
    if (!trimmed || sending || submittingRef.current || !isReady) {
      return;
    }
    submittingRef.current = true;
    try {
      const ok = await onSendQuestion(trimmed);
      if (ok && clearInputOnSuccess) {
        setQuestion("");
      }
    } finally {
      submittingRef.current = false;
    }
  }

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    await dispatchQuestion(question, true);
  }

  return (
    <section className="panel chat-panel">
      <div className="chat-header">
        <div>
          <h2 className="panel-title">
            <MessageSquare size={18} />
            Document RAG Chatbot
          </h2>
          <p className="muted">
            Grounded Q&amp;A over <strong>{document.filename}</strong> ({document.chunk_count}{" "}
            pgvector chunks)
          </p>
        </div>
        <button
          type="button"
          className="btn btn-secondary"
          disabled={!isReady || sending}
          onClick={() => void onSelectSession(null)}
        >
          <Plus size={15} />
          New Chat
        </button>
      </div>

      {sessions.length > 0 && (
        <div className="session-strip">
          {sessions.map((session) => {
            const active = session.id === activeSessionId;
            return (
              <div
                key={session.id}
                className={`session-pill ${active ? "session-pill-active" : ""}`}
              >
                <button
                  type="button"
                  className="session-pill-btn"
                  disabled={loadingHistory}
                  onClick={() => void onSelectSession(session.id)}
                >
                  {session.title} ({session.message_count})
                </button>
                <button
                  type="button"
                  className="icon-btn"
                  aria-label="Delete chat session"
                  disabled={loadingHistory}
                  onClick={() => void onDeleteSession(session.id)}
                >
                  <Trash2 size={13} />
                </button>
              </div>
            );
          })}
        </div>
      )}

      {mockAi && (
        <div className="banner banner-warn">
          <strong>Development MOCK_AI Mode:</strong> Using deterministic
          lexical-hash vectors and simulated answers. This verifies DB/API
          plumbing only and does <strong>not</strong> validate real semantic
          retrieval.
        </div>
      )}

      {!isReady && (
        <div className="banner banner-warn">
          RAG chat requires document status <strong>ready</strong>. Current status:{" "}
          <strong>{document.status}</strong>.
        </div>
      )}

      {error && (
        <div className="banner banner-error" role="alert">
          {error}
        </div>
      )}

      <div className="chat-messages">
        {loadingHistory ? (
          <div className="chat-empty">
            <p className="muted">Loading conversation history...</p>
          </div>
        ) : messages.length === 0 ? (
          <div className="chat-empty">
            <p className="muted">
              Ask any question about this document. Answers surface both the retrieved
              pgvector chunks and explicit answer references.
            </p>
            <div className="suggestion-list">
              {suggestions.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  className="suggestion-btn"
                  disabled={!isReady || sending}
                  onClick={() => void dispatchQuestion(prompt, false)}
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg) => {
            const citations = partitionMessageCitations(msg);
            const hasCitations = citations.retrievedChunks.length > 0;
            const summaryText =
              citations.referencedChunks.length > 0
                ? `Sources (${citations.referencedChunks.length} referenced in answer • ${citations.retrievedChunks.length} retrieved context)`
                : `Retrieved context (${citations.retrievedChunks.length} chunks • none explicitly referenced)`;

            return (
              <div key={msg.id} className={`chat-bubble chat-bubble-${msg.role}`}>
                <div className="chat-role">
                  {msg.role === "user" ? "You" : "Document Assistant"}
                </div>
                <div className="chat-text">{msg.content}</div>
                {hasCitations && (
                  <details className="citations-box">
                    <summary>{summaryText}</summary>
                    <div className="citations-detail-body">
                      {citations.referencedChunks.length > 0 && (
                        <div className="citations-section">
                          <h4 className="citations-heading">
                            Referenced in Answer ({citations.referencedChunks.length})
                          </h4>
                          <CitationList
                            chunks={citations.referencedChunks}
                            badgeLabel="Explicitly Referenced"
                            badgeClass="cite-badge-ref"
                          />
                        </div>
                      )}

                      {citations.contextOnlyChunks.length > 0 && (
                        <div className="citations-section">
                          <h4 className="citations-heading">
                            Retrieved Context ({citations.contextOnlyChunks.length})
                          </h4>
                          <CitationList
                            chunks={citations.contextOnlyChunks}
                            badgeLabel="Retrieved Context"
                            badgeClass="cite-badge-ctx"
                          />
                        </div>
                      )}

                      {citations.statusNote && (
                        <p className="citations-note">
                          {citations.citationsVerified ? "Verified: " : "Unverified citations: "}
                          {citations.statusNote}
                        </p>
                      )}
                    </div>
                  </details>
                )}
              </div>
            );
          })
        )}

        {sending && (
          <div className="chat-bubble chat-bubble-assistant chat-status-line">
            <span className="muted">Searching document chunks and generating answer...</span>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      <form onSubmit={handleSubmit} className="chat-input-row">
        <input
          type="text"
          value={question}
          maxLength={MAX_QUESTION_CHARS}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder={
            isReady
              ? "Ask a question about this document..."
              : "Upload a ready document to chat"
          }
          disabled={!isReady || sending || loadingHistory}
        />
        <button
          type="submit"
          className="btn btn-primary"
          disabled={!isReady || sending || loadingHistory || !question.trim()}
        >
          <Send size={16} />
          {sending ? "Thinking..." : "Send"}
        </button>
      </form>
    </section>
  );
}
