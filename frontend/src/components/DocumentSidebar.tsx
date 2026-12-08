import { useState, type FormEvent } from "react";
import { FileText, Trash2, Upload } from "lucide-react";
import type { DocumentItem, DocumentType } from "../types/api";

interface DocumentSidebarProps {
  documents: DocumentItem[];
  selectedDocId: string | null;
  uploading: boolean;
  uploadError: string | null;
  onSelect: (docId: string) => void;
  onUpload: (file: File, docType: DocumentType) => Promise<void>;
  onDelete: (docId: string) => Promise<void>;
}

const DOC_TYPE_LABELS: Record<DocumentType, string> = {
  resume: "Resume",
  job_description: "Job Description",
  technical_pdf: "Technical PDF",
  project_report: "Project Report",
  other: "Other Document",
};

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function DocumentSidebar({
  documents,
  selectedDocId,
  uploading,
  uploadError,
  onSelect,
  onUpload,
  onDelete,
}: DocumentSidebarProps) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [docType, setDocType] = useState<DocumentType>("resume");

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (!selectedFile || uploading) return;
    await onUpload(selectedFile, docType);
    setSelectedFile(null);
    const input = document.getElementById("doc-file-input") as HTMLInputElement | null;
    if (input) input.value = "";
  }

  return (
    <aside className="sidebar">
      <div className="panel">
        <h2 className="panel-title">Upload Document</h2>
        <form onSubmit={handleSubmit} className="upload-form">
          <label className="field">
            <span>Document Type</span>
            <select
              value={docType}
              onChange={(e) => setDocType(e.target.value as DocumentType)}
              disabled={uploading}
            >
              {Object.entries(DOC_TYPE_LABELS).map(([value, label]) => (
                <option key={value} value={value}>
                  {label}
                </option>
              ))}
            </select>
          </label>

          <label className="field">
            <span>File (.pdf, .docx, .txt, .md)</span>
            <input
              id="doc-file-input"
              type="file"
              accept=".pdf,.docx,.txt,.md"
              disabled={uploading}
              onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
            />
          </label>

          {uploadError && <p className="banner banner-error">{uploadError}</p>}

          <button
            type="submit"
            className="btn btn-primary"
            disabled={!selectedFile || uploading}
          >
            <Upload size={16} />
            {uploading ? "Indexing into pgvector..." : "Upload & Index"}
          </button>
        </form>
      </div>

      <div className="panel doc-list-panel">
        <div className="panel-header">
          <h2 className="panel-title">Documents ({documents.length})</h2>
        </div>

        {documents.length === 0 ? (
          <p className="muted">No documents uploaded yet. Upload a resume or PDF above.</p>
        ) : (
          <ul className="doc-list">
            {documents.map((doc) => {
              const isSelected = doc.id === selectedDocId;
              return (
                <li
                  key={doc.id}
                  className={`doc-item ${isSelected ? "doc-item-active" : ""}`}
                >
                  <button
                    type="button"
                    className="doc-select-btn"
                    onClick={() => onSelect(doc.id)}
                  >
                    <div className="doc-item-top">
                      <span className="doc-name">
                        <FileText size={15} />
                        {doc.filename}
                      </span>
                      <span className={`badge badge-${doc.status}`}>{doc.status}</span>
                    </div>
                    <div className="doc-meta">
                      <span>{DOC_TYPE_LABELS[doc.document_type]}</span>
                      <span>•</span>
                      <span>{formatBytes(doc.file_size_bytes)}</span>
                      <span>•</span>
                      <span>{doc.chunk_count} chunks</span>
                    </div>
                    {doc.error_message && (
                      <p className="doc-error-note">{doc.error_message}</p>
                    )}
                  </button>
                  <button
                    type="button"
                    className="icon-btn"
                    title="Delete document"
                    aria-label={`Delete ${doc.filename}`}
                    onClick={() => void onDelete(doc.id)}
                  >
                    <Trash2 size={15} />
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </aside>
  );
}
