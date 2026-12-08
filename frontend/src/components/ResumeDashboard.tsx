import { useState } from "react";
import { AlertTriangle, RefreshCw, Sparkles } from "lucide-react";
import type { DocumentItem, ResumeAnalysisResponse, RubricCriterion } from "../types/api";
import { KpiGrid } from "./KpiGrid";

interface ResumeDashboardProps {
  resumeDoc: DocumentItem;
  jobDescriptions: DocumentItem[];
  selectedJdId: string;
  analysis: ResumeAnalysisResponse | null;
  loading: boolean;
  error: string | null;
  mockAi: boolean;
  onSelectJd: (jdId: string) => void;
  onAnalyze: (forceRefresh: boolean) => Promise<void>;
}

type AnalysisTab =
  | "overview"
  | "skills"
  | "strengths"
  | "improvements"
  | "ats"
  | "rubric";

const TAB_LABELS: Record<AnalysisTab, string> = {
  overview: "Resume Overview",
  skills: "Skills Analysis",
  strengths: "Strengths",
  improvements: "Improvement Suggestions",
  ats: "ATS-Friendly Review",
  rubric: "Score Rubric (5x20)",
};

const RUBRIC_LABELS: Array<{ key: keyof ResumeAnalysisResponse["rubric_breakdown"]; label: string }> = [
  { key: "clarity", label: "Clarity" },
  { key: "structure", label: "Structure" },
  { key: "technical_relevance", label: "Technical Relevance" },
  { key: "measurable_achievements", label: "Measurable Achievements" },
  { key: "completeness", label: "Completeness" },
];

export function ResumeDashboard({
  resumeDoc,
  jobDescriptions,
  selectedJdId,
  analysis,
  loading,
  error,
  mockAi,
  onSelectJd,
  onAnalyze,
}: ResumeDashboardProps) {
  const [activeTab, setActiveTab] = useState<AnalysisTab>("overview");

  const isReady = resumeDoc.status === "ready";
  const isMockAnalysis = analysis ? Boolean(analysis.is_mock) : mockAi;
  const resumeTruncation = analysis?.truncation?.resume ?? null;
  const jdTruncation = analysis?.truncation?.job_description ?? null;
  const hasTruncation = Boolean(
    resumeTruncation?.was_truncated || jdTruncation?.was_truncated
  );

  return (
    <section className="panel dashboard-panel">
      <div className="dashboard-toolbar">
        <div>
          <h2 className="panel-title">Resume Analyzer Dashboard</h2>
          <p className="muted">
            Selected resume: <strong>{resumeDoc.filename}</strong>
          </p>
        </div>

        <div className="toolbar-controls">
          <select
            value={selectedJdId}
            onChange={(e) => onSelectJd(e.target.value)}
            disabled={loading || !isReady}
            aria-label="Optional target job description"
          >
            <option value="">No target Job Description (general review)</option>
            {jobDescriptions.map((jd) => (
              <option key={jd.id} value={jd.id}>
                Compare JD: {jd.filename}
              </option>
            ))}
          </select>

          <button
            type="button"
            className="btn btn-primary"
            disabled={loading || !isReady}
            onClick={() => void onAnalyze(Boolean(analysis))}
          >
            {analysis ? <RefreshCw size={16} /> : <Sparkles size={16} />}
            {loading
              ? "Analyzing..."
              : analysis
              ? "Re-run Analysis"
              : "Analyze Resume"}
          </button>
        </div>
      </div>

      {isMockAnalysis && (
        <div className="banner banner-warn">
          <strong>Development MOCK_AI Mode:</strong> Resume scores and suggestions
          are heuristic placeholders generated locally without OpenAI API calls.
        </div>
      )}

      {hasTruncation && (
        <div className="banner banner-warn truncation-banner" role="status">
          <div className="truncation-header">
            <AlertTriangle size={16} />
            <strong>Input Text Truncated for Analysis</strong>
          </div>
          <ul className="truncation-list">
            {resumeTruncation?.was_truncated && (
              <li>
                <strong>Resume:</strong> Evaluated{" "}
                {resumeTruncation.evaluated_chars.toLocaleString()} of{" "}
                {resumeTruncation.original_chars.toLocaleString()} characters (limit{" "}
                {resumeTruncation.max_chars.toLocaleString()}). Content past the limit
                was omitted from scoring.
              </li>
            )}
            {jdTruncation?.was_truncated && (
              <li>
                <strong>Job Description:</strong> Evaluated{" "}
                {jdTruncation.evaluated_chars.toLocaleString()} of{" "}
                {jdTruncation.original_chars.toLocaleString()} characters (limit{" "}
                {jdTruncation.max_chars.toLocaleString()}). Role keywords beyond the
                limit were omitted.
              </li>
            )}
          </ul>
        </div>
      )}

      {!isReady && (
        <div className="banner banner-warn">
          This resume has status <strong>{resumeDoc.status}</strong> and cannot be
          analyzed until extraction succeeds.
          {resumeDoc.error_message ? ` (${resumeDoc.error_message})` : ""}
        </div>
      )}

      {error && <div className="banner banner-error">{error}</div>}

      {isReady && !analysis && !loading && (
        <div className="empty-state">
          <p>
            No analysis saved yet for <strong>{resumeDoc.filename}</strong>.
          </p>
          <p className="muted">
            Click <strong>Analyze Resume</strong> to generate the rubric score,
            skills breakdown, strengths, improvements, and ATS-readiness review.
          </p>
        </div>
      )}

      {analysis && (
        <>
          <KpiGrid kpis={analysis.kpis} />

          <div className="tabs" role="tablist">
            {(Object.keys(TAB_LABELS) as AnalysisTab[]).map((tab) => (
              <button
                key={tab}
                type="button"
                role="tab"
                aria-selected={activeTab === tab}
                className={`tab-btn ${activeTab === tab ? "tab-btn-active" : ""}`}
                onClick={() => setActiveTab(tab)}
              >
                {TAB_LABELS[tab]}
              </button>
            ))}
          </div>

          <div className="tab-body">
            {activeTab === "overview" && (
              <div className="section-stack">
                <div className="card">
                  <h3>Summary</h3>
                  <p>{analysis.overview.summary}</p>
                  <p className="muted">{analysis.overview.skills_summary}</p>
                </div>
                <div className="two-col">
                  <div className="card">
                    <h3>Experience Highlights</h3>
                    <BulletList items={analysis.overview.experience_highlights} />
                  </div>
                  <div className="card">
                    <h3>Projects</h3>
                    <BulletList items={analysis.overview.projects} />
                  </div>
                </div>
                <div className="card">
                  <h3>Education</h3>
                  <BulletList items={analysis.overview.education} />
                </div>
              </div>
            )}

            {activeTab === "skills" && (
              <div className="section-stack">
                <div className="skills-grid">
                  {analysis.skills_analysis.categories.map((cat) => (
                    <div key={cat.category} className="card">
                      <h3>{cat.category}</h3>
                      <div className="chip-row">
                        {cat.skills.map((skill) => (
                          <span key={skill} className="chip">
                            {skill}
                          </span>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
                {analysis.skills_analysis.missing_role_skills.length > 0 && (
                  <div className="card">
                    <h3>Missing Target-Role Skills</h3>
                    <div className="chip-row">
                      {analysis.skills_analysis.missing_role_skills.map((skill) => (
                        <span key={skill} className="chip chip-warn">
                          {skill}
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

            {activeTab === "strengths" && (
              <div className="section-stack">
                {analysis.strengths.map((item, idx) => (
                  <div key={`${item.title}-${idx}`} className="card">
                    <h3>{item.title}</h3>
                    <p>{item.detail}</p>
                    {item.evidence && (
                      <blockquote className="evidence-quote">
                        Evidence: {item.evidence}
                      </blockquote>
                    )}
                  </div>
                ))}
              </div>
            )}

            {activeTab === "improvements" && (
              <div className="section-stack">
                {analysis.improvement_suggestions.map((item, idx) => (
                  <div key={`${item.area}-${idx}`} className="card">
                    <div className="card-tag">{item.area}</div>
                    <p>
                      <strong>Issue:</strong> {item.issue}
                    </p>
                    <p>
                      <strong>Suggestion:</strong> {item.suggestion}
                    </p>
                    {item.original_excerpt && (
                      <p className="excerpt-box excerpt-old">
                        <strong>Original:</strong> {item.original_excerpt}
                      </p>
                    )}
                    {item.rewritten_example && (
                      <p className="excerpt-box excerpt-new">
                        <strong>Stronger Rewrite:</strong> {item.rewritten_example}
                      </p>
                    )}
                  </div>
                ))}
              </div>
            )}

            {activeTab === "ats" && (
              <div className="section-stack">
                <div className="banner banner-info">{analysis.ats_review.disclaimer}</div>
                <div className="card">
                  <h3>Readability Notes</h3>
                  <p>{analysis.ats_review.readability_notes}</p>
                </div>
                <div className="two-col">
                  <div className="card">
                    <h3>Formatting Checks</h3>
                    <BulletList items={analysis.ats_review.formatting_checks} />
                  </div>
                  <div className="card">
                    <h3>Keyword Suggestions</h3>
                    <div className="chip-row">
                      {analysis.ats_review.keyword_suggestions.map((kw) => (
                        <span key={kw} className="chip">
                          {kw}
                        </span>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            )}

            {activeTab === "rubric" && (
              <div className="section-stack">
                {RUBRIC_LABELS.map(({ key, label }) => {
                  const criterion: RubricCriterion = analysis.rubric_breakdown[key];
                  return (
                    <div key={key} className="card">
                      <div className="rubric-row">
                        <h3>{label}</h3>
                        <span className="rubric-score">
                          {criterion.score} / {criterion.max_score}
                        </span>
                      </div>
                      <div className="progress-track">
                        <div
                          className="progress-fill"
                          style={{
                            width: `${(criterion.score / criterion.max_score) * 100}%`,
                          }}
                        />
                      </div>
                      <p>{criterion.explanation}</p>
                      {criterion.evidence.length > 0 && (
                        <BulletList items={criterion.evidence} />
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </>
      )}
    </section>
  );
}

function BulletList({ items }: { items: string[] }) {
  if (items.length === 0) {
    return <p className="muted">None detected.</p>;
  }
  return (
    <ul className="bullet-list">
      {items.map((item, idx) => (
        <li key={`${idx}-${item.slice(0, 20)}`}>{item}</li>
      ))}
    </ul>
  );
}
