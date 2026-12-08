export type DocumentType =
  | "resume"
  | "job_description"
  | "technical_pdf"
  | "project_report"
  | "other";

export type DocumentStatus =
  | "pending"
  | "processing"
  | "ready"
  | "needs_ocr"
  | "failed";

export type MessageRole = "user" | "assistant";

export type CitationStatus = "retrieved_context" | "explicitly_referenced";

export interface UserRegisterRequest {
  email: string;
  password: string;
  full_name?: string | null;
}

export interface UserLoginRequest {
  email: string;
  password: string;
}

export interface UserResponse {
  id: string;
  email: string;
  full_name: string | null;
  is_active: boolean;
  created_at: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  user: UserResponse;
}

export interface ValidationErrorDetail {
  loc: string[];
  msg: string;
  type: string;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  app_name: string;
  version: string;
  environment: string;
  database: "connected" | "disconnected";
  pgvector_enabled: boolean;
  embedding_model: string;
  embedding_dimensions: number;
  mock_ai: boolean;
  detail: string | null;
}

export interface DocumentChunkOut {
  id: string;
  chunk_index: number;
  page_number: number | null;
  content: string;
  chunk_metadata: Record<string, unknown>;
  created_at: string;
}

export interface DocumentItem {
  id: string;
  owner_id: string | null;
  document_type: DocumentType;
  filename: string;
  content_type: string;
  file_size_bytes: number;
  file_hash: string;
  page_count: number | null;
  embedding_model: string | null;
  embedding_dimensions: number | null;
  is_mock_embedded: boolean;
  status: DocumentStatus;
  error_message: string | null;
  chunk_count: number;
  created_at: string;
  updated_at: string;
}

export interface DocumentDetailResponse extends DocumentItem {
  raw_text_preview: string | null;
  chunks: DocumentChunkOut[];
}

export interface DocumentListResponse {
  items: DocumentItem[];
  total: number;
}

export interface DocumentDeleteResponse {
  id: string;
  deleted: boolean;
}

export interface RubricCriterion {
  score: number;
  max_score: number;
  explanation: string;
  evidence: string[];
}

export interface RubricBreakdown {
  clarity: RubricCriterion;
  structure: RubricCriterion;
  technical_relevance: RubricCriterion;
  measurable_achievements: RubricCriterion;
  completeness: RubricCriterion;
}

export interface DashboardKPIs {
  resume_score: number;
  skills_detected: number;
  experience_years: number | null;
  improvement_areas: number;
  score_disclaimer: string;
}

export interface ResumeOverview {
  summary: string;
  experience_highlights: string[];
  education: string[];
  projects: string[];
  skills_summary: string;
}

export interface SkillCategory {
  category: string;
  skills: string[];
}

export interface SkillsAnalysis {
  categories: SkillCategory[];
  missing_role_skills: string[];
}

export interface StrengthItem {
  title: string;
  detail: string;
  evidence: string;
}

export interface ImprovementSuggestion {
  area: string;
  issue: string;
  suggestion: string;
  original_excerpt: string;
  rewritten_example: string;
}

export interface ATSReview {
  formatting_checks: string[];
  keyword_suggestions: string[];
  readability_notes: string;
  disclaimer: string;
}

export interface TextTruncationInfo {
  was_truncated: boolean;
  original_chars: number;
  evaluated_chars: number;
  max_chars: number;
}

export interface AnalysisTruncationMetadata {
  resume: TextTruncationInfo | null;
  job_description: TextTruncationInfo | null;
}

export interface ResumeAnalysisResponse {
  id: string;
  document_id: string;
  job_description_id: string | null;
  model_name: string;
  is_mock: boolean;
  cached: boolean;
  kpis: DashboardKPIs;
  rubric_breakdown: RubricBreakdown;
  overview: ResumeOverview;
  skills_analysis: SkillsAnalysis;
  strengths: StrengthItem[];
  improvement_suggestions: ImprovementSuggestion[];
  ats_review: ATSReview;
  truncation: AnalysisTruncationMetadata;
  created_at: string;
  updated_at: string;
}

export interface ResumeAnalysisListResponse {
  items: ResumeAnalysisResponse[];
  total: number;
}

export interface CitedChunk {
  chunk_id: string;
  chunk_index: number;
  page_number: number | null;
  similarity: number;
  snippet: string;
  excerpt_number: number | null;
  referenced_in_answer: boolean;
  citation_status: CitationStatus;
}

export interface ChatMessage {
  id: string;
  session_id: string;
  role: MessageRole;
  content: string;
  cited_chunks: CitedChunk[];
  retrieved_chunks: CitedChunk[];
  referenced_chunks: CitedChunk[];
  citations_verified: boolean;
  citation_status_note: string | null;
  created_at: string;
}

export interface ChatTurnResponse {
  session_id: string;
  document_id: string;
  user_message: ChatMessage;
  assistant_message: ChatMessage;
}

export interface ChatSessionSummary {
  id: string;
  document_id: string;
  owner_id: string | null;
  title: string;
  message_count: number;
  created_at: string;
  updated_at: string;
}

export interface ChatSessionDetail extends ChatSessionSummary {
  messages: ChatMessage[];
}

export interface ChatSessionListResponse {
  items: ChatSessionSummary[];
  total: number;
}

export interface ChatSessionDeleteResponse {
  id: string;
  deleted: boolean;
}
