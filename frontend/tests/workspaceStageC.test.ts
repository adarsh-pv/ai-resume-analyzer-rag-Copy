import assert from "node:assert/strict";
import { describe, it } from "node:test";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";

import { ApiError } from "../src/api/client";
import { RagChatPanel } from "../src/components/RagChatPanel";
import { ResumeDashboard } from "../src/components/ResumeDashboard";
import { partitionMessageCitations } from "../src/components/chatCitations";
import type {
  ChatMessage,
  DocumentItem,
  ResumeAnalysisResponse,
} from "../src/types/api";
import {
  abortController,
  isAbortError,
  replaceAbortController,
} from "../src/utils/requestLifecycle";

function makeDocument(docType: DocumentItem["document_type"] = "resume"): DocumentItem {
  return {
    id: "doc-1",
    owner_id: "user-1",
    document_type: docType,
    filename: docType === "resume" ? "resume.pdf" : "spec.pdf",
    content_type: "application/pdf",
    file_size_bytes: 2048,
    file_hash: "abc123",
    page_count: 2,
    embedding_model: "mock-lexical-hash",
    embedding_dimensions: 1536,
    is_mock_embedded: true,
    status: "ready",
    error_message: null,
    chunk_count: 4,
    created_at: "2026-12-08T10:00:00Z",
    updated_at: "2026-12-08T10:00:00Z",
  };
}

function makeAnalysis(overrides?: Partial<ResumeAnalysisResponse>): ResumeAnalysisResponse {
  const criterion = {
    score: 16,
    max_score: 20,
    explanation: "Clear phrasing.",
    evidence: ["Built FastAPI APIs."],
  };
  return {
    id: "an-1",
    document_id: "doc-1",
    job_description_id: null,
    model_name: "gpt-4o-mini",
    is_mock: false,
    cached: false,
    kpis: {
      resume_score: 80,
      skills_detected: 6,
      experience_years: 4,
      improvement_areas: 1,
      score_disclaimer: "Heuristic quality indicator.",
    },
    rubric_breakdown: {
      clarity: criterion,
      structure: criterion,
      technical_relevance: criterion,
      measurable_achievements: criterion,
      completeness: criterion,
    },
    overview: {
      summary: "Strong backend engineer.",
      experience_highlights: ["4 years Python/FastAPI"],
      education: ["B.Tech CS"],
      projects: ["RAG Reader"],
      skills_summary: "Python, FastAPI, PostgreSQL",
    },
    skills_analysis: {
      categories: [{ category: "Backend", skills: ["FastAPI", "PostgreSQL"] }],
      missing_role_skills: [],
    },
    strengths: [{ title: "RAG", detail: "pgvector experience", evidence: "pgvector HNSW" }],
    improvement_suggestions: [
      {
        area: "Impact",
        issue: "Add latency figures.",
        suggestion: "Measure p95 latency.",
        original_excerpt: "Built API",
        rewritten_example: "Built API with 120ms p95",
      },
    ],
    ats_review: {
      formatting_checks: ["Clean text layout."],
      keyword_suggestions: ["Docker"],
      readability_notes: "Easy to scan.",
      disclaimer: "Readability heuristics only.",
    },
    truncation: {
      resume: {
        was_truncated: false,
        original_chars: 1800,
        evaluated_chars: 1800,
        max_chars: 24000,
      },
      job_description: null,
    },
    created_at: "2026-12-08T10:00:00Z",
    updated_at: "2026-12-08T10:00:00Z",
    ...overrides,
  };
}

describe("Stage C workspace integration, citations, truncation, and cancellation", () => {
  it("detects AbortError cleanly without misclassifying ApiError or generic errors", () => {
    const controller = replaceAbortController({ current: null });
    assert.equal(controller.signal.aborted, false);

    const ref = { current: controller };
    const nextController = replaceAbortController(ref);
    assert.equal(controller.signal.aborted, true);
    assert.equal(nextController.signal.aborted, false);

    abortController(ref);
    assert.equal(nextController.signal.aborted, true);
    assert.equal(ref.current, null);

    assert.equal(isAbortError(new DOMException("Aborted", "AbortError")), true);
    assert.equal(isAbortError(new ApiError("Unauthorized", 401)), false);
    assert.equal(isAbortError(new Error("Network failure")), false);
    assert.equal(isAbortError(null), false);
  });

  it("uses analysis.is_mock directly and renders resume + JD truncation warnings accurately", () => {
    const resumeDoc = makeDocument("resume");

    // 1) Analysis explicitly tagged is_mock=true must show MOCK_AI warning even when mockAi prop is false
    const mockTaggedAnalysis = makeAnalysis({
      is_mock: true,
      model_name: "custom-local-model",
      truncation: {
        resume: {
          was_truncated: true,
          original_chars: 25500,
          evaluated_chars: 24000,
          max_chars: 24000,
        },
        job_description: {
          was_truncated: true,
          original_chars: 13500,
          evaluated_chars: 12000,
          max_chars: 12000,
        },
      },
    });
    const htmlWithWarnings = renderToStaticMarkup(
      React.createElement(ResumeDashboard, {
        resumeDoc,
        jobDescriptions: [],
        selectedJdId: "",
        analysis: mockTaggedAnalysis,
        loading: false,
        error: null,
        mockAi: false,
        onSelectJd: () => undefined,
        onAnalyze: async () => undefined,
      })
    );
    assert.ok(htmlWithWarnings.includes("Development MOCK_AI Mode"));
    assert.ok(htmlWithWarnings.includes("Input Text Truncated for Analysis"));
    assert.ok(htmlWithWarnings.includes("24,000"));
    assert.ok(htmlWithWarnings.includes("25,500"));
    assert.ok(htmlWithWarnings.includes("12,000"));
    assert.ok(htmlWithWarnings.includes("13,500"));

    // 2) Real AI analysis must NOT infer mock mode even if model_name looks unfamiliar, and no truncation banner
    const realUntruncatedAnalysis = makeAnalysis({
      is_mock: false,
      model_name: "mock-ai-resume-evaluator", // Deliberate trap: only is_mock controls badge
    });
    const htmlReal = renderToStaticMarkup(
      React.createElement(ResumeDashboard, {
        resumeDoc,
        jobDescriptions: [],
        selectedJdId: "",
        analysis: realUntruncatedAnalysis,
        loading: false,
        error: null,
        mockAi: true,
        onSelectJd: () => undefined,
        onAnalyze: async () => undefined,
      })
    );
    assert.ok(!htmlReal.includes("Development MOCK_AI Mode"));
    assert.ok(!htmlReal.includes("Input Text Truncated for Analysis"));
  });

  it("partitions retrieved vs explicitly referenced chunks and stays backward-compatible with legacy rows", () => {
    const chunkRef = {
      chunk_id: "c-0",
      chunk_index: 0,
      page_number: 1,
      similarity: 0.94,
      snippet: "Uses pgvector HNSW.",
      excerpt_number: 1,
      referenced_in_answer: true,
      citation_status: "explicitly_referenced" as const,
    };
    const chunkCtx = {
      chunk_id: "c-1",
      chunk_index: 2,
      page_number: 2,
      similarity: 0.78,
      snippet: "Additional architecture notes.",
      excerpt_number: 2,
      referenced_in_answer: false,
      citation_status: "retrieved_context" as const,
    };

    const modernMsg: ChatMessage = {
      id: "m-1",
      session_id: "s-1",
      role: "assistant",
      content: "It uses pgvector HNSW (Page 1, Chunk 0).",
      cited_chunks: [chunkRef, chunkCtx],
      retrieved_chunks: [chunkRef, chunkCtx],
      referenced_chunks: [chunkRef],
      citations_verified: false,
      citation_status_note: "Claims are not semantically verified against sources.",
      created_at: "2026-12-08T10:00:00Z",
    };

    const modernPartition = partitionMessageCitations(modernMsg);
    assert.equal(modernPartition.referencedChunks.length, 1);
    assert.equal(modernPartition.contextOnlyChunks.length, 1);
    assert.equal(modernPartition.citationsVerified, false);

    // Legacy message lacking optional Batch 2 fields at runtime
    const legacyMsg = {
      id: "m-legacy",
      session_id: "s-1",
      role: "assistant",
      content: "Legacy answer",
      cited_chunks: [
        {
          chunk_id: "c-old",
          chunk_index: 0,
          page_number: 1,
          similarity: 0.85,
          snippet: "Legacy snippet",
        },
      ],
      created_at: "2026-12-08T09:00:00Z",
    } as unknown as ChatMessage;

    const legacyPartition = partitionMessageCitations(legacyMsg);
    assert.equal(legacyPartition.retrievedChunks.length, 1);
    assert.equal(legacyPartition.referencedChunks.length, 0);
    assert.equal(legacyPartition.contextOnlyChunks.length, 1);
    assert.equal(legacyPartition.citationsVerified, false);
    assert.ok(legacyPartition.statusNote?.includes("not semantically verified"));

    // Verify rendered RagChatPanel HTML cleanly distinguishes sections and avoids "verified" claims
    const chatHtml = renderToStaticMarkup(
      React.createElement(RagChatPanel, {
        document: makeDocument("technical_pdf"),
        sessions: [],
        activeSessionId: "s-1",
        messages: [modernMsg, legacyMsg],
        loadingHistory: false,
        sending: true,
        error: null,
        mockAi: false,
        onSelectSession: async () => undefined,
        onDeleteSession: async () => undefined,
        onSendQuestion: async () => true,
      })
    );
    assert.ok(chatHtml.includes("1 referenced in answer • 2 retrieved context"));
    assert.ok(chatHtml.includes("Referenced in Answer (1)"));
    assert.ok(chatHtml.includes("Retrieved Context (1)"));
    assert.ok(chatHtml.includes("Explicitly Referenced"));
    assert.ok(chatHtml.includes("Unverified citations:"));
    assert.ok(chatHtml.includes('maxLength="4000"'));
    assert.ok(chatHtml.includes("Searching document chunks and generating answer..."));
  });
});
