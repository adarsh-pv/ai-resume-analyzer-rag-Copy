import type {
  ChatSessionDeleteResponse,
  ChatSessionDetail,
  ChatSessionListResponse,
  ChatTurnResponse,
  DocumentDeleteResponse,
  DocumentDetailResponse,
  DocumentItem,
  DocumentListResponse,
  DocumentStatus,
  DocumentType,
  HealthResponse,
  ResumeAnalysisListResponse,
  ResumeAnalysisResponse,
  TokenResponse,
  UserLoginRequest,
  UserRegisterRequest,
  UserResponse,
  ValidationErrorDetail,
} from "../types/api";

const metaEnv = (import.meta as { env?: { VITE_API_BASE_URL?: string } }).env;
const API_BASE = (metaEnv?.VITE_API_BASE_URL ?? "").replace(/\/$/, "");
const V1 = `${API_BASE}/api/v1`;

/**
 * Storage key for the Bearer JWT access token.
 *
 * Security trade-off:
 * Persisting the access token in `localStorage` keeps user sessions across reloads
 * without altering backend cookie/CSRF handling, but makes the token readable by
 * any script running on this origin if an XSS vulnerability occurs. Production
 * deployments should pair this with strict output escaping and restrictive CSP
 * headers, or migrate to httpOnly/SameSite cookies on the backend.
 */
export const AUTH_TOKEN_STORAGE_KEY = "ai_resume_rag_access_token";

export interface UnauthorizedContext {
  status: 401;
  url: string;
  errorCode: string | null;
  message: string;
}

export type UnauthorizedHandler = (context: UnauthorizedContext) => void;

export interface RequestOptions {
  signal?: AbortSignal;
}

interface InternalRequestOptions extends RequestOptions {
  requiresAuth?: boolean;
}

let authGeneration = 0;
let memoryFallbackToken: string | null = null;
let storageWriteFailed = false;
let unauthorizedHandler: UnauthorizedHandler | null = null;

function getSafeLocalStorage(): Storage | null {
  try {
    if (typeof globalThis !== "undefined" && "localStorage" in globalThis && globalThis.localStorage) {
      return globalThis.localStorage;
    }
  } catch {
    // Restricted storage access (e.g. sandboxed iframe or privacy mode)
  }
  return null;
}

export function getStoredToken(): string | null {
  const storage = getSafeLocalStorage();
  if (storage) {
    try {
      const value = storage.getItem(AUTH_TOKEN_STORAGE_KEY);
      if (value !== null) {
        return value.trim() || null;
      }
      if (!storageWriteFailed) {
        memoryFallbackToken = null;
        return null;
      }
      return memoryFallbackToken;
    } catch {
      return memoryFallbackToken;
    }
  }
  return memoryFallbackToken;
}

export function setStoredToken(token: string): void {
  const normalized = token.trim();
  if (!normalized) {
    clearStoredToken();
    return;
  }
  authGeneration += 1;
  memoryFallbackToken = normalized;
  const storage = getSafeLocalStorage();
  if (storage) {
    try {
      storage.setItem(AUTH_TOKEN_STORAGE_KEY, normalized);
      storageWriteFailed = false;
    } catch {
      // Fall back to in-memory token only while localStorage writes fail
      storageWriteFailed = true;
    }
  } else {
    storageWriteFailed = false;
  }
}

export function clearStoredToken(): void {
  authGeneration += 1;
  memoryFallbackToken = null;
  const storage = getSafeLocalStorage();
  if (storage) {
    try {
      storage.removeItem(AUTH_TOKEN_STORAGE_KEY);
      storageWriteFailed = false;
    } catch {
      storageWriteFailed = true;
    }
  } else {
    storageWriteFailed = false;
  }
}

export function setUnauthorizedHandler(handler: UnauthorizedHandler | null): () => void {
  unauthorizedHandler = handler;
  return () => {
    if (unauthorizedHandler === handler) {
      unauthorizedHandler = null;
    }
  };
}

export class ApiError extends Error {
  status: number;
  errorCode: string | null;
  retryAfterSeconds: number | null;
  validationErrors: ValidationErrorDetail[];

  constructor(
    message: string,
    status: number,
    errorCode: string | null = null,
    options?: {
      retryAfterSeconds?: number | null;
      validationErrors?: ValidationErrorDetail[];
    }
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.errorCode = errorCode;
    this.retryAfterSeconds = options?.retryAfterSeconds ?? null;
    this.validationErrors = options?.validationErrors ?? [];
  }
}

function parseRetryAfter(headerValue: string | null): number | null {
  if (!headerValue) return null;
  const parsed = Number.parseInt(headerValue.trim(), 10);
  if (Number.isFinite(parsed) && parsed > 0) {
    return parsed;
  }
  return null;
}

function normalizeValidationErrors(rawErrors: unknown): ValidationErrorDetail[] {
  if (!Array.isArray(rawErrors)) return [];
  const normalized: ValidationErrorDetail[] = [];
  for (const item of rawErrors) {
    if (!item || typeof item !== "object") continue;
    const record = item as Record<string, unknown>;
    const loc = Array.isArray(record.loc) ? record.loc.map((part) => String(part)) : [];
    const msg = typeof record.msg === "string" ? record.msg : "Invalid value.";
    const type = typeof record.type === "string" ? record.type : "value_error";
    normalized.push({ loc, msg, type });
  }
  return normalized;
}

function formatValidationSummary(errors: ValidationErrorDetail[]): string | null {
  if (errors.length === 0) return null;
  const parts = errors.slice(0, 3).map((err) => {
    const cleanedLoc =
      err.loc.length > 1 && ["body", "query", "path", "header"].includes(err.loc[0])
        ? err.loc.slice(1)
        : err.loc;
    const field = cleanedLoc.join(".");
    return field ? `${field}: ${err.msg}` : err.msg;
  });
  const suffix = errors.length > 3 ? ` (+${errors.length - 3} more)` : "";
  return `${parts.join("; ")}${suffix}`;
}

async function requestJson<T>(
  url: string,
  init?: RequestInit,
  options?: InternalRequestOptions
): Promise<T> {
  const requiresAuth = options?.requiresAuth ?? true;
  const requestGeneration = authGeneration;
  const sentToken = requiresAuth ? getStoredToken() : null;

  if (requiresAuth && sentToken === null) {
    throw new ApiError(
      "Authentication required. Please sign in.",
      401,
      "not_authenticated"
    );
  }

  const headers = new Headers(init?.headers);
  if (requiresAuth && sentToken && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${sentToken}`);
  }

  const response = await fetch(url, {
    ...init,
    headers,
    signal: options?.signal ?? init?.signal,
  });

  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    let errorCode: string | null = null;
    let validationErrors: ValidationErrorDetail[] = [];
    const retryAfterSeconds = parseRetryAfter(response.headers.get("Retry-After"));
    let parsedJson = false;

    try {
      const payload = (await response.json()) as Record<string, unknown>;
      parsedJson = true;
      const detail = payload?.detail;
      if (typeof detail === "string") {
        message = detail;
      } else if (Array.isArray(detail)) {
        validationErrors = normalizeValidationErrors(detail);
        errorCode = "validation_error";
        message = formatValidationSummary(validationErrors) ?? "Request validation failed.";
      } else if (detail && typeof detail === "object") {
        const detailObj = detail as Record<string, unknown>;
        if (typeof detailObj.error_code === "string") {
          errorCode = detailObj.error_code;
        }
        validationErrors = normalizeValidationErrors(detailObj.errors);
        if (validationErrors.length > 0) {
          const summary = formatValidationSummary(validationErrors);
          message = summary ?? (typeof detailObj.message === "string" ? detailObj.message : message);
        } else if (typeof detailObj.message === "string") {
          message = detailObj.message;
        }
      }
    } catch {
      // Fall back when response body is not JSON (e.g. Vite proxy ECONNREFUSED)
    }

    if (!parsedJson && response.status >= 500) {
      message = `Backend unreachable (${response.status}). Make sure FastAPI is running on http://127.0.0.1:8000.`;
    }

    if (response.status === 429) {
      errorCode = errorCode ?? "rate_limit_exceeded";
      if (retryAfterSeconds !== null) {
        message = `Too many requests. Please wait ${retryAfterSeconds}s before retrying.`;
      } else if (!parsedJson || message === "Request failed (429)") {
        message = "Too many requests. Please wait a moment before retrying.";
      }
    }

    if (
      response.status === 401 &&
      requiresAuth &&
      sentToken !== null &&
      requestGeneration === authGeneration &&
      getStoredToken() === sentToken
    ) {
      // Clear only when the 401 came from the currently active token, ignoring stale pre-login or superseded requests.
      clearStoredToken();
      unauthorizedHandler?.({
        status: 401,
        url,
        errorCode,
        message,
      });
    }

    throw new ApiError(message, response.status, errorCode, {
      retryAfterSeconds,
      validationErrors,
    });
  }

  return (await response.json()) as T;
}

export const apiClient = {
  getHealth: (options?: RequestOptions) =>
    requestJson<HealthResponse>(`${V1}/health`, undefined, {
      ...options,
      requiresAuth: false,
    }),

  /**
   * Register a new user and return a TokenResponse.
   * Persistence responsibility: callers (Stage B `AuthContext`) must call
   * `setStoredToken(response.access_token)` explicitly; this method performs no side effects.
   */
  register: (payload: UserRegisterRequest, options?: RequestOptions) =>
    requestJson<TokenResponse>(
      `${V1}/auth/register`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      { ...options, requiresAuth: false }
    ),

  /**
   * Authenticate an existing user and return a TokenResponse.
   * Persistence responsibility: callers (Stage B `AuthContext`) must call
   * `setStoredToken(response.access_token)` explicitly; this method performs no side effects.
   */
  login: (payload: UserLoginRequest, options?: RequestOptions) =>
    requestJson<TokenResponse>(
      `${V1}/auth/login`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      { ...options, requiresAuth: false }
    ),

  getMe: (options?: RequestOptions) =>
    requestJson<UserResponse>(`${V1}/auth/me`, undefined, {
      ...options,
      requiresAuth: true,
    }),

  listDocuments: (options?: {
    documentType?: DocumentType;
    status?: DocumentStatus;
    limit?: number;
    offset?: number;
    signal?: AbortSignal;
  }) => {
    const params = new URLSearchParams();
    params.set("limit", String(options?.limit ?? 100));
    if (options?.offset !== undefined) {
      params.set("offset", String(options.offset));
    }
    if (options?.documentType) {
      params.set("document_type", options.documentType);
    }
    if (options?.status) {
      params.set("status", options.status);
    }
    return requestJson<DocumentListResponse>(
      `${V1}/documents?${params.toString()}`,
      undefined,
      { signal: options?.signal, requiresAuth: true }
    );
  },

  getDocument: (
    documentId: string,
    options?: { previewChunks?: number; signal?: AbortSignal }
  ) => {
    const params = new URLSearchParams();
    if (options?.previewChunks !== undefined) {
      params.set("preview_chunks", String(options.previewChunks));
    }
    const qs = params.toString();
    return requestJson<DocumentDetailResponse>(
      `${V1}/documents/${documentId}${qs ? `?${qs}` : ""}`,
      undefined,
      { signal: options?.signal, requiresAuth: true }
    );
  },

  uploadDocument: (file: File, documentType: DocumentType, options?: RequestOptions) => {
    const form = new FormData();
    form.append("file", file);
    form.append("document_type", documentType);
    return requestJson<DocumentItem>(
      `${V1}/documents/upload`,
      {
        method: "POST",
        body: form,
      },
      { ...options, requiresAuth: true }
    );
  },

  deleteDocument: (documentId: string, options?: RequestOptions) =>
    requestJson<DocumentDeleteResponse>(
      `${V1}/documents/${documentId}`,
      {
        method: "DELETE",
      },
      { ...options, requiresAuth: true }
    ),

  getLatestResumeAnalysis: (
    documentId: string,
    jobDescriptionId?: string | null,
    options?: { includeMock?: boolean; signal?: AbortSignal }
  ) => {
    const params = new URLSearchParams();
    if (jobDescriptionId) {
      params.set("job_description_id", jobDescriptionId);
    }
    if (options?.includeMock) {
      params.set("include_mock", "true");
    }
    const qs = params.toString();
    return requestJson<ResumeAnalysisResponse>(
      `${V1}/resumes/${documentId}/analysis${qs ? `?${qs}` : ""}`,
      undefined,
      { signal: options?.signal, requiresAuth: true }
    );
  },

  listResumeAnalyses: (
    documentId: string,
    options?: { includeMock?: boolean; signal?: AbortSignal }
  ) => {
    const params = new URLSearchParams();
    if (options?.includeMock) {
      params.set("include_mock", "true");
    }
    const qs = params.toString();
    return requestJson<ResumeAnalysisListResponse>(
      `${V1}/resumes/${documentId}/analyses${qs ? `?${qs}` : ""}`,
      undefined,
      { signal: options?.signal, requiresAuth: true }
    );
  },

  analyzeResume: (
    documentId: string,
    options?: { jobDescriptionId?: string | null; forceRefresh?: boolean; signal?: AbortSignal }
  ) =>
    requestJson<ResumeAnalysisResponse>(
      `${V1}/resumes/${documentId}/analyze`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          job_description_id: options?.jobDescriptionId ?? null,
          force_refresh: options?.forceRefresh ?? false,
        }),
      },
      { signal: options?.signal, requiresAuth: true }
    ),

  listChatSessions: (
    documentId: string,
    options?: { limit?: number; offset?: number; signal?: AbortSignal }
  ) => {
    const params = new URLSearchParams();
    params.set("limit", String(options?.limit ?? 50));
    if (options?.offset !== undefined) {
      params.set("offset", String(options.offset));
    }
    return requestJson<ChatSessionListResponse>(
      `${V1}/documents/${documentId}/chat/sessions?${params.toString()}`,
      undefined,
      { signal: options?.signal, requiresAuth: true }
    );
  },

  getChatSession: (sessionId: string, options?: RequestOptions) =>
    requestJson<ChatSessionDetail>(
      `${V1}/chat/sessions/${sessionId}`,
      undefined,
      { ...options, requiresAuth: true }
    ),

  deleteChatSession: (sessionId: string, options?: RequestOptions) =>
    requestJson<ChatSessionDeleteResponse>(
      `${V1}/chat/sessions/${sessionId}`,
      {
        method: "DELETE",
      },
      { ...options, requiresAuth: true }
    ),

  sendChatMessage: (
    documentId: string,
    question: string,
    sessionId?: string | null,
    options?: { topK?: number; signal?: AbortSignal }
  ) =>
    requestJson<ChatTurnResponse>(
      `${V1}/documents/${documentId}/chat`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          session_id: sessionId ?? null,
          ...(options?.topK !== undefined ? { top_k: options.topK } : {}),
        }),
      },
      { signal: options?.signal, requiresAuth: true }
    ),
};
