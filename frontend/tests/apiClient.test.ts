import assert from "node:assert/strict";
import { afterEach, beforeEach, describe, it } from "node:test";

import {
  AUTH_TOKEN_STORAGE_KEY,
  ApiError,
  apiClient,
  clearStoredToken,
  getStoredToken,
  setStoredToken,
  setUnauthorizedHandler,
  type UnauthorizedContext,
} from "../src/api/client";

class MemoryStorage implements Storage {
  private readonly store = new Map<string, string>();

  get length(): number {
    return this.store.size;
  }

  clear(): void {
    this.store.clear();
  }

  getItem(key: string): string | null {
    return this.store.get(key) ?? null;
  }

  key(index: number): string | null {
    return Array.from(this.store.keys())[index] ?? null;
  }

  removeItem(key: string): void {
    this.store.delete(key);
  }

  setItem(key: string, value: string): void {
    this.store.set(key, String(value));
  }
}

function jsonResponse(body: unknown, init?: ResponseInit): Response {
  return new Response(JSON.stringify(body), {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
}

const originalFetch = globalThis.fetch;
const originalStorageDescriptor = Object.getOwnPropertyDescriptor(globalThis, "localStorage");

function installLocalStorage(storage: Storage): void {
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    writable: true,
    value: storage,
  });
}

function restoreEnvironment(): void {
  globalThis.fetch = originalFetch;
  if (originalStorageDescriptor) {
    Object.defineProperty(globalThis, "localStorage", originalStorageDescriptor);
  } else {
    delete (globalThis as Record<string, unknown>).localStorage;
  }
}

describe("frontend apiClient Stage A auth and request safety", () => {
  let mockStorage: MemoryStorage;
  let unsubscribeUnauthorized: (() => void) | null = null;

  beforeEach(() => {
    mockStorage = new MemoryStorage();
    installLocalStorage(mockStorage);
    clearStoredToken();
  });

  afterEach(() => {
    unsubscribeUnauthorized?.();
    unsubscribeUnauthorized = null;
    clearStoredToken();
    restoreEnvironment();
  });

  it("persists, reads, normalizes, and clears JWT tokens cleanly", () => {
    assert.equal(getStoredToken(), null);

    setStoredToken("  jwt.token.one  ");
    assert.equal(getStoredToken(), "jwt.token.one");
    assert.equal(mockStorage.getItem(AUTH_TOKEN_STORAGE_KEY), "jwt.token.one");

    setStoredToken("   ");
    assert.equal(getStoredToken(), null);
    assert.equal(mockStorage.getItem(AUTH_TOKEN_STORAGE_KEY), null);
  });

  it("attaches Bearer token to protected endpoints and omits it on public/auth endpoints", async () => {
    const calls: Array<{ url: string; authHeader: string | null }> = [];
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const headers = new Headers(init?.headers);
      calls.push({ url: String(input), authHeader: headers.get("Authorization") });
      return jsonResponse({ items: [], total: 0 });
    }) as typeof fetch;

    setStoredToken("token-abc");
    await apiClient.getHealth();
    await apiClient.login({ email: "a@example.com", password: "Password123!" });
    await apiClient.register({
      email: "b@example.com",
      password: "Password123!",
      full_name: "Ada",
    });
    await apiClient.getMe();
    await apiClient.listDocuments({ documentType: "resume", limit: 25 });
    await apiClient.listResumeAnalyses("doc-1", { includeMock: true });

    assert.equal(calls[0].url, "/api/v1/health");
    assert.equal(calls[0].authHeader, null);

    assert.equal(calls[1].url, "/api/v1/auth/login");
    assert.equal(calls[1].authHeader, null);

    assert.equal(calls[2].url, "/api/v1/auth/register");
    assert.equal(calls[2].authHeader, null);

    assert.equal(calls[3].url, "/api/v1/auth/me");
    assert.equal(calls[3].authHeader, "Bearer token-abc");

    assert.equal(calls[4].url, "/api/v1/documents?limit=25&document_type=resume");
    assert.equal(calls[4].authHeader, "Bearer token-abc");

    assert.equal(calls[5].url, "/api/v1/resumes/doc-1/analyses?include_mock=true");
    assert.equal(calls[5].authHeader, "Bearer token-abc");

    // login() and register() do not silently persist tokens themselves
    clearStoredToken();
    globalThis.fetch = (async () =>
      jsonResponse({
        access_token: "returned-by-server",
        token_type: "bearer",
        expires_in: 3600,
        user: {
          id: "u1",
          email: "a@example.com",
          full_name: null,
          is_active: true,
          created_at: "2026-12-08T10:00:00Z",
        },
      })) as typeof fetch;
    const loginResp = await apiClient.login({ email: "a@example.com", password: "Password123!" });
    assert.equal(loginResp.access_token, "returned-by-server");
    assert.equal(getStoredToken(), null);
  });

  it("handles cross-tab localStorage.removeItem and storage write failure/recovery cleanly", () => {
    setStoredToken("session-token-1");
    assert.equal(getStoredToken(), "session-token-1");

    // Simulate another browser tab logging out by deleting the key directly
    mockStorage.removeItem(AUTH_TOKEN_STORAGE_KEY);
    assert.equal(getStoredToken(), null);

    // Simulate localStorage.setItem throwing QuotaExceededError -> falls back to in-memory
    const failingWriteStorage: Storage = {
      get length() {
        return mockStorage.length;
      },
      clear: () => mockStorage.clear(),
      getItem: (k) => mockStorage.getItem(k),
      key: (i) => mockStorage.key(i),
      removeItem: (k) => mockStorage.removeItem(k),
      setItem: () => {
        throw new Error("QuotaExceededError");
      },
    };
    installLocalStorage(failingWriteStorage);
    setStoredToken("memory-only-token");
    assert.equal(getStoredToken(), "memory-only-token");

    // Storage recovers -> write succeeds and normal removeItem works again
    installLocalStorage(mockStorage);
    setStoredToken("recovered-token");
    assert.equal(mockStorage.getItem(AUTH_TOKEN_STORAGE_KEY), "recovered-token");
    assert.equal(getStoredToken(), "recovered-token");

    mockStorage.removeItem(AUTH_TOKEN_STORAGE_KEY);
    assert.equal(getStoredToken(), null);
  });

  it("fails fast on protected requests without token while allowing public endpoints", async () => {
    const events: UnauthorizedContext[] = [];
    unsubscribeUnauthorized = setUnauthorizedHandler((ctx) => events.push(ctx));

    let fetchCount = 0;
    globalThis.fetch = (async () => {
      fetchCount += 1;
      return jsonResponse({
        status: "ok",
        app_name: "Test",
        version: "0.1.0",
        environment: "dev",
        database: "connected",
        pgvector_enabled: true,
        embedding_model: "mock",
        embedding_dimensions: 1536,
        mock_ai: true,
        detail: null,
      });
    }) as typeof fetch;

    clearStoredToken();
    await assert.rejects(
      apiClient.listDocuments(),
      (err: unknown) =>
        err instanceof ApiError &&
        err.status === 401 &&
        err.errorCode === "not_authenticated"
    );
    await assert.rejects(
      apiClient.getMe(),
      (err: unknown) =>
        err instanceof ApiError &&
        err.status === 401 &&
        err.errorCode === "not_authenticated"
    );
    assert.equal(fetchCount, 0);
    assert.equal(events.length, 0);

    const health = await apiClient.getHealth();
    assert.equal(health.status, "ok");
    assert.equal(fetchCount, 1);
  });

  it("attaches Bearer token on FormData uploads without setting Content-Type and forwards AbortSignal", async () => {
    const captured: Array<{ contentType: string | null; auth: string | null; signal?: AbortSignal | null }> = [];
    globalThis.fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
      const headers = new Headers(init?.headers);
      captured.push({
        contentType: headers.get("Content-Type"),
        auth: headers.get("Authorization"),
        signal: init?.signal,
      });
      return jsonResponse({ id: "doc-1", status: "ready" });
    }) as typeof fetch;

    setStoredToken("upload-jwt");
    const controller = new AbortController();
    const fakeFile = new File(["hello resume"], "resume.txt", { type: "text/plain" });
    await apiClient.uploadDocument(fakeFile, "resume", { signal: controller.signal });

    assert.equal(captured[0].auth, "Bearer upload-jwt");
    assert.equal(captured[0].contentType, null);
    assert.equal(captured[0].signal, controller.signal);
  });

  it("clears active token and triggers onUnauthorized once on active 401", async () => {
    const events: UnauthorizedContext[] = [];
    unsubscribeUnauthorized = setUnauthorizedHandler((ctx) => events.push(ctx));

    setStoredToken("expired-token");
    globalThis.fetch = (async () =>
      jsonResponse(
        { detail: { error_code: "invalid_token", message: "Could not validate credentials." } },
        { status: 401 }
      )) as typeof fetch;

    const [r1, r2] = await Promise.allSettled([
      apiClient.getMe(),
      apiClient.listDocuments(),
    ]);

    assert.equal(r1.status, "rejected");
    assert.equal(r2.status, "rejected");
    assert.equal(getStoredToken(), null);
    assert.equal(events.length, 1);
    assert.equal(events[0].errorCode, "invalid_token");
  });

  it("ignores stale in-flight 401 responses after user logs in with a newer token", async () => {
    const events: UnauthorizedContext[] = [];
    unsubscribeUnauthorized = setUnauthorizedHandler((ctx) => events.push(ctx));

    let resolveStale!: (resp: Response) => void;
    const stalePromise = new Promise<Response>((resolve) => {
      resolveStale = resolve;
    });

    let callIndex = 0;
    globalThis.fetch = (async () => {
      callIndex += 1;
      if (callIndex === 1) {
        return stalePromise;
      }
      return jsonResponse({
        id: "user-2",
        email: "new@example.com",
        full_name: "New User",
        is_active: true,
        created_at: "2026-12-08T10:00:00Z",
      });
    }) as typeof fetch;

    setStoredToken("old-token");
    const staleCall = apiClient.listDocuments();

    // User re-authenticates while the old request is still in-flight
    setStoredToken("fresh-valid-token");
    const freshUser = await apiClient.getMe();
    assert.equal(freshUser.email, "new@example.com");

    // Old request finally settles with 401 -> must NOT wipe fresh-valid-token or fire onUnauthorized
    resolveStale(
      jsonResponse(
        { detail: { error_code: "token_expired", message: "Expired." } },
        { status: 401 }
      )
    );

    await assert.rejects(staleCall, (err: unknown) => err instanceof ApiError && err.status === 401);
    assert.equal(getStoredToken(), "fresh-valid-token");
    assert.equal(events.length, 0);
  });

  it("never triggers session invalidation when /auth/login returns 401", async () => {
    const events: UnauthorizedContext[] = [];
    unsubscribeUnauthorized = setUnauthorizedHandler((ctx) => events.push(ctx));

    globalThis.fetch = (async () =>
      jsonResponse(
        { detail: { error_code: "invalid_credentials", message: "Invalid email or password." } },
        { status: 401 }
      )) as typeof fetch;

    await assert.rejects(
      apiClient.login({ email: "wrong@example.com", password: "bad" }),
      (err: unknown) =>
        err instanceof ApiError &&
        err.status === 401 &&
        err.errorCode === "invalid_credentials"
    );
    assert.equal(events.length, 0);
  });

  it("parses FastAPI 422 validation errors (envelope and raw array) and 429 Retry-After", async () => {
    // 1) Custom error envelope from backend/app/core/errors.py
    globalThis.fetch = (async () =>
      jsonResponse(
        {
          detail: {
            error_code: "validation_error",
            message: "Request validation failed.",
            errors: [
              {
                loc: ["body", "password"],
                msg: "String should have at least 8 characters",
                type: "string_too_short",
              },
            ],
          },
        },
        { status: 422 }
      )) as typeof fetch;

    await assert.rejects(
      apiClient.register({ email: "a@b.com", password: "123" }),
      (err: unknown) =>
        err instanceof ApiError &&
        err.status === 422 &&
        err.errorCode === "validation_error" &&
        err.message.includes("password: String should have at least 8 characters") &&
        err.validationErrors.length === 1
    );

    // 2) Standard FastAPI array detail
    setStoredToken("valid-test-token");
    globalThis.fetch = (async () =>
      jsonResponse(
        {
          detail: [
            { loc: ["query", "limit"], msg: "Input should be <= 100", type: "less_than_equal" },
          ],
        },
        { status: 422 }
      )) as typeof fetch;

    await assert.rejects(
      apiClient.listDocuments({ limit: 500 }),
      (err: unknown) =>
        err instanceof ApiError &&
        err.status === 422 &&
        err.message.includes("limit: Input should be <= 100")
    );

    // 3) 429 rate-limit with Retry-After header
    globalThis.fetch = (async () =>
      jsonResponse(
        {
          detail: {
            error_code: "rate_limit_exceeded",
            message: "Too many requests. Please wait before retrying.",
          },
        },
        { status: 429, headers: { "Retry-After": "42" } }
      )) as typeof fetch;

    await assert.rejects(
      apiClient.analyzeResume("doc-1"),
      (err: unknown) =>
        err instanceof ApiError &&
        err.status === 429 &&
        err.errorCode === "rate_limit_exceeded" &&
        err.retryAfterSeconds === 42 &&
        err.message.includes("42s")
    );

    // 4) 429 rate-limit without Retry-After header
    globalThis.fetch = (async () =>
      jsonResponse({}, { status: 429 })) as typeof fetch;

    await assert.rejects(
      apiClient.analyzeResume("doc-1"),
      (err: unknown) =>
        err instanceof ApiError &&
        err.status === 429 &&
        err.errorCode === "rate_limit_exceeded" &&
        err.retryAfterSeconds === null &&
        err.message.includes("Too many requests")
    );

    // 5) Non-JSON proxy 502 fallback
    globalThis.fetch = (async () =>
      new Response("Bad Gateway", {
        status: 502,
        headers: { "Content-Type": "text/plain" },
      })) as typeof fetch;

    await assert.rejects(
      apiClient.listDocuments(),
      (err: unknown) =>
        err instanceof ApiError &&
        err.status === 502 &&
        err.message.includes("Backend unreachable (502)")
    );
  });
});
