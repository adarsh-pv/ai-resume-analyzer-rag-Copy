import assert from "node:assert/strict";
import { afterEach, beforeEach, describe, it } from "node:test";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";

import App from "../src/App";
import { AuthContext, AuthProvider } from "../src/auth/AuthContext";
import { validateLoginForm, validateRegisterForm } from "../src/auth/authValidation";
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

describe("Stage B auth validation, UI gating, and session flow", () => {
  let mockStorage: MemoryStorage;
  let unsubscribeUnauthorized: (() => void) | null = null;

  beforeEach(() => {
    mockStorage = new MemoryStorage();
    Object.defineProperty(globalThis, "localStorage", {
      configurable: true,
      writable: true,
      value: mockStorage,
    });
    clearStoredToken();
  });

  afterEach(() => {
    unsubscribeUnauthorized?.();
    unsubscribeUnauthorized = null;
    clearStoredToken();
    globalThis.fetch = originalFetch;
    if (originalStorageDescriptor) {
      Object.defineProperty(globalThis, "localStorage", originalStorageDescriptor);
    } else {
      delete (globalThis as Record<string, unknown>).localStorage;
    }
  });

  it("validates login and registration inputs consistently with backend constraints", () => {
    assert.equal(validateLoginForm("", "pw").error, "Email address is required.");
    assert.equal(validateLoginForm("bad-email", "pw").error, "Enter a valid email address.");
    assert.equal(validateLoginForm("user@example.com", "").error, "Password is required.");

    const validLogin = validateLoginForm("  User@Example.com ", "Secret123!");
    assert.equal(validLogin.error, null);
    assert.deepEqual(validLogin.payload, {
      email: "user@example.com",
      password: "Secret123!",
    });

    assert.equal(
      validateRegisterForm("user@example.com", "short", "").error,
      "Password must be at least 8 characters long."
    );
    const validRegister = validateRegisterForm(" Ada@Example.com ", "Password123!", "  Ada Lovelace ");
    assert.equal(validRegister.error, null);
    assert.deepEqual(validRegister.payload, {
      email: "ada@example.com",
      password: "Password123!",
      full_name: "Ada Lovelace",
    });

    const blankName = validateRegisterForm("ada@example.com", "Password123!", "   ");
    assert.equal(blankName.payload?.full_name, null);
  });

  it("gates unauthenticated users away from the workspace and renders workspace only when authenticated", () => {
    // 1) Startup initialization shows restoring screen with no workspace access
    const initHtml = renderToStaticMarkup(
      React.createElement(AuthProvider, null, React.createElement(App))
    );
    assert.ok(initHtml.includes("Restoring session..."));
    assert.ok(!initHtml.includes("Upload Document"));
    assert.ok(!initHtml.includes("Resume Analyzer Dashboard"));

    const noop = async () => {
      throw new Error("not used in render test");
    };

    // 2) Unauthenticated after initialization shows AuthScreen (Login / Register), not workspace
    const unauthHtml = renderToStaticMarkup(
      React.createElement(
        AuthContext.Provider,
        {
          value: {
            user: null,
            initializing: false,
            sessionNotice: "Your session expired or is no longer valid. Please sign in again.",
            clearSessionNotice: () => undefined,
            login: noop,
            register: noop,
            logout: () => undefined,
          },
        },
        React.createElement(App)
      )
    );
    assert.ok(unauthHtml.includes("Sign in to your workspace"));
    assert.ok(unauthHtml.includes("Create Account"));
    assert.ok(unauthHtml.includes("Your session expired"));
    assert.ok(!unauthHtml.includes("Upload Document"));
    assert.ok(!unauthHtml.includes("Sign Out"));

    // 3) Authenticated state unlocks workspace + shows user pill and Sign Out
    const authHtml = renderToStaticMarkup(
      React.createElement(
        AuthContext.Provider,
        {
          value: {
            user: {
              id: "u-9",
              email: "ada@example.com",
              full_name: "Ada Lovelace",
              is_active: true,
              created_at: "2026-12-08T10:00:00Z",
            },
            initializing: false,
            sessionNotice: null,
            clearSessionNotice: () => undefined,
            login: noop,
            register: noop,
            logout: () => undefined,
          },
        },
        React.createElement(App)
      )
    );
    assert.ok(authHtml.includes("Upload Document"));
    assert.ok(authHtml.includes("Ada Lovelace"));
    assert.ok(authHtml.includes("Sign Out"));
    assert.ok(!authHtml.includes("Sign in to your workspace"));
  });

  it("supports register -> getMe -> page refresh restore -> logout -> re-login -> expired 401", async () => {
    const unauthorizedEvents: UnauthorizedContext[] = [];
    unsubscribeUnauthorized = setUnauthorizedHandler((ctx) => unauthorizedEvents.push(ctx));

    const userObj = {
      id: "u-1",
      email: "stageb@example.com",
      full_name: "Stage B User",
      is_active: true,
      created_at: "2026-12-08T10:00:00Z",
    };

    let activeServerToken = "jwt-initial-register";
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const authHeader = new Headers(init?.headers).get("Authorization");

      if (url.endsWith("/auth/register")) {
        return jsonResponse(
          {
            access_token: activeServerToken,
            token_type: "bearer",
            expires_in: 3600,
            user: userObj,
          },
          { status: 201 }
        );
      }

      if (url.endsWith("/auth/login")) {
        activeServerToken = "jwt-relogin";
        return jsonResponse({
          access_token: activeServerToken,
          token_type: "bearer",
          expires_in: 3600,
          user: userObj,
        });
      }

      if (url.endsWith("/auth/me")) {
        if (authHeader !== `Bearer ${activeServerToken}`) {
          return jsonResponse(
            { detail: { error_code: "invalid_token", message: "Expired token." } },
            { status: 401 }
          );
        }
        return jsonResponse(userObj);
      }

      if (url.includes("/documents")) {
        if (authHeader !== `Bearer ${activeServerToken}`) {
          return jsonResponse(
            { detail: { error_code: "invalid_token", message: "Expired token." } },
            { status: 401 }
          );
        }
        return jsonResponse({ items: [], total: 0 });
      }

      return jsonResponse({}, { status: 404 });
    }) as typeof fetch;

    // 1. Register + persist + validate via getMe
    const reg = await apiClient.register({
      email: "stageb@example.com",
      password: "Password123!",
      full_name: "Stage B User",
    });
    setStoredToken(reg.access_token);
    const me = await apiClient.getMe();
    assert.equal(me.email, "stageb@example.com");

    // 2. Simulated page refresh: token remains in storage and restores via getMe + loads docs
    assert.equal(mockStorage.getItem(AUTH_TOKEN_STORAGE_KEY), "jwt-initial-register");
    const restoredToken = getStoredToken();
    assert.equal(restoredToken, "jwt-initial-register");
    const restoredMe = await apiClient.getMe();
    assert.equal(restoredMe.id, "u-1");
    const docs = await apiClient.listDocuments();
    assert.equal(docs.total, 0);

    // 3. Logout clears token and blocks workspace calls
    clearStoredToken();
    assert.equal(getStoredToken(), null);
    await assert.rejects(
      apiClient.listDocuments(),
      (err: unknown) =>
        err instanceof ApiError && err.status === 401 && err.errorCode === "not_authenticated"
    );
    assert.equal(unauthorizedEvents.length, 0);

    // 4. Login issues fresh token; later token expiration triggers 401 handler once
    const loginResp = await apiClient.login({
      email: "stageb@example.com",
      password: "Password123!",
    });
    setStoredToken(loginResp.access_token);
    assert.equal((await apiClient.getMe()).email, "stageb@example.com");

    // Server rotates/expires token -> active request receives 401 -> clears storage & notifies
    activeServerToken = "rotated-on-server";
    await assert.rejects(
      apiClient.listDocuments(),
      (err: unknown) => err instanceof ApiError && err.status === 401
    );
    assert.equal(getStoredToken(), null);
    assert.equal(unauthorizedEvents.length, 1);
  });
});
