import { useState, type FormEvent } from "react";
import { KeyRound, LogIn, UserPlus } from "lucide-react";
import { ApiError } from "../api/client";
import { useAuth } from "../auth/AuthContext";
import { validateLoginForm, validateRegisterForm } from "../auth/authValidation";

type AuthMode = "login" | "register";

function formatAuthError(err: unknown): string {
  if (err instanceof ApiError) {
    if (err.errorCode === "email_already_registered") {
      return "An account with this email already exists. Try signing in instead.";
    }
    return err.message;
  }
  return err instanceof Error ? err.message : "Authentication request failed.";
}

export function AuthScreen() {
  const { login, register, sessionNotice, clearSessionNotice } = useAuth();
  const [mode, setMode] = useState<AuthMode>("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fullName, setFullName] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  function switchMode(nextMode: AuthMode) {
    if (nextMode === mode || submitting) return;
    setMode(nextMode);
    setPassword("");
    setError(null);
    clearSessionNotice();
  }

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (submitting) return;

    setError(null);
    clearSessionNotice();

    if (mode === "login") {
      const validation = validateLoginForm(email, password);
      if (!validation.payload) {
        setError(validation.error);
        return;
      }
      setSubmitting(true);
      try {
        await login(validation.payload);
      } catch (err) {
        setError(formatAuthError(err));
      } finally {
        setSubmitting(false);
      }
      return;
    }

    const validation = validateRegisterForm(email, password, fullName);
    if (!validation.payload) {
      setError(validation.error);
      return;
    }
    setSubmitting(true);
    try {
      await register(validation.payload);
    } catch (err) {
      setError(formatAuthError(err));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="auth-stage">
      <section className="panel auth-card" aria-labelledby="auth-heading">
        <div className="auth-card-header">
          <div className="auth-icon-badge" aria-hidden="true">
            <KeyRound size={20} />
          </div>
          <div>
            <h2 id="auth-heading" className="panel-title">
              {mode === "login" ? "Sign in to your workspace" : "Create your account"}
            </h2>
            <p className="muted">
              {mode === "login"
                ? "Access your uploaded resumes, rubric analyses, and RAG chats."
                : "Register to upload documents and run isolated RAG sessions."}
            </p>
          </div>
        </div>

        <div className="auth-mode-tabs" role="tablist" aria-label="Authentication mode">
          <button
            type="button"
            role="tab"
            aria-selected={mode === "login"}
            className={`tab-btn ${mode === "login" ? "tab-btn-active" : ""}`}
            disabled={submitting}
            onClick={() => switchMode("login")}
          >
            Sign In
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "register"}
            className={`tab-btn ${mode === "register" ? "tab-btn-active" : ""}`}
            disabled={submitting}
            onClick={() => switchMode("register")}
          >
            Create Account
          </button>
        </div>

        {sessionNotice && <div className="banner banner-warn">{sessionNotice}</div>}
        {error && <div className="banner banner-error" role="alert">{error}</div>}

        <form onSubmit={handleSubmit} className="auth-form" noValidate>
          {mode === "register" && (
            <label className="field">
              <span>Full name (optional)</span>
              <input
                type="text"
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                placeholder="Ada Lovelace"
                autoComplete="name"
                maxLength={255}
                disabled={submitting}
              />
            </label>
          )}

          <label className="field">
            <span>Email address</span>
            <input
              type="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="you@example.com"
              autoComplete="email"
              required
              disabled={submitting}
            />
          </label>

          <label className="field">
            <span>{mode === "register" ? "Password (min 8 characters)" : "Password"}</span>
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder={mode === "register" ? "At least 8 characters" : "Enter password"}
              autoComplete={mode === "login" ? "current-password" : "new-password"}
              required
              disabled={submitting}
            />
          </label>

          <button type="submit" className="btn btn-primary" disabled={submitting}>
            {mode === "login" ? <LogIn size={16} /> : <UserPlus size={16} />}
            {submitting
              ? mode === "login"
                ? "Signing in..."
                : "Creating account..."
              : mode === "login"
              ? "Sign In"
              : "Create Account"}
          </button>
        </form>

        <div className="auth-footer">
          {mode === "login" ? (
            <p className="muted">
              New here?{" "}
              <button
                type="button"
                className="link-btn"
                disabled={submitting}
                onClick={() => switchMode("register")}
              >
                Create an account
              </button>
            </p>
          ) : (
            <p className="muted">
              Already have an account?{" "}
              <button
                type="button"
                className="link-btn"
                disabled={submitting}
                onClick={() => switchMode("login")}
              >
                Sign in instead
              </button>
            </p>
          )}
        </div>
      </section>
    </div>
  );
}
