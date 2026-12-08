export interface MutableControllerRef {
  current: AbortController | null;
}

export function isAbortError(err: unknown): boolean {
  if (!err || typeof err !== "object") {
    return false;
  }
  const record = err as { name?: unknown };
  return record.name === "AbortError";
}

export function abortController(ref: MutableControllerRef): void {
  if (ref.current) {
    ref.current.abort();
    ref.current = null;
  }
}

export function replaceAbortController(ref: MutableControllerRef): AbortController {
  abortController(ref);
  const next = new AbortController();
  ref.current = next;
  return next;
}
