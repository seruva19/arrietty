export type ApiErrorFields = Readonly<Record<string, unknown>>;

export const MAX_USER_ERROR_LENGTH = 500;
const RESERVED = new Set(["code", "status", "message", "hint", "detail"]);

function cleanText(value: unknown): string | null {
  if (typeof value !== "string") return null;
  const text = value.replace(/[\x00-\x1f\x7f]+/g, " ").replace(/\s+/g, " ").trim();
  if (!text || /^[{\[<]/.test(text) || /<\/?[a-z][^>]*>|<!doctype/i.test(text)) return null;
  return text;
}

function limit(text: string, max: number): string {
  return text.length <= max ? text : `${text.slice(0, max - 1)}…`;
}

/** HTTP error with its machine fields and safe display text. */
export class ApiError extends Error {
  [key: string]: unknown;
  readonly code: string;
  readonly status: number;
  readonly hint: string | null;
  readonly responseMessage: string;
  readonly fields: ApiErrorFields;
  readonly current_version: unknown;
  readonly diagnostics: unknown;
  readonly issues: unknown;

  constructor(status: number, code: string, message: string, hint: string | null, fields: ApiErrorFields = {}) {
    const responseMessage = limit(cleanText(message) || `Request failed: ${status}`, 320);
    const cleanHint = cleanText(hint);
    const safeHint = cleanHint ? limit(cleanHint, 160) : null;
    const display = safeHint && safeHint !== responseMessage ? `${responseMessage} Hint: ${safeHint}` : responseMessage;
    super(limit(display, MAX_USER_ERROR_LENGTH));
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.hint = safeHint;
    this.responseMessage = responseMessage;
    this.fields = Object.fromEntries(Object.entries(fields).filter(([key]) => !RESERVED.has(key)));
    this.current_version = this.fields.current_version;
    this.diagnostics = this.fields.diagnostics;
    this.issues = this.fields.issues;
    for (const [key, value] of Object.entries(this.fields)) {
      if (!(key in this)) Object.defineProperty(this, key, { value, enumerable: true, configurable: true, writable: true });
    }
  }
}

export function apiErrorFromPayload(status: number, payload: unknown): ApiError {
  const record: Record<string, unknown> = payload && typeof payload === "object" && !Array.isArray(payload)
    ? payload as Record<string, unknown> : {};
  return new ApiError(
    status,
    typeof record.code === "string" ? record.code : "http_error",
    typeof record.message === "string" ? record.message : "",
    typeof record.hint === "string" ? record.hint : null,
    record,
  );
}

/** Never use raw response text as a fallback: it may be JSON, HTML, or proxy output. */
export async function readApiError(response: Response): Promise<ApiError> {
  let payload: unknown = null;
  try { payload = await response.json(); } catch { /* use a status-only fallback */ }
  return apiErrorFromPayload(response.status, payload);
}

export function userErrorMessage(reason: unknown): string {
  if (reason instanceof ApiError) return reason.message;
  const text = reason instanceof Error ? reason.message : reason;
  return limit(cleanText(text) || "The request failed.", MAX_USER_ERROR_LENGTH);
}

/** Includes machine identity so a changed code or status starts a new failure episode. */
export function failureIdentity(reason: unknown): string {
  if (reason instanceof ApiError) return JSON.stringify([reason.status, reason.code, reason.responseMessage, reason.hint]);
  return JSON.stringify([reason instanceof Error ? reason.name : typeof reason, userErrorMessage(reason)]);
}
