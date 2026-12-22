import type { ReviewBestRecord, ReviewRatingRecord, ReviewRef, ReviewSource, ReviewValue } from "./studio-types";
import { ApiError, readApiError, type ApiErrorFields } from "./studio-api-errors";

export class ReviewRequestError extends ApiError {
  constructor(status: number, message: string, code = "http_error", hint: string | null = null, fields: ApiErrorFields = {}) {
    super(status, code, message, hint, fields);
    this.name = "ReviewRequestError";
  }
}

type ReviewBatch = { scope: "project-local"; ratings: ReviewRatingRecord[]; bests: ReviewBestRecord[] };

function object(value: unknown): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid review response.");
  return value as Record<string, unknown>;
}
function version(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}
function source(value: unknown): value is ReviewSource | null {
  return value === null || value === "user" || value === "legacy";
}
function timestamp(value: unknown): value is string | null {
  return value === null || typeof value === "string";
}
function rating(value: unknown): ReviewRatingRecord {
  const item = object(value);
  if (typeof item.run_id !== "string" || !item.run_id || typeof item.artifact_id !== "string" || !item.artifact_id ||
      typeof item.workflow !== "string" || !item.workflow || !version(item.version) || !source(item.source) || !timestamp(item.updated_at) ||
      !(item.value === null || (typeof item.value === "number" && Number.isInteger(item.value) && item.value >= 1 && item.value <= 5)) ||
      (item.version === 0 && (item.value !== null || item.source !== null)) || (item.version > 0 && item.source === null)) {
    throw new Error("Invalid rating response.");
  }
  return { run_id: item.run_id, artifact_id: item.artifact_id, workflow: item.workflow, version: item.version,
    value: item.value as ReviewValue, source: item.source, updated_at: item.updated_at };
}
function best(value: unknown): ReviewBestRecord {
  const item = object(value);
  const paired = (item.run_id === null && item.artifact_id === null) ||
    (typeof item.run_id === "string" && !!item.run_id && typeof item.artifact_id === "string" && !!item.artifact_id);
  if (typeof item.workflow !== "string" || !item.workflow || !version(item.version) || !source(item.source) ||
      !timestamp(item.updated_at) || !paired || (item.version === 0 && (item.run_id !== null || item.source !== null)) ||
      (item.version > 0 && item.source === null)) throw new Error("Invalid best decision response.");
  return { workflow: item.workflow, version: item.version, run_id: item.run_id as string | null,
    artifact_id: item.artifact_id as string | null, source: item.source, updated_at: item.updated_at };
}

async function request(path: string, method: "POST" | "PUT", body: unknown, signal?: AbortSignal): Promise<unknown> {
  const response = await fetch(path, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal });
  if (!response.ok) {
    const error = await readApiError(response);
    throw new ReviewRequestError(error.status, error.responseMessage, error.code, error.hint, error.fields);
  }
  let payload: unknown;
  try { payload = await response.json(); } catch { throw new Error("Invalid review response."); }
  return payload;
}

export async function queryReviews(refs: ReviewRef[], signal?: AbortSignal): Promise<ReviewBatch> {
  const payload = object(await request("/api/reviews/query", "POST", { refs }, signal));
  if (payload.scope !== "project-local" || !Array.isArray(payload.ratings) || !Array.isArray(payload.bests)) throw new Error("Invalid review batch.");
  return { scope: "project-local", ratings: payload.ratings.map(rating), bests: payload.bests.map(best) };
}
export async function saveRating(ref: ReviewRef, value: ReviewValue, expectedVersion: number, origin: ReviewSource): Promise<ReviewRatingRecord> {
  return rating(await request("/api/reviews/rating", "PUT", { ...ref, value, expected_version: expectedVersion, source: origin }));
}
export async function saveBest(ref: ReviewRef, selected: boolean, expectedVersion: number, origin: ReviewSource): Promise<ReviewBestRecord> {
  return best(await request("/api/reviews/best", "PUT", { ...ref, selected, expected_version: expectedVersion, source: origin }));
}
