import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, apiErrorFromPayload, MAX_USER_ERROR_LENGTH, userErrorMessage } from "./studio-api-errors";
import { fetchJson } from "./studio-utils";
import { queryReviews, ReviewRequestError, saveBest, saveRating } from "./studio-review-requests";
import { exportScoreRequest, importScoreRequest, validateScoreRequest } from "./score/score-requests";

function response(status: number, payload: unknown): Response {
  return new Response(JSON.stringify(payload), { status, headers: { "Content-Type": "application/json" } });
}

async function failure(work: () => Promise<unknown>): Promise<unknown> {
  try { await work(); throw new Error("Expected request failure"); } catch (reason) { return reason; }
}

afterEach(() => vi.unstubAllGlobals());

describe("structured API errors", () => {
  it("retains arbitrary codes and semantic fields while displaying message and hint", async () => {
    const diagnostics = [{ code: "stale", message: "Evidence changed" }];
    const issues = [{ field: "score" }];
    vi.stubGlobal("fetch", vi.fn().mockImplementation(async () => response(409, {
      code: "custom/conflict-v7", message: "Evidence changed.", hint: "Refresh and retry.",
      current_version: 7, diagnostics, issues, retry_after: 5,
    })));
    const error = await failure(() => fetchJson("/api/example"));
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({
      status: 409, code: "custom/conflict-v7", responseMessage: "Evidence changed.",
      message: "Evidence changed. Hint: Refresh and retry.", hint: "Refresh and retry.",
      current_version: 7, diagnostics, issues, retry_after: 5,
    });
  });

  it("uses bounded readable fallbacks and never exposes HTML, JSON, or a legacy alias", async () => {
    vi.stubGlobal("fetch", vi.fn().mockImplementation(async () => new Response("<html>private proxy output</html>", {
      status: 502, headers: { "Content-Type": "text/html" },
    })));
    const error = await failure(() => fetchJson("/api/example"));
    expect(error).toMatchObject({ status: 502, code: "http_error", message: "Request failed: 502", hint: null });
    const markup = apiErrorFromPayload(500, { code: "bad", message: "<html>private</html>", hint: '{"secret":true}' });
    expect(markup.message).toBe("Request failed: 500");
    expect(markup.hint).toBeNull();
    // A legacy body is deliberately rejected rather than interpreted or retained.
    const legacy = apiErrorFromPayload(400, { detail: "old private response" });
    expect(legacy.message).toBe("Request failed: 400");
    expect(legacy).not.toHaveProperty("detail");
    expect(legacy.fields).not.toHaveProperty("detail");
    expect(userErrorMessage(new Error("x".repeat(2000))).length).toBeLessThanOrEqual(MAX_USER_ERROR_LENGTH);
  });

  it("preserves caller transport options and multipart bodies on success", async () => {
    const fetcher = vi.fn().mockImplementation(async () => response(200, { accepted: true }));
    vi.stubGlobal("fetch", fetcher);
    const form = new FormData();
    form.append("audio", "sample");
    const signal = new AbortController().signal;
    const options: RequestInit = { method: "POST", headers: { "X-Test": "yes" }, body: form, signal };
    await expect(fetchJson("/api/upload", options)).resolves.toEqual({ accepted: true });
    expect(fetcher).toHaveBeenCalledWith("/api/upload", options);
  });

  it("keeps review errors typed, including versions and diagnostics for every caller", async () => {
    const payload = { code: "review.stale", message: "Review changed.", hint: "Reload review.", current_version: 4, diagnostics: [{ code: "stale" }] };
    const fetcher = vi.fn().mockImplementation(async () => response(409, payload));
    vi.stubGlobal("fetch", fetcher);
    const ref = { run_id: "r", artifact_id: "a" };
    const signal = new AbortController().signal;
    for (const work of [
      () => queryReviews([ref], signal),
      () => saveRating(ref, 3, 3, "user"),
      () => saveBest(ref, true, 3, "user"),
    ]) {
      const error = await failure(work);
      expect(error).toBeInstanceOf(ReviewRequestError);
      expect(error).toMatchObject({ status: 409, code: "review.stale", current_version: 4,
        diagnostics: payload.diagnostics, message: "Review changed. Hint: Reload review.", hint: "Reload review." });
    }
    expect(fetcher.mock.calls[0][1]).toMatchObject({ method: "POST", signal });
    expect(JSON.parse(String(fetcher.mock.calls[1][1].body))).toMatchObject({ expected_version: 3, value: 3, source: "user" });
    expect(JSON.parse(String(fetcher.mock.calls[2][1].body))).toMatchObject({ expected_version: 3, selected: true, source: "user" });
  });

  it("keeps review success validation and uses a typed non-JSON fallback", async () => {
    const fetcher = vi.fn()
      .mockResolvedValueOnce(new Response("private output", { status: 503, headers: { "Content-Type": "text/plain" } }))
      .mockResolvedValueOnce(response(200, { scope: "wrong", ratings: [], bests: [] }));
    vi.stubGlobal("fetch", fetcher);
    const error = await failure(() => queryReviews([]));
    expect(error).toBeInstanceOf(ReviewRequestError);
    expect(error).toMatchObject({ status: 503, message: "Request failed: 503", hint: null });
    await expect(queryReviews([])).rejects.toThrow("Invalid review batch.");
  });

  it("preserves score request packets and structured errors for validate, export, and import", async () => {
    const issues = [{ field: "notes", message: "Missing lyric" }];
    const fetcher = vi.fn().mockImplementation(async () => response(422, { code: "score.invalid", message: "Invalid score.", hint: "Add a lyric.", issues }));
    vi.stubGlobal("fetch", fetcher);
    const file = new File([new Uint8Array([77, 84, 104, 100])], "song.mid", { type: "audio/midi" });
    Object.defineProperty(file, "arrayBuffer", { value: async () => new Uint8Array([77, 84, 104, 100]).buffer });
    for (const work of [
      () => validateScoreRequest("score text", "nnsvs", { key_shift: 2 }),
      () => exportScoreRequest("score text", "midi"),
      () => importScoreRequest(file),
    ]) {
      expect(await failure(work)).toMatchObject({ status: 422, code: "score.invalid", issues,
        message: "Invalid score. Hint: Add a lyric.", hint: "Add a lyric." });
    }
    expect(JSON.parse(String(fetcher.mock.calls[0][1].body))).toEqual({ score: "score text", target: "nnsvs", context: { key_shift: 2 } });
    expect(JSON.parse(String(fetcher.mock.calls[1][1].body))).toEqual({ score: "score text", format: "midi" });
    expect(JSON.parse(String(fetcher.mock.calls[2][1].body))).toEqual({ filename: "song.mid", content: "TVRoZA==" });
  });
});
