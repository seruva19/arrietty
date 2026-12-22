import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SampleRating } from "./SampleReviewControls";
import type { BoundRunArtifact, ReviewBestRecord, ReviewRatingRecord, ReviewRef, ReviewSource, ReviewValue } from "./studio-types";
import { useSampleReviews } from "./useSampleReviews";

const key = (ref: ReviewRef) => JSON.stringify([ref.run_id, ref.artifact_id]);
function sample(run: string, artifact: string, workflow = "Demo"): BoundRunArtifact {
  return { run_id: run, artifact_id: artifact, workflow_name: workflow, run_label: run, kind: "sample",
    name: `${artifact}.wav`, relative_path: `samples/${artifact}.wav`, size_bytes: 1, modified_at: 1 };
}
function response(payload: unknown, status = 200): Response {
  return { ok: status >= 200 && status < 300, status, json: async () => payload } as Response;
}
function Harness({ samples }: { samples: BoundRunArtifact[] }) {
  const reviews = useSampleReviews(samples);
  return <div>{samples.map((item) => <section key={key(item)} data-testid={item.artifact_id}>
    <SampleRating state={reviews.view(item)} onRate={(value) => void reviews.rate(item, value)}
      onBest={() => void reviews.markBest(item)} onRetry={reviews.reload} />
  </section>)}</div>;
}
function service(samples: BoundRunArtifact[]) {
  const workflows = new Map(samples.map((item) => [key(item), item.workflow_name]));
  const ratings = new Map<string, ReviewRatingRecord>();
  const bests = new Map<string, ReviewBestRecord>();
  let failNext = false;
  let gate: Promise<void> | null = null;
  const getRating = (ref: ReviewRef): ReviewRatingRecord => ratings.get(key(ref)) || {
    ...ref, workflow: workflows.get(key(ref)) || "", version: 0, value: null, source: null, updated_at: null,
  };
  const getBest = (workflow: string): ReviewBestRecord => bests.get(workflow) || {
    workflow, version: 0, run_id: null, artifact_id: null, source: null, updated_at: null,
  };
  const fetchMock = vi.fn(async (input: string, init?: RequestInit) => {
    const body = JSON.parse(String(init?.body || "{}")) as Record<string, unknown>;
    if (input === "/api/reviews/query") {
      const refs = body.refs as ReviewRef[];
      const names = [...new Set(refs.map((ref) => workflows.get(key(ref)) || ""))];
      return response({ scope: "project-local", ratings: refs.map(getRating), bests: names.map(getBest) });
    }
    if (gate) await gate;
    if (failNext) { failNext = false; return response({ code: "review.unavailable", message: "offline", hint: "Try again." }, 503); }
    const ref = { run_id: body.run_id as string, artifact_id: body.artifact_id as string };
    const workflow = workflows.get(key(ref)) || "";
    const origin = body.source as ReviewSource;
    if (input === "/api/reviews/rating") {
      const current = getRating(ref);
      if (current.version !== body.expected_version) return response({ code: "review.conflict", message: "conflict", hint: "Reload review.", current_version: current.version }, 409);
      const next: ReviewRatingRecord = { ...ref, workflow, version: current.version + 1,
        value: body.value as ReviewValue, source: origin, updated_at: "now" };
      ratings.set(key(ref), next);
      return response(next);
    }
    if (input === "/api/reviews/best") {
      const current = getBest(workflow);
      if (current.version !== body.expected_version) return response({ code: "review.conflict", message: "conflict", hint: "Reload review.", current_version: current.version }, 409);
      const next: ReviewBestRecord = { workflow, version: current.version + 1,
        run_id: body.selected ? ref.run_id : null, artifact_id: body.selected ? ref.artifact_id : null, source: origin, updated_at: "now" };
      bests.set(workflow, next);
      return response(next);
    }
    return response({ code: "not_found", message: "unexpected", hint: null }, 404);
  });
  return { fetchMock, ratings, bests, getRating, getBest,
    fail: () => { failNext = true; }, wait: (promise: Promise<void> | null) => { gate = promise; } };
}

beforeEach(() => localStorage.clear());
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });

describe("project sample reviews", () => {
  it("loads one shared batch, restores server ratings and best on remount", async () => {
    const a = sample("r1", "a", "Mix:rock");
    const b = sample("r2", "b", "Mix:rock");
    const api = service([a, b]);
    api.ratings.set(key(a), { ...api.getRating(a), version: 2, value: 4, source: "user", updated_at: "now" });
    api.bests.set("Mix:rock", { ...api.getBest("Mix:rock"), version: 3, run_id: b.run_id, artifact_id: b.artifact_id, source: "user", updated_at: "now" });
    vi.stubGlobal("fetch", api.fetchMock);
    const first = render(<Harness samples={[a, b]} />);
    await waitFor(() => expect(within(screen.getByTestId("a")).getByRole("button", { name: "Rate 4 of 5" }).getAttribute("aria-pressed")).toBe("true"));
    expect(within(screen.getByTestId("b")).getByRole("button", { name: "Best ✓" })).toBeTruthy();
    expect(api.fetchMock).toHaveBeenCalledTimes(1);
    first.unmount();
    render(<Harness samples={[a, b]} />);
    await waitFor(() => expect(within(screen.getByTestId("b")).getByRole("button", { name: "Best ✓" })).toBeTruthy());
    expect(api.fetchMock).toHaveBeenCalledTimes(2);
  });

  it("shows saving, failures and conflicts without displaying an unsaved value", async () => {
    const a = sample("r1", "a");
    const api = service([a]);
    vi.stubGlobal("fetch", api.fetchMock);
    render(<Harness samples={[a]} />);
    await waitFor(() => expect((screen.getByRole("button", { name: "Rate 5 of 5" }) as HTMLButtonElement).disabled).toBe(false));
    let release: () => void = () => undefined;
    api.wait(new Promise<void>((resolve) => { release = resolve; }));
    api.fail();
    fireEvent.click(screen.getByRole("button", { name: "Rate 5 of 5" }));
    expect(screen.getByText("Saving review…")).toBeTruthy();
    await act(async () => { release(); });
    await waitFor(() => expect(screen.getByRole("alert").textContent).toContain("could not be confirmed"));
    expect(screen.getByRole("alert").textContent).toContain("Hint: Try again.");
    expect(screen.getByRole("button", { name: "Rate 5 of 5" }).getAttribute("aria-pressed")).toBe("false");
    api.wait(null);
    fireEvent.click(screen.getByRole("button", { name: "Reload review" }));
    await waitFor(() => expect((screen.getByRole("button", { name: "Rate 4 of 5" }) as HTMLButtonElement).disabled).toBe(false));
    api.ratings.set(key(a), { ...api.getRating(a), version: 1, value: 2, source: "user", updated_at: "now" });
    fireEvent.click(screen.getByRole("button", { name: "Rate 4 of 5" }));
    await waitFor(() => expect(screen.getByRole("alert").textContent).toContain("conflict"));
    fireEvent.click(screen.getByRole("button", { name: "Reload review" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Rate 2 of 5" }).getAttribute("aria-pressed")).toBe("true"));
    fireEvent.click(screen.getByRole("button", { name: "Rate 5 of 5" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Rate 5 of 5" }).getAttribute("aria-pressed")).toBe("true"));
    expect(api.getRating(a).version).toBe(2);
  });

  it("imports only identity-matched legacy values into absent records and retains originals", async () => {
    const a = sample("r1", "a", "Mix:rock");
    const api = service([a]);
    const ratingKey = "arrietty:sample-rating:Mix:rock:r1:a";
    const bestKey = "arrietty:best-sample:Mix";
    localStorage.setItem(ratingKey, "4");
    localStorage.setItem(bestKey, "Mix:rock:r1:a");
    vi.stubGlobal("fetch", api.fetchMock);
    const first = render(<Harness samples={[a]} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Best ✓" })).toBeTruthy());
    expect(screen.getByRole("button", { name: "Rate 4 of 5" }).getAttribute("aria-pressed")).toBe("true");
    expect(api.getRating(a).source).toBe("legacy");
    expect(api.getBest("Mix:rock").source).toBe("legacy");
    expect(localStorage.getItem(ratingKey)).toBe("4");
    expect(localStorage.getItem(bestKey)).toBe("Mix:rock:r1:a");
    first.unmount();
    render(<Harness samples={[a]} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Best ✓" })).toBeTruthy());
    expect(api.fetchMock.mock.calls.filter(([url]) => url === "/api/reviews/rating")).toHaveLength(1);
    expect(api.fetchMock.mock.calls.filter(([url]) => url === "/api/reviews/best")).toHaveLength(1);
  });

  it("does not import ambiguous ids or overwrite an existing clear", async () => {
    const a = sample("run:ambiguous", "a");
    const b = sample("r2", "b");
    const api = service([a, b]);
    api.ratings.set(key(b), { ...api.getRating(b), version: 1, value: null, source: "user", updated_at: "now" });
    const firstKey = "arrietty:sample-rating:Demo:run:ambiguous:a";
    const secondKey = "arrietty:sample-rating:Demo:r2:b";
    localStorage.setItem(firstKey, "5");
    localStorage.setItem(secondKey, "5");
    vi.stubGlobal("fetch", api.fetchMock);
    render(<Harness samples={[a, b]} />);
    await waitFor(() => expect((within(screen.getByTestId("a")).getByRole("button", { name: "Rate 1 of 5" }) as HTMLButtonElement).disabled).toBe(false));
    expect(api.fetchMock.mock.calls.filter(([url]) => url === "/api/reviews/rating")).toHaveLength(0);
    expect(api.getRating(a).version).toBe(0);
    expect(api.getRating(b).value).toBeNull();
    expect(localStorage.getItem(firstKey)).toBe("5");
    expect(localStorage.getItem(secondKey)).toBe("5");
  });

  it("does not attach a late response to a different sample", async () => {
    const old = sample("old", "old-artifact");
    const next = sample("new", "new-artifact");
    let release: (value: Response) => void = () => undefined;
    const delayed = new Promise<Response>((resolve) => { release = resolve; });
    const batch = (item: BoundRunArtifact, value: ReviewValue) => response({ scope: "project-local",
      ratings: [{ run_id: item.run_id, artifact_id: item.artifact_id, workflow: item.workflow_name, version: 1, value, source: "user", updated_at: "now" }],
      bests: [{ workflow: item.workflow_name, version: 0, run_id: null, artifact_id: null, source: null, updated_at: null }] });
    const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body)) as { refs: ReviewRef[] };
      return body.refs[0].run_id === "old" ? delayed : batch(next, 5);
    });
    vi.stubGlobal("fetch", fetchMock);
    const rendered = render(<Harness samples={[old]} />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    rendered.rerender(<Harness samples={[next]} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Rate 5 of 5" }).getAttribute("aria-pressed")).toBe("true"));
    await act(async () => { release(batch(old, 1)); });
    expect(screen.getByRole("button", { name: "Rate 5 of 5" }).getAttribute("aria-pressed")).toBe("true");
  });
});
