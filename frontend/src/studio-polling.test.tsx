import { useState } from "react";
import { act, cleanup, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ArtifactIndex, RunEvent, RunRecord } from "./studio-types";
import { ApiError, MAX_USER_ERROR_LENGTH } from "./studio-api-errors";
import { useRunEventFeed, useRunPolling } from "./studio-run-effects";
import { useRunReviewData } from "./useRunReviewData";
import { useWorkflowReviewData } from "./useWorkflowReviewData";

const api = vi.hoisted(() => ({ fetchJson: vi.fn() }));
vi.mock("./studio-utils", async (original) => ({ ...(await original<typeof import("./studio-utils")>()), fetchJson: api.fetchJson }));
vi.mock("./studio-run-progress", async (original) => ({ ...(await original<typeof import("./studio-run-progress")>()), shouldSurfaceRunEvent: () => true }));

const run = (id: string, status = "running"): RunRecord => ({
  run_id: id, project_name: "Demo", workflow_name: "Demo", output_dir: "/project/output",
  status, stage: "train", current_step: 1, total_steps: 10, latest_metrics: {},
});
const event = (index: number): RunEvent => ({ index, timestamp: `2025-01-01T00:00:0${index}Z`,
  level: "info", kind: "progress", message: `event ${index}`, payload: {} });
function index(id: string): ArtifactIndex {
  return { version: 1, run_dir: id, artifacts: [{ artifact_id: id, kind: "sample", name: `${id}.wav`, relative_path: `${id}.wav`, size_bytes: 1, modified_at: 1 }] };
}
function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
async function flush() { await act(async () => { await Promise.resolve(); }); }
async function tick(ms: number) { await act(async () => { await vi.advanceTimersByTimeAsync(ms); }); }

beforeEach(() => { vi.useFakeTimers(); api.fetchJson.mockReset(); });
afterEach(() => { cleanup(); vi.useRealTimers(); vi.clearAllMocks(); });

describe("run polling episodes", () => {
  it("deduplicates, reports a changed code, recovers, and retains cached runs and selection", async () => {
    const cached = run("cached", "completed");
    const first = new ApiError(503, "offline", "Runs unavailable.", "Retry.");
    const changed = new ApiError(503, "different-code", "Runs unavailable.", "Retry.");
    api.fetchJson.mockRejectedValueOnce(first).mockRejectedValueOnce(first).mockRejectedValueOnce(changed)
      .mockResolvedValueOnce([cached]).mockRejectedValueOnce(first).mockResolvedValueOnce([]);
    const push = vi.fn();
    const { result } = renderHook(() => {
      const [runs, setRuns] = useState<RunRecord[]>([cached]);
      const [selected, setSelectedRunId] = useState<string | null>(cached.run_id);
      const { runsError } = useRunPolling({ runs, setRuns, setSelectedRunId, setStatusMessage: push });
      return { runs, selected, runsError };
    });
    await flush();
    expect(result.current.runsError).toBe("Runs unavailable. Hint: Retry.");
    expect(result.current.runs).toEqual([cached]);
    expect(result.current.selected).toBe("cached");
    await tick(10000);
    expect(push).toHaveBeenCalledTimes(1);
    await tick(10000);
    expect(push).toHaveBeenCalledTimes(2);
    await tick(10000);
    expect(result.current.runsError).toBeNull();
    expect(result.current.runs).toEqual([cached]);
    await tick(10000);
    expect(push).toHaveBeenCalledTimes(3);
    expect(result.current.runsError).toContain("Runs unavailable");
    await tick(10000);
    expect(result.current.runs).toEqual([]);
    expect(result.current.runsError).toBeNull();
    expect(result.current.selected).toBe("cached");
    expect(push.mock.calls.map((call) => call[2]?.source)).toEqual(["runs", "runs", "runs"]);
  });

  it("bounds the Runs error state", async () => {
    api.fetchJson.mockRejectedValue(new ApiError(500, "long", "x".repeat(2000), "y".repeat(2000)));
    const setRuns = vi.fn(), setSelectedRunId = vi.fn(), push = vi.fn();
    const { result } = renderHook(() => useRunPolling({ runs: [], setRuns, setSelectedRunId, setStatusMessage: push }));
    await flush();
    expect(result.current.runsError?.length).toBeLessThanOrEqual(MAX_USER_ERROR_LENGTH);
  });

  it("deduplicates identical failures independently for runs and events", async () => {
    const active = run("active");
    const problem = new ApiError(503, "offline", "Service unavailable.", null);
    api.fetchJson.mockRejectedValue(problem);
    const setRuns = vi.fn(), setSelectedRunId = vi.fn(), push = vi.fn();
    renderHook(() => {
      useRunPolling({ runs: [active], setRuns, setSelectedRunId, setStatusMessage: push });
      useRunEventFeed({ runs: [active], selectedRunId: active.run_id, pushStatus: push });
    });
    await flush();
    expect(push).toHaveBeenCalledTimes(2);
    expect(push.mock.calls.map((call) => call[2]?.source).sort()).toEqual(["events", "runs"]);
    await tick(12000);
    expect(push).toHaveBeenCalledTimes(2);
  });

  it("resets event failures on recovery, a new error, and a new watched source", async () => {
    const first = new ApiError(503, "offline", "Events unavailable.", null);
    const changed = new ApiError(403, "denied", "Events unavailable.", null);
    api.fetchJson.mockRejectedValueOnce(first).mockRejectedValueOnce(first).mockRejectedValueOnce(changed)
      .mockResolvedValueOnce([]).mockRejectedValueOnce(first).mockRejectedValueOnce(first);
    const push = vi.fn();
    const { rerender } = renderHook(({ runs }) => useRunEventFeed({ runs, selectedRunId: runs[0].run_id, pushStatus: push }),
      { initialProps: { runs: [run("one")] } });
    await flush();
    await tick(3000);
    expect(push).toHaveBeenCalledTimes(1);
    await tick(3000);
    expect(push).toHaveBeenCalledTimes(2);
    await tick(3000);
    await tick(3000);
    expect(push).toHaveBeenCalledTimes(3);
    rerender({ runs: [run("two")] });
    await flush();
    expect(push).toHaveBeenCalledTimes(4);
    expect(push.mock.calls.every((call) => call[2]?.source === "events")).toBe(true);
  });

  it("does not overlap event requests and advances the cursor in order", async () => {
    const pending = deferred<RunEvent[]>();
    api.fetchJson.mockReturnValueOnce(pending.promise).mockResolvedValueOnce([]);
    const push = vi.fn();
    const active = run("ordered");
    renderHook(() => useRunEventFeed({ runs: [active], selectedRunId: active.run_id, pushStatus: push }));
    await tick(9000);
    expect(api.fetchJson).toHaveBeenCalledTimes(1);
    await act(async () => { pending.resolve([event(2), event(1)]); await pending.promise; });
    expect(push.mock.calls.map((call) => call[0])).toEqual(["event 1", "event 2"]);
    await tick(3000);
    expect(api.fetchJson.mock.calls[1][0]).toBe("/api/runs/ordered/events.json?after=2&limit=32");
  });

  it("ignores late success and failure from both sources after unmount", async () => {
    for (const runsFail of [true, false]) {
      api.fetchJson.mockReset();
      const runsRequest = deferred<RunRecord[]>();
      const eventsRequest = deferred<RunEvent[]>();
      api.fetchJson.mockImplementation((path: string) => path === "/api/runs" ? runsRequest.promise : eventsRequest.promise);
      const active = run("late");
      const setRuns = vi.fn(), setSelectedRunId = vi.fn(), push = vi.fn();
      const hook = renderHook(() => {
        useRunPolling({ runs: [active], setRuns, setSelectedRunId, setStatusMessage: push });
        useRunEventFeed({ runs: [active], selectedRunId: active.run_id, pushStatus: push });
      });
      hook.unmount();
      await act(async () => {
        if (runsFail) { runsRequest.reject(new Error("late runs")); eventsRequest.resolve([event(1)]); }
        else { runsRequest.resolve([active]); eventsRequest.reject(new Error("late events")); }
        await Promise.allSettled([runsRequest.promise, eventsRequest.promise]);
      });
      expect(setRuns).not.toHaveBeenCalled();
      expect(setSelectedRunId).not.toHaveBeenCalled();
      expect(push).not.toHaveBeenCalled();
    }
  });
});

describe("review polling lifecycle", () => {
  it("keeps a slow run review through progress, failures, and activity changes", async () => {
    const slowIndex = deferred<ArtifactIndex>();
    const slowMetrics = deferred<{ step: number; value: number }[]>();
    const failedMetrics = deferred<{ step: number; value: number }[]>();
    const recoveringIndex = deferred<ArtifactIndex>();
    const terminalIndex = deferred<ArtifactIndex>();
    const first = { step: 1, value: 0.5 };
    const later = { step: 5, value: 0.1 };
    const paths: string[] = [];
    api.fetchJson.mockImplementation((path: string) => {
      if (path.startsWith("/api/runs/steady/artifacts?")) {
        paths.push(path);
        if (paths.length === 1) return slowIndex.promise;
        if (paths.length === 2) return Promise.reject(new ApiError(503, "offline", "Review unavailable.", null));
        if (paths.length === 3) return recoveringIndex.promise;
        if (paths.length === 4) return terminalIndex.promise;
        return Promise.resolve(index("active-again"));
      }
      if (path === "/api/runs/steady/metrics") {
        if (paths.length === 1) return slowMetrics.promise;
        if (paths.length === 2) return failedMetrics.promise;
        return Promise.resolve([later]);
      }
      throw new Error(`Unexpected path: ${path}`);
    });
    const hook = renderHook(({ current }) => useRunReviewData(current), { initialProps: { current: run("steady") } });
    for (const step of [2, 3, 4, 5]) {
      await tick(1500);
      hook.rerender({ current: { ...run("steady"), current_step: step } });
    }
    expect(paths).toEqual(["/api/runs/steady/artifacts?refresh=true"]);
    expect(api.fetchJson).toHaveBeenCalledTimes(2);
    expect(hook.result.current.loading).toBe(true);
    await act(async () => {
      slowIndex.resolve(index("slow"));
      slowMetrics.resolve([first]);
      await Promise.all([slowIndex.promise, slowMetrics.promise]);
    });
    expect(hook.result.current.artifacts.artifacts[0]?.artifact_id).toBe("slow");
    expect(hook.result.current.metrics).toEqual([first]);
    expect(hook.result.current.loading).toBe(false);

    await tick(4000);
    expect(paths).toHaveLength(2);
    expect(hook.result.current.error).toContain("Review unavailable.");
    expect(hook.result.current.artifacts.artifacts[0]?.artifact_id).toBe("slow");
    expect(hook.result.current.metrics).toEqual([first]);
    expect(hook.result.current.loading).toBe(true);
    await tick(5000);
    expect(paths).toHaveLength(2);
    await act(async () => { failedMetrics.resolve([later]); await failedMetrics.promise; });
    expect(hook.result.current.loading).toBe(false);
    expect(hook.result.current.metrics).toEqual([first]);

    await tick(5000);
    expect(paths).toHaveLength(3);
    expect(paths[2]).toBe("/api/runs/steady/artifacts?refresh=true");
    hook.rerender({ current: { ...run("steady", "completed"), current_step: 10 } });
    expect(paths).toHaveLength(3);
    await act(async () => { recoveringIndex.resolve(index("recovered")); await recoveringIndex.promise; });
    expect(hook.result.current.artifacts.artifacts[0]?.artifact_id).toBe("recovered");
    expect(hook.result.current.metrics).toEqual([later]);
    expect(hook.result.current.error).toBeNull();
    expect(hook.result.current.loading).toBe(true);
    expect(paths[3]).toBe("/api/runs/steady/artifacts?refresh=false");
    await act(async () => { terminalIndex.resolve(index("terminal")); await terminalIndex.promise; });
    expect(hook.result.current.artifacts.artifacts[0]?.artifact_id).toBe("terminal");
    expect(hook.result.current.loading).toBe(false);
    await tick(10000);
    expect(paths).toHaveLength(4);
    hook.rerender({ current: run("steady") });
    await flush();
    expect(paths[4]).toBe("/api/runs/steady/artifacts?refresh=true");
    expect(hook.result.current.artifacts.artifacts[0]?.artifact_id).toBe("active-again");
  });

  it("isolates runs from workflows with identical display names", async () => {
    api.fetchJson.mockImplementation((path: string) => path.includes("/artifacts")
      ? Promise.resolve(index(path.split("/")[3])) : Promise.resolve([]));
    const runs = [
      { ...run("first", "completed"), workflow_id: "one" },
      { ...run("second", "completed"), workflow_id: "two" },
      run("legacy", "completed"),
    ];
    const hook = renderHook(({ id, legacy }: { id: string; legacy?: string }) => useWorkflowReviewData(runs, "Demo", "all", id, legacy), {
      initialProps: { id: "one", legacy: undefined } as { id: string; legacy?: string },
    });
    await flush();
    expect(hook.result.current.artifacts.map((artifact) => artifact.run_id)).toEqual(["first"]);
    hook.rerender({ id: "two" });
    expect(hook.result.current.artifacts).toEqual([]);
    await flush();
    expect(hook.result.current.artifacts.map((artifact) => artifact.run_id)).toEqual(["second"]);
    hook.rerender({ id: "two", legacy: "legacy" });
    await flush();
    expect(hook.result.current.artifacts.map((artifact) => artifact.run_id)).toEqual(["second", "legacy"]);
  });

  it("loads the oldest run on demand and searches across all history", async () => {
    api.fetchJson.mockImplementation((path: string) => path.includes("/artifacts")
      ? Promise.resolve(index(path.split("/")[3]))
      : Promise.resolve([]));
    const runs = Array.from({ length: 13 }, (_, i) => run(`run-${i}`, "completed"));
    const hook = renderHook(() => useWorkflowReviewData(runs, "Demo"));
    await flush();
    expect(hook.result.current.history.pageCount).toBe(2);
    expect(hook.result.current.artifacts).toHaveLength(12);
    expect(api.fetchJson.mock.calls.some(([path]) => path.includes("/run-12/"))).toBe(false);
    await act(async () => hook.result.current.history.setPage(1));
    expect(hook.result.current.artifacts.map((item) => item.artifact_id)).toEqual(["run-12"]);
    await act(async () => hook.result.current.history.setQuery("run-10"));
    expect(hook.result.current.history.page).toBe(0);
    expect(hook.result.current.artifacts.map((item) => item.artifact_id)).toEqual(["run-10"]);
  });

  it("isolates old workflow artifacts and keeps new artifacts when metrics fail", async () => {
    api.fetchJson.mockImplementation((path: string) => {
      if (path.includes("/alpha/artifacts")) return Promise.resolve(index("sample-alpha"));
      if (path.includes("/beta/artifacts")) return Promise.resolve(index("sample-beta"));
      if (path.includes("/beta/metrics")) return Promise.reject(new Error("Metrics offline"));
      return Promise.resolve([]);
    });
    const runs = [
      { ...run("alpha"), workflow_name: "Alpha" },
      { ...run("beta"), workflow_name: "Beta" },
    ];
    const hook = renderHook(({ binding }) => useWorkflowReviewData(runs, binding), {
      initialProps: { binding: "Alpha" },
    });
    await flush();
    expect(hook.result.current.artifacts.map((item) => item.artifact_id)).toEqual(["sample-alpha"]);
    hook.rerender({ binding: "Beta" });
    expect(hook.result.current.artifacts).toEqual([]);
    await flush();
    expect(hook.result.current.artifacts.map((item) => item.artifact_id)).toEqual(["sample-beta"]);
    expect(hook.result.current.artifactError).toBeNull();
    expect(hook.result.current.error).toContain("Metrics offline");
  });

  it("keeps a slow workflow review through progress, failures, and activity changes", async () => {
    const slowIndex = deferred<ArtifactIndex>();
    const slowMetrics = deferred<{ step: number; value: number }[]>();
    const failedMetrics = deferred<{ step: number; value: number }[]>();
    const recoveringIndex = deferred<ArtifactIndex>();
    const terminalIndex = deferred<ArtifactIndex>();
    const first = { step: 1, value: 0.5 };
    const later = { step: 5, value: 0.1 };
    const paths: string[] = [];
    api.fetchJson.mockImplementation((path: string) => {
      if (path.startsWith("/api/runs/steady/artifacts?")) {
        paths.push(path);
        if (paths.length === 1) return slowIndex.promise;
        if (paths.length === 2) return Promise.reject(new ApiError(503, "offline", "Review unavailable.", null));
        if (paths.length === 3) return recoveringIndex.promise;
        if (paths.length === 4) return terminalIndex.promise;
        return Promise.resolve(index("active-again"));
      }
      if (path === "/api/runs/steady/metrics") {
        if (paths.length === 1) return slowMetrics.promise;
        if (paths.length === 2) return failedMetrics.promise;
        return Promise.resolve([later]);
      }
      if (path === "/api/runs/steady/events.json?limit=80") return Promise.resolve([event(1)]);
      throw new Error(`Unexpected path: ${path}`);
    });
    const hook = renderHook(({ runs }) => useWorkflowReviewData(runs, "Demo"), { initialProps: { runs: [run("steady")] } });
    for (const step of [2, 3, 4, 5]) {
      await tick(1500);
      hook.rerender({ runs: [{ ...run("steady"), project_name: `Demo ${step}`, current_step: step }] });
    }
    expect(paths).toEqual(["/api/runs/steady/artifacts?refresh=true"]);
    expect(api.fetchJson).toHaveBeenCalledTimes(3);
    expect(hook.result.current.boundRuns[0].current_step).toBe(5);
    await act(async () => {
      slowIndex.resolve(index("slow"));
      slowMetrics.resolve([first]);
      await Promise.all([slowIndex.promise, slowMetrics.promise]);
    });
    expect(hook.result.current.artifacts[0]?.artifact_id).toBe("slow");
    expect(hook.result.current.artifacts[0]?.run_label).toBe("Demo 5 · steady");
    expect(hook.result.current.metrics).toEqual([{ ...first, run_id: "steady" }]);
    expect(hook.result.current.events).toEqual([{ ...event(1), run_id: "steady" }]);
    expect(hook.result.current.loading).toBe(false);

    await tick(1500);
    expect(paths).toHaveLength(2);
    expect(hook.result.current.artifacts[0]?.artifact_id).toBe("slow");
    expect(hook.result.current.metrics).toEqual([{ ...first, run_id: "steady" }]);
    expect(hook.result.current.loading).toBe(true);
    await tick(2500);
    expect(paths).toHaveLength(2);
    await act(async () => { failedMetrics.resolve([later]); await failedMetrics.promise; });
    expect(hook.result.current.loading).toBe(false);
    expect(hook.result.current.error).toContain("Review unavailable.");
    expect(hook.result.current.metrics).toEqual([{ ...later, run_id: "steady" }]);

    await tick(2500);
    expect(paths).toHaveLength(3);
    expect(paths[2]).toBe("/api/runs/steady/artifacts?refresh=true");
    hook.rerender({ runs: [{ ...run("steady", "completed"), project_name: "Finished", current_step: 10 }] });
    expect(paths).toHaveLength(3);
    await act(async () => { recoveringIndex.resolve(index("recovered")); await recoveringIndex.promise; });
    expect(hook.result.current.artifacts[0]?.artifact_id).toBe("recovered");
    expect(hook.result.current.artifacts[0]?.run_label).toBe("Finished · steady");
    expect(hook.result.current.metrics).toEqual([{ ...later, run_id: "steady" }]);
    expect(hook.result.current.error).toBeNull();
    expect(hook.result.current.loading).toBe(true);
    expect(paths[3]).toBe("/api/runs/steady/artifacts?refresh=false");
    await act(async () => { terminalIndex.resolve(index("terminal")); await terminalIndex.promise; });
    expect(hook.result.current.artifacts[0]?.artifact_id).toBe("terminal");
    expect(hook.result.current.loading).toBe(false);
    await tick(10000);
    expect(paths).toHaveLength(4);
    hook.rerender({ runs: [run("steady")] });
    await flush();
    expect(paths[4]).toBe("/api/runs/steady/artifacts?refresh=true");
    expect(hook.result.current.artifacts[0]?.artifact_id).toBe("active-again");
  });

  it("does not let an old run release a new run's in-flight guard", async () => {
    const oldIndex = deferred<ArtifactIndex>();
    const newIndex = deferred<ArtifactIndex>();
    let newRequests = 0;
    api.fetchJson.mockImplementation((path: string) => {
      if (path.includes("/old/artifacts")) return oldIndex.promise;
      if (path.includes("/new/artifacts")) {
        newRequests += 1;
        return newRequests === 1 ? newIndex.promise : Promise.resolve(index("new-poll"));
      }
      return Promise.resolve([]);
    });
    const initialProps: { current: RunRecord | null } = { current: run("old") };
    const hook = renderHook(
      ({ current }: { current: RunRecord | null }) => useRunReviewData(current),
      { initialProps },
    );
    const staleRefresh = hook.result.current.refresh;
    hook.rerender({ current: run("new") });
    expect(newRequests).toBe(1);
    const count = api.fetchJson.mock.calls.length;
    await act(async () => { await staleRefresh(); });
    expect(api.fetchJson).toHaveBeenCalledTimes(count);
    await act(async () => { oldIndex.resolve(index("old")); await oldIndex.promise; });
    expect(hook.result.current.artifacts.artifacts).toEqual([]);
    expect(hook.result.current.loading).toBe(true);
    await tick(5000);
    expect(newRequests).toBe(1);
    await act(async () => { newIndex.resolve(index("new")); await newIndex.promise; });
    expect(hook.result.current.artifacts.artifacts[0]?.artifact_id).toBe("new");
    await tick(5000);
    expect(newRequests).toBe(2);
    expect(hook.result.current.artifacts.artifacts[0]?.artifact_id).toBe("new-poll");
    hook.rerender({ current: null });
    expect(hook.result.current.artifacts.artifacts).toEqual([]);
    expect(hook.result.current.metrics).toEqual([]);
    expect(hook.result.current.loading).toBe(false);
  });

  it("isolates workflow binding and scope even when the run IDs are unchanged", async () => {
    const oldBinding = deferred<ArtifactIndex>();
    const oldScope = deferred<ArtifactIndex>();
    const currentIndex = deferred<ArtifactIndex>();
    let requests = 0;
    api.fetchJson.mockImplementation((path: string) => {
      if (path.includes("/same/artifacts")) {
        requests += 1;
        if (requests === 1) return oldBinding.promise;
        if (requests === 2) return oldScope.promise;
        if (requests === 3) return currentIndex.promise;
        return Promise.resolve(index("polled"));
      }
      return Promise.resolve([]);
    });
    const hook = renderHook(({ runs, binding, scope }) => useWorkflowReviewData(runs, binding, scope), {
      initialProps: { runs: [run("same")], binding: "Demo", scope: "all" as "all" | "latest" },
    });
    const otherRun = { ...run("same"), workflow_name: "Other" };
    hook.rerender({ runs: [otherRun], binding: "Other", scope: "all" });
    expect(requests).toBe(2);
    hook.rerender({ runs: [{ ...otherRun }], binding: "Other", scope: "latest" });
    expect(requests).toBe(3);
    await act(async () => {
      oldBinding.resolve(index("old-binding"));
      oldScope.reject(new Error("old scope"));
      await Promise.allSettled([oldBinding.promise, oldScope.promise]);
    });
    expect(hook.result.current.artifacts).toEqual([]);
    expect(hook.result.current.error).toBeNull();
    expect(hook.result.current.loading).toBe(true);
    await tick(2500);
    expect(requests).toBe(3);
    await act(async () => { currentIndex.resolve(index("current")); await currentIndex.promise; });
    expect(hook.result.current.artifacts[0]?.artifact_id).toBe("current");
    expect(hook.result.current.artifacts[0]?.workflow_name).toBe("Other");
    await tick(2500);
    expect(requests).toBe(4);
    expect(hook.result.current.artifacts[0]?.artifact_id).toBe("polled");
  });

  it("invalidates workflow results when ordered membership changes", async () => {
    const oldA = deferred<ArtifactIndex>();
    let aRequests = 0;
    let bRequests = 0;
    api.fetchJson.mockImplementation((path: string) => {
      if (path.includes("/a/artifacts")) {
        aRequests += 1;
        return aRequests === 1 ? oldA.promise : Promise.resolve(index("new-a"));
      }
      if (path.includes("/b/artifacts")) {
        bRequests += 1;
        return Promise.resolve(index(bRequests === 1 ? "old-b" : "new-b"));
      }
      return Promise.resolve([]);
    });
    const hook = renderHook(({ runs }) => useWorkflowReviewData(runs, "Demo"), {
      initialProps: { runs: [run("a"), run("b")] },
    });
    hook.rerender({ runs: [run("b"), run("a")] });
    await flush();
    expect(aRequests).toBe(2);
    expect(bRequests).toBe(2);
    expect(hook.result.current.boundRuns.map((item) => item.run_id)).toEqual(["b", "a"]);
    expect(hook.result.current.artifacts.map((item) => item.artifact_id)).toEqual(["new-b", "new-a"]);
    await act(async () => { oldA.resolve(index("old-a")); await oldA.promise; });
    expect(hook.result.current.artifacts.map((item) => item.artifact_id)).toEqual(["new-b", "new-a"]);
  });

  it("does not replay queued transition work or manual refreshes after unmount", async () => {
    const runIndex = deferred<ArtifactIndex>();
    const workflowIndex = deferred<ArtifactIndex>();
    api.fetchJson.mockImplementation((path: string) => {
      if (path.includes("/unmount-run/artifacts")) return runIndex.promise;
      if (path.includes("/unmount-flow/artifacts")) return workflowIndex.promise;
      return Promise.resolve([]);
    });
    const runHook = renderHook(({ current }) => useRunReviewData(current), {
      initialProps: { current: run("unmount-run") },
    });
    const workflowHook = renderHook(({ runs }) => useWorkflowReviewData(runs, "Demo"), {
      initialProps: { runs: [run("unmount-flow")] },
    });
    runHook.rerender({ current: run("unmount-run", "completed") });
    workflowHook.rerender({ runs: [run("unmount-flow", "completed")] });
    const runRefresh = runHook.result.current.refresh;
    const workflowRefresh = workflowHook.result.current.refresh;
    runHook.unmount();
    workflowHook.unmount();
    const count = api.fetchJson.mock.calls.length;
    expect(count).toBe(5);
    await act(async () => {
      runIndex.resolve(index("late-run"));
      workflowIndex.reject(new Error("late workflow"));
      await Promise.allSettled([runIndex.promise, workflowIndex.promise]);
      await runRefresh();
      await workflowRefresh();
    });
    expect(api.fetchJson).toHaveBeenCalledTimes(count);
  });

  it("does not apply an obsolete run review or refresh after unmount", async () => {
    const oldIndex = deferred<ArtifactIndex>();
    api.fetchJson.mockImplementation((path: string) => {
      if (path.includes("/old/artifacts")) return oldIndex.promise;
      if (path.includes("/new/artifacts")) return Promise.resolve(index("new"));
      return Promise.resolve([]);
    });
    const hook = renderHook(({ current }) => useRunReviewData(current), { initialProps: { current: run("old") } });
    hook.rerender({ current: run("new") });
    await flush();
    expect(hook.result.current.artifacts.artifacts[0]?.artifact_id).toBe("new");
    await act(async () => { oldIndex.resolve(index("old")); await oldIndex.promise; });
    expect(hook.result.current.artifacts.artifacts[0]?.artifact_id).toBe("new");
    const refresh = hook.result.current.refresh;
    hook.unmount();
    const count = api.fetchJson.mock.calls.length;
    await act(async () => { await refresh(); });
    expect(api.fetchJson).toHaveBeenCalledTimes(count);
  });

  it("ignores an obsolete workflow failure and does not refresh after unmount", async () => {
    const oldIndex = deferred<ArtifactIndex>();
    api.fetchJson.mockImplementation((path: string) => {
      if (path.includes("/old/artifacts")) return oldIndex.promise;
      if (path.includes("/new/artifacts")) return Promise.resolve(index("new"));
      return Promise.resolve([]);
    });
    const hook = renderHook(({ runs }) => useWorkflowReviewData(runs, "Demo"), { initialProps: { runs: [run("old")] } });
    hook.rerender({ runs: [run("new")] });
    await flush();
    expect(hook.result.current.artifacts[0]?.artifact_id).toBe("new");
    await act(async () => { oldIndex.reject(new Error("obsolete")); await Promise.allSettled([oldIndex.promise]); });
    expect(hook.result.current.error).toBeNull();
    expect(hook.result.current.artifacts[0]?.artifact_id).toBe("new");
    const refresh = hook.result.current.refresh;
    hook.unmount();
    const count = api.fetchJson.mock.calls.length;
    await act(async () => { await refresh(); });
    expect(api.fetchJson).toHaveBeenCalledTimes(count);
  });
});
