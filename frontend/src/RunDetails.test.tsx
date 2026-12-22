import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { RunLogs } from "./RunDetails";
import * as studioUtils from "./studio-utils";
import type { RunRecord } from "./studio-types";

const run = (run_id: string, status = "running"): RunRecord => ({
  run_id, status, project_name: "Demo", output_dir: "/output", stage: "running",
  current_step: 0, total_steps: 1, latest_metrics: {},
});
const logs = (stdout: string, stderr: string, truncated = false) => ({
  stdout: { text: stdout, truncated }, stderr: { text: stderr, truncated: false },
});

afterEach(() => vi.restoreAllMocks());

describe("run logs", () => {
  it("shows separate live and final streams and reloads a completed run", async () => {
    let current = logs("before out\n", "before err\n");
    vi.spyOn(studioUtils, "fetchJson").mockImplementation(async <T,>() => current as T);
    const view = render(<RunLogs run={run("one")} />);
    expect(await screen.findByText("before out")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Stderr" }));
    expect(screen.getByText("before err")).toBeTruthy();
    current = logs("before out\nafter out\n", "before err\nafter err\n", true);
    view.rerender(<RunLogs run={run("one", "completed")} />);
    expect(await screen.findByText(/after err/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Stdout" }));
    expect(screen.getByText(/after out/)).toBeTruthy();
    expect(screen.getByText(/earlier text was discarded/)).toBeTruthy();
    view.unmount();
    render(<RunLogs run={run("one", "completed")} />);
    expect(await screen.findByText(/after out/)).toBeTruthy();
  });

  it("ignores a late response from the previously selected run", async () => {
    let resolveOld!: (value: ReturnType<typeof logs>) => void;
    const old = new Promise<ReturnType<typeof logs>>((resolve) => { resolveOld = resolve; });
    vi.spyOn(studioUtils, "fetchJson").mockImplementation(<T,>(path: string) =>
      (path.includes("/old/") ? old : Promise.resolve(logs("new run output", ""))) as Promise<T>);
    const view = render(<RunLogs run={run("old")} />);
    view.rerender(<RunLogs run={run("new")} />);
    expect(await screen.findByText("new run output")).toBeTruthy();
    resolveOld(logs("old run output", ""));
    await waitFor(() => expect(screen.queryByText("old run output")).toBeNull());
    expect(screen.getByText("new run output")).toBeTruthy();
  });
});
