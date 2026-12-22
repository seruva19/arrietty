import type { ReactNode } from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { StudioShell } from "./StudioShell";
import type { StudioShellProps } from "./studio-shell-types";
import type { GraphCatalog, GraphSpec, RunRecord } from "./studio-types";
import { GRAPH_VERSION } from "./studio-version";

vi.mock("./StudioChrome", () => ({ StudioChrome: () => null }));
vi.mock("@xyflow/react", async (original) => ({
  ...(await original<typeof import("@xyflow/react")>()),
  ReactFlow: ({ children }: { children?: ReactNode }) => <div>{children}</div>,
  Background: () => null, Controls: () => null, MiniMap: () => null,
}));
vi.mock("./useWorkflowReviewData", () => ({
  useWorkflowReviewData: (runs: RunRecord[], binding: string) => ({
    boundRuns: runs.filter((item) => (item.workflow_name || item.project_name) === binding),
    artifacts: [], metrics: [], events: [], error: null, loading: false, refresh: async () => undefined,
  }),
}));

const graph: GraphSpec = { version: GRAPH_VERSION, name: "Demo", nodes: [], edges: [] };
const catalog: GraphCatalog = { version: 8, node_types: [], templates: [], saved_workflows: [] };
const cached: RunRecord = { run_id: "saved-12345", project_name: "Demo", workflow_name: "Demo", output_dir: "/project/output",
  status: "completed", stage: "done", current_step: 10, total_steps: 10, latest_metrics: {} };
function props(runs: RunRecord[], runsError: string | null, select: (id: string) => void): StudioShellProps {
  return {
    graph, catalog, tabs: [], activeTabId: null, rightPanelMode: "runs", rightPanelOpen: true, rightPanelPinned: false,
    canvasToolbarOpen: false, selectedRun: null, selectedRunId: runs[0]?.run_id || null, selectedNodeId: null,
    runs, runsError, statusFeed: [], errorToast: null, loadingMessage: null, runProgress: "0%",
    contextRef: { current: null },
    setSelectedRunId: select, setRightPanelMode: vi.fn(), setRightPanelOpen: vi.fn(), setRightPanelPinned: vi.fn(),
    onParamChange: vi.fn(), isLaunching: false,
  } as unknown as StudioShellProps;
}

describe("Runs error propagation through the shell and workspace", () => {
  it("distinguishes failure from an empty success and keeps cached rows selectable", () => {
    const select = vi.fn();
    const view = render(<StudioShell {...props([], "Offline. Hint: Retry.", select)} />);
    expect(screen.getByRole("alert").textContent).toContain("Offline. Hint: Retry.");
    expect(screen.queryByText("No runs belong to this workflow yet.")).toBeNull();

    view.rerender(<StudioShell {...props([], null, select)} />);
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.getByText("No runs belong to this workflow yet.")).toBeTruthy();

    view.rerender(<StudioShell {...props([cached], "Offline.", select)} />);
    expect(screen.getByRole("alert").textContent).toContain("Offline.");
    fireEvent.click(screen.getByRole("button", { name: /saved-12/ }));
    expect(select).toHaveBeenCalledWith("saved-12345");

    view.rerender(<StudioShell {...props([cached], null, select)} />);
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.getByRole("button", { name: /saved-12/ })).toBeTruthy();
  });
});
