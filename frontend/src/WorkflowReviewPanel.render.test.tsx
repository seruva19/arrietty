import { useState } from "react";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { WorkflowReviewPanel } from "./WorkflowReviewPanel";
import * as studioUtils from "./studio-utils";
import { GRAPH_VERSION } from "./studio-version";
import type { CatalogNodeType, GraphNode, GraphSpec, RunRecord } from "./studio-types";

vi.mock("./studio-review-requests", () => ({
  queryReviews: vi.fn(async () => ({ scope: "project-local", ratings: [], bests: [] })),
  saveRating: vi.fn(),
  saveBest: vi.fn(),
}));

const nodeType: CatalogNodeType = {
  type: "model_demo",
  title: "Selected node title",
  category: "model",
  description: "Selected node description.",
};

const node: GraphNode = { id: "model-node", type: "model_demo", params: {}, position: { x: 0, y: 0 } };
const graph: GraphSpec = { version: GRAPH_VERSION, name: "Demo", nodes: [node], edges: [] };
const running: RunRecord = {
  run_id: "run-active", project_name: "Demo", output_dir: "", status: "running", stage: "Training",
  current_step: 2, total_steps: 10, latest_metrics: {},
};
const failed: RunRecord = {
  ...running, run_id: "run-failed", status: "failed", stage: "Evaluation", started_at: "2026-12-01T10:00:00Z",
  finished_at: "2026-12-01T10:05:00Z", error: "Evaluation failed",
};

afterEach(() => vi.restoreAllMocks());

function mockRunData() {
  vi.spyOn(studioUtils, "fetchJson").mockImplementation(async <T,>(path: string) => {
    if (path.includes("/artifacts")) return { artifacts: path.includes("run-failed") ? [{
      artifact_id: "report", kind: "report", name: "report.json", relative_path: "report.json", size_bytes: 10, modified_at: 1,
    }, {
      artifact_id: "folder", kind: "adapter", name: "report.json", relative_path: "adapter/report.json", size_bytes: 0, modified_at: 1, is_directory: true,
    }] : [] } as T;
    return [] as T;
  });
}

function renderPanel(selectedNode: GraphNode | null, selectedNodeType: CatalogNodeType | null) {
  return render(<WorkflowReviewPanel
    graph={graph}
    runs={[]}
    selectedRunId={null}
    selectedNode={selectedNode}
    selectedNodeType={selectedNodeType}
    onSelectRun={vi.fn()}
    onParamChange={vi.fn()}
    launchGraph={vi.fn()}
    isLaunching={false}
  />);
}

describe("WorkflowReviewPanel header", () => {
  it("keeps an independent runs title instead of borrowing the selected node type", () => {
    renderPanel(node, nodeType);

    expect(screen.getByRole("heading", { name: "Workflow runs" })).toBeTruthy();
    expect(screen.getByText("Runs and outputs produced by this workflow.")).toBeTruthy();
    expect(screen.queryByText("Selected node title")).toBeNull();
    expect(screen.queryByText("Selected node description.")).toBeNull();
  });

  it("uses the same runs title without a selection", () => {
    renderPanel(null, null);

    expect(screen.getByRole("heading", { name: "Workflow runs" })).toBeTruthy();
    expect(screen.getByText("Runs and outputs produced by this workflow.")).toBeTruthy();
  });
});

describe("dependency preparation", () => {
  it("shows indeterminate progress and the latest dependency step only during setup", async () => {
    const run = { ...running, status: "queued", stage: "environment" };
    vi.spyOn(studioUtils, "fetchJson").mockImplementation(async <T,>(path: string) => {
      if (path.includes("/events.json")) return [
        { index: 4, kind: "environment", level: "info", timestamp: "2026-12-01T10:00:04Z", message: "Installing backend dependencies." },
        { index: 2, kind: "environment", level: "info", timestamp: "2026-12-01T10:00:02Z", message: "Creating the environment." },
      ] as T;
      return (path.includes("/artifacts") ? { artifacts: [] } : []) as T;
    });
    const panel = (record: RunRecord) => <WorkflowReviewPanel graph={graph} runs={[record]}
      selectedRunId={record.run_id} selectedNode={null} selectedNodeType={null} onSelectRun={vi.fn()}
      onParamChange={vi.fn()} launchGraph={vi.fn()} isLaunching={false} />;
    const view = render(panel(run));
    expect(screen.getByRole("progressbar", { name: "Preparing dependencies" }).hasAttribute("value")).toBe(false);
    expect(await screen.findByText("Installing backend dependencies.")).toBeTruthy();
    view.rerender(panel(running));
    expect(screen.queryByRole("progressbar", { name: "Preparing dependencies" })).toBeNull();
  });
});

describe("run selection", () => {
  it("uses the saved passport and copies the selected artifact path after editor changes", async () => {
    const copy = vi.fn().mockResolvedValue(undefined);
    const originalClipboard = Object.getOwnPropertyDescriptor(navigator, "clipboard");
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText: copy } });
    try {
      vi.spyOn(studioUtils, "fetchJson").mockImplementation(async <T,>(path: string) => {
        if (path.includes("/artifacts")) return { artifacts: [{ artifact_id: "a", kind: "report", name: "result.json",
          relative_path: "result.json", path: "/saved/run/result.json", size_bytes: 10, modified_at: 1 }] } as T;
        if (path.endsWith("/logs")) return { stdout: { text: "saved output", truncated: false },
          stderr: { text: "", truncated: false } } as T;
        return [] as T;
      });
      const saved = { ...failed, model_variant: "record-variant", sink_node_id: "record-sink", output_dir: "/saved/run",
        passport: { workflow: "Original workflow", variant: "original-variant", dataset: { manifest_csv: "/old/data.csv" },
          sink: "original-sink", output: "/original/output" } };
      const props = { graph, runs: [saved], selectedRunId: saved.run_id, selectedNode: null, selectedNodeType: null,
        onSelectRun: vi.fn(), onParamChange: vi.fn(), launchGraph: vi.fn(), isLaunching: false };
      const view = render(<WorkflowReviewPanel {...props} />);
      view.rerender(<WorkflowReviewPanel {...props} graph={{ ...graph, nodes: [{ ...node, params: { variant: "edited" } }] }} />);
      const passport = within(screen.getByRole("region", { name: "Run passport" }));
      expect(passport.getByText("Original workflow")).toBeTruthy();
      expect(passport.getByText("original-variant")).toBeTruthy();
      expect(passport.getByText("manifest_csv: /old/data.csv")).toBeTruthy();
      expect(passport.getByText("original-sink")).toBeTruthy();
      expect(passport.getByText("/original/output")).toBeTruthy();
      fireEvent.click(await screen.findByRole("button", { name: "Copy path for result.json" }));
      expect(copy).toHaveBeenCalledWith("/saved/run/result.json");
      expect(await screen.findByText("Path copied.")).toBeTruthy();
      expect(screen.getByRole("link", { name: "Download result.json" }).getAttribute("href"))
        .toBe("/api/runs/run-failed/artifacts/a/content");
    } finally {
      if (originalClipboard) Object.defineProperty(navigator, "clipboard", originalClipboard);
      else Reflect.deleteProperty(navigator, "clipboard");
    }
  });

  it("opens artifacts from the oldest run using the history controls", async () => {
    mockRunData();
    const runs = [...Array.from({ length: 12 }, (_, i) => ({ ...running, run_id: `new-${i}` })), failed];
    function History() {
      const [selectedRunId, onSelectRun] = useState<string | null>(null);
      return <WorkflowReviewPanel graph={graph} runs={runs} selectedRunId={selectedRunId}
        selectedNode={null} selectedNodeType={null} onSelectRun={onSelectRun}
        onParamChange={vi.fn()} launchGraph={vi.fn()} isLaunching={false} />;
    }
    render(<History />);
    expect(screen.getByText("Page 1 of 2")).toBeTruthy();
    expect(screen.queryByRole("button", { name: /Evaluation/ })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Older" }));
    expect(screen.getByText("Page 2 of 2")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /Evaluation/ }));
    const details = within(screen.getByRole("region", { name: "Selected run details" }));
    expect(await details.findByRole("link", { name: "Download report.json" })).toBeTruthy();
  });

  it("only lists executions of the selected inference output", () => {
    mockRunData();
    const outputs = ["left", "right"].map((id) => ({ ...node, id, type: "inference_demo" }));
    const runs = [
      { ...running, workflow_id: "one", sink_node_id: "left" },
      { ...failed, workflow_id: "one", sink_node_id: "right" },
    ];
    const props = {
      graph: { ...graph, nodes: outputs }, runs, workflowRunId: "one", selectedRunId: null,
      selectedNodeType: null, onSelectRun: vi.fn(), onParamChange: vi.fn(), launchGraph: vi.fn(), isLaunching: false,
    };
    const { rerender } = render(<WorkflowReviewPanel {...props} selectedNode={outputs[0]} />);
    expect(screen.getByText("Training")).toBeTruthy();
    expect(screen.queryByText("Evaluation")).toBeNull();
    rerender(<WorkflowReviewPanel {...props} selectedNode={outputs[1]} />);
    expect(screen.getByText("Evaluation")).toBeTruthy();
    expect(screen.queryByText("Training")).toBeNull();
  });

  it("shows details and artifacts for the clicked workflow run", async () => {
    mockRunData();
    function Harness() {
      const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
      return <WorkflowReviewPanel graph={graph} runs={[running, failed, { ...running, run_id: "foreign", project_name: "Other" }]}
        selectedRunId={selectedRunId} selectedNode={null} selectedNodeType={null} onSelectRun={setSelectedRunId}
        onParamChange={vi.fn()} launchGraph={vi.fn()} isLaunching={false} />;
    }
    render(<Harness />);
    expect(screen.queryByLabelText("Selected run details")).toBeNull();
    expect(screen.queryByText(/foreign/)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /failed.*Evaluation/i }));
    const details = screen.getByLabelText("Selected run details");
    expect(within(details).getByText("failed · Evaluation")).toBeTruthy();
    expect(within(details).getByText("Started: 2026-12-01T10:00:00Z")).toBeTruthy();
    expect(within(details).getByText("Finished: 2026-12-01T10:05:00Z")).toBeTruthy();
    expect(within(details).getByText("Error: Evaluation failed")).toBeTruthy();
    const artifact = await within(details).findByRole("link", { name: "Download report.json" });
    expect(artifact.getAttribute("href")).toBe("/api/runs/run-failed/artifacts/report/content");
    expect(within(details).getByText("adapter/report.json")).toBeTruthy();
    expect(within(details).queryByRole("link", { name: "Download adapter/report.json" })).toBeNull();
    fireEvent.click(within(details).getByRole("button", { name: "Package adapter/report.json" }));
    expect(within(details).getByText(/run run-failed · artifact folder/)).toBeTruthy();
    expect(within(details).getByRole("button", { name: "Create adapter package" })).not.toHaveProperty("disabled", true);
  });

  it("does not claim the artifact list is empty when fetching it fails", async () => {
    vi.spyOn(studioUtils, "fetchJson").mockRejectedValue(new Error("Offline"));
    render(<WorkflowReviewPanel graph={graph} runs={[failed]} selectedRunId="run-failed" selectedNode={null}
      selectedNodeType={null} onSelectRun={vi.fn()} onParamChange={vi.fn()} launchGraph={vi.fn()} isLaunching={false} />);
    expect(await screen.findByText("Artifacts unavailable.")).toBeTruthy();
    expect(screen.queryByText("No artifacts indexed.")).toBeNull();
  });

  it.each(["training_monitor", "metrics_timeline", "inference_demo"])(
    "shows the selected bound run in %s even when another run is active", (type) => {
      mockRunData();
      const monitor: GraphNode = { ...node, type };
      const runs = [running, failed].map((run) => ({ ...run, sink_node_id: monitor.id }));
      render(<WorkflowReviewPanel graph={graph} runs={runs} selectedRunId="run-failed"
        selectedNode={monitor} selectedNodeType={null} onSelectRun={vi.fn()}
        onParamChange={vi.fn()} launchGraph={vi.fn()} isLaunching={false} />);
      expect(screen.getByText("Evaluation")).toBeTruthy();
      expect(screen.queryByText("Training")).toBeNull();
    },
  );
});
