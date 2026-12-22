import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { App } from "./StudioApp";
import { createEmptyGraph, makeEditorTab } from "./studio-model";
import type { StudioShellProps } from "./studio-shell-types";
import { STORAGE_KEY } from "./studio-utils";
import { GRAPH_VERSION } from "./studio-version";
import { workflowTabStatus } from "./studio-workflow-state";

vi.mock("./StudioShell", () => ({
  StudioShell: (props: StudioShellProps) => {
    const active = props.tabs.find((tab) => tab.id === props.activeTabId);
    return <>
      {props.tabs.map((tab) => <button key={tab.id} onClick={() => props.setActiveTabId(tab.id)}>{tab.id}</button>)}
      <button onClick={props.onOpenModelHub}>Hub</button>
      <button onClick={() => props.onGraphNameChange("Edited draft")}>Rename</button>
      <button onClick={() => props.onEdgePathStyleChange("straight")}>{props.edgePathStyle}</button>
      {active && <output>{active.graph.name} / {workflowTabStatus(active).kind} / {props.selectedRun?.run_id ?? "idle"}</output>}
      <span>{props.saveState}</span>
      {props.hubPanel}
    </>;
  },
}));

function mockServer(runs: object[] = []) {
  vi.stubGlobal("fetch", async (path: string) => {
    if (path === "/api/graphs/catalog") {
      return Response.json({ version: GRAPH_VERSION, node_types: [], templates: [], saved_workflows: [] });
    }
    if (path === "/api/runs") return Response.json(runs);
    if (path.startsWith("/api/runs/")) return Response.json([]);
    throw new Error(`Unexpected request: ${path}`);
  });
}

afterEach(() => vi.unstubAllGlobals());

it("boots and keeps edits in memory when the localStorage getter throws", async () => {
  mockServer();
  const blocked = vi.spyOn(window, "localStorage", "get").mockImplementation(() => {
    throw new DOMException("Blocked", "SecurityError");
  });
  try {
    render(<App />);
    await screen.findByText(/^Workflow \/ draft \/ idle$/);
    fireEvent.click(screen.getByText("curve"));
    expect(screen.getByText("straight")).toBeTruthy();
    fireEvent.click(screen.getByText("Rename"));
    expect(screen.getByText("Edited draft / unsaved / idle")).toBeTruthy();
    expect(screen.getByText(/Unsaved: browser storage unavailable/)).toBeTruthy();
  } finally {
    blocked.mockRestore();
  }
});

it("preserves an unsaved draft and its running job across a round trip to a same-name tab", async () => {
  const tabs = ["first", "second"].map((id) => makeEditorTab(createEmptyGraph("Demo"), id));
  localStorage.setItem(STORAGE_KEY, JSON.stringify({ tabs, activeTabId: "first", selectedRunId: "live" }));
  mockServer([{
    run_id: "live", workflow_id: "draft:first", workflow_name: "Demo", project_name: "Demo",
    status: "running", stage: "Training", current_step: 1, total_steps: 10, latest_metrics: {},
  }]);
  render(<App />);
  await screen.findByText(/^Demo .* live$/);
  expect(screen.queryByRole("complementary", { name: "Start a workflow" })).toBeNull();
  fireEvent.click(screen.getByText("Hub"));
  const hubDock = screen.getByRole("complementary", { name: "Start a workflow" });
  expect(hubDock.getAttribute("aria-modal")).toBeNull();
  fireEvent.keyDown(hubDock, { key: "Escape" });
  expect(screen.queryByRole("complementary", { name: "Start a workflow" })).toBeNull();
  fireEvent.click(screen.getByText("Rename"));
  expect(screen.getByText("Edited draft / unsaved / live")).toBeTruthy();
  fireEvent.click(screen.getByText("second"));
  expect(screen.getByText(/^Demo .* idle$/)).toBeTruthy();
  fireEvent.click(screen.getByText("first"));
  expect(screen.getByText("Edited draft / unsaved / live")).toBeTruthy();
  expect(JSON.parse(localStorage.getItem(STORAGE_KEY)!)).toMatchObject({
    activeTabId: "first", selectedRunId: "live", tabs: [{ graph: { name: "Edited draft" } }, { graph: { name: "Demo" } }],
  });
});
