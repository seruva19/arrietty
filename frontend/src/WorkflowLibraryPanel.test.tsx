import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { WorkflowLibraryPanel } from "./WorkflowLibraryPanel";
import { GRAPH_VERSION } from "./studio-version";

afterEach(() => localStorage.clear());

it("reports rewired links before restoring an equally sized graph", () => {
  const nodes = ["a", "b", "c"].map((id) => ({ id, type: "node", params: {}, position: { x: 0, y: 0 } }));
  const edge = { source: "a", source_port: "out", target: "b", target_port: "in" };
  const graph = { version: GRAPH_VERSION, name: "Current", nodes, edges: [edge] };
  const snapshot = { ...graph, name: "Rewired", edges: [{ ...edge, target: "c" }] };
  localStorage.setItem("arrietty:workflow-versions", JSON.stringify([
    { id: "snapshot", createdAt: "2026-12-01T10:00:00Z", graph: snapshot },
  ]));
  const onReplace = vi.fn();
  render(<WorkflowLibraryPanel graph={graph} selectedNodeId={null} onReplace={onReplace} onMerge={vi.fn()} />);
  const row = screen.getByRole("button", { name: /Rewired/ });
  expect(row.getAttribute("aria-expanded")).toBe("false");
  fireEvent.click(row);
  expect(row.getAttribute("aria-expanded")).toBe("true");
  expect(row.nextElementSibling).toBe(screen.getByRole("group", { name: "Library item preview" }));
  const preview = within(screen.getByRole("group", { name: "Library item preview" }));
  expect(preview.getByText(/Nodes \+0 \/ −0 · Links \+1 \/ −1/)).toBeTruthy();
  expect(onReplace).not.toHaveBeenCalled();
  fireEvent.click(preview.getByRole("button", { name: "Cancel" }));
  expect(row.getAttribute("aria-expanded")).toBe("false");
  expect(screen.queryByRole("group", { name: "Library item preview" })).toBeNull();
});

it("finds old versions and branches and previews them before restoring or inserting", () => {
  const graph = { version: GRAPH_VERSION, name: "Current", nodes: [], edges: [] };
  const versions = Array.from({ length: 5 }, (_, i) => ({
    id: String(i), createdAt: "2026-12-01T10:00:00Z", graph: { ...graph, name: `Version ${i + 1}` },
  }));
  const branches = Array.from({ length: 6 }, (_, i) => ({
    id: String(i), name: `Branch ${i + 1}`, nodes: [], edges: [],
  }));
  localStorage.setItem("arrietty:workflow-versions", JSON.stringify(versions));
  localStorage.setItem("arrietty:subgraphs", JSON.stringify(branches));
  const onReplace = vi.fn(), onMerge = vi.fn();
  render(<WorkflowLibraryPanel graph={graph} selectedNodeId={null} onReplace={onReplace} onMerge={onMerge} />);
  const search = screen.getByRole("searchbox", { name: "Search versions and branches" });
  fireEvent.change(search, { target: { value: "version 5" } });
  expect(screen.queryByText("Version 1")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: /Version 5/ }));
  expect(onReplace).not.toHaveBeenCalled();
  fireEvent.click(within(screen.getByRole("group", { name: "Library item preview" })).getByText("Restore into current workflow"));
  expect(onReplace).toHaveBeenCalledWith(versions[4].graph);
  fireEvent.change(search, { target: { value: "branch 6" } });
  fireEvent.click(screen.getByRole("button", { name: /Branch 6/ }));
  expect(onMerge).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "Insert branch" }));
  expect(onMerge).toHaveBeenCalledWith([], []);
});

it("shows branch provenance in rows and previews, with explicit fallbacks and snapshot dates", () => {
  const graph = { version: GRAPH_VERSION, name: "Current", nodes: [], edges: [] };
  const branchDate = "2026-11-30T10:00:00Z";
  const versionDate = "2026-12-01T10:00:00Z";
  localStorage.setItem("arrietty:workflow-versions", JSON.stringify([
    { id: "snapshot", createdAt: versionDate, graph: { ...graph, name: "Snapshot" } },
  ]));
  localStorage.setItem("arrietty:subgraphs", JSON.stringify([
    { id: "recorded", name: "Recorded branch", source: "Source workflow", createdAt: branchDate, nodes: [], edges: [] },
    { id: "historical", name: "Historical branch", nodes: [], edges: [] },
  ]));
  render(<WorkflowLibraryPanel graph={graph} selectedNodeId={null} onReplace={vi.fn()} onMerge={vi.fn()} />);
  const recordedSummary = `Source: Source workflow / Date: ${new Date(branchDate).toLocaleString()} / 0 nodes, 0 links`;
  const historicalSummary = "Source not recorded / Date not recorded / 0 nodes, 0 links";
  expect(screen.getByText(recordedSummary)).toBeTruthy();
  expect(screen.getByText(historicalSummary)).toBeTruthy();

  fireEvent.click(screen.getByRole("button", { name: /Recorded branch/ }));
  let preview = within(screen.getByRole("group", { name: "Library item preview" }));
  expect(preview.getByText(recordedSummary)).toBeTruthy();

  fireEvent.click(screen.getByRole("button", { name: /Historical branch/ }));
  preview = within(screen.getByRole("group", { name: "Library item preview" }));
  expect(preview.getByText(historicalSummary)).toBeTruthy();

  fireEvent.click(screen.getByText("Snapshot"));
  preview = within(screen.getByRole("group", { name: "Library item preview" }));
  expect(preview.getByText(`${new Date(versionDate).toLocaleString()} / Nodes +0 / −0 · Links +0 / −0 · 0 node settings changed`)).toBeTruthy();
});
