import { describe, expect, it } from "vitest";
import { makeEditorTab } from "./studio-model";
import type { GraphSpec } from "./studio-types";
import { GRAPH_VERSION } from "./studio-version";
import {
  markWorkflowTabSaved,
  normalizeWorkflowTabMetadata,
  workflowGraphDigest,
  workflowTabStatus,
} from "./studio-workflow-state";

const graph: GraphSpec = { version: GRAPH_VERSION, name: "Base", nodes: [], edges: [] };

describe("workflow tab provenance state", () => {
  it("uses a stable graph digest independent of object key order", () => {
    const reordered: GraphSpec = { edges: [], nodes: [], name: "Base", version: GRAPH_VERSION };
    expect(workflowGraphDigest(graph)).toBe(workflowGraphDigest(reordered));
    expect(workflowGraphDigest({ ...graph, name: "Changed" })).not.toBe(workflowGraphDigest(graph));
  });

  it("keeps clean template, saved and restored-draft states distinct", () => {
    const template = makeEditorTab(graph, "template", "template");
    const saved = makeEditorTab(graph, "saved", "saved");
    saved.workflowId = "saved-slug";
    const restored = makeEditorTab(graph, "restored", "draft");
    restored.restoredDraft = true;

    expect(workflowTabStatus(template)).toMatchObject({ kind: "template", dirty: false });
    expect(workflowTabStatus(saved)).toMatchObject({ kind: "saved", dirty: false });
    expect(workflowTabStatus(restored)).toMatchObject({ kind: "restored-draft", dirty: false });
  });

  it("marks edits against the explicit save revision instead of trusting workflowId", () => {
    const opened = makeEditorTab(graph, "tab", "saved");
    const marked = markWorkflowTabSaved(opened, "saved-slug", graph);
    expect(workflowTabStatus(marked)).toMatchObject({ kind: "saved", dirty: false });

    const edited = { ...marked, graph: { ...graph, name: "Edited" } };
    expect(workflowTabStatus(edited)).toMatchObject({ kind: "unsaved", dirty: true });
    expect(workflowTabStatus(edited).description).toBe("Unsaved changes since the last explicit save.");

    const identityOnly = { ...edited, baselineDigest: undefined };
    expect(workflowTabStatus(identityOnly)).toMatchObject({ kind: "unsaved", dirty: true });
    expect(workflowTabStatus(identityOnly).description).toContain("saved revision is not recorded");
  });

  it("treats incomplete saved provenance as unsaved even when a digest matches", () => {
    const missingOrigin = { ...makeEditorTab(graph, "tab", "draft"), workflowId: "saved-slug" };
    const missingWorkflowId = makeEditorTab(graph, "tab", "saved");
    expect(workflowTabStatus(missingOrigin)).toMatchObject({ kind: "unsaved", dirty: true });
    expect(workflowTabStatus(missingWorkflowId)).toMatchObject({ kind: "unsaved", dirty: true });
    expect(workflowTabStatus(missingOrigin).description).toContain("provenance is incomplete");
  });

  it("migrates pre-provenance local snapshots as restored drafts without forgiving metadata loss", () => {
    const legacy = normalizeWorkflowTabMetadata({ id: "legacy", graph, selectedNodeId: null }, true);
    expect(workflowTabStatus(legacy)).toMatchObject({ kind: "restored-draft", dirty: false });

    const corrupt = makeEditorTab(graph, "corrupt", "draft");
    delete corrupt.baselineDigest;
    const normalized = normalizeWorkflowTabMetadata(corrupt, true);
    expect(workflowTabStatus(normalized)).toMatchObject({ kind: "unsaved", dirty: true });
  });
});
