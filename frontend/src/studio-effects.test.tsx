import { useState } from "react";
import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useCatalogBootstrap, usePersistEditorState } from "./studio-effects";
import { makeEditorTab, type EditorTab } from "./studio-model";
import type { GraphCatalog, GraphSpec, GraphTemplateDescriptor } from "./studio-types";
import { loadTemplateRequest, loadWorkflowRequest } from "./studio-requests";
import { STORAGE_KEY } from "./studio-utils";
import { GRAPH_VERSION } from "./studio-version";
import { workflowTabStatus } from "./studio-workflow-state";

vi.mock("./studio-requests", () => ({
  loadTemplateRequest: vi.fn(),
  loadWorkflowRequest: vi.fn(),
}));

const descriptor: GraphTemplateDescriptor = {
  id: "generated.ZGVtbw.training", name: "Demo training", backend: "demo", mode: "training", variant: null,
};

function emptyCatalog(): GraphCatalog {
  return { version: GRAPH_VERSION, node_types: [], templates: [], saved_workflows: [] };
}

function bootstrapWith(catalog: GraphCatalog, recovery?: { current: unknown[] }) {
  const controls = {
    recovery,
    refreshCatalog: vi.fn(async () => catalog),
    setTabs: vi.fn(),
    setActiveTabId: vi.fn(),
    setSelectedRunId: vi.fn(),
    setStatusMessage: vi.fn(),
    setCatalogLoading: vi.fn(),
    setShowStartChooser: vi.fn(),
  };
  renderHook(() => useCatalogBootstrap(controls));
  return controls;
}

beforeEach(() => window.localStorage.removeItem(STORAGE_KEY));
afterEach(() => {
  window.localStorage.removeItem(STORAGE_KEY);
  vi.resetAllMocks();
});

describe("catalog bootstrap loading state", () => {
  it("stays busy until the initial catalog request settles", async () => {
    let resolveCatalog!: (catalog: GraphCatalog) => void;
    const refreshCatalog = vi.fn(() => new Promise<GraphCatalog>((resolve) => { resolveCatalog = resolve; }));
    const setCatalogLoading = vi.fn();

    renderHook(() => useCatalogBootstrap({
      refreshCatalog,
      setTabs: vi.fn(),
      setActiveTabId: vi.fn(),
      setSelectedRunId: vi.fn(),
      setStatusMessage: vi.fn(),
      setCatalogLoading,
      setShowStartChooser: vi.fn(),
    }));

    expect(setCatalogLoading).toHaveBeenLastCalledWith(true);
    expect(setCatalogLoading).not.toHaveBeenCalledWith(false);

    await act(async () => {
      resolveCatalog(emptyCatalog());
      await Promise.resolve();
    });

    expect(setCatalogLoading).toHaveBeenLastCalledWith(false);
  });
});

describe("catalog bootstrap graph versions", () => {
  it("restores compatible tabs and keeps unsupported tabs in the next snapshot", async () => {
    const graph = { version: GRAPH_VERSION, name: "Current", nodes: [], edges: [] };
    const valid = { id: "valid", graph, selectedNodeId: null };
    const legacy = { ...valid, id: "legacy", graph: { ...graph, version: 7 } };
    const unknown = { ...valid, id: "unknown", graph: { ...graph, nodes: [
      { id: "missing", type: "unknown_type", params: {}, position: { x: 208, y: 145 } },
    ] } };
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({
      tabs: [legacy, valid, unknown], activeTabId: "legacy", recovery: ["previous recovery"],
    }));
    const recovery = { current: [] as unknown[] };
    const controls = bootstrapWith(emptyCatalog(), recovery);
    await waitFor(() => expect(controls.setActiveTabId).toHaveBeenCalledWith("valid"));
    expect(controls.setTabs).toHaveBeenCalledWith([expect.objectContaining({ id: "valid", graph })]);
    expect(controls.setStatusMessage).toHaveBeenCalledWith(expect.stringContaining("2 incompatible"), "warning");
    const { result } = renderHook(() => usePersistEditorState({
      tabs: [valid], activeTabId: "valid", selectedRunId: null, recovery,
    }));
    expect(result.current).toBe("Saved locally");
    const secondRecovery = { current: [] as unknown[] };
    const reloaded = bootstrapWith(emptyCatalog(), secondRecovery);
    await waitFor(() => expect(reloaded.setTabs).toHaveBeenCalledWith([expect.objectContaining({ id: "valid", graph })]));
    expect(secondRecovery.current).toEqual(["previous recovery", legacy, unknown]);
  });

  const invalidLocalGraphs: [string, unknown][] = [
    ["missing", { name: "Stored", nodes: [], edges: [] }],
    ["old", { version: 7, name: "Stored", nodes: [], edges: [] }],
    ["future", { version: 9, name: "Stored", nodes: [], edges: [] }],
  ];

  it.each(invalidLocalGraphs)("reports a %s local tab and starts an empty current draft", async (_label, graph) => {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({
      tabs: [{ id: "stored", graph, selectedNodeId: null }],
      activeTabId: "stored",
      selectedRunId: "old-run",
    }));
    const controls = bootstrapWith(emptyCatalog());
    await waitFor(() => expect(controls.setCatalogLoading).toHaveBeenLastCalledWith(false));

    expect(controls.setTabs).toHaveBeenCalledOnce();
    const tabs = controls.setTabs.mock.calls[0][0] as EditorTab[];
    expect(tabs).toHaveLength(1);
    expect(tabs[0].graph).toEqual({ version: GRAPH_VERSION, name: "Workflow", nodes: [], edges: [] });
    expect(controls.setActiveTabId).toHaveBeenCalledWith(tabs[0].id);
    expect(controls.setSelectedRunId).toHaveBeenCalledWith(null);
    expect(controls.setStatusMessage).toHaveBeenCalledWith(
      expect.stringContaining("Unsupported graph version"), "warning",
    );
    expect(controls.setStatusMessage).not.toHaveBeenCalledWith("Session restored");
  });

  it("checks an unsupported empty single-graph snapshot before falling back", async () => {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({
      graph: { version: 7, name: "Old empty", nodes: [], edges: [] },
    }));
    const controls = bootstrapWith(emptyCatalog());
    await waitFor(() => expect(controls.setCatalogLoading).toHaveBeenLastCalledWith(false));

    const tabs = controls.setTabs.mock.calls[0][0] as EditorTab[];
    expect(tabs[0].graph).toEqual({ version: GRAPH_VERSION, name: "Workflow", nodes: [], edges: [] });
    expect(controls.setStatusMessage).toHaveBeenCalledWith(
      expect.stringContaining("Unsupported graph version: 7"), "warning",
    );
    expect(controls.setStatusMessage).not.toHaveBeenCalledWith("Session restored");
  });

  it("restores a current known-type tab with its manual position", async () => {
    const graph: GraphSpec = {
      version: GRAPH_VERSION,
      name: "Current",
      nodes: [{ id: "ace", type: "model_acestep", params: {}, position: { x: 913, y: 547 } }],
      edges: [],
    };
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({
      tabs: [{ id: "current", graph, selectedNodeId: "ace" }],
      activeTabId: "current",
      selectedRunId: "run-1",
    }));
    const catalog = emptyCatalog();
    catalog.node_types.push({ type: "model_acestep", title: "ACE-Step", category: "model" });
    catalog.templates.push(descriptor);
    catalog.saved_workflows.push({ name: "Saved", slug: "saved" });
    const controls = bootstrapWith(catalog);
    await waitFor(() => expect(controls.setCatalogLoading).toHaveBeenLastCalledWith(false));

    const tabs = controls.setTabs.mock.calls[0][0] as EditorTab[];
    expect(tabs).toHaveLength(1);
    expect(tabs[0].id).toBe("current");
    expect(tabs[0].graph.version).toBe(GRAPH_VERSION);
    expect(tabs[0].graph.nodes[0].position).toEqual(graph.nodes[0].position);
    expect(graph.nodes[0].position).toEqual({ x: 913, y: 547 });
    expect(controls.setSelectedRunId).toHaveBeenCalledWith("run-1");
    expect(controls.setStatusMessage).toHaveBeenCalledWith("Session restored");
    expect(loadTemplateRequest).not.toHaveBeenCalled();
    expect(loadWorkflowRequest).not.toHaveBeenCalled();
  });

  it("restores a deliberate empty tab without opening onboarding or saved work", async () => {
    const graph: GraphSpec = { version: GRAPH_VERSION, name: "Blank by choice", nodes: [], edges: [] };
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({
      tabs: [{ id: "blank", graph, selectedNodeId: null }], activeTabId: "blank", selectedRunId: null,
    }));
    const catalog = emptyCatalog();
    catalog.templates.push(descriptor);
    catalog.saved_workflows.push({ name: "Saved", slug: "saved" });
    const controls = bootstrapWith(catalog);
    await waitFor(() => expect(controls.setCatalogLoading).toHaveBeenLastCalledWith(false));
    const tabs = controls.setTabs.mock.calls[0][0] as EditorTab[];
    expect(tabs[0].id).toBe("blank");
    expect(tabs[0].graph).toEqual(graph);
    expect(controls.setShowStartChooser).not.toHaveBeenCalledWith(true);
    expect(loadTemplateRequest).not.toHaveBeenCalled();
    expect(loadWorkflowRequest).not.toHaveBeenCalled();
  });

  it("restores an empty current single-graph snapshot", async () => {
    const graph: GraphSpec = { version: GRAPH_VERSION, name: "Empty snapshot", nodes: [], edges: [] };
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ graph }));
    const catalog = emptyCatalog();
    catalog.templates.push(descriptor);
    const controls = bootstrapWith(catalog);
    await waitFor(() => expect(controls.setCatalogLoading).toHaveBeenLastCalledWith(false));
    const tabs = controls.setTabs.mock.calls[0][0] as EditorTab[];
    expect(tabs[0].graph).toEqual(graph);
    expect(controls.setStatusMessage).toHaveBeenCalledWith("Session restored");
    expect(controls.setShowStartChooser).not.toHaveBeenCalledWith(true);
    expect(loadTemplateRequest).not.toHaveBeenCalled();
  });

  it("restores template, dirty saved and local draft state per tab across reload", async () => {
    const baseGraph: GraphSpec = { version: GRAPH_VERSION, name: "Base", nodes: [], edges: [] };
    const templateTab = makeEditorTab({ ...baseGraph, name: "Template copy" }, "template-tab", "template");
    const cleanSaved = makeEditorTab({ ...baseGraph, name: "Saved copy" }, "saved-tab", "saved");
    cleanSaved.workflowId = "saved-copy";
    const dirtySaved = { ...cleanSaved, graph: { ...baseGraph, name: "Edited saved copy" } };
    const draftTab = makeEditorTab({ ...baseGraph, name: "Local copy" }, "draft-tab", "draft");
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({
      tabs: [templateTab, dirtySaved, draftTab], activeTabId: "template-tab",
    }));

    const controls = bootstrapWith(emptyCatalog());
    await waitFor(() => expect(controls.setCatalogLoading).toHaveBeenLastCalledWith(false));
    const tabs = controls.setTabs.mock.calls[0][0] as EditorTab[];
    expect(tabs.map((tab) => workflowTabStatus(tab).kind)).toEqual(["template", "unsaved", "restored-draft"]);
    expect(workflowTabStatus(tabs[1]).description).toBe("Unsaved changes since the last explicit save.");
    expect(tabs[1].workflowId).toBe("saved-copy");
  });

  it("does not infer a clean saved tab from workflowId alone", async () => {
    const graph: GraphSpec = { version: GRAPH_VERSION, name: "Legacy saved copy", nodes: [], edges: [] };
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({
      tabs: [{ id: "legacy-saved", graph, selectedNodeId: null, workflowId: "saved-copy" }],
      activeTabId: "legacy-saved",
    }));

    const controls = bootstrapWith(emptyCatalog());
    await waitFor(() => expect(controls.setCatalogLoading).toHaveBeenLastCalledWith(false));
    const [tab] = controls.setTabs.mock.calls[0][0] as EditorTab[];
    expect(tab.workflowId).toBe("saved-copy");
    expect(workflowTabStatus(tab)).toMatchObject({ kind: "unsaved", dirty: true });
    expect(workflowTabStatus(tab).description).toContain("saved revision is not recorded");
  });

});

describe("lazy bootstrap hydration", () => {
  it("offers an explicit choice when the server already has saved workflows", async () => {
    const catalog = emptyCatalog();
    catalog.saved_workflows.push({ name: "Saved", slug: "saved" });
    catalog.templates.push(descriptor);
    const controls = bootstrapWith(catalog);
    await waitFor(() => expect(controls.setCatalogLoading).toHaveBeenLastCalledWith(false));
    expect(controls.setShowStartChooser).toHaveBeenLastCalledWith(true);
    expect(loadWorkflowRequest).not.toHaveBeenCalled();
    expect(loadTemplateRequest).not.toHaveBeenCalled();
    const [tab] = controls.setTabs.mock.calls[0][0] as EditorTab[];
    expect(tab.graph.name).toBe("Workflow");
    expect(tab.workflowId).toBeUndefined();
  });

  it("offers a chooser on a fresh session without requesting any template detail", async () => {
    const catalog = emptyCatalog();
    catalog.templates.push(descriptor);
    const controls = bootstrapWith(catalog);
    await waitFor(() => expect(controls.setCatalogLoading).toHaveBeenLastCalledWith(false));
    const tabs = controls.setTabs.mock.calls[0][0] as EditorTab[];
    expect(tabs[0].graph).toEqual({ version: GRAPH_VERSION, name: "Workflow", nodes: [], edges: [] });
    expect(controls.setShowStartChooser).toHaveBeenLastCalledWith(true);
    expect(controls.setStatusMessage).toHaveBeenCalledWith("Ready");
    expect(loadTemplateRequest).not.toHaveBeenCalled();
    expect(loadWorkflowRequest).not.toHaveBeenCalled();
  });

  it("persists the provisional blank only after the chooser is dismissed", async () => {
    const catalog = emptyCatalog();
    catalog.templates.push(descriptor);
    const refreshCatalog = vi.fn(async () => catalog);
    const setStatusMessage = vi.fn();
    const { result } = renderHook(() => {
      const [tabs, setTabs] = useState<EditorTab[]>([]);
      const [activeTabId, setActiveTabId] = useState<string | null>(null);
      const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
      const [loading, setCatalogLoading] = useState(true);
      const [show, setShowStartChooser] = useState(false);
      useCatalogBootstrap({ refreshCatalog, setTabs, setActiveTabId, setSelectedRunId, setStatusMessage, setCatalogLoading, setShowStartChooser });
      usePersistEditorState({ tabs, activeTabId, selectedRunId, enabled: !loading && !show });
      return { show, setShowStartChooser };
    });
    await waitFor(() => expect(result.current.show).toBe(true));
    expect(window.localStorage.getItem(STORAGE_KEY)).toBeNull();
    act(() => result.current.setShowStartChooser(false));
    await waitFor(() => expect(window.localStorage.getItem(STORAGE_KEY)).not.toBeNull());
    const persisted = JSON.parse(window.localStorage.getItem(STORAGE_KEY)!);
    expect(persisted.tabs[0].graph.nodes).toEqual([]);
    expect(loadTemplateRequest).not.toHaveBeenCalled();
  });


  it("does not show the chooser after a cancelled, late catalog response", async () => {
    let resolveCatalog!: (value: GraphCatalog) => void;
    const controls = {
      refreshCatalog: vi.fn(() => new Promise<GraphCatalog>((resolve) => { resolveCatalog = resolve; })),
      setTabs: vi.fn(), setActiveTabId: vi.fn(), setSelectedRunId: vi.fn(),
      setStatusMessage: vi.fn(), setCatalogLoading: vi.fn(), setShowStartChooser: vi.fn(),
    };
    const { result } = renderHook(() => useCatalogBootstrap(controls));
    act(() => result.current());
    await act(async () => { resolveCatalog(emptyCatalog()); await Promise.resolve(); });
    expect(controls.setTabs).not.toHaveBeenCalled();
    expect(controls.setShowStartChooser).not.toHaveBeenCalledWith(true);
    expect(controls.setCatalogLoading).toHaveBeenLastCalledWith(false);
  });

  it("does not overwrite a stored session when the catalog request fails", async () => {
    const stored = JSON.stringify({ tabs: [{ id: "stored", graph: { version: GRAPH_VERSION, name: "Stored", nodes: [], edges: [] }, selectedNodeId: null }] });
    window.localStorage.setItem(STORAGE_KEY, stored);
    const controls = {
      refreshCatalog: vi.fn(async () => { throw new Error("Catalog unavailable"); }),
      setTabs: vi.fn(), setActiveTabId: vi.fn(), setSelectedRunId: vi.fn(),
      setStatusMessage: vi.fn(), setCatalogLoading: vi.fn(), setShowStartChooser: vi.fn(),
    };
    renderHook(() => useCatalogBootstrap(controls));
    await waitFor(() => expect(controls.setCatalogLoading).toHaveBeenLastCalledWith(false));
    expect(controls.setTabs).not.toHaveBeenCalled();
    expect(controls.setShowStartChooser).not.toHaveBeenCalledWith(true);
    expect(window.localStorage.getItem(STORAGE_KEY)).toBe(stored);
    expect(controls.setStatusMessage).toHaveBeenCalledWith("Catalog unavailable", "error");
  });
});

describe("editor persistence failure", () => {
  it("keeps the session state visibly unsaved when browser storage rejects the write", () => {
    const setItem = vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("quota exceeded", "QuotaExceededError");
    });
    try {
      const graph: GraphSpec = { version: GRAPH_VERSION, name: "Unsaved work", nodes: [], edges: [] };
      const tab = makeEditorTab(graph, "storage-failure");
      const { result } = renderHook(() => usePersistEditorState({
        tabs: [tab], activeTabId: tab.id, selectedRunId: null,
      }));
      expect(result.current).toBe("Unsaved: browser storage unavailable. Export the workflow to keep a copy.");
    } finally {
      setItem.mockRestore();
    }
  });
});
