import { useRef } from "react";
import { act, renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { CompileDiagnostic, GraphLaunchResponse, GraphSpec, GraphTemplate, GraphTemplateDescriptor } from "./studio-types";
import { useStudioCommands } from "./useStudioCommands";
import { useStudioTabs } from "./useStudioTabs";
import { useFitOnTabChange } from "./studio-effects";
import { ApiError } from "./studio-api-errors";
import { launchGraphRequest, loadTemplateRequest, loadWorkflowRequest, saveWorkflowRequest, validateGraphRequest } from "./studio-requests";
import * as studioUtils from "./studio-utils";
import { GRAPH_VERSION } from "./studio-version";
import { makeEditorTab } from "./studio-ui";
import { markWorkflowTabSaved, workflowTabStatus } from "./studio-workflow-state";

vi.mock("./studio-requests", () => ({
  launchGraphRequest: vi.fn(),
  loadTemplateRequest: vi.fn(),
  loadWorkflowRequest: vi.fn(),
  saveWorkflowRequest: vi.fn(),
  stopRunRequest: vi.fn(),
  validateGraphRequest: vi.fn(),
}));

const graph: GraphSpec = { version: GRAPH_VERSION, name: "Demo", nodes: [], edges: [] };
const demoTemplate: GraphTemplateDescriptor = {
  id: "generated.ZGVtbw.training", name: "Demo training", backend: "demo", mode: "training", variant: null,
};

const unsupportedWarning: CompileDiagnostic = {
  code: "prompt_field_unsupported",
  severity: "warning",
  message: "Backend 'musicgen' declares generic prompt field 'lyrics' unsupported. Review or remove it.",
  backend: "musicgen",
  operation: "generate",
  node_id: "generation-prompt",
  node_type: "generation_prompt",
  field: "lyrics",
  config_path: "eval.lyrics",
  status: "unsupported",
  capability: { evidence: [{ source: "not-for-ui", symbol: "unsupported-evidence" }] },
};

const unknownWarning: CompileDiagnostic = {
  code: "prompt_field_unknown",
  severity: "warning",
  message: "Support for generic prompt field 'style_prompt' on backend 'yue2' is unknown. Check documented inputs or remove the field.",
  backend: "yue2",
  operation: "generate",
  node_id: "generation-prompt",
  node_type: "generation_prompt",
  field: "style_prompt",
  config_path: "eval.style_prompt",
  status: "unknown",
  capability: { evidence: [{ source: "not-for-ui", symbol: "unknown-evidence" }] },
};

function commandArgs() {
  return {
    graph,
    activeTabId: null,
    selectedRun: null,
    nodeTypeMap: new Map(),
    refreshCatalog: vi.fn(),
    openGraphInNewTab: vi.fn(),
    updateGraph: vi.fn(),
    scheduleFitView: vi.fn(),
    pushStatus: vi.fn(),
    setSelectedRunId: vi.fn(),
    setRightPanelMode: vi.fn(),
    setRightPanelOpen: vi.fn(),
    onGraphActionError: vi.fn(),
  };
}

function useCommandSession(base: ReturnType<typeof commandArgs>) {
  const tabs = useStudioTabs(base.pushStatus);
  const activeTab = tabs.tabs.find((tab) => tab.id === tabs.activeTabId) || null;
  const commands = useStudioCommands({
    ...base,
    graph: tabs.graph,
    activeTabId: tabs.activeTabId,
    workflowId: activeTab?.workflowId,
    openGraphInNewTab: tabs.openGraphInNewTab,
    updateGraph: tabs.updateGraph,
    onWorkflowSaved: (tabId, workflowId, savedGraph) => {
      tabs.setTabs((current) => current.map((tab) => tab.id === tabId ? markWorkflowTabSaved(tab, workflowId, savedGraph) : tab));
    },
  });
  return { tabs, commands };
}

afterEach(() => {
  vi.resetAllMocks();
  vi.restoreAllMocks();
  vi.useRealTimers();
});

describe("workflow opening state", () => {
  it("keeps the latest saved-workflow request and cancels the previous one", async () => {
    let resolveRequest!: (value: { name: string; slug: string; graph: GraphSpec }) => void;
    vi.mocked(loadWorkflowRequest).mockReturnValue(new Promise((resolve) => { resolveRequest = resolve; }));
    const args = commandArgs();
    const { result } = renderHook(() => useStudioCommands(args));

    let first!: Promise<void>;
    let second!: Promise<void>;
    act(() => {
      first = result.current.loadSavedWorkflow("saved-demo");
      second = result.current.loadSavedWorkflow("saved-demo");
    });
    expect(loadWorkflowRequest).toHaveBeenCalledTimes(2);
    expect(vi.mocked(loadWorkflowRequest).mock.calls[0][1]?.aborted).toBe(true);
    expect(result.current.openingWorkflowLabel).toBe("Opening saved workflow…");

    await act(async () => {
      resolveRequest({ name: "Saved demo", slug: "saved-demo", graph });
      await Promise.all([first, second]);
    });
    expect(args.openGraphInNewTab).toHaveBeenCalledOnce();
    expect(result.current.openingWorkflowLabel).toBeNull();
  });

  it("preserves manually arranged coordinates when opening a saved workflow", async () => {
    const savedGraph: GraphSpec = {
      version: GRAPH_VERSION,
      name: "Hand arranged",
      nodes: [{
        id: "source",
        type: "dataset_source",
        params: {},
        position: { x: 913, y: 547 },
      }],
      edges: [],
    };
    vi.mocked(loadWorkflowRequest).mockResolvedValue({
      name: savedGraph.name,
      slug: "hand-arranged",
      graph: savedGraph,
    });
    const args = commandArgs();
    const { result } = renderHook(() => useStudioCommands(args));

    await act(async () => result.current.loadSavedWorkflow("hand-arranged"));

    const opened = args.openGraphInNewTab.mock.calls[0][0];
    expect(opened.version).toBe(GRAPH_VERSION);
    expect(savedGraph.nodes[0].position).toEqual({ x: 913, y: 547 });
    expect(opened.nodes[0].position).toEqual({ x: 913, y: 547 });
    expect(Number.isFinite(opened.nodes[0].position.x)).toBe(true);
    expect(Number.isFinite(opened.nodes[0].position.y)).toBe(true);
  });

  it("rejects unsupported saved workflows and clears the opening state", async () => {
    const invalids = [
      {
        slug: "missing",
        graph: { name: "Stored", nodes: [], edges: [] },
        message: "Unsupported graph version: missing; expected 8.",
      },
      {
        slug: "old",
        graph: { name: "Stored", version: 7, nodes: [], edges: [] },
        message: "Unsupported graph version: 7; expected numeric version 8.",
      },
      {
        slug: "future",
        graph: { name: "Stored", version: 9, nodes: [], edges: [] },
        message: "Unsupported graph version: 9; expected numeric version 8.",
      },
    ];
    const args = commandArgs();
    const { result } = renderHook(() => useStudioCommands(args));

    for (const invalid of invalids) {
      const before = JSON.stringify(invalid.graph);
      vi.mocked(loadWorkflowRequest).mockResolvedValueOnce({
        name: "Stored",
        slug: invalid.slug,
        graph: invalid.graph as unknown as GraphSpec,
      });
      await act(async () => { await result.current.loadSavedWorkflow(invalid.slug); });
      expect(args.pushStatus).toHaveBeenLastCalledWith(
        `Unable to load saved workflow: ${invalid.message}`, "error", { source: "workflow" },
      );
      expect(JSON.stringify(invalid.graph)).toBe(before);
      expect(result.current.openingWorkflowLabel).toBeNull();
    }

    expect(loadWorkflowRequest).toHaveBeenCalledTimes(invalids.length);
    expect(args.openGraphInNewTab).not.toHaveBeenCalled();
    expect(args.setRightPanelMode).not.toHaveBeenCalled();
    expect(args.pushStatus).toHaveBeenCalledTimes(invalids.length);

    vi.mocked(loadWorkflowRequest).mockResolvedValueOnce({ name: "Current", slug: "current", graph });
    await act(async () => result.current.loadSavedWorkflow("current"));
    expect(args.openGraphInNewTab).toHaveBeenCalledOnce();
    expect(args.setRightPanelMode).toHaveBeenCalledWith("workflow");
  });

  it("opens a balanced template from a top-down tab", async () => {
    const args = commandArgs();
    const nodes = ["a", "b"].map(id => ({ id, type: "demo", params: {}, position: { x: 0, y: 0 } }));
    vi.mocked(loadTemplateRequest).mockResolvedValueOnce({ ...demoTemplate, graph: { ...graph, nodes } });
    const { result } = renderHook(() => useStudioCommands({ ...args, layoutMode: "topdown" }));
    await act(async () => { await result.current.openTemplate(demoTemplate); });
    const opened: GraphSpec = args.openGraphInNewTab.mock.calls[0][0];
    expect(opened.nodes[0].position.x).toBe(opened.nodes[1].position.x);
    expect(opened.nodes[0].position.y).toBeLessThan(opened.nodes[1].position.y);
  });

  it("reports an unsupported fetched template without modifying it", async () => {
    const args = commandArgs();
    const template = { ...demoTemplate, name: "Old template" };
    const detail = { ...template, graph: { ...graph, version: 7 } };
    const before = JSON.stringify(detail.graph);
    vi.mocked(loadTemplateRequest).mockResolvedValueOnce(detail);
    const { result } = renderHook(() => useStudioCommands(args));

    await act(async () => { await result.current.openTemplate(template); });
    expect(JSON.stringify(detail.graph)).toBe(before);
    expect(args.openGraphInNewTab).not.toHaveBeenCalled();
    expect(args.setRightPanelMode).not.toHaveBeenCalled();
    expect(args.pushStatus).toHaveBeenCalledWith(
      expect.stringContaining("Unsupported graph version: 7;"), "error", { source: "workflow" },
    );
    expect(result.current.openingWorkflowLabel).toBeNull();
  });

  it("fetches the selected template and remains busy until its graph opens", async () => {
    let resolveDetail!: (value: GraphTemplate) => void;
    vi.mocked(loadTemplateRequest).mockReturnValue(new Promise((resolve) => { resolveDetail = resolve; }));
    const args = commandArgs();
    const { result } = renderHook(() => useStudioCommands(args));
    let attempt!: Promise<void>;
    act(() => { attempt = result.current.openTemplate(demoTemplate); });
    expect(loadTemplateRequest).toHaveBeenCalledWith(demoTemplate.id, expect.any(AbortSignal));
    expect(result.current.openingWorkflowLabel).toBe("Opening Demo training…");
    expect(args.openGraphInNewTab).not.toHaveBeenCalled();
    await act(async () => { resolveDetail({ ...demoTemplate, graph }); await attempt; });
    expect(args.openGraphInNewTab).toHaveBeenCalledWith(graph, "Opened Demo training", null, undefined, "template");
    expect(result.current.openingWorkflowLabel).toBeNull();
  });

  it("fits the new tab after the selected template is fetched and opened", async () => {
    const selected: GraphSpec = {
      version: GRAPH_VERSION, name: "Selected", edges: [],
      nodes: [{ id: "model", type: "model_demo", params: {}, position: { x: 10, y: 20 } }],
    };
    vi.mocked(loadTemplateRequest).mockResolvedValueOnce({ ...demoTemplate, graph: selected });
    const base = commandArgs();
    const { result } = renderHook(() => {
      const tabs = useStudioTabs(base.pushStatus);
      const fitted = useRef<string | null>(null);
      useFitOnTabChange(tabs.activeTabId, base.scheduleFitView, fitted);
      const commands = useStudioCommands({ ...base, graph: tabs.graph, activeTabId: tabs.activeTabId, openGraphInNewTab: tabs.openGraphInNewTab });
      return { tabs, commands };
    });
    act(() => result.current.tabs.createTab());
    const blankId = result.current.tabs.activeTabId;
    const before = base.scheduleFitView.mock.calls.length;
    expect(before).toBe(1);
    const onOpened = vi.fn();
    await act(async () => { await result.current.commands.openTemplate(demoTemplate, onOpened); });
    expect(result.current.tabs.activeTabId).not.toBe(blankId);
    expect(result.current.tabs.graph.name).toBe("Selected");
    expect(base.scheduleFitView).toHaveBeenCalledTimes(before + 1);
    expect(onOpened).toHaveBeenCalledOnce();
  });

  it.each(["template", "saved"] as const)("replaces an untouched startup tab when opening a %s workflow", async (kind) => {
    const selected = { ...graph, name: "Selected" };
    vi.mocked(loadTemplateRequest).mockResolvedValue({ ...demoTemplate, graph: selected });
    vi.mocked(loadWorkflowRequest).mockResolvedValue({ name: "Selected", slug: "selected", graph: selected });
    const base = commandArgs();
    const { result } = renderHook(() => {
      const tabs = useStudioTabs(base.pushStatus);
      const fitted = useRef<string | null>(null);
      useFitOnTabChange(tabs.activeTabId, base.scheduleFitView, fitted);
      return { tabs, commands: useStudioCommands({ ...base, graph: tabs.graph, activeTabId: tabs.activeTabId, openGraphInNewTab: tabs.openGraphInNewTab }) };
    });
    act(() => {
      result.current.tabs.setTabs([makeEditorTab({ ...graph, name: "Workflow" }, "startup")]);
      result.current.tabs.setActiveTabId("startup");
    });
    const before = base.scheduleFitView.mock.calls.length;
    await act(async () => {
      if (kind === "template") await result.current.commands.openTemplate(demoTemplate);
      else await result.current.commands.loadSavedWorkflow("selected");
    });
    expect(result.current.tabs.tabs).toHaveLength(1);
    expect(result.current.tabs.activeTabId).not.toBe("startup");
    expect(result.current.tabs.graph.name).toBe("Selected");
    expect(base.scheduleFitView).toHaveBeenCalledTimes(before + 1);
  });

  it("preserves a startup tab changed while a template request is pending", async () => {
    let resolveDetail!: (value: GraphTemplate) => void;
    vi.mocked(loadTemplateRequest).mockReturnValue(new Promise((resolve) => { resolveDetail = resolve; }));
    const base = commandArgs();
    const { result } = renderHook(() => {
      const tabs = useStudioTabs(base.pushStatus);
      return { tabs, commands: useStudioCommands({ ...base, graph: tabs.graph, activeTabId: tabs.activeTabId, openGraphInNewTab: tabs.openGraphInNewTab }) };
    });
    act(() => {
      result.current.tabs.setTabs([makeEditorTab({ ...graph, name: "Workflow" }, "startup")]);
      result.current.tabs.setActiveTabId("startup");
    });
    let pending!: Promise<void>;
    act(() => { pending = result.current.commands.openTemplate(demoTemplate); });
    act(() => result.current.tabs.updateGraph((current) => ({ ...current, name: "My workflow" })));
    await act(async () => { resolveDetail({ ...demoTemplate, graph }); await pending; });
    expect(result.current.tabs.tabs.map((tab) => tab.graph.name)).toEqual(["My workflow", "Demo"]);
  });

  it("preserves a startup tab with edit history even if it is empty again", async () => {
    vi.mocked(loadWorkflowRequest).mockResolvedValue({ name: "Saved", slug: "saved", graph });
    const base = commandArgs();
    const { result } = renderHook(() => {
      const tabs = useStudioTabs(base.pushStatus);
      return { tabs, commands: useStudioCommands({ ...base, graph: tabs.graph, activeTabId: tabs.activeTabId, openGraphInNewTab: tabs.openGraphInNewTab }) };
    });
    act(() => {
      result.current.tabs.setTabs([makeEditorTab({ ...graph, name: "Workflow" }, "startup")]);
      result.current.tabs.setActiveTabId("startup");
    });
    act(() => result.current.tabs.updateGraph((current) => ({ ...current, name: "Edited" })));
    act(() => result.current.tabs.undo());
    await act(async () => result.current.commands.loadSavedWorkflow("saved"));
    expect(result.current.tabs.tabs.map((tab) => tab.graph.name)).toEqual(["Workflow", "Demo"]);
  });

  it("does not notify the chooser on failure or after a cancelled open", async () => {
    let resolveDetail!: (value: GraphTemplate) => void;
    vi.mocked(loadTemplateRequest)
      .mockRejectedValueOnce(new Error("Unavailable"))
      .mockReturnValueOnce(new Promise((resolve) => { resolveDetail = resolve; }));
    const args = commandArgs();
    const { result } = renderHook(() => useStudioCommands(args));
    const onOpened = vi.fn();
    await act(async () => { await result.current.openTemplate(demoTemplate, onOpened); });
    expect(args.pushStatus).toHaveBeenCalledWith(
      "Unable to open Demo training: Unavailable", "error", { source: "workflow" },
    );
    let pending!: Promise<void>;
    act(() => { pending = result.current.openTemplate(demoTemplate, onOpened); });
    act(() => result.current.cancelWorkflowOpen());
    expect(vi.mocked(loadTemplateRequest).mock.calls[1][1]?.aborted).toBe(true);
    await act(async () => { resolveDetail({ ...demoTemplate, graph }); await pending; });
    expect(onOpened).not.toHaveBeenCalled();
    expect(args.openGraphInNewTab).not.toHaveBeenCalled();
  });

  it("lets the latest selection win even if the earlier request resolves last", async () => {
    const beta = { ...demoTemplate, id: "generated.YmV0YQ.training", name: "Beta" };
    const betaGraph = { ...graph, name: "Beta graph" };
    let resolveFirst!: (value: GraphTemplate) => void;
    let resolveSecond!: (value: GraphTemplate) => void;
    vi.mocked(loadTemplateRequest)
      .mockReturnValueOnce(new Promise((resolve) => { resolveFirst = resolve; }))
      .mockReturnValueOnce(new Promise((resolve) => { resolveSecond = resolve; }));
    const args = commandArgs();
    const { result } = renderHook(() => useStudioCommands(args));
    let first!: Promise<void>;
    let second!: Promise<void>;
    const firstOpened = vi.fn();
    const secondOpened = vi.fn();
    act(() => {
      first = result.current.openTemplate(demoTemplate, firstOpened);
      second = result.current.openTemplate(beta, secondOpened);
    });
    expect(vi.mocked(loadTemplateRequest).mock.calls[0][1]?.aborted).toBe(true);
    expect(result.current.openingWorkflowLabel).toBe("Opening Beta…");
    await act(async () => {
      resolveSecond({ ...beta, graph: betaGraph });
      await second;
      resolveFirst({ ...demoTemplate, graph });
      await first;
    });
    expect(args.openGraphInNewTab).toHaveBeenCalledOnce();
    expect(args.openGraphInNewTab).toHaveBeenCalledWith(betaGraph, "Opened Beta", null, undefined, "template");
    expect(firstOpened).not.toHaveBeenCalled();
    expect(secondOpened).toHaveBeenCalledOnce();
    expect(args.pushStatus).not.toHaveBeenCalled();
    expect(result.current.openingWorkflowLabel).toBeNull();
  });

  it("reports fetch failures and permits a retry", async () => {
    const error = new ApiError(404, "not_found", "Template not found.", "Refresh the library.");
    vi.mocked(loadTemplateRequest).mockRejectedValueOnce(error).mockResolvedValueOnce({ ...demoTemplate, graph });
    const args = commandArgs();
    const { result } = renderHook(() => useStudioCommands(args));
    await act(async () => { await result.current.openTemplate(demoTemplate); });
    expect(args.pushStatus).toHaveBeenCalledWith(
      "Unable to open Demo training: Template not found. Hint: Refresh the library.", "error", { source: "workflow" },
    );
    expect(result.current.openingWorkflowLabel).toBeNull();
    await act(async () => { await result.current.openTemplate(demoTemplate); });
    expect(args.openGraphInNewTab).toHaveBeenCalledOnce();
  });

  it("cancels a pending open when the active tab changes", async () => {
    let resolveDetail!: (value: GraphTemplate) => void;
    vi.mocked(loadTemplateRequest).mockReturnValue(new Promise((resolve) => { resolveDetail = resolve; }));
    const base = commandArgs();
    const { result } = renderHook(() => {
      const tabs = useStudioTabs(base.pushStatus);
      const commands = useStudioCommands({ ...base, graph: tabs.graph, activeTabId: tabs.activeTabId, openGraphInNewTab: tabs.openGraphInNewTab });
      return { tabs, commands };
    });
    act(() => { result.current.tabs.createTab(); result.current.tabs.createTab(); });
    const firstTabId = result.current.tabs.tabs[0].id;
    let pending!: Promise<void>;
    act(() => { pending = result.current.commands.openTemplate(demoTemplate); });
    act(() => result.current.tabs.setActiveTabId(firstTabId));
    expect(vi.mocked(loadTemplateRequest).mock.calls[0][1]?.aborted).toBe(true);
    await act(async () => { resolveDetail({ ...demoTemplate, graph }); await pending; });
    expect(result.current.tabs.tabs).toHaveLength(2);
    expect(result.current.tabs.activeTabId).toBe(firstTabId);
    expect(result.current.commands.openingWorkflowLabel).toBeNull();
  });
});

describe("workflow provenance and dirty state", () => {
  it("tracks a newly opened template and keeps its edits unsaved across tab switches", async () => {
    vi.mocked(loadTemplateRequest).mockResolvedValue({ ...demoTemplate, graph });
    const base = commandArgs();
    const { result } = renderHook(() => useCommandSession(base));

    await act(async () => { await result.current.commands.openTemplate(demoTemplate); });
    const templateTabId = result.current.tabs.activeTabId!;
    let tab = result.current.tabs.tabs.find((item) => item.id === templateTabId)!;
    expect(tab.origin).toBe("template");
    expect(tab.workflowId).toBeUndefined();
    expect(workflowTabStatus(tab)).toMatchObject({ kind: "template", dirty: false });

    act(() => result.current.tabs.updateGraph((current) => ({ ...current, name: "Edited template" })));
    tab = result.current.tabs.tabs.find((item) => item.id === templateTabId)!;
    expect(workflowTabStatus(tab)).toMatchObject({ kind: "unsaved", dirty: true });
    expect(workflowTabStatus(tab).description).toContain("template copy");

    act(() => result.current.tabs.createTab());
    expect(result.current.tabs.activeTabId).not.toBe(templateTabId);
    act(() => result.current.tabs.setActiveTabId(templateTabId));
    tab = result.current.tabs.tabs.find((item) => item.id === templateTabId)!;
    expect(workflowTabStatus(tab)).toMatchObject({ kind: "unsaved", dirty: true });
  });

  it("tracks an explicit save and marks a later edit dirty until undo returns to the saved revision", async () => {
    const savedGraph = { ...graph, name: "Saved demo" };
    vi.mocked(loadWorkflowRequest).mockResolvedValue({ name: "Saved demo", slug: "saved-demo", graph: savedGraph });
    vi.mocked(saveWorkflowRequest).mockImplementation(async (saved) => ({ name: saved.name, slug: "saved-demo", graph: saved }));
    const base = commandArgs();
    const { result } = renderHook(() => useCommandSession(base));

    await act(async () => { await result.current.commands.loadSavedWorkflow("saved-demo"); });
    const tabId = result.current.tabs.activeTabId!;
    let tab = result.current.tabs.tabs.find((item) => item.id === tabId)!;
    expect(tab).toMatchObject({ origin: "saved", workflowId: "saved-demo" });
    expect(workflowTabStatus(tab)).toMatchObject({ kind: "saved", dirty: false });

    act(() => result.current.tabs.updateGraph((current) => ({ ...current, name: "Edited before save" })));
    tab = result.current.tabs.tabs.find((item) => item.id === tabId)!;
    expect(workflowTabStatus(tab)).toMatchObject({ kind: "unsaved", dirty: true });

    await act(async () => { await result.current.commands.saveWorkflow(); });
    expect(saveWorkflowRequest).toHaveBeenCalledWith(
      expect.objectContaining({ name: "Edited before save" }), base.refreshCatalog, "saved-demo",
    );
    tab = result.current.tabs.tabs.find((item) => item.id === tabId)!;
    expect(workflowTabStatus(tab)).toMatchObject({ kind: "saved", dirty: false });

    act(() => result.current.tabs.updateGraph((current) => ({ ...current, name: "Edited after save" })));
    tab = result.current.tabs.tabs.find((item) => item.id === tabId)!;
    expect(workflowTabStatus(tab)).toMatchObject({ kind: "unsaved", dirty: true });
    expect(workflowTabStatus(tab).description).toBe("Unsaved changes since the last explicit save.");

    act(() => result.current.tabs.undo());
    tab = result.current.tabs.tabs.find((item) => item.id === tabId)!;
    expect(workflowTabStatus(tab)).toMatchObject({ kind: "saved", dirty: false });
  });

  it("does not clean edits made while a save request is still in flight", async () => {
    vi.mocked(loadWorkflowRequest).mockResolvedValue({ name: "Saved demo", slug: "saved-demo", graph });
    let finishSave!: (value: { name: string; slug: string; graph: GraphSpec }) => void;
    vi.mocked(saveWorkflowRequest).mockReturnValue(new Promise((resolve) => { finishSave = resolve; }));
    const base = commandArgs();
    const { result } = renderHook(() => useCommandSession(base));
    await act(async () => { await result.current.commands.loadSavedWorkflow("saved-demo"); });
    const tabId = result.current.tabs.activeTabId!;

    act(() => result.current.tabs.updateGraph((current) => ({ ...current, name: "Ready to save" })));
    let pending!: Promise<void>;
    act(() => { pending = result.current.commands.saveWorkflow(); });
    act(() => result.current.tabs.updateGraph((current) => ({ ...current, name: "Changed while saving" })));
    await act(async () => {
      finishSave({ name: "Ready to save", slug: "saved-demo", graph });
      await pending;
    });

    const tab = result.current.tabs.tabs.find((item) => item.id === tabId)!;
    expect(tab.workflowId).toBe("saved-demo");
    expect(workflowTabStatus(tab)).toMatchObject({ kind: "unsaved", dirty: true });
  });
});

describe("graph launch diagnostics", () => {
  it("launches once, selects the run, and records warnings after launch success", async () => {
    let resolveRequest!: (value: GraphLaunchResponse) => void;
    vi.mocked(launchGraphRequest).mockReturnValue(
      new Promise<GraphLaunchResponse>((resolve) => { resolveRequest = resolve; }),
    );
    const args = commandArgs();
    const { result } = renderHook(() => useStudioCommands(args));

    let first!: Promise<void>;
    act(() => { first = result.current.launchGraphForSink("sink-choice"); });
    expect(result.current.isLaunching).toBe(true);
    expect(args.setRightPanelMode).toHaveBeenCalledWith("runs");
    expect(args.setRightPanelOpen).toHaveBeenCalledWith(true);
    expect(args.setSelectedRunId).not.toHaveBeenCalled();
    await act(async () => { await result.current.launchGraphForSink("other-sink"); });
    expect(launchGraphRequest).toHaveBeenCalledOnce();
    expect(launchGraphRequest).toHaveBeenCalledWith(graph, "sink-choice", undefined);
    expect(validateGraphRequest).not.toHaveBeenCalled();

    await act(async () => {
      resolveRequest({ run_id: "run-123", diagnostics: [unknownWarning] });
      await first;
    });

    expect(result.current.isLaunching).toBe(false);
    expect(args.setSelectedRunId).toHaveBeenCalledOnce();
    expect(args.setSelectedRunId).toHaveBeenCalledWith("run-123");
    expect(args.pushStatus).toHaveBeenCalledTimes(3);
    expect(args.pushStatus).toHaveBeenNthCalledWith(
      1, "Submitting workflow…", "info", { source: "Demo", kind: "launch" },
    );
    const meta = { source: "Demo", runId: "run-123", kind: "launch" };
    expect(args.pushStatus).toHaveBeenNthCalledWith(2, "Launched run-123", "success", meta);
    expect(args.pushStatus).toHaveBeenNthCalledWith(
      3, expect.stringContaining(unknownWarning.message), "warning", meta,
    );
    const warning = args.pushStatus.mock.calls[2][0] as string;
    expect(warning).toContain("backend: yue2");
    expect(warning).toContain("field: style_prompt");
    expect(warning).toContain("node: generation-prompt");
    expect(warning).not.toContain("not-for-ui");
    expect(args.onGraphActionError).not.toHaveBeenCalled();
  });

  it("publishes the accepted run immediately and coalesces rapid submission clicks", async () => {
    const accepted = {
      run_id: "new", project_name: "Demo", workflow_name: "Demo", output_dir: "output",
      status: "queued", stage: "queued", current_step: 0, total_steps: 0, latest_metrics: {},
    };
    vi.mocked(launchGraphRequest).mockResolvedValue(accepted);
    const args = { ...commandArgs(), onRunAccepted: vi.fn() };
    const { result } = renderHook(() => useStudioCommands(args));

    await act(async () => {
      await Promise.all([result.current.launchGraph(), result.current.launchGraph()]);
    });
    expect(launchGraphRequest).toHaveBeenCalledOnce();
    expect(args.onRunAccepted).toHaveBeenCalledWith(accepted);
    expect(args.setSelectedRunId).toHaveBeenCalledWith("new");
  });

  it("launches and selects a run from an older response without diagnostics", async () => {
    vi.mocked(launchGraphRequest).mockResolvedValue({ run_id: "legacy-run" });
    const args = commandArgs();
    const { result } = renderHook(() => useStudioCommands(args));

    await act(async () => { await result.current.launchGraph(); });

    expect(launchGraphRequest).toHaveBeenCalledOnce();
    expect(launchGraphRequest).toHaveBeenCalledWith(graph, undefined, undefined);
    expect(validateGraphRequest).not.toHaveBeenCalled();
    expect(args.setSelectedRunId).toHaveBeenCalledWith("legacy-run");
    expect(args.pushStatus).toHaveBeenCalledTimes(2);
    expect(args.pushStatus).toHaveBeenNthCalledWith(2, "Launched legacy-run", "success", {
      source: "Demo", runId: "legacy-run", kind: "launch",
    });
    expect(result.current.isLaunching).toBe(false);
    expect(args.onGraphActionError).not.toHaveBeenCalled();
  });

  it("preserves launch errors and clears the launching state", async () => {
    const error = new Error("launch failed");
    vi.mocked(launchGraphRequest).mockRejectedValue(error);
    const args = commandArgs();
    const { result } = renderHook(() => useStudioCommands(args));

    await act(async () => { await result.current.launchGraphForSink("bad-sink"); });

    expect(launchGraphRequest).toHaveBeenCalledOnce();
    expect(launchGraphRequest).toHaveBeenCalledWith(graph, "bad-sink", undefined);
    expect(validateGraphRequest).not.toHaveBeenCalled();
    expect(args.onGraphActionError).toHaveBeenCalledWith(error, "launch");
    expect(args.setSelectedRunId).not.toHaveBeenCalled();
    expect(args.pushStatus).toHaveBeenCalledOnce();
    expect(args.pushStatus).toHaveBeenCalledWith(
      "Submitting workflow…", "info", { source: "Demo", kind: "launch" },
    );
    expect(result.current.isLaunching).toBe(false);
  });
});

describe("graph request contracts", () => {
  it("encodes template IDs, checks returned identity, and propagates request errors", async () => {
    const id = "id/with ?";
    const detail = { ...demoTemplate, id, graph };
    const error = new ApiError(404, "not_found", "Template not found.", null);
    const fetchJson = vi.spyOn(studioUtils, "fetchJson")
      .mockResolvedValueOnce(detail)
      .mockResolvedValueOnce({ ...detail, id: "other" })
      .mockRejectedValueOnce(error);
    const requests = await vi.importActual<typeof import("./studio-requests")>("./studio-requests");
    const signal = new AbortController().signal;
    expect(await requests.loadTemplateRequest(id, signal)).toEqual(detail);
    expect(fetchJson).toHaveBeenNthCalledWith(1, "/api/graphs/templates/id%2Fwith%20%3F", { signal });
    await expect(requests.loadTemplateRequest(id)).rejects.toThrow("Template response did not match the requested ID.");
    await expect(requests.loadTemplateRequest(id)).rejects.toBe(error);
  });

  it("saves a current graph without changing it", async () => {
    const fetchJson = vi.spyOn(studioUtils, "fetchJson").mockResolvedValue({
      name: "Demo", slug: "demo", graph,
    });
    const refreshCatalog = vi.fn(async () => undefined);
    const requests = await vi.importActual<typeof import("./studio-requests")>("./studio-requests");

    expect(await requests.saveWorkflowRequest(graph, refreshCatalog)).toMatchObject({ name: "Demo", slug: "demo" });
    expect(fetchJson).toHaveBeenCalledWith("/api/graphs/workflows", {
      method: "POST", body: JSON.stringify({ name: "Demo", graph }),
    });
    expect(refreshCatalog).toHaveBeenCalledOnce();
  });

  it("does not send or refresh for unsupported graph versions", async () => {
    const fetchJson = vi.spyOn(studioUtils, "fetchJson").mockResolvedValue({});
    const refreshCatalog = vi.fn(async () => undefined);
    const requests = await vi.importActual<typeof import("./studio-requests")>("./studio-requests");
    const invalids: unknown[] = [
      { name: "Missing", nodes: [], edges: [] },
      { ...graph, version: 7 },
      { ...graph, version: 9 },
    ];

    for (const invalid of invalids) {
      const before = JSON.stringify(invalid);
      const candidate = invalid as GraphSpec;
      await expect(requests.saveWorkflowRequest(candidate, refreshCatalog)).rejects.toThrow("Unsupported graph version");
      await expect(requests.validateGraphRequest(candidate)).rejects.toThrow("Unsupported graph version");
      await expect(requests.launchGraphRequest(candidate)).rejects.toThrow("Unsupported graph version");
      expect(JSON.stringify(invalid)).toBe(before);
    }
    expect(fetchJson).not.toHaveBeenCalled();
    expect(refreshCatalog).not.toHaveBeenCalled();
  });

  it("propagates graph, sink, diagnostics, older responses, and errors", async () => {
    const compiled = { graph, yaml: "yaml", diagnostics: [unsupportedWarning] };
    const launched = { run_id: "run-456", diagnostics: [unknownWarning] };
    const older = { run_id: "old-run" };
    const compileError = new Error("compile rejected");
    const launchError = new Error("launch rejected");
    const fetchJson = vi.spyOn(studioUtils, "fetchJson")
      .mockResolvedValueOnce(compiled)
      .mockResolvedValueOnce(launched)
      .mockResolvedValueOnce(older)
      .mockRejectedValueOnce(compileError)
      .mockRejectedValueOnce(launchError);
    const requests = await vi.importActual<typeof import("./studio-requests")>("./studio-requests");

    expect(await requests.validateGraphRequest(graph, "sink-a")).toBe(compiled);
    expect(await requests.launchGraphRequest(graph, "sink-a")).toBe(launched);
    expect(await requests.launchGraphRequest(graph)).toBe(older);
    await expect(requests.validateGraphRequest(graph, "bad-sink")).rejects.toBe(compileError);
    await expect(requests.launchGraphRequest(graph, "bad-sink")).rejects.toBe(launchError);

    expect(fetchJson).toHaveBeenCalledTimes(5);
    expect(fetchJson).toHaveBeenNthCalledWith(1, "/api/graphs/compile", {
      method: "POST", body: JSON.stringify({ graph, sink_node_id: "sink-a" }),
    });
    expect(fetchJson).toHaveBeenNthCalledWith(2, "/api/graphs/launch", {
      method: "POST", body: JSON.stringify({ graph, sink_node_id: "sink-a" }),
    });
    expect(fetchJson).toHaveBeenNthCalledWith(3, "/api/graphs/launch", {
      method: "POST", body: JSON.stringify({ graph }),
    });
    expect(fetchJson).toHaveBeenNthCalledWith(4, "/api/graphs/compile", {
      method: "POST", body: JSON.stringify({ graph, sink_node_id: "bad-sink" }),
    });
    expect(fetchJson).toHaveBeenNthCalledWith(5, "/api/graphs/launch", {
      method: "POST", body: JSON.stringify({ graph, sink_node_id: "bad-sink" }),
    });
  });
});
