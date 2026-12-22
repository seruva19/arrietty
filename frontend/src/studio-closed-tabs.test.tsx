import { StrictMode, useRef, useState } from "react";
import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useCatalogBootstrap, usePersistEditorState } from "./studio-effects";
import { makeEditorTab } from "./studio-ui";
import { STORAGE_KEY } from "./studio-utils";
import { GRAPH_VERSION } from "./studio-version";
import { useStudioTabs } from "./useStudioTabs";
import { workflowTabStatus } from "./studio-workflow-state";
import type { GraphCatalog, GraphSpec } from "./studio-types";

const graph: GraphSpec = {
  version: GRAPH_VERSION,
  name: "Template",
  nodes: [{ id: "model", type: "model_acestep", params: {}, position: { x: 913, y: 547 } }],
  edges: [],
};
const catalog: GraphCatalog = {
  version: GRAPH_VERSION,
  node_types: [{ type: "model_acestep", title: "ACE-Step", category: "model" }],
  templates: [],
  saved_workflows: [],
};
const refreshCatalog = async () => catalog;
const pushStatus = vi.fn();

function useSession() {
  const editor = useStudioTabs(pushStatus);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [loading, setCatalogLoading] = useState(true);
  const [showChooser, setShowStartChooser] = useState(false);
  const recovery = useRef<unknown[]>([]);
  useCatalogBootstrap({
    recovery, refreshCatalog, setTabs: editor.setTabs, setRecentlyClosedTabs: editor.setRecentlyClosedTabs,
    setActiveTabId: editor.setActiveTabId, setSelectedRunId, setStatusMessage: pushStatus,
    setCatalogLoading, setShowStartChooser,
  });
  usePersistEditorState({
    tabs: editor.tabs, recentlyClosedTabs: editor.recentlyClosedTabs, activeTabId: editor.activeTabId,
    selectedRunId, recovery, enabled: !loading && !showChooser,
  });
  return { ...editor, loading, setShowStartChooser, recovery };
}

beforeEach(() => { window.localStorage.removeItem(STORAGE_KEY); pushStatus.mockClear(); });
afterEach(() => window.localStorage.removeItem(STORAGE_KEY));

describe("closed workflow recovery", () => {
  it("restores an unsaved named draft with its identity and layout after reload without changing the open tab", async () => {
    const first = renderHook(() => useSession(), { wrapper: StrictMode });
    await waitFor(() => expect(first.result.current.loading).toBe(false));
    act(() => {
      first.result.current.setShowStartChooser(false);
      first.result.current.setTabs([{ ...makeEditorTab(graph, "draft-id"), viewport: { x: 15, y: -27, zoom: 0.8 } }]);
      first.result.current.setActiveTabId("draft-id");
    });
    act(() => first.result.current.updateGraph((current) => ({ ...current, name: "Unsaved draft" })));
    act(() => first.result.current.createTab());
    const openTab = first.result.current.tabs.find((tab) => tab.id !== "draft-id")!;
    act(() => first.result.current.closeTab("draft-id"));
    expect(first.result.current.tabs).toEqual([openTab]);
    expect(first.result.current.recentlyClosedTabs[0].graph.name).toBe("Unsaved draft");
    first.unmount();

    const reloaded = renderHook(() => useSession(), { wrapper: StrictMode });
    await waitFor(() => expect(reloaded.result.current.loading).toBe(false));
    expect(reloaded.result.current.tabs).toHaveLength(1);
    expect(reloaded.result.current.tabs[0]).toMatchObject({ id: openTab.id, graph: openTab.graph });
    expect(reloaded.result.current.recentlyClosedTabs).toHaveLength(1);
    act(() => reloaded.result.current.restoreClosedTab());
    expect(reloaded.result.current.tabs[0]).toMatchObject({ id: openTab.id, graph: openTab.graph });
    expect(reloaded.result.current.tabs[1]).toMatchObject({
      id: "draft-id", graph: { ...graph, name: "Unsaved draft" }, selectedNodeId: "model",
      viewport: { x: 15, y: -27, zoom: 0.8 },
    });
    expect(reloaded.result.current.activeTabId).toBe("draft-id");
    expect(workflowTabStatus(reloaded.result.current.tabs[1])).toMatchObject({ kind: "unsaved", dirty: true });
    expect(reloaded.result.current.recentlyClosedTabs).toEqual([]);
    expect(JSON.parse(window.localStorage.getItem(STORAGE_KEY)!).recentlyClosedTabs).toBeUndefined();
  });

  it("retains existing tabs when a restored id is already in use and preserves the last-tab guard", () => {
    const view = renderHook(() => useStudioTabs(pushStatus));
    const original = makeEditorTab(graph, "shared");
    const blank = makeEditorTab({ ...graph, name: "Other", nodes: [] }, "other");
    act(() => { view.result.current.setTabs([original, blank]); view.result.current.setActiveTabId("shared"); });
    act(() => view.result.current.closeTab("shared"));
    act(() => view.result.current.closeTab("other"));
    expect(view.result.current.tabs).toEqual([blank]);
    expect(view.result.current.recentlyClosedTabs).toEqual([original]);
    const current = makeEditorTab({ ...graph, name: "Current" }, "shared");
    act(() => view.result.current.setTabs([blank, current]));
    act(() => view.result.current.restoreClosedTab());
    expect(view.result.current.tabs).toEqual([blank, current, { ...original, id: "shared-restored-1", restoredDraft: true }]);
    expect(view.result.current.activeTabId).toBe("shared-restored-1");
  });

  it("bounds closed history and keeps invalid stale records in exportable recovery data", async () => {
    const view = renderHook(() => useStudioTabs(pushStatus));
    const tabs = Array.from({ length: 7 }, (_, index) => makeEditorTab(graph, `tab-${index}`));
    act(() => view.result.current.setTabs(tabs));
    for (let index = 0; index < 6; index += 1) act(() => view.result.current.closeTab(`tab-${index}`));
    expect(view.result.current.recentlyClosedTabs.map((tab) => tab.id)).toEqual(["tab-1", "tab-2", "tab-3", "tab-4", "tab-5"]);
    view.unmount();

    const invalid = { id: "old", graph: { ...graph, version: 7 }, selectedNodeId: null };
    const unknown = { id: "unknown", graph: { ...graph, nodes: [{ ...graph.nodes[0], type: "missing" }] } };
    const missingIdentity = { graph, selectedNodeId: "missing", viewport: { x: "bad", y: 2, zoom: 1 } };
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({
      tabs: [tabs[6]], activeTabId: "tab-6", recentlyClosedTabs: [invalid, unknown, missingIdentity],
    }));
    const loaded = renderHook(() => useSession());
    await waitFor(() => expect(loaded.result.current.loading).toBe(false));
    expect(loaded.result.current.tabs).toHaveLength(1);
    expect(loaded.result.current.tabs[0]).toMatchObject({ id: tabs[6].id, graph: tabs[6].graph });
    expect(loaded.result.current.recovery.current).toEqual([invalid, unknown]);
    expect(loaded.result.current.recentlyClosedTabs).toHaveLength(1);
    expect(loaded.result.current.recentlyClosedTabs[0]).toMatchObject({ graph, selectedNodeId: null });
    expect(loaded.result.current.recentlyClosedTabs[0].id).toBeTruthy();
    expect(loaded.result.current.recentlyClosedTabs[0].viewport).toBeUndefined();
    expect(JSON.parse(window.localStorage.getItem(STORAGE_KEY)!).recovery).toEqual([invalid, unknown]);
  });

  it("loads older sessions without a closed-tab history", async () => {
    const tab = makeEditorTab(graph, "old-session");
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ tabs: [tab], activeTabId: tab.id }));
    const loaded = renderHook(() => useSession());
    await waitFor(() => expect(loaded.result.current.loading).toBe(false));
    expect(loaded.result.current.tabs).toHaveLength(1);
    expect(loaded.result.current.tabs[0]).toMatchObject({ id: tab.id, graph: tab.graph });
    expect(loaded.result.current.recentlyClosedTabs).toEqual([]);
  });
});
