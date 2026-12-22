import { useCallback, useMemo, useReducer, type SetStateAction } from "react";
import type { GraphSpec, PushStatus } from "./studio-types";
import { createEmptyGraph, makeEditorTab, type EditorTab } from "./studio-ui";
import { deepClone } from "./studio-utils";
import { MAX_RECENTLY_CLOSED_TABS } from "./studio-closed-tabs";
import { normalizeWorkflowTabMetadata, type WorkflowTabOrigin } from "./studio-workflow-state";

type History = { past: GraphSpec[]; future: GraphSpec[]; baseline?: GraphSpec };
type GraphUpdate = (graph: GraphSpec) => GraphSpec;
type TabState = { histories: Map<string, History>; tabs: EditorTab[]; activeTabId: string | null; recentlyClosedTabs: EditorTab[] };
type TabAction =
  | { type: "edit" | "transient"; tabId: string | undefined; update: GraphUpdate; capture?: boolean }
  | { type: "undo" | "redo"; tabId: string | undefined }
  | { type: "open"; tab: EditorTab; replace?: string | null }
  | { type: "tabs"; value: SetStateAction<EditorTab[]> }
  | { type: "active"; value: SetStateAction<string | null> }
  | { type: "recentlyClosed"; value: EditorTab[] }
  | { type: "close"; id: string }
  | { type: "restore" };

function tabReducer(state: TabState, action: TabAction): TabState {
  switch (action.type) {
    case "edit":
    case "transient":
    case "undo":
    case "redo": {
      const index = state.tabs.findIndex(tab => tab.id === action.tabId);
      const tab = state.tabs[index];
      if (!tab) return state;
      const { past, future, baseline } = state.histories.get(tab.id) ?? { past: [], future: [] };
      const histories = new Map(state.histories);
      const tabs = state.tabs.slice();
      if (action.type === "undo" || action.type === "redo") {
        const undo = action.type === "undo";
        const source = undo ? past : future;
        const graph = source[source.length - 1];
        if (!graph) return state;
        const current = baseline ?? tab.graph;
        histories.set(tab.id, undo
          ? { past: past.slice(0, -1), future: [...future, current] }
          : { past: [...past, current], future: future.slice(0, -1) });
        tabs[index] = { ...tab, graph, selectedNodeId: graph.nodes.some(n => n.id === tab.selectedNodeId) ? tab.selectedNodeId : null };
      } else if ("update" in action) {
        const transient = action.type === "transient";
        const graph = action.update(transient ? tab.graph : deepClone(tab.graph));
        if (transient && graph === tab.graph) return state;
        const base = baseline ?? tab.graph;
        if (transient) {
          histories.set(tab.id, { past, future, baseline: action.capture ? base : baseline });
        } else {
          histories.set(tab.id, JSON.stringify(graph) === JSON.stringify(base)
            ? { past, future } : { past: [...past.slice(-79), base], future: [] });
        }
        tabs[index] = { ...tab, graph };
      }
      return { ...state, tabs, histories };
    }
    case "open": {
      const tabs = state.tabs.slice();
      const index = tabs.findIndex(tab => tab.id === action.replace);
      const existing = tabs[index];
      const history = existing && state.histories.get(existing.id);
      if (existing && existing.id === state.activeTabId && existing.graph.name === "Workflow"
          && !existing.graph.nodes.length && !existing.graph.edges.length
          && !history?.past.length && !history?.future.length && !history?.baseline) {
        tabs[index] = action.tab;
      } else {
        tabs.push(action.tab);
      }
      return { ...state, tabs, activeTabId: action.tab.id };
    }
    case "tabs":
      return { ...state, tabs: typeof action.value === "function" ? action.value(state.tabs) : action.value };
    case "active":
      return { ...state, activeTabId: typeof action.value === "function" ? action.value(state.activeTabId) : action.value };
    case "recentlyClosed":
      return { ...state, recentlyClosedTabs: action.value.slice(-MAX_RECENTLY_CLOSED_TABS) };
    case "close": {
      const index = state.tabs.findIndex((tab) => tab.id === action.id);
      if (state.tabs.length <= 1 || index < 0) return state;
      const tabs = state.tabs.filter((tab) => tab.id !== action.id);
      return {
        ...state, tabs,
        activeTabId: state.activeTabId === action.id ? (tabs[Math.max(0, index - 1)] || tabs[0]).id : state.activeTabId,
        recentlyClosedTabs: [...state.recentlyClosedTabs, state.tabs[index]].slice(-MAX_RECENTLY_CLOSED_TABS),
      };
    }
    case "restore": {
      const closed = state.recentlyClosedTabs[state.recentlyClosedTabs.length - 1];
      if (!closed) return state;
      const usedIds = new Set(state.tabs.map((tab) => tab.id));
      let id = closed.id;
      let suffix = 1;
      while (usedIds.has(id)) id = `${closed.id}-restored-${suffix++}`;
      const restored = normalizeWorkflowTabMetadata({ ...(id === closed.id ? closed : { ...closed, id }), restoredDraft: true }, true);
      return {
        ...state, tabs: [...state.tabs, restored],
        activeTabId: id,
        recentlyClosedTabs: state.recentlyClosedTabs.slice(0, -1),
      };
    }
  }
}

export function useStudioTabs(pushStatus: PushStatus) {
  const [{ histories, tabs, activeTabId, recentlyClosedTabs }, dispatch] = useReducer(tabReducer, {
    histories: new Map(), tabs: [], activeTabId: null, recentlyClosedTabs: [],
  });
  const setTabs = useCallback((value: SetStateAction<EditorTab[]>) => dispatch({ type: "tabs", value }), []);
  const setActiveTabId = useCallback((value: SetStateAction<string | null>) => dispatch({ type: "active", value }), []);
  const setRecentlyClosedTabs = useCallback((value: EditorTab[]) => dispatch({ type: "recentlyClosed", value }), []);
  const activeTab = useMemo(
    () => tabs.find((tab) => tab.id === activeTabId) || tabs[0] || null,
    [activeTabId, tabs],
  );
  const graph = activeTab?.graph || createEmptyGraph();
  const selectedNodeId = activeTab?.selectedNodeId || null;

  const updateActiveTab = useCallback((updater: (tab: EditorTab) => EditorTab) => {
    setTabs((current) => {
      if (!current.length) return current;
      const next = deepClone(current);
      const resolvedId = activeTabId || next[0]?.id || null;
      const index = next.findIndex((tab) => tab.id === resolvedId);
      if (index < 0) return current;
      next[index] = updater(next[index]);
      return next;
    });
  }, [activeTabId]);

  // Async field handlers retain the dispatcher from the tab where they started.
  const tabId = activeTab?.id;
  const updateGraph = useCallback((update: GraphUpdate) => dispatch({ type: "edit", tabId, update }), [tabId]);
  const updateGraphTransient = useCallback((update: GraphUpdate, capture = true) => {
    dispatch({ type: "transient", tabId, update, capture });
  }, [tabId]);

  const history = activeTab ? histories.get(activeTab.id) : undefined;
  const moveHistory = (direction: "undo" | "redo") => {
    if (!(direction === "undo" ? history?.past.length : history?.future.length)) return;
    dispatch({ type: direction, tabId });
    pushStatus(direction === "undo" ? "Undid graph change" : "Redid graph change", "info", { source: "workflow" });
  };

  const setSelectedNodeId = useCallback((nodeId: string | null) => {
    updateActiveTab((tab) => ({ ...tab, selectedNodeId: nodeId }));
  }, [updateActiveTab]);

  const openGraphInNewTab = useCallback((nextGraph: GraphSpec, message: string, replaceEmptyTabId?: string | null, workflowId?: string, origin?: WorkflowTabOrigin) => {
    const tab = makeEditorTab(nextGraph, undefined, origin || (workflowId ? "saved" : "draft"));
    if (workflowId) tab.workflowId = workflowId;
    dispatch({ type: "open", tab, replace: replaceEmptyTabId });
    pushStatus(message, "success", { source: "workflow" });
  }, [pushStatus]);

  const closeTab = useCallback((tabId: string) => dispatch({ type: "close", id: tabId }), []);
  const restoreClosedTab = useCallback(() => dispatch({ type: "restore" }), []);

  const createTab = useCallback(
    () => openGraphInNewTab(createEmptyGraph(), "Opened new workflow"),
    [openGraphInNewTab],
  );


  return {
    tabs,
    setTabs,
    activeTabId,
    setActiveTabId,
    recentlyClosedTabs,
    setRecentlyClosedTabs,
    graph,
    selectedNodeId,
    updateGraph,
    updateGraphTransient,
    setSelectedNodeId,
    openGraphInNewTab,
    closeTab,
    restoreClosedTab,
    createTab,
    undo: () => moveHistory("undo"),
    redo: () => moveHistory("redo"),
    canUndo: Boolean(history?.past.length),
    canRedo: Boolean(history?.future.length),
  };
}
