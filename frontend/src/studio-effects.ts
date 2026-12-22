import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { MutableRefObject, RefObject } from "react";
import type { CustomNodesStatus, GraphCatalog, StatusLevel } from "./studio-types";
import { userErrorMessage } from "./studio-api-errors";
import { fetchJson, STORAGE_KEY } from "./studio-utils";
import { readLocalItem, writeLocalItem } from "./studio-storage";
import { readRecentlyClosedTabs } from "./studio-closed-tabs";
import { normalizeWorkflowTabMetadata } from "./studio-workflow-state";
import {
  createEmptyGraph,
  graphUsesKnownTypes,
  isThemeName,
  makeEditorTab,
  requireCurrentGraph,
  themeMetaColors,
  type ContextMenuState,
  type EditorTab,
  type PersistedEditorState,
  type ThemeName,
} from "./studio-ui";

type SessionRecovery = MutableRefObject<unknown[]>;

type BootstrapArgs = {
  recovery?: SessionRecovery;
  refreshCatalog: () => Promise<GraphCatalog>;
  setTabs: (value: EditorTab[]) => void;
  setRecentlyClosedTabs?: (value: EditorTab[]) => void;
  setActiveTabId: (value: string | null) => void;
  setSelectedRunId: (value: string | null) => void;
  setStatusMessage: (value: string, level?: StatusLevel) => void;
  setCatalogLoading: (loading: boolean) => void;
  setShowStartChooser: (show: boolean) => void;
};

type PersistArgs = {
  recovery?: SessionRecovery;
  tabs: EditorTab[];
  recentlyClosedTabs?: EditorTab[];
  activeTabId: string | null;
  selectedRunId: string | null;
  enabled?: boolean;
};


export function useThemePersistence(theme: ThemeName, themeKey: string) {
  useLayoutEffect(() => {
    const { body } = document;
    body.classList.add("theme-switching");
    body.dataset.theme = theme;
    // Resolve the new palette while transitions are disabled, before paint.
    void body.offsetWidth;
    body.classList.remove("theme-switching");
    writeLocalItem(themeKey, theme);
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) {
      meta.setAttribute("content", themeMetaColors[theme] || themeMetaColors.moss);
    }
  }, [theme, themeKey]);
}

export function useEnsureActiveTab(
  activeTabId: string | null,
  tabs: EditorTab[],
  setActiveTabId: (value: string | null) => void,
) {
  useEffect(() => {
    if (!activeTabId && tabs[0]) {
      setActiveTabId(tabs[0].id);
    }
  }, [activeTabId, setActiveTabId, tabs]);
}

export function useFitOnTabChange(
  activeTabId: string | null,
  scheduleFitView: () => void,
  fittedTabIdRef: MutableRefObject<string | null>,
) {
  useEffect(() => {
    if (!activeTabId) {
      fittedTabIdRef.current = null;
      return;
    }
    if (fittedTabIdRef.current === activeTabId) {
      return;
    }
    fittedTabIdRef.current = activeTabId;
    scheduleFitView();
  }, [activeTabId, fittedTabIdRef, scheduleFitView]);
}

type CustomNodesLiveSyncArgs = {
  enabled: boolean;
  pollIntervalSeconds: number;
  refreshCatalog: () => Promise<GraphCatalog>;
  onError?: (message: string) => void;
};

export function useCustomNodesLiveSync({
  enabled,
  pollIntervalSeconds,
  refreshCatalog,
  onError,
}: CustomNodesLiveSyncArgs) {
  const revisionRef = useRef<number | null>(null);

  useEffect(() => {
    revisionRef.current = null;
    if (!enabled) return undefined;
    let cancelled = false;
    let timer: number | null = null;
    const intervalMs = Math.max(1, Math.min(60, pollIntervalSeconds || 2)) * 1000;

    const schedule = () => {
      if (!cancelled) timer = window.setTimeout(tick, intervalMs);
    };
    const tick = async () => {
      if (cancelled) return;
      if (document.hidden) {
        schedule();
        return;
      }
      try {
        const status = await fetchJson<CustomNodesStatus>("/api/custom-nodes/status");
        const previous = revisionRef.current;
        revisionRef.current = status.revision;
        if (!cancelled && previous !== null && status.revision !== previous) {
          await refreshCatalog();
        }
      } catch (error) {
        if (!cancelled && onError) {
          onError(error instanceof Error ? error.message : "Custom nodes status polling failed.");
        }
      }
      schedule();
    };

    void tick();
    return () => {
      cancelled = true;
      if (timer !== null) window.clearTimeout(timer);
    };
  }, [enabled, onError, pollIntervalSeconds, refreshCatalog]);
}


export function useCatalogBootstrap({
  refreshCatalog,
  setTabs,
  setRecentlyClosedTabs,
  setActiveTabId,
  setSelectedRunId,
  setStatusMessage,
  setCatalogLoading,
  setShowStartChooser,
  recovery,
}: BootstrapArgs) {
  const requestRef = useRef<AbortController | null>(null);
  const cancelBootstrap = useCallback(() => {
    const request = requestRef.current;
    if (!request) return;
    requestRef.current = null;
    request.abort();
    setCatalogLoading(false);
  }, [setCatalogLoading]);

  useEffect(() => {
    const request = new AbortController();
    requestRef.current = request;
    const isCurrent = () => requestRef.current === request && !request.signal.aborted;
    // Capture the stored session before any user-created tab can be persisted.
    const raw = readLocalItem(STORAGE_KEY);
    let catalogLoaded = false;
    setShowStartChooser(false);
    setCatalogLoading(true);
    refreshCatalog()
      .then(async (loaded) => {
        if (!isCurrent()) return;
        catalogLoaded = true;
        const knownTypes = new Set(loaded.node_types.map((nodeType) => nodeType.type));
        if (raw) {
          try {
            const payload = JSON.parse(raw) as PersistedEditorState;
            if (recovery) recovery.current = Array.isArray(payload.recovery) ? [...payload.recovery] : [];
            const closed = readRecentlyClosedTabs(payload.recentlyClosedTabs, knownTypes);
            setRecentlyClosedTabs?.(closed.tabs);
            if (recovery) recovery.current.push(...closed.incompatible);
            if (payload.tabs?.length) {
              const incompatible: unknown[] = [];
              let firstError: unknown;
              const restoredTabs = payload.tabs.flatMap((tab) => {
                try {
                  const graph = requireCurrentGraph(tab.graph);
                  if (!graphUsesKnownTypes(graph, knownTypes)) throw new Error("Unknown node type");
                  return [normalizeWorkflowTabMetadata({ ...tab, graph }, true)];
                } catch (error) {
                  firstError ??= error;
                  incompatible.push(tab);
                  return [];
                }
              });
              if (!restoredTabs.length && incompatible.length) throw firstError;
              if (recovery) recovery.current.push(...incompatible);
              if (restoredTabs.length) {
                setTabs(restoredTabs);
                setActiveTabId(
                  payload.activeTabId && restoredTabs.some((tab) => tab.id === payload.activeTabId)
                    ? payload.activeTabId
                    : restoredTabs[0].id,
                );
                setSelectedRunId(payload.selectedRunId || null);
                const incompatibleCount = incompatible.length + closed.incompatible.length;
                if (incompatibleCount) {
                  setStatusMessage(`Session restored. ${incompatibleCount} incompatible tab(s) retained in session recovery data.`, "warning");
                } else {
                  setStatusMessage("Session restored");
                }
                return;
              }
            }
            if (payload.graph !== undefined) {
              const currentGraph = requireCurrentGraph(payload.graph);
              if (!graphUsesKnownTypes(currentGraph, knownTypes)) {
                throw new Error("Stored graph uses unknown node types.");
              }
              const tab = makeEditorTab(currentGraph);
              tab.selectedNodeId = payload.selectedNodeId || tab.selectedNodeId;
              const restoredTab = normalizeWorkflowTabMetadata(tab, true);
              setTabs([restoredTab]);
              setActiveTabId(restoredTab.id);
              setSelectedRunId(payload.selectedRunId || null);
              setStatusMessage("Session restored");
              return;
            }
          } catch (error) {
            if (recovery) recovery.current.push(raw);
            const blankTab = makeEditorTab(createEmptyGraph("Workflow"));
            setTabs([blankTab]);
            setActiveTabId(blankTab.id);
            setSelectedRunId(null);
            const detail = error instanceof Error ? error.message : "Invalid stored editor state.";
            setStatusMessage(`Unable to restore session: ${detail}`, "warning");
            return;
          }
        }

        const blankTab = makeEditorTab(createEmptyGraph("Workflow"));
        setTabs([blankTab]);
        setActiveTabId(blankTab.id);
        setSelectedRunId(null);
        // Only a genuinely fresh session is offered onboarding. A restored or
        // invalid stored session must not be trapped by an empty canvas.
        setShowStartChooser(raw === null);
        setStatusMessage("Ready");
      })
      .catch((error: unknown) => {
        if (!isCurrent()) return;
        // Do not overwrite a stored session when the catalog itself is unavailable.
        if (catalogLoaded) {
          const blankTab = makeEditorTab(createEmptyGraph("Workflow"));
          setTabs([blankTab]);
          setActiveTabId(blankTab.id);
          setSelectedRunId(null);
        }
        setStatusMessage(userErrorMessage(error), "error");
      })
      .finally(() => {
        if (isCurrent()) {
          requestRef.current = null;
          setCatalogLoading(false);
        }
      });
    return () => {
      if (requestRef.current === request) requestRef.current = null;
      request.abort();
    };
  }, [recovery, refreshCatalog, setActiveTabId, setCatalogLoading, setRecentlyClosedTabs, setSelectedRunId, setShowStartChooser, setStatusMessage, setTabs]);
  return cancelBootstrap;
}

export function usePersistEditorState({ tabs, recentlyClosedTabs, activeTabId, selectedRunId, recovery, enabled = true }: PersistArgs) {
  const [saveState, setSaveState] = useState("Not saved");
  useEffect(() => {
    if (!enabled || !tabs.length) {
      return;
    }
    const payload: PersistedEditorState = {
      tabs,
      ...(recentlyClosedTabs?.length ? { recentlyClosedTabs } : {}),
      ...(recovery?.current.length ? { recovery: recovery.current } : {}),
      activeTabId,
      selectedRunId,
    };
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
      setSaveState("Saved locally");
    } catch {
      setSaveState("Unsaved: browser storage unavailable. Export the workflow to keep a copy.");
    }
  }, [activeTabId, enabled, recovery, recentlyClosedTabs, selectedRunId, tabs]);
  return saveState;
}

export function useContextMenuDismissal(
  contextRef: RefObject<HTMLDivElement | null>,
  setContextMenu: (value: ContextMenuState) => void,
) {
  useEffect(() => {
    const handler = (event: PointerEvent) => {
      if (contextRef.current && !contextRef.current.contains(event.target as Node)) {
        setContextMenu(null);
      }
    };
    window.addEventListener("pointerdown", handler);
    return () => window.removeEventListener("pointerdown", handler);
  }, [contextRef, setContextMenu]);
}

export function useResetContextIndex(
  contextQuery: string,
  setContextIndex: (value: number) => void,
) {
  useEffect(() => {
    setContextIndex(0);
  }, [contextQuery, setContextIndex]);
}

export function useDismissibleFocusPanel(
  active: boolean,
  panelRef: RefObject<HTMLDivElement | null>,
  focusRef: RefObject<HTMLInputElement | null>,
  dismiss: (value: null) => void,
) {
  useEffect(() => {
    const handler = (event: PointerEvent) => {
      if (panelRef.current && !panelRef.current.contains(event.target as Node)) dismiss(null);
    };
    window.addEventListener("pointerdown", handler);
    return () => window.removeEventListener("pointerdown", handler);
  }, [dismiss, panelRef]);
  useEffect(() => {
    if (active) window.setTimeout(() => focusRef.current?.focus(), 30);
  }, [active, focusRef]);
}

const LEGACY_THEME_ALIASES: Record<string, ThemeName> = {
  atelier: "moss",
  "atelier-dark": "moss",
  "instrument-paper": "paper",
};

export function getInitialTheme(themeKey: string): ThemeName {
  if (typeof window === "undefined") {
    return "moss";
  }
  const stored = readLocalItem(themeKey);
  if (stored && Object.hasOwn(LEGACY_THEME_ALIASES, stored)) {
    return LEGACY_THEME_ALIASES[stored];
  }
  return isThemeName(stored) ? stored : "moss";
}
