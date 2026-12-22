import { createRef, useLayoutEffect, type ComponentProps } from "react";
import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { StudioChrome } from "./StudioChrome";
import { StudioWorkspace } from "./StudioWorkspace";
import { createEmptyGraph, makeEditorTab } from "./studio-model";
import { useStudioTabs } from "./useStudioTabs";

const originalTabs = [
  makeEditorTab(createEmptyGraph("First"), "first tab"),
  makeEditorTab(createEmptyGraph("Second"), "second/✨"),
  makeEditorTab(createEmptyGraph("Third"), "third"),
];

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class {
    observe() {}
    unobserve() {}
    disconnect() {}
  });
});
afterEach(() => vi.unstubAllGlobals());

function Editor({ populated = false }: { populated?: boolean }) {
  const editor = useStudioTabs(vi.fn());
  useLayoutEffect(() => {
    editor.setTabs(originalTabs);
    editor.setActiveTabId(originalTabs[1].id);
  }, [editor.setActiveTabId, editor.setTabs]);
  const noop = () => {};
  const chrome = {
    graph: editor.graph, tabs: editor.tabs, activeTabId: editor.activeTabId, workflowTabSetId: "test-workflows",
    sidebarPinned: false, sidebarOpen: false, canvasToolbarOpen: false, rightPanelVisible: false,
    sidebarQuery: "", sidebarGroups: new Map(), sidebarGroupColors: {}, collapsedCats: new Set(),
    sidebarGrouping: "type", theme: "midnight", selectedRun: null, statusMessage: "Ready",
    runStatus: "idle", runProgress: "0%", progressNum: 0, isLaunching: false,
    runActivity: { stageLabel: "Idle", activeNodeId: null, activeNodeTitle: null },
    setSidebarPinned: noop, setSidebarOpen: noop, setCanvasToolbarOpen: noop, onToggleRightPanel: noop,
    setSidebarQuery: noop, toggleCategory: noop, collapseAllGroups: noop, expandAllGroups: noop,
    setSidebarGrouping: noop, onThemeChange: noop, launchGraph: noop, stopRun: noop,
    createTab: editor.createTab, setActiveTabId: editor.setActiveTabId, closeTab: editor.closeTab,
    lastClosedTab: editor.recentlyClosedTabs.at(-1), restoreClosedTab: editor.restoreClosedTab,
    onSidebarNodeAdd: noop, onSidebarNodeDragStart: noop, onSidebarNodeDragEnd: noop, onActiveNodeClick: noop,
  } as ComponentProps<typeof StudioChrome>;
  const workspace = {
    onFitWorkflow: noop,
    graph: populated ? { ...editor.graph, nodes: [{ id: "demo", type: "demo", params: {}, position: { x: 0, y: 0 } }] } : editor.graph,
    editorTabId: editor.activeTabId, tabIds: editor.tabs.map((tab) => tab.id),
    workflowTabSetId: "test-workflows", nodeTypeMap: new Map(),
    catalog: { version: 8, node_types: [], templates: [], saved_workflows: [] },
    rightPanelMode: "workflow", rightPanelOpen: false, rightPanelPinned: false,
    selectedRun: null, selectedRunId: null, selectedNodeId: null, runs: [], rfNodes: [], rfEdges: [],
    contextMenu: null, contextRef: createRef<HTMLDivElement>(), connectionPicker: null,
    isLaunching: false, isWorkflowLoading: false, toolbarOpen: false,
    setRightPanelMode: noop, setRightPanelOpen: noop, setRightPanelPinned: noop,
  } as unknown as ComponentProps<typeof StudioWorkspace>;
  return <><StudioChrome {...chrome} /><StudioWorkspace {...workspace} /></>;
}

it("collapses and restores the workflow minimap", () => {
  const { container } = render(<Editor populated />);
  const button = screen.getByRole("button", { name: "Collapse minimap" });
  fireEvent.click(button);
  expect(button.getAttribute("aria-expanded")).toBe("false");
  expect(container.querySelector(".workflow-minimap")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Expand minimap" }));
  expect(container.querySelector(".workflow-minimap")).toBeTruthy();
});

function tab(name: string) {
  return screen.getByRole("tab", { name: `${name} — local draft` });
}

describe("workflow tabs", () => {
  it("keeps stable tab and panel associations while arrows, Home and End select and focus", () => {
    render(<Editor />);
    const list = screen.getByRole("tablist", { name: "Workflows" });
    const tabs = within(list).getAllByRole("tab");
    expect(tabs).toHaveLength(3);
    expect(within(list).queryByRole("button")).toBeNull();
    const panelIds = tabs.map((item) => item.getAttribute("aria-controls")!);
    expect(new Set(panelIds).size).toBe(3);
    for (const [index, item] of tabs.entries()) {
      const panel = document.getElementById(panelIds[index])!;
      expect(panel.getAttribute("role")).toBe("tabpanel");
      expect(panel.getAttribute("aria-labelledby")).toBe(item.id);
      expect(panel.hidden).toBe(index !== 1);
      expect(item.tabIndex).toBe(index === 1 ? 0 : -1);
      expect(item.getAttribute("aria-selected")).toBe(String(index === 1));
    }
    expect(screen.getByRole("tabpanel")).toBe(document.getElementById(panelIds[1]));

    tab("Second").focus();
    fireEvent.keyDown(tab("Second"), { key: "ArrowRight" });
    expect(document.activeElement).toBe(tab("Third"));
    expect(tab("Third").getAttribute("aria-selected")).toBe("true");
    expect(screen.getByRole("tabpanel").id).toBe(panelIds[2]);
    fireEvent.keyDown(tab("Third"), { key: "ArrowRight" });
    expect(document.activeElement).toBe(tab("First"));
    fireEvent.keyDown(tab("First"), { key: "ArrowLeft" });
    expect(document.activeElement).toBe(tab("Third"));
    fireEvent.keyDown(tab("Third"), { key: "Home" });
    expect(document.activeElement).toBe(tab("First"));
    fireEvent.keyDown(tab("First"), { key: "End" });
    expect(document.activeElement).toBe(tab("Third"));
    expect(screen.getAllByRole("tab").map((item) => item.getAttribute("aria-controls"))).toEqual(panelIds);
  });

  it("deletes to the following tab or previous tab at the end and keeps the last tab", () => {
    render(<Editor />);
    tab("Second").focus();
    fireEvent.keyDown(tab("Second"), { key: "Delete" });
    expect(screen.queryByRole("tab", { name: /Second/ })).toBeNull();
    expect(document.activeElement).toBe(tab("Third"));
    expect(tab("Third").getAttribute("aria-selected")).toBe("true");
    fireEvent.keyDown(tab("Third"), { key: "Delete" });
    expect(document.activeElement).toBe(tab("First"));
    expect(tab("First").getAttribute("aria-selected")).toBe("true");
    fireEvent.keyDown(tab("First"), { key: "Delete" });
    expect(screen.getAllByRole("tab")).toHaveLength(1);
    expect(document.activeElement).toBe(tab("First"));
  });

  it("tabs out of the selected tab to the separate actions", async () => {
    const user = userEvent.setup();
    render(<Editor />);
    tab("Second").focus();
    await user.tab();
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Close First" }));
    await user.tab();
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Close Second" }));
    await user.tab();
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Close Third" }));
    await user.tab();
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "New workflow tab" }));
    await user.keyboard("{Enter}");
    expect(tab("Untitled").getAttribute("aria-selected")).toBe("true");
  });

  it("keeps Close, New and Restore keyboard reachable and restores focus after a close", () => {
    render(<Editor />);
    const list = screen.getByRole("tablist", { name: "Workflows" });
    const closeFirst = screen.getByRole("button", { name: "Close First" });
    expect(list.contains(closeFirst)).toBe(false);
    expect(closeFirst.tabIndex).toBe(0);
    expect(list.contains(screen.getByRole("button", { name: "New workflow tab" }))).toBe(false);
    closeFirst.focus();
    fireEvent.click(closeFirst);
    expect(document.activeElement).toBe(tab("Second"));
    expect(tab("Second").getAttribute("aria-selected")).toBe("true");
    const closeSecond = screen.getByRole("button", { name: "Close Second" });
    closeSecond.focus();
    fireEvent.click(closeSecond);
    expect(document.activeElement).toBe(tab("Third"));
    fireEvent.click(screen.getByRole("button", { name: "Restore closed workflow" }));
    expect(screen.getByRole("tab", { name: "Second — restored local draft" }).getAttribute("aria-selected")).toBe("true");
    fireEvent.click(screen.getByRole("button", { name: "New workflow tab" }));
    expect(tab("Untitled").getAttribute("aria-selected")).toBe("true");
  });
});
