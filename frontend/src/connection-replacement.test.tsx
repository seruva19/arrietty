import type { Connection } from "@xyflow/react";
import { act, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useCallback, useMemo, useRef, useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { ConnectionPickerMenu } from "./ConnectionPickerMenu";
import { ConnectionReplacementConfirmation } from "./ConnectionReplacementConfirmation";
import { buildConnectionReplacement } from "./studio-connection-replacement";
import type { ConnectionPickerOption, ConnectionPickerState } from "./studio-connection-picker";
import type { CatalogNodeType, GraphSpec, PushStatus } from "./studio-types";
import { edgeId } from "./studio-utils";
import { GRAPH_VERSION } from "./studio-version";
import { makeEditorTab, type ActiveConnection, type ContextMenuState } from "./studio-ui";
import { useConnectionPickerActions } from "./useConnectionPickerActions";
import { useConnectionReplacement } from "./useConnectionReplacement";
import { useStudioCanvasHandlers } from "./useStudioCanvasHandlers";
import { useStudioTabs } from "./useStudioTabs";

const oldSourceType: CatalogNodeType = {
  type: "old_source",
  title: "Old Source",
  category: "data",
  inputs: [],
  outputs: [{ key: "out", label: "Old output", kind: "audio" }],
};
const newSourceType: CatalogNodeType = {
  type: "new_source",
  title: "New Source",
  category: "data",
  inputs: [],
  outputs: [{ key: "out", label: "New output", kind: "audio" }],
};
const targetType: CatalogNodeType = {
  type: "target_node",
  title: "Target Node",
  category: "process",
  inputs: [{ key: "in", label: "Audio in", kind: "audio" }],
  outputs: [],
};
const multiTargetType: CatalogNodeType = {
  type: "multi_target_node",
  title: "Multi Target",
  category: "process",
  inputs: [{ key: "in", label: "Audio in", kind: "audio", multi: true }],
  outputs: [],
};
const nodeTypes = [oldSourceType, newSourceType, targetType, multiTargetType];
const nodeTypeMap = new Map(nodeTypes.map((nodeType) => [nodeType.type, nodeType]));

function node(id: string, type: string) {
  return { id, type, params: {}, position: { x: 0, y: 0 } };
}

function occupiedGraph(): GraphSpec {
  return {
    version: GRAPH_VERSION,
    name: "Replacement test",
    nodes: [node("old", "old_source"), node("replacement-existing", "new_source"), node("target", "target_node")],
    edges: [{ source: "old", source_port: "out", target: "target", target_port: "in" }],
  };
}

const replacementConnection = {
  source: "replacement-existing",
  sourceHandle: "out",
  target: "target",
  targetHandle: "in",
};

function targetPicker(): ConnectionPickerState {
  return {
    x: 10,
    y: 10,
    canvasX: 100,
    canvasY: 100,
    connection: { nodeId: "target", handleId: "in", handleType: "target" },
  };
}

function existingOption(): ConnectionPickerOption {
  return {
    id: "existing:replacement-existing:in",
    kind: "existing",
    label: "New Source",
    note: "Replace existing · Audio in",
    category: "data",
    connection: replacementConnection,
  };
}

function newSourceOption(): ConnectionPickerOption {
  return {
    id: "new:new_source:out:source",
    kind: "new",
    label: "New Source",
    note: "Add node · New output",
    category: "data",
    nodeType: newSourceType,
    portKey: "out",
    connectionSide: "source",
  };
}

function useReplacementHarness(pushStatus: PushStatus) {
  const tabs = useStudioTabs(pushStatus);
  const [picker, setPicker] = useState<ConnectionPickerState | null>(null);
  const [query, setQuery] = useState("");
  const [index, setIndex] = useState(0);
  const [activeConnection, setActiveConnection] = useState<ActiveConnection>(null);
  const [contextMenu, setContextMenu] = useState<ContextMenuState>(null);
  const [, setContextQuery] = useState("");
  const [contextIndex, setContextIndex] = useState(0);
  const [, setSidebarOpen] = useState(false);
  const draggedTypeRef = useRef<string | null>(null);
  const searchRef = useRef<HTMLInputElement | null>(null);
  const reactFlow = useMemo(() => ({ screenToFlowPosition: (point: { x: number; y: number }) => point }), []);
  const replacement = useConnectionReplacement({
    graph: tabs.graph,
    nodeTypeMap,
    updateGraph: tabs.updateGraph,
    setSelectedNodeId: tabs.setSelectedNodeId,
    pushStatus,
  });
  const canvas = useStudioCanvasHandlers({
    graph: tabs.graph,
    nodeTypeMap,
    reactFlow,
    draggedTypeRef,
    searchRef,
    contextMenu,
    contextResults: [],
    contextIndex,
    activeConnection,
    updateGraph: tabs.updateGraph,
    updateGraphTransient: tabs.updateGraphTransient,
    requestConnectionReplacement: replacement.requestConnectionReplacement,
    setActiveSelectedNodeId: tabs.setSelectedNodeId,
    setActiveConnection,
    setConnectionPicker: setPicker,
    setConnectionPickerQuery: setQuery,
    setConnectionPickerIndex: setIndex,
    setSidebarOpen,
    setStatusMessage: pushStatus,
    setContextMenu,
    setContextQuery,
    setContextIndex,
  });
  const pickerActions = useConnectionPickerActions({
    picker,
    results: [],
    index,
    graph: tabs.graph,
    nodeTypeMap,
    onConnect: canvas.onConnect,
    requestConnectionReplacement: replacement.requestConnectionReplacement,
    updateGraph: tabs.updateGraph,
    setSelectedNodeId: tabs.setSelectedNodeId,
    setPicker,
    setQuery,
    setIndex,
    pushStatus,
  });
  return { tabs, replacement, activeConnection, canvas, pickerActions, picker, setPicker, query };
}

function renderReplacementHarness(initialGraph = occupiedGraph()) {
  const pushStatus = vi.fn();
  const view = renderHook(() => useReplacementHarness(pushStatus));
  act(() => {
    view.result.current.tabs.setTabs([makeEditorTab(initialGraph, "tab-replacement")]);
    view.result.current.tabs.setActiveTabId("tab-replacement");
  });
  return { ...view, pushStatus };
}

it.each([true, false])("deletes in one undo/redo step (with node=%s)", withNode => {
  const graph = occupiedGraph();
  const { result } = renderReplacementHarness(graph);
  const nodes = withNode ? [{ id: "target" }] : [];
  const edges = graph.edges.map(edge => ({ id: edgeId(edge) }));
  act(() => {
    result.current.canvas.onNodesChange(nodes.map(({ id }) => ({ type: "remove", id })));
    result.current.canvas.onDelete({ nodes, edges });
  });
  const deleted = { ...graph, nodes: graph.nodes.filter(node => !withNode || node.id !== "target"), edges: [] };
  expect(result.current.tabs.graph).toEqual(deleted);
  act(() => result.current.tabs.undo());
  expect(result.current.tabs.graph).toEqual(graph);
  expect(result.current.tabs.canUndo).toBe(false);
  act(() => result.current.tabs.redo());
  expect(result.current.tabs.graph).toEqual(deleted);
  expect(result.current.tabs.canRedo).toBe(false);
});

it("clears measured growth without moving distant nodes or consuming redo", () => {
  const graph = occupiedGraph();
  graph.nodes[1].position = { x: 900, y: 50 };
  graph.nodes[2].position.y = 150;
  const { result } = renderReplacementHarness(graph);
  const measure = (id: string, height: number) => ({
    type: "dimensions" as const, id, dimensions: { width: 300, height },
  });
  act(() => result.current.canvas.onNodesChange(graph.nodes.map(n => measure(n.id, 100))));
  act(() => result.current.tabs.updateGraph(current => ({ ...current, name: "Edited" })));
  act(() => result.current.tabs.undo());
  act(() => result.current.canvas.onNodesChange([measure("old", 260)]));
  const [upper, distant, lower] = result.current.tabs.graph.nodes;
  expect(upper.position).toEqual({ x: 0, y: 0 });
  expect(lower.position.y).toBeGreaterThanOrEqual(260);
  expect(distant.position).toEqual({ x: 900, y: 50 });
  expect(result.current.tabs.canUndo).toBe(false);
  expect(result.current.tabs.canRedo).toBe(true);
  act(() => result.current.tabs.redo());
  expect(result.current.tabs.graph.name).toBe("Edited");
});

it("copies a catalog type through HTML drag and drop", () => {
  const { result } = renderReplacementHarness({ ...occupiedGraph(), nodes: [], edges: [] });
  const payload = new Map<string, string>();
  const dataTransfer = { setData: payload.set.bind(payload), getData: payload.get.bind(payload), effectAllowed: "", dropEffect: "" };
  const event = { preventDefault: vi.fn(), dataTransfer, clientX: 120, clientY: 210 } as unknown as React.DragEvent;
  act(() => result.current.canvas.onDragStart(event, newSourceType));
  expect(payload.get("application/x-arrietty-node-type")).toBe(newSourceType.type);
  expect(payload.get("text/plain")).toBe(newSourceType.type);
  expect(dataTransfer.effectAllowed).toBe("copy");
  act(() => result.current.canvas.onCanvasDragOver(event));
  expect(event.preventDefault).toHaveBeenCalled();
  act(() => result.current.canvas.onCanvasDrop(event));
  expect(result.current.tabs.graph.nodes[0]).toMatchObject({ type: newSourceType.type, position: { x: 120, y: 210 } });
});

it("places repeated additions using their first measured size and leaves manual moves alone", () => {
  const { result } = renderReplacementHarness({ ...occupiedGraph(), nodes: [], edges: [] });
  for (let i = 0; i < 4; i++) {
    act(() => result.current.canvas.addNode(newSourceType, { x: 0, y: 0 }));
  }
  act(() => result.current.canvas.onNodesChange(result.current.tabs.graph.nodes.map(({ id }) => ({
    type: "dimensions", id, dimensions: { width: 360, height: 650 },
  }))));
  const nodes = result.current.tabs.graph.nodes;
  for (const [i, a] of nodes.entries()) for (const b of nodes.slice(i + 1)) {
    expect(Math.abs(a.position.x - b.position.x) >= 392 || Math.abs(a.position.y - b.position.y) >= 674).toBe(true);
  }
  const id = nodes[3].id;
  act(() => result.current.canvas.onNodesChange([{ id, type: "position", position: nodes[0].position, dragging: true }]));
  act(() => result.current.canvas.onNodesChange([{ id, type: "dimensions", dimensions: { width: 360, height: 700 } }]));
  expect(result.current.tabs.graph.nodes[3].position).toEqual(nodes[0].position);
});

function ReplacementFocusHarness() {
  const [graph, setGraph] = useState(occupiedGraph);
  const [picker, setPicker] = useState<ConnectionPickerState | null>(null);
  const [query, setQuery] = useState("");
  const [index, setIndex] = useState(0);
  const menuRef = useRef<HTMLDivElement | null>(null);
  const searchRef = useRef<HTMLInputElement | null>(null);
  const updateGraph = useCallback((updater: (current: GraphSpec) => GraphSpec) => {
    setGraph((current) => updater(current));
  }, []);
  const replacement = useConnectionReplacement({
    graph,
    nodeTypeMap,
    updateGraph,
    setSelectedNodeId: () => {},
    pushStatus: () => {},
  });
  const onConnect = useCallback((connection: Connection) => {
    replacement.requestConnectionReplacement({ kind: "connect", connection });
  }, [replacement.requestConnectionReplacement]);
  const results = useMemo(() => [existingOption()], []);
  const pickerActions = useConnectionPickerActions({
    picker,
    results,
    index,
    graph,
    nodeTypeMap,
    onConnect,
    requestConnectionReplacement: replacement.requestConnectionReplacement,
    updateGraph,
    setSelectedNodeId: () => {},
    setPicker,
    setQuery,
    setIndex,
    pushStatus: () => {},
  });

  return (
    <>
      <button
        type="button"
        onClick={(event) => {
          setQuery("");
          setIndex(0);
          setPicker({ ...targetPicker(), returnFocus: event.currentTarget });
        }}
      >
        Connect audio in
      </button>
      {picker ? (
        <ConnectionPickerMenu
          picker={picker}
          query={query}
          index={index}
          results={results}
          menuRef={menuRef}
          searchRef={searchRef}
          setQuery={setQuery}
          onKeyDown={pickerActions.onConnectionPickerKeyDown}
          onPick={pickerActions.onConnectionPickerPick}
        />
      ) : null}
      {replacement.connectionReplacement ? (
        <ConnectionReplacementConfirmation
          confirmation={replacement.connectionReplacement}
          onCancel={replacement.cancelConnectionReplacement}
          onAccept={replacement.acceptConnectionReplacement}
        />
      ) : null}
    </>
  );
}

describe("single-input link replacement confirmation", () => {
  it("dragging onto an occupied input asks first, and cancel preserves graph and history", () => {
    const initial = occupiedGraph();
    const { result } = renderReplacementHarness(initial);

    act(() => result.current.canvas.onConnectStart(new MouseEvent("mousedown"), {
      nodeId: replacementConnection.source, handleId: "out", handleType: "source",
    }));
    expect(result.current.activeConnection).not.toBeNull();
    act(() => result.current.canvas.onConnect(replacementConnection));
    expect(result.current.activeConnection).toBeNull();
    expect(result.current.picker).toBeNull();

    expect(result.current.replacement.connectionReplacement).not.toBeNull();
    expect(result.current.replacement.connectionReplacement?.existingSource.nodeTitle).toBe("Old Source");
    expect(result.current.replacement.connectionReplacement?.replacementSource.nodeTitle).toBe("New Source");
    expect(result.current.replacement.connectionReplacement?.target.nodeTitle).toBe("Target Node");
    expect(result.current.tabs.graph).toEqual(initial);
    expect(result.current.tabs.canUndo).toBe(false);

    act(() => result.current.replacement.cancelConnectionReplacement());

    expect(result.current.replacement.connectionReplacement).toBeNull();
    expect(result.current.tabs.graph).toEqual(initial);
    expect(result.current.tabs.canUndo).toBe(false);
  });

  it("accepting a dragged replacement uses one undo step to restore the original link", () => {
    const initial = occupiedGraph();
    const { result } = renderReplacementHarness(initial);

    act(() => result.current.canvas.onConnectStart(new MouseEvent("mousedown"), {
      nodeId: replacementConnection.source, handleId: "out", handleType: "source",
    }));
    expect(result.current.activeConnection).not.toBeNull();
    act(() => result.current.canvas.onConnect(replacementConnection));
    expect(result.current.activeConnection).toBeNull();
    expect(result.current.picker).toBeNull();
    act(() => result.current.replacement.acceptConnectionReplacement());
    expect(result.current.replacement.connectionReplacement).toBeNull();

    expect(result.current.tabs.graph.edges).toEqual([
      { source: "replacement-existing", source_port: "out", target: "target", target_port: "in" },
    ]);
    expect(result.current.tabs.canUndo).toBe(true);

    act(() => result.current.tabs.undo());

    expect(result.current.tabs.graph).toEqual(initial);
    expect(result.current.tabs.canUndo).toBe(false);
  });

  it("picker selection of an existing replacement source asks before mutating", () => {
    const initial = occupiedGraph();
    const { result } = renderReplacementHarness(initial);
    const picker = targetPicker();
    act(() => result.current.setPicker(picker));

    act(() => result.current.pickerActions.onConnectionPickerPick(existingOption(), picker));

    expect(result.current.replacement.connectionReplacement?.action).toEqual({ kind: "connect", connection: replacementConnection });
    expect(result.current.tabs.graph).toEqual(initial);
    expect(result.current.picker).toBeNull();
    expect(result.current.tabs.canUndo).toBe(false);

    act(() => result.current.replacement.cancelConnectionReplacement());

    expect(result.current.tabs.graph).toEqual(initial);
    expect(result.current.tabs.canUndo).toBe(false);
  });

  it("picker new-source addition is deferred, then accepted atomically with one undo restoring node and link", () => {
    const initial = occupiedGraph();
    const { result } = renderReplacementHarness(initial);
    const picker = targetPicker();
    act(() => result.current.setPicker(picker));

    act(() => result.current.pickerActions.onConnectionPickerPick(newSourceOption(), picker));

    const confirmation = result.current.replacement.connectionReplacement;
    expect(confirmation?.action.kind).toBe("add-node");
    expect(result.current.tabs.graph).toEqual(initial);
    expect(result.current.tabs.graph.nodes.some((entry) => entry.id === "new-source-1")).toBe(false);
    expect(result.current.picker).toBeNull();
    expect(result.current.tabs.canUndo).toBe(false);

    act(() => result.current.replacement.cancelConnectionReplacement());

    expect(result.current.tabs.graph).toEqual(initial);
    expect(result.current.tabs.canUndo).toBe(false);

    act(() => result.current.pickerActions.onConnectionPickerPick(newSourceOption(), picker));
    act(() => result.current.replacement.acceptConnectionReplacement());

    expect(result.current.tabs.graph.nodes.some((entry) => entry.id === "new-source-1")).toBe(true);
    expect(result.current.tabs.graph.edges).toEqual([
      { source: "new-source-1", source_port: "out", target: "target", target_port: "in" },
    ]);
    expect(result.current.tabs.selectedNodeId).toBe("new-source-1");
    expect(result.current.tabs.canUndo).toBe(true);

    act(() => result.current.tabs.undo());

    expect(result.current.tabs.graph).toEqual(initial);
    expect(result.current.tabs.graph.nodes.some((entry) => entry.id === "new-source-1")).toBe(false);
    expect(result.current.tabs.selectedNodeId).toBeNull();
    expect(result.current.tabs.canUndo).toBe(false);
  });

  it("does not ask for confirmation when the target input accepts multiple links", () => {
    const multiGraph: GraphSpec = {
      ...occupiedGraph(),
      nodes: [node("old", "old_source"), node("replacement-existing", "new_source"), node("target", "multi_target_node")],
    };
    const { result } = renderReplacementHarness(multiGraph);

    act(() => result.current.canvas.onConnect(replacementConnection));

    expect(result.current.replacement.connectionReplacement).toBeNull();
    expect(result.current.tabs.graph.edges).toHaveLength(2);
  });

  it("does not ask for confirmation or mutate history for the exact existing link", () => {
    const initial = occupiedGraph();
    const { result } = renderReplacementHarness(initial);

    act(() => result.current.canvas.onConnect({
      source: "old",
      sourceHandle: "out",
      target: "target",
      targetHandle: "in",
    }));

    expect(result.current.replacement.connectionReplacement).toBeNull();
    expect(result.current.tabs.graph).toEqual(initial);
    expect(result.current.tabs.canUndo).toBe(false);
  });

  it("rejects invalid replacements without confirmation or mutation", () => {
    const initial = occupiedGraph();
    const { result } = renderReplacementHarness(initial);

    for (const connection of [
      { source: "replacement-existing", sourceHandle: "missing", target: "target", targetHandle: "in" },
      { source: "replacement-existing", sourceHandle: "out", target: "target", targetHandle: null },
    ]) {
      act(() => result.current.canvas.onConnect(connection));
    }

    expect(result.current.replacement.connectionReplacement).toBeNull();
    expect(result.current.tabs.graph).toEqual(initial);
    expect(result.current.tabs.canUndo).toBe(false);
  });

  it("adds a picker new source immediately when the target input is unoccupied", () => {
    const initial = { ...occupiedGraph(), edges: [] };
    const { result } = renderReplacementHarness(initial);
    const picker = targetPicker();

    act(() => result.current.pickerActions.onConnectionPickerPick(newSourceOption(), picker));

    expect(result.current.replacement.connectionReplacement).toBeNull();
    expect(result.current.tabs.graph.nodes.some((entry) => entry.id === "new-source-1")).toBe(true);
    expect(result.current.tabs.graph.edges).toEqual([
      { source: "new-source-1", source_port: "out", target: "target", target_port: "in" },
    ]);
    expect(result.current.tabs.canUndo).toBe(true);
  });
});

describe("connection replacement focus return", () => {
  it("restores the exact picker anchor after explicit cancel and accept", async () => {
    const user = userEvent.setup();
    render(<ReplacementFocusHarness />);
    const anchor = screen.getByRole("button", { name: "Connect audio in" });

    anchor.focus();
    fireEvent.click(anchor);
    const search = screen.getByLabelText("Search compatible nodes");
    expect(document.activeElement).toBe(search);
    fireEvent.keyDown(search, { key: "Enter" });
    const dialog = screen.getByRole("dialog", { name: "Replace the existing link?" });
    fireEvent.keyDown(dialog, { key: "Escape" });
    expect(screen.queryByRole("dialog", { name: "Replace the existing link?" })).toBeNull();
    await waitFor(() => expect(document.activeElement).toBe(anchor));

    fireEvent.click(anchor);
    fireEvent.keyDown(screen.getByLabelText("Search compatible nodes"), { key: "Enter" });
    const accept = screen.getByRole("button", { name: "Replace link" });
    accept.focus();
    await user.keyboard("{Enter}");
    expect(screen.queryByRole("dialog", { name: "Replace the existing link?" })).toBeNull();
    await waitFor(() => expect(document.activeElement).toBe(anchor));
  });
});

describe("ConnectionReplacementConfirmation", () => {
  it("shows current and replacement endpoints and exposes explicit cancel and accept actions", () => {
    const built = buildConnectionReplacement(occupiedGraph(), nodeTypeMap, { kind: "connect", connection: replacementConnection });
    if (!built.ok) throw new Error(built.reason);
    const onCancel = vi.fn();
    const onAccept = vi.fn();
    render(<ConnectionReplacementConfirmation confirmation={built.confirmation} onCancel={onCancel} onAccept={onAccept} />);

    const dialog = screen.getByRole("dialog", { name: "Replace the existing link?" });
    expect(dialog.getAttribute("aria-modal")).toBe("true");
    expect(dialog.textContent).toContain("Current link");
    expect(dialog.textContent).toContain("Old Source · Old output (old) → Target Node · Audio in (target)");
    expect(dialog.textContent).toContain("Replacement");
    expect(dialog.textContent).toContain("New Source · New output (replacement-existing) → Target Node · Audio in (target)");

    fireEvent.click(screen.getByRole("button", { name: "Keep existing link" }));
    expect(onCancel).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole("button", { name: "Replace link" }));
    expect(onAccept).toHaveBeenCalledTimes(1);
    fireEvent.keyDown(dialog, { key: "Escape" });
    expect(onCancel).toHaveBeenCalledTimes(2);
  });
});
