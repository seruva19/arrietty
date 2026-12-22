import { fireEvent, render, screen } from "@testing-library/react";
import { useState, type ReactNode } from "react";
import { describe, expect, it, vi } from "vitest";
import { App } from "./StudioApp";

vi.mock("@xyflow/react", () => ({ ReactFlowProvider: ({ children }: { children: ReactNode }) => <>{children}</>, useStoreApi: () => ({}), useReactFlow: () => ({ setCenter: vi.fn() }) }));
vi.mock("./FirstRunChooser", () => ({ FirstRunChooser: () => null }));
vi.mock("./StudioShell", () => ({ StudioShell: (props: {
  selectedNodeId: string | null; rightPanelMode: string; rightPanelOpen: boolean;
  onNodesChange: (changes: { type: "select"; id: string; selected: boolean }[]) => void;
  onNodeClick: (event: unknown, node: { id: string }) => void;
  setRightPanelMode: (mode: string) => void; setRightPanelOpen: (open: boolean) => void;
  rfNodes: Array<{ data: { onOpenInspector?: (id: string) => void } }>;
}) => <div>
  <output data-testid="app-state">{`${props.rightPanelMode}/${props.rightPanelOpen ? "open" : "closed"}/${props.selectedNodeId || "none"}`}</output>
  <button type="button" onClick={(event) => {
    if (event.ctrlKey || event.metaKey || event.shiftKey) {
      props.onNodesChange([{ type: "select", id: "node-1", selected: false }]);
    }
    props.onNodeClick(event, { id: "node-1" });
  }}>Canvas click</button>
  <button type="button" onClick={() => { props.setRightPanelMode("runs"); props.setRightPanelOpen(true); }}>Open runs</button>
  <button type="button" onClick={() => props.setRightPanelOpen(false)}>Close runs</button>
  {["training_monitor", "checkpoint_index", "epoch_sample_stack", "metrics_timeline", "adapter_package", "folkrnn_abc_review", "inference_demo"].map((type) =>
    <button key={type} type="button" onClick={(event) => props.onNodeClick(event, { id: type })}>{type}</button>
  )}
  <button type="button" onClick={() => { props.setRightPanelMode("workflow"); props.setRightPanelOpen(false); }}>Close inspector</button>
  <button type="button" onClick={() => props.rfNodes[0]?.data.onOpenInspector?.("node-1")}>Keyboard activation</button>
</div> }));
vi.mock("./studio-effects", () => ({ getInitialTheme: () => "dark", useCatalogBootstrap: () => () => {}, useContextMenuDismissal: () => {}, useCustomNodesLiveSync: () => {}, useDismissibleFocusPanel: () => {}, useEnsureActiveTab: () => {}, useFitOnTabChange: () => {}, usePersistEditorState: () => {}, useResetContextIndex: () => {}, useThemePersistence: () => {} }));
vi.mock("./studio-run-effects", () => ({ useRunDocumentTitle: () => {}, useRunEventFeed: () => {}, useRunPolling: () => ({ runsError: null }) }));
vi.mock("./studio-run-progress", () => ({ describeRunActivity: () => ({ activeNodeId: null, stageLabel: "" }) }));
vi.mock("./studio-context-results", () => ({ buildContextResults: () => [] }));
vi.mock("./studio-connection-picker", () => ({
  buildConnectionPickerOptions: () => [],
  filterConnectionPickerOptions: () => [],
}));
vi.mock("./studio-view-preferences", () => ({
  getInitialExpandAllNodes: () => false,
  persistExpandAllNodes: () => {},
  getInitialFullHeightNodes: () => false,
  persistFullHeightNodes: () => {},
  getInitialLayoutMode: () => "balanced",
  persistLayoutMode: () => {},
}));
vi.mock("./useStudioStatus", () => ({ useStudioStatus: () => ({ statusMessage: "", statusFeed: [], errorToast: null, dismissErrorToast: () => {}, pushStatus: () => {} }) }));
vi.mock("./useStudioTabs", () => ({ useStudioTabs: () => {
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  return { tabs: [], setTabs: () => {}, activeTabId: "tab", setActiveTabId: () => {}, recentlyClosedTabs: [], setRecentlyClosedTabs: () => {}, graph: { version: 8, name: "Workflow", nodes: [], edges: [] }, selectedNodeId, setSelectedNodeId, updateGraph: () => {}, updateGraphTransient: () => {}, openGraphInNewTab: () => {}, closeTab: () => {}, restoreClosedTab: () => {}, createTab: () => {}, undo: () => {}, redo: () => {}, canUndo: false, canRedo: false };
} }));
vi.mock("./useStudioDerivedModel", () => ({ useStudioDerivedModel: () => ({ visibleNodeTypes: [], nodeTypeMap: new Map(), graphNodeMap: new Map(["training_monitor", "checkpoint_index", "epoch_sample_stack", "metrics_timeline", "adapter_package", "folkrnn_abc_review", "inference_demo"].map((type) => [type, { id: type, type }])), selectedRun: null, sidebarGroups: [], sidebarGroupColors: {}, scheduleFitView: () => {} }) }));
vi.mock("./useWorkflowEditorTools", () => ({ useWorkflowEditorTools: ({ graph }: { graph: unknown }) => ({ visibleGraph: graph, focusedNodeIds: null, collapsedStages: new Set(), focusMode: false, edgeVisibility: "all", saveState: "saved" }) }));
vi.mock("./useStudioCommands", () => ({ useStudioCommands: () => ({ saveWorkflow: async () => {}, loadSavedWorkflow: async () => {}, openTemplate: async () => {}, alignGraph: () => {}, launchGraph: async () => {}, launchGraphForSink: async () => {}, stopRun: async () => {}, isLaunching: false, openingWorkflowLabel: null, cancelWorkflowOpen: () => {} }), useStudioPreferences: () => ({}) }));
vi.mock("./useStudioCanvasHandlers", () => ({ useStudioCanvasHandlers: () => ({ onNodesChange: vi.fn() }) }));
vi.mock("./useConnectionPickerActions", () => ({ useConnectionPickerActions: () => ({}) }));
vi.mock("./usePairedCheckpointCommit", () => ({ usePairedCheckpointCommit: () => () => {} }));
vi.mock("./useStudioFlowRendering", () => ({ useStudioFlowRendering: (args: { onOpenInspector?: (id: string) => void }) => ({ rfNodes: [{ id: "node-1", data: { onOpenInspector: args.onOpenInspector } }], rfEdges: [] }) }));

describe("actual App inspector wiring", () => {
  it.each(["ctrlKey", "metaKey", "shiftKey"])("preserves native deselection on %s click", key => {
    render(<App />);
    const button = screen.getByRole("button", { name: "Canvas click" });
    fireEvent.click(button);
    expect(screen.getByTestId("app-state").textContent).toBe("inspector/open/node-1");
    fireEvent.click(button, { [key]: true });
    expect(screen.getByTestId("app-state").textContent).toBe("inspector/open/none");
  });

  it("keeps Runs open when selecting review nodes, then opens the inspector for an ordinary node", () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Open runs" }));
    for (const type of ["training_monitor", "checkpoint_index", "epoch_sample_stack", "metrics_timeline", "adapter_package", "folkrnn_abc_review", "inference_demo"]) {
      fireEvent.click(screen.getByRole("button", { name: type }));
      expect(screen.getByTestId("app-state").textContent).toBe(`runs/open/${type}`);
    }
    fireEvent.click(screen.getByRole("button", { name: "Close runs" }));
    fireEvent.click(screen.getByRole("button", { name: "training_monitor" }));
    expect(screen.getByTestId("app-state").textContent).toBe("runs/open/training_monitor");
    fireEvent.click(screen.getByRole("button", { name: "Canvas click" }));
    expect(screen.getByTestId("app-state").textContent).toBe("inspector/open/node-1");
  });

  it("opens the inspector from the actual shell node-click callback, including a repeated click", () => {
    render(<App />);
    expect(screen.getByTestId("app-state").textContent).toBe("workflow/closed/none");
    fireEvent.click(screen.getByRole("button", { name: "Canvas click" }));
    expect(screen.getByTestId("app-state").textContent).toBe("inspector/open/node-1");
    fireEvent.click(screen.getByRole("button", { name: "Close inspector" }));
    expect(screen.getByTestId("app-state").textContent).toBe("workflow/closed/node-1");
    fireEvent.click(screen.getByRole("button", { name: "Canvas click" }));
    expect(screen.getByTestId("app-state").textContent).toBe("inspector/open/node-1");
  });
  it("passes the same opener to keyboard-accessible flow data", () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Keyboard activation" }));
    expect(screen.getByTestId("app-state").textContent).toBe("inspector/open/node-1");
  });
});
