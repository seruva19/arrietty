import type {
  DragEvent,
  KeyboardEvent as ReactKeyboardEvent,
  MouseEvent as ReactMouseEvent,
  ReactNode,
  RefObject,
} from "react";
import type { Connection, Edge, OnDelete, HandleType, Node, NodeChange } from "@xyflow/react";
import type { LayoutMode } from "./studio-layout";
import type { ArriettyNodeData } from "./ArriettyNode";
import type { ConnectionPickerOption, ConnectionPickerState } from "./studio-connection-picker";
import type { RunActivity } from "./studio-run-progress";
import type {
  CatalogNodeType,
  CommandResult,
  FieldSpec,
  GraphCatalog,
  GraphSpec,
  RunRecord,
  StatusEntry,
  StatusLevel,
} from "./studio-types";
import type { ContextMenuState, EditorTab, PanelMode, SidebarGrouping, ThemeName } from "./studio-ui";
import type { EdgePathStyle, EdgeVisibility, WorkflowStage } from "./WorkflowCanvasToolbar";
import type { PairedCommit } from "./studio-paired-checkpoint";
import type { GraphErrorTarget } from "./studio-error-focus";
import type { GraphProblem, ValidationPhase } from "./studio-graph-problems";
import type { GpuProfileId, GpuProfileResponse } from "./gpu-profiles";

export type StudioShellProps = {
  graph: GraphSpec;
  workflowRunId?: string;
  catalog: GraphCatalog;
  reloadCustomNodes?: () => void | Promise<void>;
  tabs: EditorTab[];
  activeTabId: string | null;
  sidebarPinned: boolean;
  sidebarOpen: boolean;
  sidebarQuery: string;
  sidebarGroups: Map<string, GraphCatalog["node_types"][number][]>;
  sidebarGroupColors: Record<string, string>;
  collapsedCats: Set<string>;
  sidebarGrouping: SidebarGrouping;
  theme: ThemeName;
  gpuProfile?: GpuProfileId;
  gpuProfileInfo?: GpuProfileResponse | null;
  onGpuProfileChange?: (profile: GpuProfileId) => void;
  rightPanelMode: PanelMode;
  rightPanelOpen: boolean;
  rightPanelPinned: boolean;
  canvasToolbarOpen: boolean;
  selectedRun: RunRecord | null;
  selectedRunId: string | null;
  selectedNodeId: string | null;
  runs: RunRecord[];
  runsError?: string | null;
  refreshRuns?: () => void;
  statusMessage: string;
  statusFeed: StatusEntry[];
  errorToast: StatusEntry | null;
  dismissErrorToast: () => void;
  runStatus: string;
  runProgress: string;
  progressNum: number;
  isLaunching: boolean;
  isValidating?: boolean;
  validationPhase?: ValidationPhase;
  problems?: GraphProblem[];
  problemsOpen?: boolean;
  onToggleProblems?: () => void;
  onSelectProblem?: (target: GraphErrorTarget) => void;
  loadingMessage: string | null;
  isWorkflowLoading: boolean;
  nodeTypeMap: Map<string, CatalogNodeType>;
  focusMode: boolean;
  expandAllNodes: boolean;
  edgeVisibility: EdgeVisibility;
  edgePathStyle: EdgePathStyle;
  onToggleFocus: () => void;
  onToggleExpandAllNodes: () => void;
  onEdgeVisibilityChange: (value: EdgeVisibility) => void;
  onEdgePathStyleChange: (value: EdgePathStyle) => void;
  onFitWorkflow: () => void;
  onZoomIn?: () => void;
  onZoomOut?: () => void;
  onZoomReset?: () => void;
  onJumpToNode: (nodeId: string, stageOnly?: boolean) => void;
  onOpenPalette: () => void;
  onActiveNodeClick: () => void;
  canUndo: boolean;
  canRedo: boolean;
  onUndo: () => void;
  onRedo: () => void;
  onDuplicate: () => void;
  onCopy: () => void;
  onPaste: () => void;
  saveState: string;
  onExportRecovery?: () => void;
  collapsedStages: Set<WorkflowStage>;
  onToggleStage: (stage: WorkflowStage) => void;
  onReplaceGraph: (graph: GraphSpec) => void;
  onImportWorkflow?: (graph: GraphSpec) => void;
  onAddAudioInputNode?: (uploadedPath: string, fileName: string) => void;
  onDropStatus?: (message: string, level: StatusLevel) => void;
  onMergeSubgraph: (nodes: GraphSpec["nodes"], edges: GraphSpec["edges"]) => void;
  runActivity: RunActivity;
  rfNodes: Node<ArriettyNodeData>[];
  rfEdges: Edge[];
  contextMenu: ContextMenuState;
  contextQuery: string;
  contextIndex: number;
  contextResults: CommandResult[];
  contextRef: RefObject<HTMLDivElement | null>;
  searchRef: RefObject<HTMLInputElement | null>;
  connectionPicker: ConnectionPickerState | null;
  connectionPickerQuery: string;
  connectionPickerIndex: number;
  connectionPickerResults: ConnectionPickerOption[];
  connectionPickerRef: RefObject<HTMLDivElement | null>;
  connectionPickerSearchRef: RefObject<HTMLInputElement | null>;
  setSidebarPinned: (value: boolean | ((current: boolean) => boolean)) => void;
  setSidebarOpen: (value: boolean | ((current: boolean) => boolean)) => void;
  setCanvasToolbarOpen: (value: boolean | ((current: boolean) => boolean)) => void;
  setSidebarQuery: (value: string) => void;
  toggleCategory: (category: string) => void;
  collapseAllGroups: () => void;
  expandAllGroups: () => void;
  setSidebarGrouping: (value: SidebarGrouping) => void;
  onThemeChange: (theme: ThemeName) => void;
  hubOpen?: boolean;
  hubPanel?: ReactNode;
  onOpenModelHub?: () => void;
  onCloseModelHub?: () => void;
  onArrangeModeChange?: (active: boolean) => void;
  saveWorkflow: (saveCopy?: boolean) => void;
  validateGraph: () => void;
  runOutputs: GraphSpec["nodes"];
  runOutputId?: string;
  onRunOutputChange: (id: string) => void;
  autoAlignGraph: () => void;
  autoAlignAndFitGraph: () => void;
  layoutMode?: LayoutMode;
  measuringLayout?: boolean;
  onGraphReturn?: () => void;
  onAlignWithMode?: (mode: LayoutMode) => void;
  fullHeightNodes?: boolean;
  onToggleFullHeightNodes?: () => void;
  launchGraph: (sinkNodeId?: string) => void;
  stopRun: () => void;
  createTab: () => void;
  setActiveTabId: (tabId: string) => void;
  closeTab: (tabId: string) => void;
  lastClosedTab?: EditorTab;
  restoreClosedTab?: () => void;
  onSidebarNodeAdd: (nodeType: GraphCatalog["node_types"][number]) => void;
  onSidebarNodeDragStart: (event: DragEvent, nodeType: GraphCatalog["node_types"][number]) => void;
  onSidebarNodeDragEnd: () => void;
  onGraphNameChange: (value: string) => void;
  openTemplate: (template: GraphCatalog["templates"][number]) => Promise<void>;
  loadSavedWorkflow: (slug: string) => Promise<void>;
  setRightPanelMode: (mode: PanelMode) => void;
  setRightPanelOpen: (value: boolean | ((current: boolean) => boolean)) => void;
  setRightPanelPinned: (value: boolean | ((current: boolean) => boolean)) => void;
  setSelectedRunId: (runId: string) => void;
  onParamChange: (nodeId: string, field: FieldSpec, value: unknown) => void;
  onParamsChange?: (nodeId: string, values: Record<string, unknown>) => void;
  onConnectPort?: (nodeId: string, portKey: string, anchor: HTMLElement, direction: "source" | "target") => void;
  onCommitPairedCheckpoint: PairedCommit;
  onCanvasDragOver: (event: DragEvent<Element>) => void;
  onCanvasDrop: (event: DragEvent<Element>) => void;
  onCanvasViewportSaved?: (viewport: { x: number; y: number; zoom: number }) => void;
  onConnectStart: (
    event: MouseEvent | TouchEvent,
    params: { nodeId: string | null; handleId: string | null; handleType: HandleType | null },
  ) => void;
  onConnectEnd: (event: MouseEvent | TouchEvent, connectionState: import("@xyflow/react").FinalConnectionState) => void;
  onNodesChange: (changes: NodeChange[]) => void;
  onDelete: OnDelete;
  onConnect: (connection: Connection) => void;
  isValidConnection: (connection: Connection | Edge) => boolean;
  onNodeClick: (event: ReactMouseEvent, node: { id: string }) => void;
  onEdgeClick: (_event: unknown, edge: { id: string }) => void;
  onPaneClick: () => void;
  onPaneContextMenu: (event: ReactMouseEvent<Element> | MouseEvent) => void;
  setContextQuery: (value: string) => void;
  onContextMenuKeyDown: (event: ReactKeyboardEvent<HTMLInputElement>) => void;
  onContextMenuPick: (result: CommandResult, contextMenu: Exclude<ContextMenuState, null>) => void;
  setConnectionPickerQuery: (value: string) => void;
  onConnectionPickerKeyDown: (event: ReactKeyboardEvent<HTMLInputElement>) => void;
  onConnectionPickerPick: (option: ConnectionPickerOption, picker: ConnectionPickerState) => void;
};
