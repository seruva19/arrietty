import type { MutableRefObject, RefObject } from "react";
import type { CatalogNodeType, CommandResult, GraphSpec, StatusLevel } from "./studio-types";
import type { ConnectionPickerState } from "./studio-connection-picker";
import type { ConnectionReplacementAction } from "./studio-connection-replacement";
import type { ContextMenuState, ActiveConnection } from "./studio-ui";

export type UseStudioCanvasHandlersArgs = {
  graph: GraphSpec;
  nodeTypeMap: Map<string, CatalogNodeType>;
  reactFlow: {
    screenToFlowPosition: (point: { x: number; y: number }) => { x: number; y: number };
  };
  awaitingSize?: MutableRefObject<Set<string>>;
  draggedTypeRef: MutableRefObject<string | null>;
  searchRef: RefObject<HTMLInputElement | null>;
  contextMenu: ContextMenuState;
  contextResults: CommandResult[];
  contextIndex: number;
  activeConnection: ActiveConnection;
  updateGraph: (updater: (current: GraphSpec) => GraphSpec) => void;
  updateGraphTransient: (updater: (current: GraphSpec) => GraphSpec, captureHistory?: boolean) => void;
  requestConnectionReplacement: (action: ConnectionReplacementAction) => boolean;
  setActiveSelectedNodeId: (nodeId: string | null) => void;
  setActiveConnection: (value: ActiveConnection) => void;
  setConnectionPicker: (value: ConnectionPickerState | null) => void;
  setConnectionPickerQuery: (value: string) => void;
  setConnectionPickerIndex: (value: number) => void;
  setSidebarOpen: (value: boolean | ((current: boolean) => boolean)) => void;
  setStatusMessage: (value: string, level?: StatusLevel) => void;
  setContextMenu: (value: ContextMenuState) => void;
  setContextQuery: (value: string) => void;
  setContextIndex: (value: number | ((current: number) => number)) => void;
};
