import { useCallback, useState } from "react";
import {
  applyConnectionReplacement,
  buildConnectionReplacement,
  type ConnectionReplacementAction,
  type ConnectionReplacementConfirmationData,
} from "./studio-connection-replacement";
import type { CatalogNodeType, GraphSpec, PushStatus } from "./studio-types";

type UseConnectionReplacementArgs = {
  graph: GraphSpec;
  nodeTypeMap: Map<string, CatalogNodeType>;
  updateGraph: (updater: (graph: GraphSpec) => GraphSpec) => void;
  setSelectedNodeId: (nodeId: string | null) => void;
  pushStatus: PushStatus;
};

type ConnectionReplacementRequestOptions = {
  returnFocus?: HTMLElement;
};

type PendingConnectionReplacement = {
  confirmation: ConnectionReplacementConfirmationData;
  returnFocus?: HTMLElement;
};

function restoreReturnFocus(returnFocus: HTMLElement | undefined) {
  if (!returnFocus) return;
  queueMicrotask(() => {
    if (returnFocus.isConnected) returnFocus.focus();
  });
}

export function useConnectionReplacement({
  graph,
  nodeTypeMap,
  updateGraph,
  setSelectedNodeId,
  pushStatus,
}: UseConnectionReplacementArgs) {
  const [pending, setPending] = useState<PendingConnectionReplacement | null>(null);
  const confirmation = pending?.confirmation ?? null;

  const requestConnectionReplacement = useCallback((action: ConnectionReplacementAction, options: ConnectionReplacementRequestOptions = {}) => {
    const built = buildConnectionReplacement(graph, nodeTypeMap, action);
    if (!built.ok) {
      pushStatus(built.reason, "warning", { source: "graph" });
      return false;
    }
    setPending({ confirmation: built.confirmation, returnFocus: options.returnFocus });
    return true;
  }, [graph, nodeTypeMap, pushStatus]);

  const cancelConnectionReplacement = useCallback(() => {
    if (!pending) return;
    setPending(null);
    restoreReturnFocus(pending.returnFocus);
    pushStatus("Kept existing link.", "info", { source: "graph" });
  }, [pending, pushStatus]);

  const acceptConnectionReplacement = useCallback(() => {
    if (!pending) return;
    const { confirmation, returnFocus } = pending;
    const stillValid = buildConnectionReplacement(graph, nodeTypeMap, confirmation.action);
    if (!stillValid.ok) {
      setPending(null);
      restoreReturnFocus(returnFocus);
      pushStatus("The workflow changed before the link could be replaced.", "warning", { source: "graph" });
      return;
    }
    updateGraph((current) => applyConnectionReplacement(current, nodeTypeMap, confirmation.action));
    setPending(null);
    restoreReturnFocus(returnFocus);
    if (confirmation.action.kind === "add-node") {
      setSelectedNodeId(confirmation.action.node.id);
      pushStatus(
        `Added ${confirmation.replacementSource.nodeTitle} and replaced the link to ${confirmation.target.nodeTitle}: ${confirmation.target.portLabel}`,
        "success",
        { source: "graph" },
      );
    } else {
      pushStatus(
        `Replaced the link to ${confirmation.target.nodeTitle}: ${confirmation.target.portLabel}`,
        "success",
        { source: "graph" },
      );
    }
  }, [pending, graph, nodeTypeMap, pushStatus, setSelectedNodeId, updateGraph]);

  return {
    connectionReplacement: confirmation,
    requestConnectionReplacement,
    cancelConnectionReplacement,
    acceptConnectionReplacement,
  };
}
