import { useCallback, useEffect, useState } from 'react';
import { focusGraphErrorTarget, type GraphErrorTarget } from './studio-error-focus';
import type { PanelMode } from './studio-ui';

type Args = {
  activeTabId: string | null;
  semanticKey: string;
  selectedNodeId: string | null;
  inspectorOpen: boolean;
  inspectorMode: PanelMode;
  selectNode: (nodeId: string) => void;
};

type FocusRequest = { target: GraphErrorTarget; tabId: string | null; semanticKey: string };

export function useProblemFocus(args: Args) {
  const [request, setRequest] = useState<FocusRequest | null>(null);
  const selectProblem = useCallback((target: GraphErrorTarget) => {
    args.selectNode(target.nodeId);
    setRequest({ target, tabId: args.activeTabId, semanticKey: args.semanticKey });
  }, [args.activeTabId, args.selectNode, args.semanticKey]);

  useEffect(() => {
    if (!request) return;
    if (request.tabId !== args.activeTabId || request.semanticKey !== args.semanticKey
      || args.selectedNodeId !== request.target.nodeId || !args.inspectorOpen || args.inspectorMode !== 'inspector') {
      setRequest(null);
      return;
    }
    // This effect runs after the selected inspector has committed. Cancel the
    // scheduled focus if selection, tab, graph, or panel changes first.
    const timer = window.setTimeout(() => {
      focusGraphErrorTarget(request.target);
      setRequest((current) => current === request ? null : current);
    }, 0);
    return () => window.clearTimeout(timer);
  }, [request, args.activeTabId, args.semanticKey, args.selectedNodeId, args.inspectorOpen, args.inspectorMode]);
  return selectProblem;
}
