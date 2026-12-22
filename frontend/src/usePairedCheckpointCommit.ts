import { useCallback, useRef } from 'react';
import { flushSync } from 'react-dom';
import { patchCheckpoint, type PairedCommit } from './studio-paired-checkpoint';
import type { GraphSpec } from './studio-types';

/** Commit only into the initiating tab and only if its whole graph still matches preflight. */
export function usePairedCheckpointCommit(
  activeTabId: string | null,
  updateGraph: (updater: (graph: GraphSpec) => GraphSpec) => void,
): PairedCommit {
  const activeTab = useRef(activeTabId);
  activeTab.current = activeTabId;
  return useCallback((request) => {
    if (!request.tabId || activeTab.current !== request.tabId) return false;
    let committed = false;
    // This is a synchronous editor update, not an asynchronous graph save.
    flushSync(() => updateGraph((current) => {
      if (activeTab.current !== request.tabId || JSON.stringify(current) !== request.graphJson ||
          current.nodes.filter((node) => node.id === request.targetNodeId && node.type === 'checkpoint_index').length !== 1) {
        return current;
      }
      committed = true;
      return patchCheckpoint(current, request.targetNodeId, request.selection);
    }));
    return committed;
  }, [updateGraph]);
}
