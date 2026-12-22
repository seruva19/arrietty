import { useCallback, useLayoutEffect, useRef, useState } from 'react';
import { collectLocalProblems, failedProblems, graphSemanticKey, returnedProblems, type GraphProblem, type ValidationPhase } from './studio-graph-problems';
import { validateGraphRequest } from './studio-requests';
import type { CatalogNodeType, GraphSpec } from './studio-types';

type Snapshot = { key: string; phase: ValidationPhase; problems: GraphProblem[] };
const idle = (key: string): Snapshot => ({ key, phase: 'idle', problems: [] });

type Request = { key: string; controller: AbortController };

export function useGraphValidation(graph: GraphSpec, types: Map<string, CatalogNodeType>, tabId: string | null, sinkNodeId?: string) {
  const semanticKey = JSON.stringify([graphSemanticKey(graph, types, tabId), sinkNodeId]);
  const [snapshot, setSnapshot] = useState<Snapshot>(() => idle(semanticKey));
  const [open, setOpen] = useState(false);
  const currentKey = useRef(semanticKey);
  const request = useRef<Request | null>(null);

  // A mismatched snapshot is hidden during render; this effect also prevents it
  // from reappearing if the user later returns to an earlier tab or graph.
  useLayoutEffect(() => {
    currentKey.current = semanticKey;
    if (request.current && request.current.key !== semanticKey) {
      const previous = request.current;
      request.current = null;
      previous.controller.abort();
    }
    setSnapshot((current) => current.key === semanticKey ? current : idle(semanticKey));
  }, [semanticKey]);
  useLayoutEffect(() => () => {
    const previous = request.current;
    request.current = null;
    previous?.controller.abort();
  }, []);

  const validate = useCallback(async () => {
    request.current?.controller.abort();
    const active: Request = { key: semanticKey, controller: new AbortController() };
    request.current = active;
    setOpen(true);
    const local = collectLocalProblems(graph, types);
    setSnapshot({ key: semanticKey, phase: 'validating', problems: local });
    const isCurrent = () => request.current === active && currentKey.current === semanticKey && !active.controller.signal.aborted;
    try {
      const payload = await validateGraphRequest(graph, sinkNodeId, active.controller.signal, true);
      if (isCurrent()) {
        setSnapshot({ key: semanticKey, phase: 'complete', problems: [...local, ...returnedProblems(payload, graph, types)] });
      }
    } catch (error) {
      if (isCurrent()) {
        setSnapshot({ key: semanticKey, phase: 'failed', problems: [...local, ...failedProblems(error, graph, types)] });
      }
    } finally {
      if (request.current === active) request.current = null;
    }
  }, [graph, semanticKey, types, sinkNodeId]);
  const togglePanel = useCallback(() => setOpen((current) => !current), []);
  const shown = snapshot.key === semanticKey ? snapshot : idle(semanticKey);
  return {
    semanticKey,
    phase: shown.phase,
    problems: shown.problems,
    isValidating: shown.phase === 'validating',
    open,
    togglePanel,
    validate,
  };
}
