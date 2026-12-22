import { useCallback, useState } from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { NodeInspector } from './NodeInspector';
import { ProblemsPanel } from './ProblemsPanel';
import { ApiError } from './studio-api-errors';
import type { CatalogNodeType, GraphNode, GraphSpec } from './studio-types';
import type { PanelMode } from './studio-ui';
import * as studioUtils from './studio-utils';
import { GRAPH_VERSION } from './studio-version';
import { useGraphValidation } from './useGraphValidation';
import { useProblemFocus } from './useProblemFocus';

const type: CatalogNodeType = {
  type: 'demo', title: 'Demo', category: 'core',
  inputs: [{ key: 'audio', label: 'Reference audio', kind: 'audio' }],
  fields: [{ key: 'caption', label: 'Caption', kind: 'string', default: '', required: true }],
};
const node: GraphNode = { id: 'node-a', type: 'demo', params: { caption: '' }, position: { x: 0, y: 0 } };

function Harness() {
  const [tab, setTab] = useState('a');
  const [selected, setSelected] = useState<string | null>(null);
  const [open, setOpen] = useState(false);
  const [mode, setMode] = useState<PanelMode>('workflow');
  const selectNode = useCallback((nodeId: string) => {
    setSelected(nodeId);
    setMode('inspector');
    setOpen(true);
  }, []);
  const selectProblem = useProblemFocus({
    activeTabId: tab, semanticKey: tab, selectedNodeId: selected,
    inspectorOpen: open, inspectorMode: mode, selectNode,
  });
  return <>
    <div data-node-id='node-a' data-field-key='caption'><input aria-label='Canvas field' /></div>
    <button type='button' onClick={() => selectProblem({ nodeId: 'node-a', fieldKey: 'caption' })}>Jump to issue</button>
    <button type='button' onClick={() => selectProblem({ nodeId: 'node-a' })}>Jump to node issue</button>
    <button type='button' onClick={() => selectProblem({ nodeId: 'node-a', portKey: 'audio' })}>Jump to input issue</button>
    <button type='button' onClick={() => setTab('b')}>Switch tab</button>
    <div id='workflow-tools-panel' aria-hidden={!open} inert={!open ? true : undefined}>
      {mode === 'inspector' ? <NodeInspector node={selected ? node : null} nodeType={selected ? type : null} onParamChange={() => {}} /> : null}
    </div>
  </>;
}

afterEach(() => { vi.useRealTimers(); vi.restoreAllMocks(); });

describe('problem focus', () => {
  it('reveals the input list and focuses the exact structured port', () => {
    vi.useFakeTimers();
    render(<Harness />);
    fireEvent.click(screen.getByRole('button', { name: 'Jump to input issue' }));
    act(() => { vi.runAllTimers(); });
    const input = screen.getByText('Reference audio · Required');
    expect(input.closest('details')?.open).toBe(true);
    expect(document.activeElement).toBe(input);
  });
  it('turns a node-only compiler error into a clickable problem that focuses its inspector', async () => {
    vi.useFakeTimers();
    vi.spyOn(studioUtils, 'fetchJson').mockRejectedValue(new ApiError(400, 'invalid_request', 'Node node-a requires input.', null));
    const graph: GraphSpec = { version: GRAPH_VERSION, name: 'Demo', nodes: [node], edges: [] };
    const types = new Map([[type.type, type]]);
    function ValidationHarness() {
      const [selected, setSelected] = useState<string | null>(null);
      const [open, setOpen] = useState(false);
      const [mode, setMode] = useState<PanelMode>('workflow');
      const validation = useGraphValidation(graph, types, 'a');
      const selectNode = useCallback((nodeId: string) => {
        setSelected(nodeId);
        setMode('inspector');
        setOpen(true);
      }, []);
      const selectProblem = useProblemFocus({ activeTabId: 'a', semanticKey: validation.semanticKey,
        selectedNodeId: selected, inspectorOpen: open, inspectorMode: mode, selectNode });
      return <>
        <button type='button' onClick={() => void validation.validate()}>Validate</button>
        <ProblemsPanel problems={validation.problems} phase={validation.phase} open={validation.open}
          onToggle={validation.togglePanel} onSelectTarget={selectProblem} />
        <div id='workflow-tools-panel' aria-hidden={!open} inert={!open ? true : undefined}>
          {mode === 'inspector' ? <NodeInspector node={selected ? node : null} nodeType={selected ? type : null} onParamChange={() => {}} /> : null}
        </div>
      </>;
    }
    render(<ValidationHarness />);
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Validate' })); });
    fireEvent.click(screen.getByRole('button', { name: /Node node-a requires input/ }));
    const inspector = document.querySelector<HTMLElement>('#workflow-tools-panel [data-node-id="node-a"]');
    expect(inspector).toBeTruthy();
    act(() => { vi.runAllTimers(); });
    expect(document.activeElement).toBe(inspector);
  });

  it('opens and focuses the inspector for a node-level issue', () => {
    vi.useFakeTimers();
    render(<Harness />);
    fireEvent.click(screen.getByRole('button', { name: 'Jump to node issue' }));
    const inspector = document.querySelector<HTMLElement>('#workflow-tools-panel [data-node-id="node-a"]');
    expect(inspector).toBeTruthy();
    act(() => { vi.runAllTimers(); });
    expect(document.activeElement).toBe(inspector);
  });

  it('opens the inspector before focusing its actual field, not the canvas copy', () => {
    vi.useFakeTimers();
    render(<Harness />);
    expect(document.querySelector('#workflow-tools-panel [data-node-id]')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Jump to issue' }));
    const field = document.querySelector<HTMLElement>('#workflow-tools-panel [data-node-id="node-a"] [data-field-key="caption"] input');
    expect(field).toBeTruthy();
    expect(document.activeElement).not.toBe(field);
    act(() => { vi.runAllTimers(); });
    expect(document.activeElement).toBe(field);
    expect(document.activeElement).not.toBe(screen.getByLabelText('Canvas field'));
  });

  it('cancels scheduled focus when the tab changes', () => {
    vi.useFakeTimers();
    render(<Harness />);
    fireEvent.click(screen.getByRole('button', { name: 'Jump to issue' }));
    const field = document.querySelector<HTMLElement>('#workflow-tools-panel [data-node-id="node-a"] [data-field-key="caption"] input');
    expect(field).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Switch tab' }));
    act(() => { vi.runAllTimers(); });
    expect(document.activeElement).not.toBe(field);
  });
});
