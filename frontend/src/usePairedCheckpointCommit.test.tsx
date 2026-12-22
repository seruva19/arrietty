import { act, renderHook } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { usePairedCheckpointCommit } from './usePairedCheckpointCommit';
import { useStudioTabs } from './useStudioTabs';
import { makeEditorTab } from './studio-ui';
import { GRAPH_VERSION } from './studio-version';
import type { GraphSpec } from './studio-types';
import type { CheckpointSelection } from './studio-paired-checkpoint';

const graph: GraphSpec = { version: GRAPH_VERSION, name: 'Original', nodes: [{ id: 'stack', type: 'checkpoint_index',
  params: { workflow_name: 'Training', unrelated: 'keep' }, position: { x: 0, y: 0 } }], edges: [] };
const selection: CheckpointSelection = { selected_run_id: 'train', selected_checkpoint_id: 'indexed',
  selected_checkpoint_name: 'checkpoint-4', selected_checkpoint_path: '/project/checkpoint-4', selected_checkpoint_step: 4 };
function setup() {
  return renderHook(() => {
    const tabs = useStudioTabs(vi.fn());
    const commit = usePairedCheckpointCommit(tabs.activeTabId, tabs.updateGraph);
    return { ...tabs, commit };
  });
}

describe('paired editor commit', () => {
  it('preserves existing edits and creates one undoable graph change', () => {
    const { result } = setup();
    act(() => { result.current.setTabs([makeEditorTab(graph, 'a')]); result.current.setActiveTabId('a'); });
    act(() => result.current.updateGraph((current) => ({ ...current, name: 'Edited before preflight' })));
    const snapshot = JSON.stringify(result.current.graph);
    let committed = false;
    act(() => { committed = result.current.commit({ tabId: 'a', graphJson: snapshot, targetNodeId: 'stack', selection }); });
    expect(committed).toBe(true);
    expect(result.current.graph.name).toBe('Edited before preflight');
    expect(result.current.graph.nodes[0].params).toMatchObject({ workflow_name: 'Training', unrelated: 'keep', ...selection });
    act(() => result.current.undo());
    expect(result.current.graph.name).toBe('Edited before preflight');
    expect(result.current.graph.nodes[0].params.selected_checkpoint_id).toBeUndefined();
  });
  it('refuses a graph edited during preflight', () => {
    const { result } = setup();
    act(() => { result.current.setTabs([makeEditorTab(graph, 'a')]); result.current.setActiveTabId('a'); });
    const commit = result.current.commit;
    const snapshot = JSON.stringify(result.current.graph);
    act(() => result.current.updateGraph((current) => ({ ...current, name: 'Newer edit' })));
    let committed = true;
    act(() => { committed = commit({ tabId: 'a', graphJson: snapshot, targetNodeId: 'stack', selection }); });
    expect(committed).toBe(false);
    expect(result.current.graph.name).toBe('Newer edit');
    expect(result.current.graph.nodes[0].params.selected_checkpoint_id).toBeUndefined();
  });
  it('does not apply a delayed result to a different active tab', () => {
    const { result } = setup();
    act(() => { result.current.setTabs([makeEditorTab(graph, 'a'), makeEditorTab({ ...graph, name: 'Other' }, 'b')]); result.current.setActiveTabId('a'); });
    const commit = result.current.commit;
    const snapshot = JSON.stringify(result.current.graph);
    act(() => result.current.setActiveTabId('b'));
    let committed = true;
    act(() => { committed = commit({ tabId: 'a', graphJson: snapshot, targetNodeId: 'stack', selection }); });
    expect(committed).toBe(false);
    expect(result.current.graph.name).toBe('Other');
    expect(result.current.tabs.find((tab) => tab.id === 'a')?.graph.nodes[0].params.selected_checkpoint_id).toBeUndefined();
  });
});
