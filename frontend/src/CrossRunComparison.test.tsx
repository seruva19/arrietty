// @vitest-environment jsdom
import { useState } from 'react';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { NodeInspector } from './NodeInspector';
import type { CatalogNodeType, FieldSpec, GraphNode } from './studio-types';

const field: FieldSpec = { key: 'selected_run_ids', label: 'Selected saved run IDs', kind: 'string', default: '[]', section: 'Selection' };
const nodeType: CatalogNodeType = { type: 'cross_run_comparison', title: 'Cross-run Comparison', category: 'evaluation', fields: [field] };
const makeNode = (id = 'comparison-1', selected = '[]'): GraphNode => ({ id, type: 'cross_run_comparison', params: { selected_run_ids: selected }, position: { x: 0, y: 0 } });
const runs = [{ run_id: 'run-a', status: 'completed' }, { run_id: 'run-b', status: 'completed' }, { run_id: 'run-c', status: 'completed' }];
const digest = 'a'.repeat(64);
const recorded = (value: unknown) => ({ state: 'recorded', value, points: [{ value, event: { source: 'events.jsonl', line: 1 } }] });
const missing = { state: 'missing', value: null, points: [] };
const report = {
  schema: 'arrietty-cross-run-comparison/1', run_ids: ['run-a', 'run-b'],
  runs: ['run-a', 'run-b'].map((id) => ({ run_ref: { run_id: id }, revision: 1, evidence_signature: digest,
    sources: { 'events.jsonl': { state: 'present', sha256: digest } }, pagination: {}, configuration: { source: 'config.resolved.yaml' },
    lineage: { dataset: { state: 'recorded', fields: [{ path: ['dataset', 'manifest_csv'], value: { state: 'recorded_redacted', value: null } }] },
      adapter: { state: 'unknown', fields: [] }, base: { state: 'unknown', fields: [] } }, diagnostics: [] })),
  metrics: { note: 'Exact recorded steps only.', rows: [
    { metric: 'loss', step: 10, runs: { 'run-a': recorded(0.8), 'run-b': missing } },
    { metric: 'loss', step: 20, runs: { 'run-a': missing, 'run-b': recorded(0.7) } },
    { metric: 'loss', step: 30, runs: { 'run-a': recorded(0.4), 'run-b': recorded(0.3) } },
  ], unplaced: [], diagnostics: [], coverage: {} },
  samples: { note: 'Only recorded keys are paired.', rows: [{ key: { prompt: 'a real prompt', seed: 7, step: 30 }, state: 'matched',
    runs: { 'run-a': { state: 'recorded', items: [{ sample_key: { artifact_id: 'sample-a' }, availability: 'present', sources: [] }] },
      'run-b': { state: 'recorded', items: [{ sample_key: { artifact_id: 'sample-b' }, availability: 'present', sources: [] }] } } }],
    unpaired: [{ run_id: 'run-b', sample_key: { artifact_id: 'unknown-seed' }, reason: 'missing or invalid seed', sources: [] }] },
  config_differences: [{ path: ['trainer', 'learning_rate'], state: 'different', runs: { 'run-a': { state: 'recorded', value: 0.01 }, 'run-b': { state: 'recorded', value: 0.02 } } }],
  notes: ['Configuration files are observations.'],
};
const publication = { report_id: digest, sha256: digest, report_url: `/api/run-comparisons/${digest}/download`, report };
const evidence = (id: string) => ({ schema: 'arrietty-comparison-evidence/1', run_id: id, revision: 1 });
function response(body: unknown, status = 200): Response {
  return { ok: status >= 200 && status < 300, status, json: async () => body, text: async () => JSON.stringify(body) } as Response;
}
type ParamChange = (nodeId: string, field: FieldSpec, value: unknown) => void;
function Harness({ onChange }: { onChange: ParamChange }) {
  const [node, setNode] = useState(makeNode());
  return <NodeInspector node={node} nodeType={nodeType} onParamChange={(id, spec, value) => {
    onChange(id, spec, value);
    setNode((previous) => ({ ...previous, params: { ...previous.params, [spec.key]: value } }));
  }} />;
}
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

describe('Cross-run Comparison inspector', () => {
  it('selects actual managed IDs, requests revisions and renders the returned alignment and lineage', async () => {
    const fetchMock = vi.fn().mockResolvedValueOnce(response(runs)).mockResolvedValueOnce(response(evidence('run-a')))
      .mockResolvedValueOnce(response(evidence('run-b'))).mockResolvedValueOnce(response(publication, 201));
    vi.stubGlobal('fetch', fetchMock);
    const onChange = vi.fn<ParamChange>();
    render(<Harness onChange={onChange} />);
    fireEvent.click(await screen.findByLabelText('run-a (completed)'));
    fireEvent.click(screen.getByLabelText('run-b (completed)'));
    expect(onChange).toHaveBeenLastCalledWith('comparison-1', field, JSON.stringify(['run-a', 'run-b']));
    fireEvent.click(screen.getByRole('button', { name: 'Generate comparison' }));
    expect(await screen.findByText('a real prompt')).toBeTruthy();
    expect(screen.getByRole('link', { name: 'Open sample sample-b from run-b' }).getAttribute('href'))
      .toBe('/api/runs/run-b/artifacts/sample-b/content');
    expect(screen.getAllByText('missing').length).toBeGreaterThan(0);
    expect(screen.getByRole('list', { name: 'Unpaired samples' }).textContent).toContain('unknown-seed');
    expect(screen.getByText('trainer.learning_rate')).toBeTruthy();
    expect(screen.getByText('0.01')).toBeTruthy();
    expect(screen.getAllByText('dataset: recorded')).toHaveLength(2);
    expect(screen.getByRole('link', { name: 'Download saved comparison report' }).getAttribute('href')).toBe(publication.report_url);
    expect(fetchMock.mock.calls[1][0]).toBe('/api/run-comparisons/evidence/run-a');
    expect(fetchMock.mock.calls[2][0]).toBe('/api/run-comparisons/evidence/run-b');
    const options = fetchMock.mock.calls[3][1] as RequestInit;
    expect(JSON.parse(String(options.body))).toEqual({ run_ids: ['run-a', 'run-b'], revisions: { 'run-a': 1, 'run-b': 1 } });
  });

  it('restores selections from node parameters and displays server errors', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValueOnce(response(runs)).mockResolvedValueOnce(response({ code: 'comparison.evidence_changed', message: 'Evidence changed; retry.', hint: null }, 409)));
    render(<NodeInspector node={makeNode('comparison-1', JSON.stringify(['run-a', 'run-b']))} nodeType={nodeType} onParamChange={vi.fn()} />);
    expect((await screen.findByLabelText('run-a (completed)') as HTMLInputElement).checked).toBe(true);
    expect((screen.getByLabelText('run-b (completed)') as HTMLInputElement).checked).toBe(true);
    fireEvent.click(screen.getByRole('button', { name: 'Generate comparison' }));
    expect((await screen.findByRole('alert')).textContent).toContain('Evidence changed; retry.');
  });

  it('cancels an in-flight request and ignores its late response', async () => {
    let resolveEvidence!: (value: Response) => void;
    const pending = new Promise<Response>((resolve) => { resolveEvidence = resolve; });
    const fetchMock = vi.fn().mockResolvedValueOnce(response(runs)).mockReturnValueOnce(pending);
    vi.stubGlobal('fetch', fetchMock);
    render(<NodeInspector node={makeNode('comparison-1', JSON.stringify(['run-a', 'run-b']))} nodeType={nodeType} onParamChange={vi.fn()} />);
    await screen.findByLabelText('run-a (completed)');
    fireEvent.click(screen.getByRole('button', { name: 'Generate comparison' }));
    fireEvent.click(screen.getByRole('button', { name: 'Cancel comparison' }));
    expect((fetchMock.mock.calls[1][1] as RequestInit).signal?.aborted).toBe(true);
    await act(async () => { resolveEvidence(response(evidence('run-a'))); await pending; });
    expect(screen.queryByText('a real prompt')).toBeNull();
    expect(screen.getByRole('alert').textContent).toContain('Stopped waiting');
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it('aborts stale node context and preserves generic inspector behaviour', async () => {
    let resolveEvidence!: (value: Response) => void;
    const pending = new Promise<Response>((resolve) => { resolveEvidence = resolve; });
    const fetchMock = vi.fn().mockResolvedValueOnce(response(runs)).mockReturnValueOnce(pending).mockResolvedValue(response(runs));
    vi.stubGlobal('fetch', fetchMock);
    const onChange = vi.fn();
    const view = render(<NodeInspector node={makeNode('comparison-1', JSON.stringify(['run-a', 'run-b']))} nodeType={nodeType} onParamChange={onChange} />);
    await screen.findByLabelText('run-a (completed)');
    fireEvent.click(screen.getByRole('button', { name: 'Generate comparison' }));
    view.rerender(<NodeInspector node={makeNode('comparison-2', JSON.stringify(['run-a', 'run-c']))} nodeType={nodeType} onParamChange={onChange} />);
    expect((fetchMock.mock.calls[1][1] as RequestInit).signal?.aborted).toBe(true);
    await act(async () => { resolveEvidence(response(evidence('run-a'))); await pending; });
    expect(screen.queryByText('a real prompt')).toBeNull();
    expect(onChange).not.toHaveBeenCalled();
    const other: CatalogNodeType = { type: 'trainer', title: 'Trainer', category: 'training', fields: [] };
    view.rerender(<NodeInspector node={{ ...makeNode(), type: 'trainer' }} nodeType={other} onParamChange={onChange} />);
    expect(screen.queryByLabelText('Cross-run Comparison')).toBeNull();
    expect(screen.getByText('This node has no editable settings.')).toBeTruthy();
  });

  it('blocks unavailable saved IDs rather than silently dropping them', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response(runs)));
    render(<NodeInspector node={makeNode('comparison-1', JSON.stringify(['run-a', 'gone']))} nodeType={nodeType} onParamChange={vi.fn()} />);
    await screen.findByLabelText('run-a (completed)');
    expect(screen.getByText('gone (unavailable; remove to continue)')).toBeTruthy();
    await waitFor(() => expect((screen.getByRole('button', { name: 'Generate comparison' }) as HTMLButtonElement).disabled).toBe(true));
  });
});
