// @vitest-environment jsdom
import { useState } from 'react';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { NodeInspector } from './NodeInspector';
import type { CatalogNodeType, FieldSpec, GraphNode } from './studio-types';

const fields: FieldSpec[] = [
  { key: 'selected_run_id', label: 'Managed run', kind: 'string', default: '' },
  { key: 'selected_execution_id', label: 'Evaluation evidence', kind: 'string', default: '' },
  { key: 'group_by', label: 'Group by', kind: 'string', default: '["prompt","checkpoint"]' },
  { key: 'confidence_percent', label: 'Confidence (%)', kind: 'number', default: 95 },
  { key: 'resamples', label: 'Bootstrap resamples', kind: 'number', default: 1000 },
  { key: 'seed', label: 'Bootstrap seed', kind: 'number', default: 0 },
  { key: 'min_samples', label: 'Minimum rated samples', kind: 'number', default: 5 },
];
const nodeType: CatalogNodeType = { type: 'evaluation_coverage_report', title: 'Evaluation Coverage Report', category: 'evaluation', fields };
const execution = 'b'.repeat(32);
const manifestDigest = 'c'.repeat(64);
const digest = 'a'.repeat(64);
const params = { group_by: ['prompt', 'checkpoint'], confidence_percent: 95, resamples: 1000, seed: 0, min_samples: 5 };
const counts = { planned: 6, generated: 5, reused: 0, available: 5, missing: 1, missing_now: 0, changed_now: 0, failed: 0, cancelled: 0, not_attempted: 0, running: 0, invalidated: 0, unverified: 0, not_available: 1 };
const ratingCounts = { rated_user: 5, rated_legacy: 0, absent: 0, cleared: 0, invalid: 0 };
const report = {
  schema: 'arrietty-evaluation-coverage/1', source: { run_id: 'run-a', execution_id: execution, manifest_sha256: manifestDigest }, parameters: params,
  coverage: { overall: counts, prompts: [{ key: 'prompt-hash', counts }], seeds: [{ key: '7', counts }], checkpoints: [{ key: 'checkpoint-hash', step: 10, counts }] },
  ratings: { scheme: 'review_store_stars_1_to_5', store_state: 'present', counts: ratingCounts },
  groups: [{ key: { prompt: 'prompt-hash', checkpoint: 'checkpoint-hash', variant: 'adapter', adapter_strength: 1 }, coverage: counts, ratings: ratingCounts,
    scores: [{ source: 'user', n: 5, mean: 3, status: 'available', interval: [2, 4] }, { source: 'legacy', n: 0, mean: null, status: 'insufficient_data', interval: null }] }],
  unavailable: [{ case_id: 'case-missing', prompt: 'prompt-hash', seed: '7', checkpoint: 'checkpoint-hash', status: 'missing', availability: 'not_available' }],
  notes: ['Scores never replace listening.'],
};
const publication = { schema: 'arrietty-evaluation-coverage-publication/1', report_id: digest, sha256: digest, report_url: `/api/evaluation-coverage/${digest}/download`, report };
const evidence = { schema: 'arrietty-evaluation-evidence/1', run_id: 'run-a', evaluations: [{ execution_id: execution, status: 'generated', manifest_sha256: manifestDigest, planned_cases: 6 }] };
const runs = [{ run_id: 'run-a', status: 'completed' }, { run_id: 'run-b', status: 'failed' }];
function response(body: unknown, status = 200): Response {
  return { ok: status >= 200 && status < 300, status, json: async () => body, text: async () => JSON.stringify(body) } as Response;
}
const makeNode = (id = 'coverage-1', selected = false): GraphNode => ({ id, type: 'evaluation_coverage_report', position: { x: 0, y: 0 }, params: selected ? { selected_run_id: 'run-a', selected_execution_id: execution } : {} });
type Change = (id: string, field: FieldSpec, value: unknown) => void;
function Harness({ onChange }: { onChange: Change }) {
  const [node, setNode] = useState(makeNode());
  return <NodeInspector node={node} nodeType={nodeType} onParamChange={(id, field, value) => {
    onChange(id, field, value);
    setNode((old) => ({ ...old, params: { ...old.params, [field.key]: value } }));
  }} />;
}
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

describe('Evaluation Coverage inspector', () => {
  it('selects managed evidence, sends explicit parameters and renders coverage, intervals and download', async () => {
    const fetchMock = vi.fn().mockResolvedValueOnce(response(runs)).mockResolvedValueOnce(response(evidence)).mockResolvedValueOnce(response(publication, 201));
    vi.stubGlobal('fetch', fetchMock);
    const onChange = vi.fn<Change>();
    render(<Harness onChange={onChange} />);
    await screen.findByRole('option', { name: 'run-a (completed)' });
    fireEvent.change(screen.getByLabelText('Managed run'), { target: { value: 'run-a' } });
    await screen.findByText(/generated · 6 cases/);
    fireEvent.change(screen.getByLabelText('Evaluation evidence'), { target: { value: execution } });
    expect(onChange).toHaveBeenCalledWith('coverage-1', fields[1], execution);
    fireEvent.click(screen.getByRole('button', { name: 'Generate coverage report' }));
    expect((await screen.findByRole('link', { name: 'Download saved coverage report' })).getAttribute('href')).toBe(publication.report_url);
    expect(screen.getByRole('region', { name: 'Prompt coverage table' }).textContent).toContain('prompt-hash');
    expect(screen.getByRole('region', { name: 'Seed coverage table' }).textContent).toContain('7');
    expect(screen.getByRole('region', { name: 'Checkpoint coverage table' }).textContent).toContain('step 10');
    expect(screen.getByRole('region', { name: 'Group summaries table' }).textContent).toContain('2.00–4.00');
    expect(screen.getByRole('region', { name: 'Group summaries table' }).textContent).toContain('insufficient data');
    expect(screen.getByRole('region', { name: 'Unavailable cases table' }).textContent).toContain('case-missing');
    expect(fetchMock.mock.calls[1][0]).toBe('/api/evaluation-coverage/evidence/run-a');
    expect(JSON.parse(String((fetchMock.mock.calls[2][1] as RequestInit).body))).toEqual({ run_id: 'run-a', execution_id: execution, manifest_sha256: manifestDigest, params });
  });

  it('restores a selection, blocks invalid aggregation and displays API errors', async () => {
    const fetchMock = vi.fn().mockResolvedValueOnce(response(runs)).mockResolvedValueOnce(response(evidence))
      .mockResolvedValueOnce(response({ code: 'evaluation.manifest_changed', message: 'Evaluation manifest changed; refresh and retry.', hint: null }, 409));
    vi.stubGlobal('fetch', fetchMock);
    const view = render(<NodeInspector node={makeNode('coverage-1', true)} nodeType={nodeType} onParamChange={vi.fn()} />);
    await screen.findByText(/generated · 6 cases/);
    await waitFor(() => expect((screen.getByRole('button', { name: 'Generate coverage report' }) as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(screen.getByRole('button', { name: 'Generate coverage report' }));
    expect((await screen.findByRole('alert')).textContent).toContain('manifest changed');
    view.rerender(<NodeInspector node={{ ...makeNode('coverage-1', true), params: { ...makeNode('coverage-1', true).params, min_samples: 2 } }} nodeType={nodeType} onParamChange={vi.fn()} />);
    expect((screen.getByRole('button', { name: 'Generate coverage report' }) as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByText(/valid integer aggregation parameters/)).toBeTruthy();
  });

  it('cancels an in-flight generation and ignores a late response', async () => {
    let resolveReport!: (value: Response) => void;
    const pending = new Promise<Response>((resolve) => { resolveReport = resolve; });
    const fetchMock = vi.fn().mockResolvedValueOnce(response(runs)).mockResolvedValueOnce(response(evidence)).mockReturnValueOnce(pending);
    vi.stubGlobal('fetch', fetchMock);
    render(<NodeInspector node={makeNode('coverage-1', true)} nodeType={nodeType} onParamChange={vi.fn()} />);
    await screen.findByText(/generated · 6 cases/);
    fireEvent.click(screen.getByRole('button', { name: 'Generate coverage report' }));
    fireEvent.click(screen.getByRole('button', { name: 'Cancel report' }));
    expect((fetchMock.mock.calls[2][1] as RequestInit).signal?.aborted).toBe(true);
    await act(async () => { resolveReport(response(publication, 201)); await pending; });
    expect(screen.queryByRole('link', { name: 'Download saved coverage report' })).toBeNull();
    expect(screen.getByRole('alert').textContent).toContain('Stopped waiting');
  });
});
