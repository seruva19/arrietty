import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { WorkflowReviewPanel } from './WorkflowReviewPanel';
import { GRAPH_VERSION } from './studio-version';
import type { BoundRunArtifact, GraphSpec, RunArtifact, RunRecord } from './studio-types';
import type { PairedAssignment, PairedCandidate, PairedCheckpoint, PairedDecision } from './studio-paired-review-requests';

const mocks = vi.hoisted(() => ({ fetchJson: vi.fn(), compile: vi.fn() }));
vi.mock('./studio-utils', async (original) => ({ ...(await original<typeof import('./studio-utils')>()), fetchJson: mocks.fetchJson }));
vi.mock('./studio-requests', async (original) => ({ ...(await original<typeof import('./studio-requests')>()), validateGraphRequest: mocks.compile }));
vi.mock('./useWorkflowReviewData', () => ({ useWorkflowReviewData: () => ({
  artifacts: samples, boundRuns: [], metrics: [], events: [], error: null, loading: false, refresh: async () => undefined,
}) }));

const id = `b-${'1'.repeat(32)}`;
const a = `l-${'a'.repeat(32)}`;
const b = `l-${'b'.repeat(32)}`;
const path = '/project/output/train/checkpoint-4';
const axes = { prompt_id: 'same', seed: '9007199254740993', suite_id: 'suite', suite_revision: 'rev', source_case_id: 'same', source_case_revision: 'rev', prompt_revision: null };
const checkpoint: PairedCheckpoint = { kind: 'adapter', identity: 'opaque-not-index-id', path, step: '4', label: 'recorded-label' };
const candidates: PairedCandidate[] = [
  { label: b, sample_ref: { run_id: 'evaluation-run', artifact_id: 'sample-one' }, workflow: 'Mix', checkpoint, recorded_conditions: {}, generation_status: 'generated' },
  { label: a, sample_ref: { run_id: 'evaluation-run', artifact_id: 'sample-two' }, workflow: 'Mix', checkpoint: { ...checkpoint, path: '/project/other' }, recorded_conditions: {}, generation_status: 'generated' },
];
const samples: BoundRunArtifact[] = ['sample-one', 'sample-two'].map((artifact_id) => ({ artifact_id, kind: 'sample', name: `${artifact_id}.wav`,
  relative_path: `samples/${artifact_id}.wav`, size_bytes: 10, modified_at: 1, run_id: 'evaluation-run', run_label: 'evaluation', workflow_name: 'Mix' }));
const graph: GraphSpec = { version: GRAPH_VERSION, name: 'Mix', nodes: [
  { id: 'stack', type: 'checkpoint_index', params: { workflow_name: 'Mix', keep: 'edit' }, position: { x: 0, y: 0 } },
  { id: 'sink', type: 'inference_demo', params: {}, position: { x: 1, y: 0 } },
], edges: [{ source: 'stack', source_port: 'checkpoints', target: 'sink', target_port: 'checkpoints' }] };
const train: RunRecord = { run_id: 'training-run', project_name: 'Mix', workflow_name: 'Mix', output_dir: '/project/output/train', status: 'completed', stage: 'completed', current_step: 4, total_steps: 4, latest_metrics: {} };
const evaluation: RunRecord = { ...train, run_id: 'evaluation-run', output_dir: '/project/output/evaluation' };
const artifact: RunArtifact = { artifact_id: 'indexed-4', kind: 'checkpoint', name: 'checkpoint-4', relative_path: 'checkpoint-4', path, size_bytes: 0, modified_at: 1, step: 4 };
let stored: PairedAssignment | null;
let conflict: boolean;
let createBody: unknown;
function initial(): PairedAssignment {
  return { scope: 'project-local', mode: 'paired', assignment_id: id, mapping_version: 1, version: 1, revealed: false,
    choice_label: null, choice_version: null, labels: [b, a].map((label) => ({ label, content_url: `/api/reviews/blind/${id}/content/${label}` })), common_axes: axes, decision_record: null };
}
function makeDecision(label: string | null, version: number, revealed: boolean, items = candidates): PairedDecision {
  const selected = items.find((item) => item.label === label);
  return { kind: 'paired_review_decision', version: 1, decision_id: `d-${'3'.repeat(32)}`, assignment_id: id, mapping_version: 1,
    assignment_version: version, choice_label: label, common_axes: axes, candidates: revealed ? items : null,
    chosen_ref: revealed && selected ? selected.sample_ref : null, chosen_checkpoint: revealed && selected ? selected.checkpoint : null,
    scope: { kind: 'project-local' }, status: selected ? 'selected' : 'cleared', created_at: 'now', visibility: revealed ? 'revealed' : 'blind' };
}
function response(payload: unknown, status = 200): Response {
  return { ok: status >= 200 && status < 300, status, text: async () => JSON.stringify(payload) } as Response;
}
function serverFetch(url: string, init?: RequestInit): Promise<Response> {
  const body = init?.body ? JSON.parse(String(init.body)) : {};
  if (url === '/api/reviews/paired/latest') return Promise.resolve(response({ scope: 'project-local', workflow: 'Mix', latest_assignment: stored, latest_decision: stored?.decision_record || null }));
  if (url === '/api/reviews/paired') { createBody = body; stored = initial(); return Promise.resolve(response(stored)); }
  if (url === `/api/reviews/blind/${id}`) return Promise.resolve(response(stored));
  if (url.endsWith('/decision') && stored) {
    if (conflict) { conflict = false; return Promise.resolve(response({ code: 'review.conflict', message: 'Review changed.', hint: 'Reload review.', current_version: stored.version + 1 }, 409)); }
    const version = stored.version + 1;
    stored = { ...stored, version, choice_label: body.label, choice_version: version, decision_record: makeDecision(body.label, version, stored.revealed) };
    return Promise.resolve(response(stored));
  }
  if (url.endsWith('/reveal') && stored) {
    stored = { ...stored, version: stored.version + 1, revealed: true,
      decision_record: stored.choice_version === null ? null : makeDecision(stored.choice_label, stored.choice_version, true) };
    return Promise.resolve(response(stored));
  }
  return Promise.resolve(response({ code: 'not_found', message: 'Unexpected request', hint: null }, 404));
}
function renderPanel(onCommit = vi.fn(() => true), currentGraph = graph) {
  return { onCommit, ...render(<WorkflowReviewPanel graph={currentGraph} runs={[]} selectedRunId={null} selectedNode={currentGraph.nodes[0]}
    selectedNodeType={null} onSelectRun={vi.fn()} onParamChange={vi.fn()} editorTabId='tab-a' onCommitPairedCheckpoint={onCommit}
    launchGraph={vi.fn()} isLaunching={false} />) };
}
async function startPair() {
  fireEvent.click(screen.getByRole('button', { name: 'Paired A/B' }));
  await screen.findByLabelText('Candidate 1');
  await waitFor(() => expect((screen.getByRole('button', { name: 'Create blind pair' }) as HTMLButtonElement).disabled).toBe(true));
  fireEvent.change(screen.getByLabelText('Candidate 1'), { target: { value: JSON.stringify(['evaluation-run', 'sample-one']) } });
  fireEvent.change(screen.getByLabelText('Candidate 2'), { target: { value: JSON.stringify(['evaluation-run', 'sample-two']) } });
  await waitFor(() => expect((screen.getByRole('button', { name: 'Create blind pair' }) as HTMLButtonElement).disabled).toBe(false));
  fireEvent.click(screen.getByRole('button', { name: 'Create blind pair' }));
  await screen.findByRole('button', { name: 'Choose A' });
}

beforeEach(() => {
  stored = null; conflict = false; createBody = null;
  mocks.fetchJson.mockReset(); mocks.compile.mockReset();
  mocks.fetchJson.mockImplementation(async (url: string) => {
    if (url === '/api/runs') return [train, evaluation];
    return { version: 4, run_dir: '/project/output', artifacts: url.includes('training-run') ? [artifact] : [] };
  });
  mocks.compile.mockImplementation(async (candidateGraph: GraphSpec) => ({ graph: candidateGraph, yaml: `eval:\n  adapter_path: ${path}\n` }));
  vi.stubGlobal('fetch', vi.fn(serverFetch));
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

describe('paired review in WorkflowReviewPanel', () => {
  it('creates a blind pair, restores stable A/B on a fresh mount, reveals and applies the indexed selection', async () => {
    const firstRender = renderPanel();
    await startPair();
    expect(createBody).toEqual({ candidates: [{ run_id: 'evaluation-run', artifact_id: 'sample-one' }, { run_id: 'evaluation-run', artifact_id: 'sample-two' }] });
    const panel = screen.getByRole('region', { name: 'Paired review' });
    expect(panel.textContent).not.toContain('sample-one');
    expect(panel.textContent).not.toContain('opaque-not-index-id');
    expect(panel.textContent).not.toContain(path);
    expect(within(panel).getByText('9007199254740993')).toBeTruthy();
    const before = [...panel.querySelectorAll('audio')].map((item) => item.getAttribute('src'));
    fireEvent.click(screen.getByRole('button', { name: 'Choose A' }));
    await screen.findByRole('button', { name: 'Selected A' });
    expect(stored?.choice_label).toBe(b);
    firstRender.unmount();

    const fresh = renderPanel();
    fireEvent.click(screen.getByRole('button', { name: 'Paired A/B' }));
    await screen.findByRole('button', { name: 'Selected A' });
    const freshPanel = screen.getByRole('region', { name: 'Paired review' });
    expect([...freshPanel.querySelectorAll('audio')].map((item) => item.getAttribute('src'))).toEqual(before);
    expect(freshPanel.textContent).not.toContain(path);
    fireEvent.click(screen.getByRole('button', { name: 'Reveal checkpoint' }));
    await screen.findByText(path);
    expect(fresh.onCommit).not.toHaveBeenCalled();
    fireEvent.change(screen.getByLabelText('Checkpoint Stack target'), { target: { value: 'stack' } });
    fireEvent.change(screen.getByLabelText('Inference sink'), { target: { value: 'sink' } });
    fireEvent.click(screen.getByRole('button', { name: 'Use checkpoint' }));
    await waitFor(() => expect(fresh.onCommit).toHaveBeenCalledOnce());
    expect(fresh.onCommit).toHaveBeenCalledWith({ tabId: 'tab-a', graphJson: JSON.stringify(graph), targetNodeId: 'stack', selection: {
      selected_run_id: 'training-run', selected_checkpoint_id: 'indexed-4', selected_checkpoint_name: 'checkpoint-4',
      selected_checkpoint_path: path, selected_checkpoint_step: 4,
    } });
    expect(await screen.findByText(/Unsaved: open Workflow settings/)).toBeTruthy();
  });
  it('shows explicit base and missing-provenance refusals without applying', async () => {
    const base: PairedCheckpoint = { kind: 'base', identity: 'base', path: null, step: null, label: null };
    const baseItems = [{ ...candidates[0], checkpoint: base }, candidates[1]];
    stored = { ...initial(), version: 3, revealed: true, choice_label: b, choice_version: 2, decision_record: makeDecision(b, 2, true, baseItems) };
    const firstRender = renderPanel();
    fireEvent.click(screen.getByRole('button', { name: 'Paired A/B' }));
    await screen.findByText(/base, not an adapter/);
    expect(firstRender.onCommit).not.toHaveBeenCalled();
    firstRender.unmount();
    const missingItems = [{ ...candidates[0], checkpoint: null }, candidates[1]];
    stored = { ...initial(), version: 3, revealed: true, choice_label: b, choice_version: 2, decision_record: makeDecision(b, 2, true, missingItems) };
    const secondRender = renderPanel();
    fireEvent.click(screen.getByRole('button', { name: 'Paired A/B' }));
    await screen.findByText(/chosen checkpoint metadata is missing/);
    expect(secondRender.onCommit).not.toHaveBeenCalled();
  });
  it('downloads the selected pair only after revealing it', async () => {
    renderPanel();
    await startPair();
    fireEvent.click(screen.getByRole('button', { name: 'Choose A' }));
    await screen.findByRole('button', { name: 'Selected A' });
    expect(screen.queryByText('Export preference JSONL')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Reveal checkpoint' }));
    const button = await screen.findByRole('button', { name: 'Export preference JSONL' });
    const blob = new Blob(['{}']);
    const download = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => undefined);
    const create = vi.fn(() => 'blob:pair');
    const original = URL;
    vi.stubGlobal('URL', class extends original {
      static createObjectURL = create;
      static revokeObjectURL = vi.fn();
    });
    try {
      vi.mocked(fetch).mockResolvedValueOnce({ ok: true, blob: async () => blob } as Response);
      fireEvent.click(button);
      await waitFor(() => expect(download).toHaveBeenCalledOnce());
      expect(create).toHaveBeenCalledWith(blob);
      expect(fetch).toHaveBeenCalledWith('/api/reviews/export-preference', expect.objectContaining({
        method: 'POST', body: JSON.stringify({ assignment_id: id, expected_version: 3 }),
      }));
    } finally {
      download.mockRestore();
    }
  });
  it('requires a reload after an export conflict', async () => {
    renderPanel();
    await startPair();
    fireEvent.click(screen.getByRole('button', { name: 'Choose A' }));
    await screen.findByRole('button', { name: 'Selected A' });
    fireEvent.click(screen.getByRole('button', { name: 'Reveal checkpoint' }));
    const button = await screen.findByRole('button', { name: 'Export preference JSONL' });
    vi.mocked(fetch).mockResolvedValueOnce(response({ code: 'review.conflict', message: 'Changed', current_version: 4 }, 409));
    fireEvent.click(button);
    expect((await screen.findByRole('alert')).textContent).toContain('Review changed on the server');
    expect((button as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(screen.getByRole('button', { name: 'Reload review' }));
    await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(false));
  });
  it('surfaces a stale decision and recovers with Reload review', async () => {
    renderPanel();
    await startPair();
    conflict = true;
    fireEvent.click(screen.getByRole('button', { name: 'Choose A' }));
    await screen.findByRole('alert');
    expect(screen.getByRole('alert').textContent).toContain('Reload review');
    fireEvent.click(screen.getByRole('button', { name: 'Reload review' }));
    await waitFor(() => expect(screen.queryByRole('alert')).toBeNull());
    expect(screen.getByRole('button', { name: 'Choose A' })).toBeTruthy();
  });
});
