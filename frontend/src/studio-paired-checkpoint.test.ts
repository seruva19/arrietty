import { beforeEach, describe, expect, it, vi } from 'vitest';
import { GRAPH_VERSION } from './studio-version';
import type { GraphSpec, RunArtifact, RunRecord } from './studio-types';
import type { PairedAssignment, PairedCandidate, PairedCheckpoint, PairedDecision } from './studio-paired-review-requests';
import { compiledEvalAdapter, pairedSinksForTarget, pairedTargetNodes, preflightPairedCheckpoint } from './studio-paired-checkpoint';

const mocks = vi.hoisted(() => ({ fetchJson: vi.fn(), compile: vi.fn(), get: vi.fn() }));
vi.mock('./studio-utils', async (original) => ({ ...(await original<typeof import('./studio-utils')>()), fetchJson: mocks.fetchJson }));
vi.mock('./studio-requests', async (original) => ({ ...(await original<typeof import('./studio-requests')>()), validateGraphRequest: mocks.compile }));
vi.mock('./studio-paired-review-requests', async (original) => ({ ...(await original<typeof import('./studio-paired-review-requests')>()), getPairedReview: mocks.get }));

const id = `b-${'1'.repeat(32)}`;
const a = `l-${'a'.repeat(32)}`;
const b = `l-${'b'.repeat(32)}`;
const path = '/project/output/train/checkpoint-4';
const axes = { prompt_id: 'same', seed: '9007199254740993', suite_id: 'suite', suite_revision: 'rev', source_case_id: 'same', source_case_revision: 'rev', prompt_revision: null };
const checkpoint: PairedCheckpoint = { kind: 'adapter', identity: 'opaque-not-an-artifact-id', path, step: '4', label: 'declared' };
const candidate: PairedCandidate = { label: a, sample_ref: { run_id: 'evaluation-run', artifact_id: 'sample-a' }, workflow: 'Evaluation', checkpoint, recorded_conditions: {}, generation_status: 'generated' };
const other: PairedCandidate = { ...candidate, label: b, sample_ref: { run_id: 'evaluation-run', artifact_id: 'sample-b' } };
const decision: PairedDecision = { kind: 'paired_review_decision', version: 1, decision_id: `d-${'3'.repeat(32)}`, assignment_id: id,
  mapping_version: 1, assignment_version: 2, choice_label: a, common_axes: axes, candidates: [candidate, other],
  chosen_ref: candidate.sample_ref, chosen_checkpoint: checkpoint, scope: {}, status: 'selected', created_at: 'now', visibility: 'revealed' };
const assignment: PairedAssignment = { scope: 'project-local', mode: 'paired', assignment_id: id, mapping_version: 1, version: 3,
  revealed: true, choice_label: a, choice_version: 2, labels: [a, b].map((label) => ({ label, content_url: `/api/reviews/blind/${id}/content/${label}` })), common_axes: axes, decision_record: decision };
const graph: GraphSpec = { version: GRAPH_VERSION, name: 'Evaluation', nodes: [
  { id: 'stack', type: 'checkpoint_index', params: { workflow_name: 'Training', keep: 'edit' }, position: { x: 0, y: 0 } },
  { id: 'sink', type: 'inference_demo', params: {}, position: { x: 1, y: 0 } },
], edges: [{ source: 'stack', source_port: 'checkpoints', target: 'sink', target_port: 'checkpoints' }] };
const trainingRun: RunRecord = { run_id: 'training-run', project_name: 'Training', workflow_name: 'Training', output_dir: '/project/output/train', status: 'completed', stage: 'completed', current_step: 4, total_steps: 4, latest_metrics: {} };
const evaluationRun: RunRecord = { ...trainingRun, run_id: 'evaluation-run', project_name: 'Evaluation', workflow_name: 'Evaluation' };
const artifact: RunArtifact = { artifact_id: 'indexed-artifact-4', kind: 'checkpoint', name: 'checkpoint-4', relative_path: 'checkpoint-4', path, size_bytes: 0, modified_at: 1, step: 4 };
const index = (artifacts: RunArtifact[]) => ({ version: 4, run_dir: '/project/output/train', artifacts });
const input = () => ({ assignment, graph, targetNodeId: 'stack', sinkNodeId: 'sink' });

beforeEach(() => {
  mocks.fetchJson.mockReset(); mocks.compile.mockReset(); mocks.get.mockReset();
  mocks.get.mockResolvedValue(assignment);
  mocks.fetchJson.mockImplementation(async (url: string) => url === '/api/runs' ? [trainingRun, evaluationRun] : index([artifact]));
  mocks.compile.mockImplementation(async (candidateGraph: GraphSpec) => ({ graph: candidateGraph, yaml: `eval:\n  adapter_path: ${path}\n` }));
});

describe('paired checkpoint preflight', () => {
  it('binds the training index identity rather than the evaluation run or opaque checkpoint identity', async () => {
    const result = await preflightPairedCheckpoint(input());
    expect(result.selection).toEqual({ selected_run_id: 'training-run', selected_checkpoint_id: 'indexed-artifact-4',
      selected_checkpoint_name: 'checkpoint-4', selected_checkpoint_path: path, selected_checkpoint_step: 4 });
    expect(result.graphJson).toBe(JSON.stringify(graph));
    expect(mocks.compile).toHaveBeenCalledOnce();
    const compiledInput = mocks.compile.mock.calls[0][0] as GraphSpec;
    expect(compiledInput.nodes[0].params.workflow_name).toBe('Training');
    expect(compiledInput.nodes[0].params.keep).toBe('edit');
    expect(mocks.compile.mock.calls[0][1]).toBe('sink');
    expect(mocks.get).toHaveBeenCalledTimes(2);
  });
  it('rejects a successful compile that falls back to another adapter path', async () => {
    mocks.compile.mockImplementation(async (candidateGraph: GraphSpec) => ({ graph: candidateGraph, yaml: 'eval:\n  adapter_path: /project/other\n' }));
    await expect(preflightPairedCheckpoint(input())).rejects.toThrow('different adapter path');
  });
  it('rejects a changed compiled graph binding', async () => {
    mocks.compile.mockImplementation(async (candidateGraph: GraphSpec) => ({
      graph: { ...candidateGraph, nodes: candidateGraph.nodes.map((node) => node.id === 'stack'
        ? { ...node, params: { ...node.params, selected_checkpoint_id: 'fallback' } } : node) },
      yaml: `eval:\n  adapter_path: ${path}\n`,
    }));
    await expect(preflightPairedCheckpoint(input())).rejects.toThrow('changed the requested indexed checkpoint');
  });
  it('refuses base, missing, ambiguous, and removed checkpoints', async () => {
    const base: PairedCheckpoint = { kind: 'base', identity: 'base', path: null, step: null, label: null };
    const baseAssignment = { ...assignment, decision_record: { ...decision, chosen_checkpoint: base } };
    await expect(preflightPairedCheckpoint({ ...input(), assignment: baseAssignment })).rejects.toThrow('base, not an adapter');
    mocks.fetchJson.mockImplementation(async (url: string) => url === '/api/runs' ? [trainingRun] : index([]));
    await expect(preflightPairedCheckpoint(input())).rejects.toThrow('not currently indexed');
    mocks.fetchJson.mockImplementation(async (url: string) => url === '/api/runs' ? [trainingRun] : index([artifact, { ...artifact, artifact_id: 'other-id' }]));
    await expect(preflightPairedCheckpoint(input())).rejects.toThrow('ambiguous');
    let reads = 0;
    mocks.fetchJson.mockImplementation(async (url: string) => url === '/api/runs' ? [trainingRun] : index(++reads === 1 ? [artifact] : []));
    await expect(preflightPairedCheckpoint(input())).rejects.toThrow('not currently indexed');
  });
  it('refuses a decision changed while compile was pending', async () => {
    mocks.get.mockResolvedValueOnce(assignment).mockResolvedValueOnce({ ...assignment, version: 4 });
    await expect(preflightPairedCheckpoint(input())).rejects.toThrow('decision changed');
  });
  it('requires unambiguous wiring and reads only an exact supported YAML scalar', () => {
    const ambiguous: GraphSpec = { ...graph, nodes: [...graph.nodes, { ...graph.nodes[0], id: 'other-stack' }],
      edges: [...graph.edges, { source: 'other-stack', source_port: 'checkpoints', target: 'sink', target_port: 'checkpoints' }] };
    expect(pairedTargetNodes(ambiguous, ambiguous.nodes[1])).toHaveLength(2);
    expect(pairedSinksForTarget(ambiguous, 'stack')).toHaveLength(0);
    expect(compiledEvalAdapter("eval:\n  adapter_path: '/project/a''b'\n")).toBe("/project/a'b");
    expect(compiledEvalAdapter('eval:\n  adapter_path: /project/a # comment\n')).toBeNull();
    expect(compiledEvalAdapter('eval:\n  adapter_path: /a\neval:\n  adapter_path: /b\n')).toBeNull();
  });
});
