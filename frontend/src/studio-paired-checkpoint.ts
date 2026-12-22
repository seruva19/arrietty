import { upstreamSourceNodes, workflowBinding } from './studio-review-bindings';
import { getPairedReview, type PairedAssignment, type PairedCheckpoint } from './studio-paired-review-requests';
import { validateGraphRequest } from './studio-requests';
import type { ArtifactIndex, GraphNode, GraphSpec, RunArtifact, RunRecord } from './studio-types';
import { fetchJson } from './studio-utils';

export type CheckpointSelection = {
  selected_run_id: string;
  selected_checkpoint_id: string;
  selected_checkpoint_name: string;
  selected_checkpoint_path: string;
  selected_checkpoint_step: number | '';
};
export type PairedCommitRequest = {
  tabId: string;
  graphJson: string;
  targetNodeId: string;
  selection: CheckpointSelection;
};
export type PairedCommit = (request: PairedCommitRequest) => boolean;

export function patchCheckpoint(graph: GraphSpec, targetNodeId: string, selection: CheckpointSelection): GraphSpec {
  return {
    ...graph,
    nodes: graph.nodes.map((node) => node.id === targetNodeId
      ? { ...node, params: { ...node.params, ...selection } } : node),
  };
}

export function pairedTargetNodes(graph: GraphSpec, selectedNode: GraphNode | null): GraphNode[] {
  if (selectedNode?.type === 'checkpoint_index') {
    return graph.nodes.filter((node) => node.id === selectedNode.id && node.type === 'checkpoint_index');
  }
  if (selectedNode?.type.startsWith('inference_')) {
    return upstreamSourceNodes(graph, selectedNode.id, 'checkpoints', 'checkpoint_index');
  }
  // A target is still explicitly selected in the UI, even if this list has one entry.
  return graph.nodes.filter((node) => node.type === 'checkpoint_index');
}

export function pairedSinksForTarget(graph: GraphSpec, targetNodeId: string): GraphNode[] {
  return graph.nodes.filter((node) => {
    if (!node.type.startsWith('inference_')) return false;
    const upstream = upstreamSourceNodes(graph, node.id, 'checkpoints', 'checkpoint_index');
    return upstream.length === 1 && upstream[0].id === targetNodeId;
  });
}

function sameCheckpoint(left: PairedCheckpoint, right: PairedCheckpoint): boolean {
  return left.kind === right.kind && left.identity === right.identity && left.path === right.path &&
    left.step === right.step && left.label === right.label;
}

/** The opaque identity is provenance only; it is never used as an artifact ID. */
export function chosenCheckpointPath(assignment: PairedAssignment): string {
  const decision = assignment.decision_record;
  if (!assignment.revealed || !decision || decision.visibility !== 'revealed' ||
      decision.status !== 'selected' || !decision.choice_label) {
    throw new Error('Unavailable: reveal a selected paired decision first.');
  }
  const checkpoint = decision.chosen_checkpoint;
  if (!checkpoint) throw new Error('Unavailable: chosen checkpoint metadata is missing.');
  if (checkpoint.kind === 'base') throw new Error('Unavailable: the chosen sample is base, not an adapter checkpoint.');
  if (!checkpoint.path || !checkpoint.identity) throw new Error('Unavailable: adapter checkpoint path or identity is missing.');
  if (!decision.chosen_ref || !decision.candidates) throw new Error('Unavailable: chosen sample provenance is missing.');
  const matches = decision.candidates.filter((item) => item.label === decision.choice_label);
  const candidate = matches[0];
  if (matches.length !== 1 || !candidate.checkpoint || candidate.generation_status !== 'generated' ||
      candidate.sample_ref.run_id !== decision.chosen_ref.run_id ||
      candidate.sample_ref.artifact_id !== decision.chosen_ref.artifact_id ||
      !sameCheckpoint(candidate.checkpoint, checkpoint)) {
    throw new Error('Unavailable: chosen candidate and checkpoint provenance disagree.');
  }
  return checkpoint.path;
}

const axes = ['prompt_id', 'seed', 'suite_id', 'suite_revision', 'source_case_id', 'source_case_revision', 'prompt_revision'] as const;
export function samePairedMapping(first: PairedAssignment, next: PairedAssignment): boolean {
  return first.assignment_id === next.assignment_id && first.mapping_version === next.mapping_version &&
    first.labels.length === 2 && next.labels.length === 2 &&
    first.labels.every((item, index) => item.label === next.labels[index].label && item.content_url === next.labels[index].content_url) &&
    axes.every((key) => first.common_axes[key] === next.common_axes[key]);
}

function assertSameDecision(expected: PairedAssignment, current: PairedAssignment): void {
  if (!samePairedMapping(expected, current) || expected.version !== current.version ||
      expected.choice_label !== current.choice_label || !current.revealed ||
      expected.decision_record?.decision_id !== current.decision_record?.decision_id ||
      chosenCheckpointPath(expected) !== chosenCheckpointPath(current)) {
    throw new Error('The paired decision changed on the server. Reload review and retry.');
  }
  const left = expected.decision_record!;
  const right = current.decision_record!;
  if (!left.chosen_ref || !right.chosen_ref || !left.chosen_checkpoint || !right.chosen_checkpoint ||
      left.chosen_ref.run_id !== right.chosen_ref.run_id || left.chosen_ref.artifact_id !== right.chosen_ref.artifact_id ||
      !sameCheckpoint(left.chosen_checkpoint, right.chosen_checkpoint)) {
    throw new Error('The paired decision changed on the server. Reload review and retry.');
  }
}

function workflowOf(run: RunRecord): string {
  return String(run.workflow_name || run.project_name || '').trim();
}
function checkAbort(signal?: AbortSignal): void {
  if (signal?.aborted) throw new Error('Preflight cancelled.');
}

/** Refresh every run in the target binding, not just the evaluation sample run. */
export async function resolveIndexedCheckpoint(workflow: string, path: string, signal?: AbortSignal): Promise<CheckpointSelection> {
  const options = signal ? { signal } : undefined;
  const runs = await fetchJson<RunRecord[]>('/api/runs', options);
  checkAbort(signal);
  if (!Array.isArray(runs)) throw new Error('Unavailable: current project runs could not be read.');
  const matching = runs.filter((run) => workflowOf(run) === workflow);
  if (!matching.length) throw new Error('Unavailable: no current runs belong to the target workflow.');
  const ids = matching.map((run) => run.run_id);
  if (ids.some((id) => typeof id !== 'string' || !id) || new Set(ids).size !== ids.length) {
    throw new Error('Unavailable: target workflow run identities are ambiguous.');
  }
  const batches = await Promise.all(matching.map(async (run) => {
    const index = await fetchJson<ArtifactIndex>(`/api/runs/${encodeURIComponent(run.run_id)}/artifacts?refresh=true`, options);
    if (!index || !Array.isArray(index.artifacts)) throw new Error('Unavailable: a current artifact index could not be read.');
    return { run, index };
  }));
  checkAbort(signal);
  const matches: Array<{ run: RunRecord; index: ArtifactIndex; artifact: RunArtifact }> = [];
  for (const batch of batches) {
    for (const artifact of batch.index.artifacts) {
      if (artifact && ['checkpoint', 'adapter', 'weights'].includes(artifact.kind) &&
          artifact.name?.toLowerCase() !== 'trainer_state.pt' && artifact.path === path) {
        matches.push({ ...batch, artifact });
      }
    }
  }
  if (!matches.length) throw new Error('Unavailable: the checkpoint is not currently indexed in the target workflow or was removed.');
  if (matches.length !== 1) throw new Error('Unavailable: the checkpoint path is ambiguous in the target workflow indexes.');
  const { run, index, artifact } = matches[0];
  if (typeof artifact.artifact_id !== 'string' || !artifact.artifact_id ||
      typeof artifact.name !== 'string' || !artifact.name || typeof artifact.path !== 'string' || !artifact.path ||
      index.artifacts.filter((item) => item && item.artifact_id === artifact.artifact_id).length !== 1) {
    throw new Error('Unavailable: indexed checkpoint identity or name is missing or ambiguous.');
  }
  const step = artifact.step ?? artifact.epoch ?? '';
  if (step !== '' && (!Number.isSafeInteger(step) || step < 0)) {
    throw new Error('Unavailable: indexed checkpoint step is not an exact integer.');
  }
  return {
    selected_run_id: run.run_id,
    selected_checkpoint_id: artifact.artifact_id,
    selected_checkpoint_name: artifact.name,
    selected_checkpoint_path: artifact.path,
    selected_checkpoint_step: step,
  };
}

/** Read only the emitted eval.adapter_path scalar; unsupported YAML fails closed. */
export function compiledEvalAdapter(yaml: unknown): string | null {
  if (typeof yaml !== 'string') return null;
  const lines = yaml.split(/\r?\n/);
  const starts = lines.map((line, index) => /^eval:/.test(line) ? index : -1).filter((index) => index >= 0);
  if (starts.length !== 1 || !/^eval:\s*$/.test(lines[starts[0]])) return null;
  let end = starts[0] + 1;
  while (end < lines.length && (!lines[end].trim() || /^\s/.test(lines[end]) || /^#/.test(lines[end]))) end += 1;
  const fields = lines.slice(starts[0] + 1, end).filter((line) => /^ {2}adapter_path:(?:\s|$)/.test(line));
  if (fields.length !== 1) return null;
  const raw = fields[0].slice(fields[0].indexOf(':') + 1).trim();
  if (raw.startsWith("'")) {
    if (!/^'(?:[^']|'')*'$/.test(raw)) return null;
    return raw.slice(1, -1).replace(/''/g, "'");
  }
  if (raw.charCodeAt(0) === 34) {
    try { const value: unknown = JSON.parse(raw); return typeof value === 'string' ? value : null; } catch { return null; }
  }
  if (!/^(?:\/|[A-Za-z]:[\\/])/.test(raw) || /[#\x00-\x1f]|:\s/.test(raw)) return null;
  return raw;
}

export async function preflightPairedCheckpoint(input: {
  assignment: PairedAssignment;
  graph: GraphSpec;
  targetNodeId: string;
  sinkNodeId: string;
  signal?: AbortSignal;
}): Promise<PairedCommitRequest> {
  const { assignment, graph, targetNodeId, sinkNodeId, signal } = input;
  const path = chosenCheckpointPath(assignment);
  const targets = graph.nodes.filter((node) => node.id === targetNodeId && node.type === 'checkpoint_index');
  if (targets.length !== 1 || !pairedSinksForTarget(graph, targetNodeId).some((node) => node.id === sinkNodeId)) {
    throw new Error('Unavailable: select a Checkpoint Stack and an unambiguously connected inference sink.');
  }
  const workflow = workflowBinding(graph, targets[0]);
  const live = await getPairedReview(assignment.assignment_id, signal);
  assertSameDecision(assignment, live);
  const selected = await resolveIndexedCheckpoint(workflow, path, signal);
  const candidateGraph = patchCheckpoint(graph, targetNodeId, selected);
  const compiled = await validateGraphRequest(candidateGraph, sinkNodeId);
  checkAbort(signal);
  const compiledTargets = compiled.graph?.nodes?.filter((node) => node.id === targetNodeId && node.type === 'checkpoint_index') || [];
  const bound = compiledTargets[0];
  if (compiledTargets.length !== 1 || workflowBinding(compiled.graph, bound) !== workflow ||
      bound.params.selected_run_id !== selected.selected_run_id ||
      bound.params.selected_checkpoint_id !== selected.selected_checkpoint_id ||
      bound.params.selected_checkpoint_name !== selected.selected_checkpoint_name ||
      bound.params.selected_checkpoint_path !== selected.selected_checkpoint_path) {
    throw new Error('Unavailable: compile changed the requested indexed checkpoint binding.');
  }
  const compiledPath = compiledEvalAdapter(compiled.yaml);
  if (compiledPath === null) throw new Error('Unavailable: compiled eval.adapter_path could not be inspected.');
  if (compiledPath !== selected.selected_checkpoint_path) throw new Error('Unavailable: compile selected a different adapter path.');
  const refreshed = await resolveIndexedCheckpoint(workflow, path, signal);
  if (JSON.stringify(refreshed) !== JSON.stringify(selected)) {
    throw new Error('Unavailable: the indexed checkpoint changed during preflight.');
  }
  const finalDecision = await getPairedReview(assignment.assignment_id, signal);
  assertSameDecision(assignment, finalDecision);
  checkAbort(signal);
  return { tabId: '', graphJson: JSON.stringify(graph), targetNodeId, selection: selected };
}
