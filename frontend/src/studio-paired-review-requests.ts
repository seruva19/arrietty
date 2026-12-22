import type { ReviewRef } from './studio-types';
import { ApiError, apiErrorFromPayload, type ApiErrorFields } from './studio-api-errors';

export type PairedCommonAxes = {
  prompt_id: string;
  seed: string;
  suite_id: string | null;
  suite_revision: string | null;
  source_case_id: string | null;
  source_case_revision: string | null;
  prompt_revision: string | null;
};

export type PairedCheckpoint = {
  kind: 'adapter' | 'base';
  identity: string | null;
  path: string | null;
  step: string | null;
  label: string | null;
};

export type PairedCandidate = {
  label: string;
  sample_ref: ReviewRef;
  workflow: string;
  checkpoint: PairedCheckpoint | null;
  recorded_conditions: Record<string, unknown>;
  generation_status: string;
};

export type PairedDecision = {
  kind: 'paired_review_decision';
  version: 1;
  decision_id: string;
  assignment_id: string;
  mapping_version: number;
  assignment_version: number;
  choice_label: string | null;
  common_axes: PairedCommonAxes;
  candidates: PairedCandidate[] | null;
  chosen_ref: ReviewRef | null;
  chosen_checkpoint: PairedCheckpoint | null;
  scope: Record<string, unknown>;
  status: 'selected' | 'cleared';
  created_at: string;
  visibility: 'blind' | 'revealed';
};

export type PairedLabel = { label: string; content_url: string };
export type PairedAssignment = {
  scope: 'project-local';
  mode: 'paired';
  assignment_id: string;
  mapping_version: number;
  version: number;
  revealed: boolean;
  choice_label: string | null;
  choice_version: number | null;
  labels: PairedLabel[];
  common_axes: PairedCommonAxes;
  decision_record: PairedDecision | null;
  mapping?: unknown;
  candidate_provenance?: unknown;
};
export type LatestPairedReview = {
  scope: 'project-local';
  workflow: string;
  latest_assignment: PairedAssignment | null;
  latest_decision: PairedDecision | null;
};

export class PairedReviewRequestError extends ApiError {
  constructor(
    status: number, message: string, readonly currentVersion: number | null,
    code = 'http_error', hint: string | null = null, fields: ApiErrorFields = {},
  ) {
    super(status, code, message, hint, fields);
    this.name = 'PairedReviewRequestError';
  }
}

const axisKeys = [
  'prompt_id', 'seed', 'suite_id', 'suite_revision', 'source_case_id',
  'source_case_revision', 'prompt_revision',
] as const;
const blindAssignmentKeys = new Set([
  'scope', 'mode', 'assignment_id', 'mapping_version', 'version', 'revealed',
  'choice_label', 'choice_version', 'labels', 'common_axes', 'decision_record',
]);
const blindDecisionKeys = new Set([
  'kind', 'version', 'decision_id', 'assignment_id', 'mapping_version',
  'assignment_version', 'choice_label', 'common_axes', 'candidates', 'chosen_ref',
  'chosen_checkpoint', 'scope', 'status', 'created_at', 'visibility',
]);
const blindScopeKeys = new Set([
  'kind', 'pairing_check', 'checkpoint_attestation', 'other_conditions',
  'source_provenance', 'model_provenance', 'quality',
]);

function object(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}
function assignmentId(value: unknown): value is string {
  return typeof value === 'string' && /^b-[0-9a-f]{32}$/.test(value);
}
function labelId(value: unknown): value is string {
  return typeof value === 'string' && /^l-[0-9a-f]{32}$/.test(value);
}
function decisionId(value: unknown): value is string {
  return typeof value === 'string' && /^d-[0-9a-f]{32}$/.test(value);
}
function integer(value: unknown, minimum: number): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= minimum;
}
function ref(value: unknown): value is ReviewRef {
  return object(value) && typeof value.run_id === 'string' && Boolean(value.run_id.trim()) &&
    typeof value.artifact_id === 'string' && Boolean(value.artifact_id.trim());
}
function checkpoint(value: unknown): value is PairedCheckpoint {
  return object(value) && (value.kind === 'adapter' || value.kind === 'base') &&
    ['identity', 'path', 'step', 'label'].every((key) => value[key] === null || typeof value[key] === 'string');
}
function candidate(value: unknown): value is PairedCandidate {
  return object(value) && labelId(value.label) && ref(value.sample_ref) &&
    typeof value.workflow === 'string' && Boolean(value.workflow.trim()) &&
    (value.checkpoint === null || checkpoint(value.checkpoint)) &&
    object(value.recorded_conditions) && typeof value.generation_status === 'string';
}
function validAxes(value: unknown): value is PairedCommonAxes {
  if (!object(value) || typeof value.prompt_id !== 'string' || !value.prompt_id ||
      typeof value.seed !== 'string' || !/^(?:0|-?[1-9][0-9]*)$/.test(value.seed)) return false;
  return axisKeys.slice(2).every((key) => value[key] === null || typeof value[key] === 'string');
}

function checkedDecision(value: unknown): PairedDecision | null {
  if (value === null) return null;
  if (!object(value) || value.kind !== 'paired_review_decision' || value.version !== 1 ||
      !decisionId(value.decision_id) || !assignmentId(value.assignment_id) || value.mapping_version !== 1 ||
      !integer(value.assignment_version, 1) || !validAxes(value.common_axes) || !object(value.scope) ||
      typeof value.created_at !== 'string' || !value.created_at ||
      (value.status !== 'selected' && value.status !== 'cleared') ||
      (value.visibility !== 'blind' && value.visibility !== 'revealed')) {
    throw new Error('Paired decision metadata is unavailable.');
  }
  if ((value.status === 'selected' && !labelId(value.choice_label)) ||
      (value.status === 'cleared' && value.choice_label !== null)) {
    throw new Error('Paired decision choice is unavailable.');
  }
  if (value.visibility === 'blind') {
    if (Object.keys(value).some((key) => !blindDecisionKeys.has(key)) ||
        Object.keys(value.scope).some((key) => !blindScopeKeys.has(key)) ||
        value.candidates !== null || value.chosen_ref !== null || value.chosen_checkpoint !== null) {
      throw new Error('Blind decision contained candidate metadata.');
    }
  } else {
    if (value.candidates !== null && (!Array.isArray(value.candidates) || value.candidates.length !== 2 ||
        !value.candidates.every(candidate) || value.candidates[0].label === value.candidates[1].label)) {
      throw new Error('Revealed candidate metadata is unavailable.');
    }
    if (value.chosen_ref !== null && !ref(value.chosen_ref)) throw new Error('Revealed sample reference is unavailable.');
    if (value.chosen_checkpoint !== null && !checkpoint(value.chosen_checkpoint)) throw new Error('Revealed checkpoint metadata is unavailable.');
    if (value.status === 'cleared' && (value.chosen_ref !== null || value.chosen_checkpoint !== null)) {
      throw new Error('Cleared decision contains a choice.');
    }
  }
  return value as unknown as PairedDecision;
}

function checkedAssignment(value: unknown): PairedAssignment {
  if (!object(value) || value.scope !== 'project-local' || value.mode !== 'paired' ||
      !assignmentId(value.assignment_id) || value.mapping_version !== 1 || !integer(value.version, 1) ||
      typeof value.revealed !== 'boolean' ||
      (value.choice_version !== null && !integer(value.choice_version, 1))) {
    throw new Error('Paired assignment metadata is unavailable.');
  }
  if (!validAxes(value.common_axes)) throw new Error('Paired prompt identity or exact seed is unavailable.');
  if (!Array.isArray(value.labels) || value.labels.length !== 2) throw new Error('Paired audio labels are unavailable.');
  const labels = new Set<string>();
  for (const item of value.labels) {
    if (!object(item) || Object.keys(item).some((key) => key !== 'label' && key !== 'content_url') ||
        !labelId(item.label) || labels.has(item.label) ||
        item.content_url !== `/api/reviews/blind/${value.assignment_id}/content/${item.label}`) {
      throw new Error('Paired audio labels are unavailable.');
    }
    labels.add(item.label);
  }
  if (value.choice_label !== null && (typeof value.choice_label !== 'string' || !labels.has(value.choice_label))) {
    throw new Error('Paired choice label is unavailable.');
  }
  if (!value.revealed && Object.keys(value).some((key) => !blindAssignmentKeys.has(key))) {
    throw new Error('Blind assignment contained candidate metadata.');
  }
  const decision = checkedDecision(value.decision_record);
  if ((!decision && (value.choice_label !== null || value.choice_version !== null)) || (decision && (
    decision.assignment_id !== value.assignment_id || decision.mapping_version !== value.mapping_version ||
    decision.assignment_version !== value.choice_version || decision.assignment_version > value.version ||
    decision.choice_label !== value.choice_label ||
    decision.visibility !== (value.revealed ? 'revealed' : 'blind') ||
    axisKeys.some((key) => decision.common_axes[key] !== (value.common_axes as PairedCommonAxes)[key])
  ))) throw new Error('Paired assignment and decision disagree.');
  return value as unknown as PairedAssignment;
}

async function request(path: string, method: 'GET' | 'POST', body?: unknown, signal?: AbortSignal): Promise<unknown> {
  const response = await fetch(path, {
    method, cache: 'no-store', headers: { 'Content-Type': 'application/json' },
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
    ...(signal ? { signal } : {}),
  });
  return readPairedReviewResponse(response);
}

export async function readPairedReviewResponse(response: Response): Promise<unknown> {
  let payload: unknown = null;
  try {
    const text = await response.text();
    payload = text ? JSON.parse(text) : null;
  } catch { payload = null; }
  if (!response.ok) {
    const error = apiErrorFromPayload(response.status, payload);
    const currentVersion = integer(error.current_version, 0) ? error.current_version : null;
    throw new PairedReviewRequestError(error.status, error.responseMessage, currentVersion, error.code, error.hint, error.fields);
  }
  if (payload === null) throw new Error('Review response was not valid JSON.');
  return payload;
}
function checkedId(value: string): string {
  if (!assignmentId(value)) throw new Error('Invalid paired assignment identity.');
  return value;
}
function checkedVersion(value: number): number {
  if (!integer(value, 1)) throw new Error('Invalid paired assignment version.');
  return value;
}

export async function createPairedReview(
  candidates: readonly [ReviewRef, ReviewRef],
  options: { assignmentId?: string; signal?: AbortSignal } = {},
): Promise<PairedAssignment> {
  if (candidates.length !== 2 || candidates.some((item) => !ref(item)) ||
      (candidates[0].run_id === candidates[1].run_id && candidates[0].artifact_id === candidates[1].artifact_id)) {
    throw new Error('Select two distinct run and artifact references.');
  }
  const identifier = options.assignmentId === undefined ? undefined : checkedId(options.assignmentId);
  const body = {
    candidates: candidates.map((item) => ({ run_id: item.run_id, artifact_id: item.artifact_id })),
    ...(identifier === undefined ? {} : { assignment_id: identifier }),
  };
  const result = checkedAssignment(await request('/api/reviews/paired', 'POST', body, options.signal));
  if (identifier !== undefined && result.assignment_id !== identifier) throw new Error('Paired assignment identity changed.');
  return result;
}

export async function latestPairedReview(workflow: string, signal?: AbortSignal): Promise<LatestPairedReview> {
  const value = await request('/api/reviews/paired/latest', 'POST', { workflow }, signal);
  if (!object(value) || value.scope !== 'project-local' || value.workflow !== workflow ||
      !('latest_assignment' in value) || !('latest_decision' in value)) {
    throw new Error('Paired review discovery is unavailable for this workflow.');
  }
  return {
    scope: 'project-local', workflow,
    latest_assignment: value.latest_assignment === null ? null : checkedAssignment(value.latest_assignment),
    latest_decision: checkedDecision(value.latest_decision),
  };
}

export async function getPairedReview(id: string, signal?: AbortSignal): Promise<PairedAssignment> {
  const checked = checkedId(id);
  const result = checkedAssignment(await request(`/api/reviews/blind/${encodeURIComponent(checked)}`, 'GET', undefined, signal));
  if (result.assignment_id !== checked) throw new Error('Paired assignment identity changed.');
  return result;
}

export async function decidePairedReview(
  id: string, label: string | null, expectedVersion: number, signal?: AbortSignal,
): Promise<PairedAssignment> {
  const checked = checkedId(id);
  if (label !== null && !labelId(label)) throw new Error('Invalid blind choice label.');
  const version = checkedVersion(expectedVersion);
  const result = checkedAssignment(await request(`/api/reviews/blind/${encodeURIComponent(checked)}/decision`, 'POST', {
    label, expected_version: version,
  }, signal));
  if (result.assignment_id !== checked || result.version !== version + 1 ||
      result.choice_version !== version + 1 || result.choice_label !== label || !result.decision_record) {
    throw new Error('The paired decision could not be confirmed; reload review.');
  }
  return result;
}

export async function revealPairedReview(id: string, expectedVersion: number, signal?: AbortSignal): Promise<PairedAssignment> {
  const checked = checkedId(id);
  const version = checkedVersion(expectedVersion);
  const result = checkedAssignment(await request(`/api/reviews/blind/${encodeURIComponent(checked)}/reveal`, 'POST', {
    expected_version: version,
  }, signal));
  if (result.assignment_id !== checked || result.version !== version + 1 || !result.revealed) {
    throw new Error('The paired reveal could not be confirmed; reload review.');
  }
  return result;
}

export type AudibleDeltaReport = {
  assignment_id: string;
  labels: string[];
  target_lufs: number;
  band_delta_db: { low: number; mid: number; high: number };
  max_abs_band_delta_db: number;
  spectral_centroid_delta_hz: number;
  stereo_width_delta: number;
  audible_pass: boolean;
  below_audible_threshold: boolean;
  warning: string | null;
};

export const TINDER_DEFECT_TAGS = [
  'metallic_vocal',
  'rhythm_drift',
  'overcompressed',
  'too_quiet',
] as const;

export type TinderDefectTag = typeof TINDER_DEFECT_TAGS[number];
export type TinderFeedbackAction = 'save' | 'online_flow_dpo' | 'anti_artifact_slider';

export type TinderFeedbackResponse = {
  saved: boolean;
  assignment_id: string;
  choice_label: string;
  defect_tags: TinderDefectTag[];
  action: TinderFeedbackAction;
  record_source: string;
  online_training_plan?: {
    status: string;
    method: string;
    steps: number;
    defect_tags: TinderDefectTag[];
    negative_prompts: string[];
  };
};

export async function getAudibleDelta(id: string, signal?: AbortSignal): Promise<AudibleDeltaReport | null> {
  const checked = checkedId(id);
  const response = await fetch(`/api/reviews/blind/${encodeURIComponent(checked)}/audible-delta`, {
    method: 'GET',
    signal,
  });
  if (!response.ok) return null;
  const payload = await response.json();
  if (!object(payload) || typeof payload.audible_pass !== 'boolean' || !object(payload.band_delta_db)) {
    return null;
  }
  return payload as AudibleDeltaReport;
}

export async function submitTinderFeedback(
  payload: {
    assignment_id: string;
    choice_label: string;
    defect_tags: TinderDefectTag[];
    action?: TinderFeedbackAction;
    steps?: number;
  },
  signal?: AbortSignal,
): Promise<TinderFeedbackResponse> {
  const checked = checkedId(payload.assignment_id);
  if (!labelId(payload.choice_label)) throw new Error('Invalid blind choice label.');
  const value = await request('/api/reviews/tinder-feedback', 'POST', {
    assignment_id: checked,
    choice_label: payload.choice_label,
    defect_tags: payload.defect_tags,
    action: payload.action ?? 'save',
    steps: payload.steps ?? 15,
  }, signal);
  if (!object(value) || value.saved !== true) {
    throw new Error('Tinder feedback could not be confirmed.');
  }
  return value as TinderFeedbackResponse;
}
