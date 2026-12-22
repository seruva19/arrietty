import { afterEach, describe, expect, it, vi } from 'vitest';
import type { ReviewRef } from './studio-types';
import {
  createPairedReview, decidePairedReview, latestPairedReview, revealPairedReview,
  type PairedAssignment, type PairedCandidate, type PairedCheckpoint, type PairedDecision,
} from './studio-paired-review-requests';

const id = `b-${'1'.repeat(32)}`;
const otherId = `b-${'2'.repeat(32)}`;
const a = `l-${'a'.repeat(32)}`;
const b = `l-${'b'.repeat(32)}`;
const axes = { prompt_id: 'same', seed: '9007199254740993', suite_id: 'suite', suite_revision: 'revision',
  source_case_id: 'same', source_case_revision: 'case-revision', prompt_revision: null };
const refA: ReviewRef = { run_id: 'private-run', artifact_id: 'private-sample-a' };
const refB: ReviewRef = { run_id: 'private-run', artifact_id: 'private-sample-b' };
const checkpoint: PairedCheckpoint = { kind: 'adapter', identity: 'declared-adapter', path: '/private/checkpoint', step: '4', label: 'epoch-4' };
const candidateA: PairedCandidate = { label: a, sample_ref: refA, workflow: 'Mix:rock', checkpoint, recorded_conditions: {}, generation_status: 'generated' };
const candidateB: PairedCandidate = { label: b, sample_ref: refB, workflow: 'Mix:rock', checkpoint, recorded_conditions: {}, generation_status: 'generated' };
function labels(assignment: string) { return [a, b].map((label) => ({ label, content_url: `/api/reviews/blind/${assignment}/content/${label}` })); }
function initial(assignment = id): PairedAssignment {
  return { scope: 'project-local', mode: 'paired', assignment_id: assignment, mapping_version: 1, version: 1,
    revealed: false, choice_label: null, choice_version: null, labels: labels(assignment), common_axes: axes, decision_record: null };
}
const blindDecision: PairedDecision = { kind: 'paired_review_decision', version: 1, decision_id: `d-${'3'.repeat(32)}`,
  assignment_id: id, mapping_version: 1, assignment_version: 2, choice_label: a, common_axes: axes,
  candidates: null, chosen_ref: null, chosen_checkpoint: null, scope: { kind: 'project-local' }, status: 'selected', created_at: 'now', visibility: 'blind' };
const chosen: PairedAssignment = { ...initial(), version: 2, choice_label: a, choice_version: 2, decision_record: blindDecision };
const fullDecision: PairedDecision = { ...blindDecision, visibility: 'revealed', candidates: [candidateA, candidateB],
  chosen_ref: refA, chosen_checkpoint: checkpoint, scope: { kind: 'project-local', workflows: ['Mix:rock'] } };
const revealed: PairedAssignment = { ...chosen, version: 3, revealed: true, decision_record: fullDecision,
  mapping: [{ label: a, ...refA }, { label: b, ...refB }], candidate_provenance: [candidateA, candidateB] };
function response(payload: unknown, status = 200): Response {
  return { ok: status >= 200 && status < 300, status, text: async () => JSON.stringify(payload) } as Response;
}
function install(payload: unknown) {
  const fetcher = vi.fn(async (_path: string, _options: RequestInit) => response(payload));
  vi.stubGlobal('fetch', fetcher);
  return fetcher;
}
afterEach(() => vi.unstubAllGlobals());

describe('paired review requests', () => {
  it('sends only explicit references and retains the exact server seed', async () => {
    const fetcher = install(initial());
    const result = await createPairedReview([refA, refB]);
    expect(fetcher.mock.calls[0][0]).toBe('/api/reviews/paired');
    expect(JSON.parse(String(fetcher.mock.calls[0][1].body))).toEqual({ candidates: [refA, refB] });
    expect(result.common_axes.seed).toBe('9007199254740993');
    expect(JSON.stringify(result)).not.toContain('private-run');
    expect(JSON.stringify(result)).not.toContain('/private/checkpoint');
  });
  it('confirms a decision and explicit reveal using server versions', async () => {
    const fetcher = install(null);
    fetcher.mockResolvedValueOnce(response(chosen)).mockResolvedValueOnce(response(revealed));
    const saved = await decidePairedReview(id, a, 1);
    expect(saved.decision_record?.chosen_checkpoint).toBeNull();
    expect(JSON.parse(String(fetcher.mock.calls[0][1].body))).toEqual({ label: a, expected_version: 1 });
    const opened = await revealPairedReview(id, 2);
    expect(opened.decision_record?.chosen_ref).toEqual(refA);
    expect(opened.decision_record?.chosen_checkpoint).toEqual(checkpoint);
    expect(JSON.parse(String(fetcher.mock.calls[1][1].body))).toEqual({ expected_version: 2 });
  });
  it('discovers an independent latest decision by workflow', async () => {
    const fetcher = install({ scope: 'project-local', workflow: 'Mix:rock', latest_assignment: initial(otherId), latest_decision: blindDecision });
    const latest = await latestPairedReview('Mix:rock');
    expect(JSON.parse(String(fetcher.mock.calls[0][1].body))).toEqual({ workflow: 'Mix:rock' });
    expect(latest.latest_assignment?.assignment_id).toBe(otherId);
    expect(latest.latest_decision?.assignment_id).toBe(id);
    expect(latest.latest_decision?.chosen_checkpoint).toBeNull();
  });
  it('retains conflict information and rejects an unconfirmed version', async () => {
    const fetcher = install(null);
    fetcher.mockResolvedValueOnce(response({ code: 'review.conflict', message: 'Review changed.', hint: 'Reload review.', current_version: 3, diagnostics: [{ code: 'stale' }] }, 409));
    fetcher.mockResolvedValueOnce(response(chosen));
    await expect(decidePairedReview(id, a, 1)).rejects.toMatchObject({
      name: 'PairedReviewRequestError', status: 409, code: 'review.conflict',
      message: 'Review changed. Hint: Reload review.', hint: 'Reload review.',
      currentVersion: 3, current_version: 3, diagnostics: [{ code: 'stale' }],
    });
    await expect(decidePairedReview(id, a, 2)).rejects.toThrow('could not be confirmed');
  });
  it('uses a safe HTTP fallback without losing request options', async () => {
    const fetcher = install(null);
    fetcher.mockResolvedValueOnce({ ok: false, status: 502, text: async () => '<html>private proxy output</html>' } as Response);
    const controller = new AbortController();
    await expect(createPairedReview([refA, refB], { signal: controller.signal })).rejects.toMatchObject({
      name: 'PairedReviewRequestError', status: 502, code: 'http_error',
      message: 'Request failed: 502', hint: null, currentVersion: null,
    });
    expect(fetcher.mock.calls[0][1]).toMatchObject({ method: 'POST', cache: 'no-store', signal: controller.signal });
  });
  it('rejects numeric seeds and unexpected blind metadata', async () => {
    const fetcher = install(null);
    fetcher.mockResolvedValueOnce(response({ ...initial(), common_axes: { ...axes, seed: 9007199254740993 } }));
    fetcher.mockResolvedValueOnce(response({ ...initial(), mapping: [{ label: a, ...refA }] }));
    await expect(createPairedReview([refA, refB])).rejects.toThrow('exact seed');
    await expect(createPairedReview([refA, refB])).rejects.toThrow('candidate metadata');
  });
  it('retains a revealed base choice without manufacturing an adapter', async () => {
    const base: PairedCheckpoint = { kind: 'base', identity: 'declared-base', path: null, step: null, label: null };
    const baseCandidate = { ...candidateA, checkpoint: base };
    const baseDecision: PairedDecision = { ...fullDecision, candidates: [baseCandidate, candidateB], chosen_checkpoint: base };
    const fetcher = install(null);
    fetcher.mockResolvedValueOnce(response({ ...revealed, decision_record: baseDecision }));
    expect((await revealPairedReview(id, 2)).decision_record?.chosen_checkpoint).toEqual(base);
  });
});
