import { useEffect, useRef, useState } from 'react';
import type { CatalogNodeType, FieldSpec, GraphNode } from './studio-types';
import { fetchJson } from './studio-utils';
import './EvaluationCoverage.css';

type Props = { node: GraphNode; nodeType: CatalogNodeType; onParamChange: (id: string, field: FieldSpec, value: unknown) => void };
type Run = { run_id: string; status?: string };
type EvidenceItem = { execution_id: string; status: string; manifest_sha256: string | null; planned_cases: number | null };
type Evidence = { schema: string; run_id: string; evaluations: EvidenceItem[] };
type Params = { group_by: string[]; confidence_percent: number; resamples: number; seed: number; min_samples: number };
type Counts = Record<string, number>;
type Axis = { key: string; step?: number | null; counts: Counts };
type Score = { source: string; n: number; mean: number | null; status: string; interval: [number, number] | null };
type Report = {
  schema: string; source: { run_id: string; execution_id: string; manifest_sha256: string }; parameters: Params;
  coverage: { overall: Counts; prompts: Axis[]; seeds: Axis[]; checkpoints: Axis[] };
  ratings: { scheme: string; store_state: string; counts: Counts };
  groups: Array<{ key: Record<string, string | number | null>; coverage: Counts; ratings: Counts; scores: Score[] }>;
  unavailable: Array<{ case_id: string; prompt: string; seed: string; checkpoint: string; status: string; availability: string }>;
  notes: string[];
};
type Publication = { schema: string; report_id: string; sha256: string; report_url: string; report: Report };

const dimensions = ['prompt', 'seed', 'checkpoint'];
const names = ['selected_run_id', 'selected_execution_id', 'group_by', 'confidence_percent', 'resamples', 'seed', 'min_samples'];
const limits: Record<string, [number, number]> = { confidence_percent: [80, 99], resamples: [200, 2000], seed: [0, 4294967295], min_samples: [5, 100] };
const labels: Record<string, string> = { confidence_percent: 'Confidence (%)', resamples: 'Bootstrap resamples', seed: 'Bootstrap seed', min_samples: 'Minimum rated samples' };

function groups(value: unknown): string[] | null {
  if (typeof value !== 'string') return null;
  try {
    const parsed: unknown = JSON.parse(value);
    if (!Array.isArray(parsed) || parsed.length < 1 || parsed.length > 3 ||
        !parsed.every((item) => typeof item === 'string' && dimensions.includes(item)) || new Set(parsed).size !== parsed.length) return null;
    return dimensions.filter((item) => parsed.includes(item));
  } catch { return null; }
}

function validEvidence(value: Evidence, runId: string): boolean {
  return Boolean(value && value.schema === 'arrietty-evaluation-evidence/1' && value.run_id === runId &&
    Array.isArray(value.evaluations) && value.evaluations.every((item) => item && /^[0-9a-f]{32}$/.test(item.execution_id) &&
      typeof item.status === 'string' && (item.manifest_sha256 === null || /^[0-9a-f]{64}$/.test(item.manifest_sha256)) &&
      (item.planned_cases === null || (Number.isInteger(item.planned_cases) && item.planned_cases >= 0))) &&
    new Set(value.evaluations.map((item) => item.execution_id)).size === value.evaluations.length);
}

function validPublication(value: Publication, runId: string, executionId: string, digest: string, params: Params): boolean {
  const report = value?.report;
  return Boolean(value && value.schema === 'arrietty-evaluation-coverage-publication/1' && /^[0-9a-f]{64}$/.test(value.report_id) &&
    value.sha256 === value.report_id && value.report_url === `/api/evaluation-coverage/${value.report_id}/download` &&
    report?.schema === 'arrietty-evaluation-coverage/1' && report.source?.run_id === runId &&
    report.source.execution_id === executionId && report.source.manifest_sha256 === digest &&
    JSON.stringify(report.parameters?.group_by) === JSON.stringify(params.group_by) &&
    report.parameters.confidence_percent === params.confidence_percent && report.parameters.resamples === params.resamples &&
    report.parameters.seed === params.seed && report.parameters.min_samples === params.min_samples &&
    report.coverage?.overall && Array.isArray(report.coverage.prompts) && Array.isArray(report.coverage.seeds) &&
    Array.isArray(report.coverage.checkpoints) && report.ratings?.counts && Array.isArray(report.groups) &&
    report.groups.every((group) => group && group.key && group.coverage && Array.isArray(group.scores)) &&
    Array.isArray(report.unavailable) && Array.isArray(report.notes));
}

function AxisTable({ title, rows }: { title: string; rows: Axis[] }) {
  return <div><h4>{title}</h4><div className='evaluation-coverage-scroll' role='region' aria-label={`${title} table`} tabIndex={0}>
    <table><thead><tr><th>Identity</th><th>Planned</th><th>Generated at recording</th><th>Reused</th><th>Available now</th><th>Missing / missing now</th><th>Failed</th><th>Not attempted</th></tr></thead>
      <tbody>{rows.map((row) => <tr key={row.key}><th>{row.key}{row.step != null ? ` · step ${row.step}` : ''}</th>
        <td>{row.counts.planned}</td><td>{row.counts.generated}</td><td>{row.counts.reused}</td><td>{row.counts.available}</td>
        <td>{row.counts.missing} / {row.counts.missing_now}</td><td>{row.counts.failed}</td><td>{row.counts.not_attempted}</td></tr>)}</tbody></table>
  </div></div>;
}

export function EvaluationCoverage({ node, nodeType, onParamChange }: Props) {
  const field = (key: string) => nodeType.fields?.find((item) => item.key === key);
  const raw = (key: string) => node.params[key] ?? field(key)?.default;
  const allFields = names.every((name) => Boolean(field(name)));
  const runValue = raw('selected_run_id');
  const executionValue = raw('selected_execution_id');
  const runId = typeof runValue === 'string' ? runValue : '';
  const executionId = typeof executionValue === 'string' ? executionValue : '';
  const selectedGroups = groups(raw('group_by'));
  const numericValid = Object.entries(limits).every(([name, [min, max]]) => {
    const value = raw(name);
    return typeof value === 'number' && Number.isInteger(value) && value >= min && value <= max;
  });
  const params: Params | null = selectedGroups && numericValid ? {
    group_by: selectedGroups, confidence_percent: raw('confidence_percent') as number,
    resamples: raw('resamples') as number, seed: raw('seed') as number, min_samples: raw('min_samples') as number,
  } : null;
  const [runs, setRuns] = useState<Run[]>([]);
  const [loadingRuns, setLoadingRuns] = useState(true);
  const [listError, setListError] = useState('');
  const [evidence, setEvidence] = useState<{ runId: string; items: EvidenceItem[] } | null>(null);
  const [loadingEvidence, setLoadingEvidence] = useState(false);
  const [evidenceError, setEvidenceError] = useState('');
  const [refresh, setRefresh] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [publication, setPublication] = useState<{ context: string; value: Publication } | null>(null);
  const action = useRef<AbortController | null>(null);
  const mounted = useRef(false);
  const items = evidence?.runId === runId ? evidence.items : [];
  const selected = items.find((item) => item.execution_id === executionId);
  const context = JSON.stringify([node.id, runId, executionId, selected?.manifest_sha256 ?? null, params]);
  const liveContext = useRef(context);
  liveContext.current = context;
  const current = publication?.context === context ? publication.value : null;

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; action.current?.abort(); action.current = null; };
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    setLoadingRuns(true); setListError('');
    fetchJson<Run[]>('/api/runs', { signal: controller.signal }).then((value) => {
      if (controller.signal.aborted) return;
      if (!Array.isArray(value) || !value.every((run) => run && typeof run.run_id === 'string')) throw new Error('The server returned an invalid run list.');
      const seen = new Set<string>();
      setRuns(value.filter((run) => { if (seen.has(run.run_id)) return false; seen.add(run.run_id); return true; }));
    }).catch((reason: unknown) => { if (!controller.signal.aborted) setListError(reason instanceof Error ? reason.message : String(reason)); })
      .finally(() => { if (!controller.signal.aborted) setLoadingRuns(false); });
    return () => controller.abort();
  }, [node.id, refresh]);
  useEffect(() => {
    const controller = new AbortController();
    setEvidence(null); setEvidenceError('');
    if (!runId) { setLoadingEvidence(false); return () => controller.abort(); }
    setLoadingEvidence(true);
    fetchJson<Evidence>(`/api/evaluation-coverage/evidence/${encodeURIComponent(runId)}`, { signal: controller.signal }).then((value) => {
      if (controller.signal.aborted) return;
      if (!validEvidence(value, runId)) throw new Error('The server returned invalid evaluation evidence.');
      setEvidence({ runId, items: value.evaluations });
    }).catch((reason: unknown) => { if (!controller.signal.aborted) setEvidenceError(reason instanceof Error ? reason.message : String(reason)); })
      .finally(() => { if (!controller.signal.aborted) setLoadingEvidence(false); });
    return () => controller.abort();
  }, [runId, refresh]);
  useEffect(() => {
    action.current?.abort(); action.current = null; setBusy(false); setError(''); setPublication(null);
  }, [context]);

  function update(key: string, value: unknown) {
    const spec = field(key);
    if (!spec) { setError('A coverage node field is unavailable.'); return; }
    try { onParamChange(node.id, spec, value); }
    catch { setError('The coverage selection could not be saved.'); }
  }
  function cancel() {
    action.current?.abort(); action.current = null; setBusy(false);
    setError('Stopped waiting. A report already being saved by the server may still exist.');
  }
  const knownRun = runs.some((run) => run.run_id === runId);
  const canGenerate = allFields && Boolean(params) && Boolean(selected?.manifest_sha256) && knownRun &&
    !loadingRuns && !loadingEvidence && !listError && !evidenceError && !busy;
  async function generate() {
    if (!canGenerate || !params || !selected?.manifest_sha256 || action.current) return;
    const controller = new AbortController();
    const requestContext = context;
    const digest = selected.manifest_sha256;
    action.current = controller; setBusy(true); setError(''); setPublication(null);
    const active = () => mounted.current && action.current === controller && !controller.signal.aborted && liveContext.current === requestContext;
    try {
      const result = await fetchJson<Publication>('/api/evaluation-coverage', {
        method: 'POST', signal: controller.signal,
        body: JSON.stringify({ run_id: runId, execution_id: executionId, manifest_sha256: digest, params }),
      });
      if (!active()) return;
      if (!validPublication(result, runId, executionId, digest, params)) throw new Error('The server returned an invalid coverage report.');
      setPublication({ context: requestContext, value: result });
    } catch (reason) {
      if (active()) setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      if (action.current === controller) { action.current = null; if (mounted.current) setBusy(false); }
    }
  }

  return <section className='evaluation-coverage nodrag nopan nowheel' aria-label='Evaluation Coverage Report'>
    <strong>Evaluation coverage</strong>
    <p>Select a managed run and its recorded grid. This CPU-only observer does not start a job or change the manifest or ratings.</p>
    <p>Prompt and checkpoint identities are hashed; prompt text, paths and credentials are not copied. Scores never replace listening.</p>
    <button type='button' className='drawer-btn' onClick={() => setRefresh((value) => value + 1)} disabled={loadingRuns || loadingEvidence}>Refresh evidence</button>
    {loadingRuns ? <p role='status'>Loading managed runs…</p> : null}
    {listError ? <p role='alert'>{listError}</p> : null}
    {!allFields ? <p role='alert'>Coverage node fields are unavailable.</p> : null}
    <label>Managed run<select aria-label='Managed run' value={runId} onChange={(event) => { update('selected_run_id', event.target.value); update('selected_execution_id', ''); }}>
      <option value=''>Select a managed run</option>
      {runId && !knownRun ? <option value={runId}>{runId} (unavailable)</option> : null}
      {runs.map((run) => <option key={run.run_id} value={run.run_id}>{run.run_id}{run.status ? ` (${run.status})` : ''}</option>)}
    </select></label>
    {loadingEvidence ? <p role='status'>Loading evaluation evidence…</p> : null}
    {evidenceError ? <p role='alert'>{evidenceError}</p> : null}
    <label>Evaluation evidence<select aria-label='Evaluation evidence' value={executionId} disabled={!runId || loadingEvidence} onChange={(event) => update('selected_execution_id', event.target.value)}>
      <option value=''>Select an evaluation</option>
      {executionId && !selected ? <option value={executionId}>{executionId} (unavailable)</option> : null}
      {items.map((item) => <option key={item.execution_id} value={item.execution_id} disabled={!item.manifest_sha256}>
        {item.execution_id.slice(0, 12)} · {item.status} · {item.planned_cases ?? '?'} cases
      </option>)}
    </select></label>
    {runId && !loadingEvidence && !evidenceError && items.length === 0 ? <p>No managed evaluation-grid evidence was found for this run.</p> : null}
    <fieldset><legend>Group by</legend>
      {dimensions.map((dimension) => <label className='evaluation-coverage-option' key={dimension}>
        <input type='checkbox' checked={selectedGroups?.includes(dimension) ?? false} onChange={(event) => {
          const next = new Set(selectedGroups ?? []);
          if (event.target.checked) next.add(dimension); else next.delete(dimension);
          update('group_by', JSON.stringify(dimensions.filter((item) => next.has(item))));
        }} /> Group by {dimension}
      </label>)}
      <p>Variant and adapter strength are always separate; user and legacy ratings are never pooled.</p>
    </fieldset>
    {Object.entries(limits).map(([name, [min, max]]) => <label key={name}>{labels[name]}
      <input aria-label={labels[name]} type='number' min={min} max={max} step={1}
        value={typeof raw(name) === 'number' || typeof raw(name) === 'string' ? String(raw(name)) : ''}
        onChange={(event) => update(name, event.target.value === '' ? '' : Number(event.target.value))} />
    </label>)}
    {!params ? <p role='alert'>Choose at least one grouping dimension and valid integer aggregation parameters.</p> : null}
    <button type='button' className='drawer-btn drawer-btn-primary' onClick={() => void generate()} disabled={!canGenerate}>{busy ? 'Generating…' : 'Generate coverage report'}</button>
    {busy ? <button type='button' className='drawer-btn drawer-btn-subtle' onClick={cancel}>Cancel report</button> : null}
    {error ? <p role='alert'>{error}</p> : null}
    {current ? <div className='evaluation-coverage-results' aria-live='polite'>
      <p><a href={current.report_url} download>Download saved coverage report</a> · SHA-256: <code>{current.sha256}</code></p>
      <h4>Overall coverage</h4>
      <p>Planned: {current.report.coverage.overall.planned} · generated at recording: {current.report.coverage.overall.generated} · reused: {current.report.coverage.overall.reused} · available now: {current.report.coverage.overall.available}</p>
      <p>Missing: {current.report.coverage.overall.missing} · missing now: {current.report.coverage.overall.missing_now} · changed now: {current.report.coverage.overall.changed_now} · failed: {current.report.coverage.overall.failed} · cancelled: {current.report.coverage.overall.cancelled} · not attempted: {current.report.coverage.overall.not_attempted} · running: {current.report.coverage.overall.running} · invalidated: {current.report.coverage.overall.invalidated} · unverified: {current.report.coverage.overall.unverified}</p>
      <p>Ratings ({current.report.ratings.scheme}, store {current.report.ratings.store_state}): user {current.report.ratings.counts.rated_user}, legacy {current.report.ratings.counts.rated_legacy}, absent {current.report.ratings.counts.absent}, cleared {current.report.ratings.counts.cleared}, invalid {current.report.ratings.counts.invalid}.</p>
      <AxisTable title='Prompt coverage' rows={current.report.coverage.prompts} />
      <AxisTable title='Seed coverage' rows={current.report.coverage.seeds} />
      <AxisTable title='Checkpoint coverage' rows={current.report.coverage.checkpoints} />
      <h4>Deterministic group summaries</h4>
      <p>Percentile bootstrap, {current.report.parameters.confidence_percent}% confidence, {current.report.parameters.resamples} resamples, seed {current.report.parameters.seed}. Fewer than {current.report.parameters.min_samples} rated units is insufficient data.</p>
      <div className='evaluation-coverage-scroll' role='region' aria-label='Group summaries table' tabIndex={0}><table><thead><tr><th>Group</th><th>Rating source</th><th>Planned</th><th>Available</th><th>Rated</th><th>Mean</th><th>Interval / status</th></tr></thead><tbody>
        {current.report.groups.flatMap((group, index) => group.scores.map((score) => <tr key={`${index}-${score.source}`}>
          <th>{Object.entries(group.key).map(([key, value]) => `${key}: ${value ?? 'unknown'}`).join(' · ')}</th><td>{score.source}</td>
          <td>{group.coverage.planned}</td><td>{group.coverage.available}</td><td>{score.n}</td><td>{score.mean === null ? '—' : score.mean.toFixed(2)}</td>
          <td>{score.interval ? `${score.interval[0].toFixed(2)}–${score.interval[1].toFixed(2)}` : 'insufficient data'}</td>
        </tr>))}
      </tbody></table></div>
      <h4>Unavailable logical cases</h4>
      {current.report.unavailable.length ? <div className='evaluation-coverage-scroll' role='region' aria-label='Unavailable cases table' tabIndex={0}><table><thead><tr><th>Case</th><th>Prompt</th><th>Seed</th><th>Checkpoint</th><th>Recorded status</th><th>Current availability</th></tr></thead><tbody>
        {current.report.unavailable.map((item) => <tr key={item.case_id}><td>{item.case_id}</td><td>{item.prompt}</td><td>{item.seed}</td><td>{item.checkpoint}</td><td>{item.status}</td><td>{item.availability}</td></tr>)}
      </tbody></table></div> : <p>No unavailable logical cases were recorded.</p>}
      <ul>{current.report.notes.map((note) => <li key={note}>{note}</li>)}</ul>
    </div> : null}
  </section>;
}
