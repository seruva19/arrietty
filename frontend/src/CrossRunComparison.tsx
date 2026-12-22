import { useEffect, useRef, useState } from 'react';
import type { CatalogNodeType, FieldSpec, GraphNode } from './studio-types';
import { fetchJson } from './studio-utils';
import './CrossRunComparison.css';

type Props = {
  node: GraphNode;
  nodeType: CatalogNodeType;
  onParamChange: (nodeId: string, field: FieldSpec, value: unknown) => void;
};
type Run = { run_id: string; status?: string };
type Cell = { state: string; value?: unknown; points?: Array<{ value: number; event: unknown }>; items?: Array<{ sample_key: { artifact_id: string }; availability: string; sources: unknown[] }> };

function sampleContentUrl(runId: string, artifactId: string) {
  if ([runId, artifactId].some((id) => !id || id === "." || id === ".." || /[/\\]/.test(id))) return null;
  return `/api/runs/${encodeURIComponent(runId)}/artifacts/${encodeURIComponent(artifactId)}/content`;
}
type Report = {
  schema: string;
  run_ids: string[];
  runs: Array<{ run_ref: { run_id: string }; revision: number; evidence_signature: string; sources: Record<string, { state: string; sha256?: string }>; pagination: Record<string, { returned: number; total: number; truncated: boolean }>; configuration: unknown; lineage: Record<string, { state: string; fields: Array<{ path: string[]; value: Cell }> }>; diagnostics: unknown[] }>;
  metrics: { rows: Array<{ metric: string; step: number; runs: Record<string, Cell> }>; unplaced: unknown[]; diagnostics: unknown[]; note: string; coverage: unknown };
  samples: { rows: Array<{ key: { prompt: string; seed: number; step: number }; state: string; runs: Record<string, Cell> }>; unpaired: Array<{ run_id: string; sample_key: { artifact_id: string } | null; reason: string; sources: unknown[] }>; note: string };
  config_differences: Array<{ path: string[]; state: string; runs: Record<string, Cell> }>;
  notes: string[];
};
type Publication = { report_id: string; report_url: string; sha256: string; report: Report };
type Evidence = { schema: string; run_id: string; revision: number };

function selection(value: unknown): { ids: string[]; valid: boolean } {
  if (value === undefined || value === null) return { ids: [], valid: true };
  if (typeof value !== 'string') return { ids: [], valid: false };
  try {
    const parsed: unknown = JSON.parse(value);
    if (!Array.isArray(parsed) || parsed.length > 8 || !parsed.every((item) => typeof item === 'string' && item.length > 0) || new Set(parsed).size !== parsed.length) {
      return { ids: [], valid: false };
    }
    return { ids: parsed as string[], valid: true };
  } catch {
    return { ids: [], valid: false };
  }
}

function cellText(cell: Cell | undefined): string {
  if (!cell) return 'unknown';
  if (cell.state === 'recorded') return cell.value === null ? 'recorded null' : String(cell.value);
  if (cell.state === 'recorded_redacted') return 'recorded (redacted; see hash)';
  if (cell.state === 'duplicate' || cell.state === 'conflicting') return `${cell.state} (${cell.points?.length ?? 0} observations)`;
  return cell.state;
}

function numericCell(cell: Cell | undefined): number | null {
  if (!cell || cell.state !== 'recorded' || typeof cell.value !== 'number' || !Number.isFinite(cell.value)) {
    return null;
  }
  return cell.value;
}

type TelemetryPoint = { runId: string; step: number; x: number; y: number; vendi?: number | null };

function extractPairedTelemetry(
  rows: Report['metrics']['rows'],
  selected: string[],
  xMetric: string | readonly string[],
  yMetric: string | readonly string[],
  extraMetric?: string | readonly string[],
): TelemetryPoint[] {
  const xNames = typeof xMetric === 'string' ? [xMetric] : xMetric;
  const yNames = typeof yMetric === 'string' ? [yMetric] : yMetric;
  const extraNames = !extraMetric ? [] : (typeof extraMetric === 'string' ? [extraMetric] : extraMetric);
  const byRunStep = new Map<string, { runId: string; step: number; x?: number; y?: number; vendi?: number | null }>();
  for (const row of rows) {
    const isX = xNames.includes(row.metric);
    const isY = yNames.includes(row.metric);
    const isExtra = extraNames.includes(row.metric);
    if (!isX && !isY && !isExtra) continue;
    for (const runId of selected) {
      const val = numericCell(row.runs[runId]);
      if (val === null) continue;
      const key = `${runId}::${row.step}`;
      const entry = byRunStep.get(key) ?? { runId, step: row.step };
      if (isX) entry.x = val;
      if (isY) entry.y = val;
      if (isExtra) entry.vendi = val;
      byRunStep.set(key, entry);
    }
  }
  const points: TelemetryPoint[] = [];
  for (const item of byRunStep.values()) {
    if (typeof item.x === 'number' && typeof item.y === 'number') {
      points.push({ runId: item.runId, step: item.step, x: item.x, y: item.y, vendi: item.vendi ?? null });
    }
  }
  return points;
}

function TelemetryScatterChart({
  title,
  xLabel,
  yLabel,
  points,
}: {
  title: string;
  xLabel: string;
  yLabel: string;
  points: TelemetryPoint[];
}) {
  if (!points.length) return null;
  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  const minX = Math.min(0, ...xs);
  const maxX = Math.max(1, ...xs);
  const minY = Math.min(0, ...ys);
  const maxY = Math.max(1, ...ys);
  const spanX = Math.max(1e-6, maxX - minX);
  const spanY = Math.max(1e-6, maxY - minY);
  return (
    <figure className='telemetry-radar-chart' aria-label={title}>
      <figcaption><strong>{title}</strong> ({points.length} pts)</figcaption>
      <svg viewBox='0 0 240 120' width='240' height='120' role='img' aria-label={`${title} scatter plot`}>
        <line x1='28' y1='100' x2='228' y2='100' stroke='currentColor' strokeOpacity='0.4' />
        <line x1='28' y1='12' x2='28' y2='100' stroke='currentColor' strokeOpacity='0.4' />
        <text x='128' y='116' textAnchor='middle' fontSize='9' fill='currentColor'>{xLabel}</text>
        <text x='10' y='56' textAnchor='middle' fontSize='9' fill='currentColor' transform='rotate(-90 10 56)'>{yLabel}</text>
        {points.map((pt) => {
          const cx = 28 + ((pt.x - minX) / spanX) * 196;
          const cy = 96 - ((pt.y - minY) / spanY) * 80;
          return (
            <circle key={`${pt.runId}-${pt.step}`} cx={cx} cy={cy} r='4' fill='currentColor'>
              <title>{`${pt.runId} @ step ${pt.step}: ${xLabel}=${pt.x.toFixed(3)}, ${yLabel}=${pt.y.toFixed(3)}${pt.vendi != null ? `, Vendi=${pt.vendi.toFixed(2)}` : ''}`}</title>
            </circle>
          );
        })}
      </svg>
    </figure>
  );
}

function validPublication(value: Publication, ids: string[]): boolean {
  return Boolean(value && /^[0-9a-f]{64}$/.test(value.report_id) && value.sha256 === value.report_id &&
    value.report_url === `/api/run-comparisons/${value.report_id}/download` && value.report &&
    value.report.schema === 'arrietty-cross-run-comparison/1' && Array.isArray(value.report.run_ids) &&
    JSON.stringify(value.report.run_ids) === JSON.stringify(ids) && Array.isArray(value.report.runs) &&
    Array.isArray(value.report.metrics?.rows) && Array.isArray(value.report.metrics?.unplaced) &&
    Array.isArray(value.report.samples?.rows) && Array.isArray(value.report.samples?.unpaired) &&
    Array.isArray(value.report.config_differences));
}

export function CrossRunComparison({ node, nodeType, onParamChange }: Props) {
  const field = nodeType.fields?.find((item) => item.key === 'selected_run_ids' && item.kind === 'string');
  const parsed = selection(node.params.selected_run_ids);
  const selected = parsed.ids;
  const context = JSON.stringify([node.id, parsed.valid, selected]);
  const liveContext = useRef(context);
  liveContext.current = context;
  const mounted = useRef(false);
  const action = useRef<AbortController | null>(null);
  const [runs, setRuns] = useState<Run[]>([]);
  const [listError, setListError] = useState('');
  const [loadingRuns, setLoadingRuns] = useState(true);
  const [refresh, setRefresh] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [publication, setPublication] = useState<{ context: string; value: Publication } | null>(null);
  const current = publication?.context === context ? publication.value : null;

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; action.current?.abort(); action.current = null; };
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    setLoadingRuns(true);
    setListError('');
    fetchJson<Run[]>('/api/runs', { signal: controller.signal }).then((value) => {
      if (controller.signal.aborted) return;
      if (!Array.isArray(value) || !value.every((run) => run && typeof run.run_id === 'string')) {
        throw new Error('The server returned an invalid run list.');
      }
      const seen = new Set<string>();
      setRuns(value.filter((run) => { if (seen.has(run.run_id)) return false; seen.add(run.run_id); return true; }));
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setListError(reason instanceof Error ? reason.message : String(reason));
    }).finally(() => { if (!controller.signal.aborted) setLoadingRuns(false); });
    return () => controller.abort();
  }, [node.id, refresh]);

  useEffect(() => {
    action.current?.abort();
    action.current = null;
    setBusy(false);
    setError('');
    setPublication(null);
  }, [context]);

  function changeSelection(ids: string[]) {
    action.current?.abort();
    action.current = null;
    setBusy(false);
    setPublication(null);
    setError('');
    if (!field) { setError('The saved run selection field is unavailable.'); return; }
    try { onParamChange(node.id, field, JSON.stringify(ids)); }
    catch { setError('The run selection could not be saved in this node.'); }
  }

  function cancel() {
    action.current?.abort();
    action.current = null;
    setBusy(false);
    setError('Stopped waiting. A report already being saved by the server may still exist.');
  }

  const known = new Set(runs.map((run) => run.run_id));
  const unavailable = selected.filter((id) => !known.has(id));
  const canGenerate = parsed.valid && Boolean(field) && !loadingRuns && !listError && !busy && selected.length >= 2 && unavailable.length === 0;

  async function generate() {
    if (!canGenerate || action.current) return;
    const controller = new AbortController();
    const requestContext = context;
    const ids = [...selected];
    action.current = controller;
    setBusy(true);
    setError('');
    setPublication(null);
    const active = () => mounted.current && action.current === controller && !controller.signal.aborted && liveContext.current === requestContext;
    try {
      const revisions: Record<string, number> = {};
      for (const id of ids) {
        const evidence = await fetchJson<Evidence>(`/api/run-comparisons/evidence/${encodeURIComponent(id)}`, { signal: controller.signal });
        if (!active()) return;
        if (!evidence || evidence.schema !== 'arrietty-comparison-evidence/1' || evidence.run_id !== id || !Number.isInteger(evidence.revision) || evidence.revision < 1) {
          throw new Error('The server returned an invalid evidence revision.');
        }
        revisions[id] = evidence.revision;
      }
      const result = await fetchJson<Publication>('/api/run-comparisons', {
        method: 'POST', signal: controller.signal, body: JSON.stringify({ run_ids: ids, revisions }),
      });
      if (!active()) return;
      if (!validPublication(result, ids)) throw new Error('The server returned an invalid comparison report.');
      setPublication({ context: requestContext, value: result });
    } catch (reason) {
      if (active()) setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      if (action.current === controller) {
        action.current = null;
        if (mounted.current) setBusy(false);
      }
    }
  }

  return <section className='cross-run-comparison nodrag nopan nowheel' aria-label='Cross-run Comparison'>
    <strong>Compare saved runs</strong>
    <p>This observer selects managed run IDs; it has no trainer input or executed graph ports. Generating refreshes the existing metrics-lineage cache, then saves a separate report without changing source evidence or starting a job.</p>
    <p>Sample matching requires recorded prompt/text, seed and step on the same linked event. Prompts appear in the saved report.</p>
    <button type='button' className='drawer-btn' onClick={() => setRefresh((value) => value + 1)} disabled={loadingRuns}>Refresh run list</button>
    {loadingRuns ? <p role='status'>Loading managed runs…</p> : null}
    {listError ? <p role='alert'>{listError}</p> : null}
    {!parsed.valid ? <p role='alert'>The saved run selection is invalid. Clear it and select runs again.</p> : null}
    {!field ? <p role='alert'>The saved run selection field is unavailable.</p> : null}
    <fieldset>
      <legend>Saved runs (select 2–8)</legend>
      {runs.map((run) => <label key={run.run_id} className='cross-run-option'>
        <input type='checkbox' checked={selected.includes(run.run_id)} disabled={!parsed.valid || (!selected.includes(run.run_id) && selected.length >= 8)}
          onChange={(event) => changeSelection(event.target.checked ? [...selected, run.run_id] : selected.filter((id) => id !== run.run_id))} />
        <span>{run.run_id}{run.status ? ` (${run.status})` : ''}</span>
      </label>)}
      {unavailable.map((id) => <label key={id} className='cross-run-option'>
        <input type='checkbox' checked onChange={() => changeSelection(selected.filter((item) => item !== id))} />
        <span>{id} (unavailable; remove to continue)</span>
      </label>)}
      {!loadingRuns && !listError && runs.length === 0 ? <p>No managed runs are available.</p> : null}
      {!parsed.valid ? <button type='button' className='drawer-btn drawer-btn-subtle' onClick={() => changeSelection([])}>Clear invalid selection</button> : null}
    </fieldset>
    <button type='button' className='drawer-btn drawer-btn-primary' onClick={() => void generate()} disabled={!canGenerate}>{busy ? 'Generating…' : 'Generate comparison'}</button>
    {busy ? <button type='button' className='drawer-btn drawer-btn-subtle' onClick={cancel}>Cancel comparison</button> : null}
    {error ? <p role='alert'>{error}</p> : null}
    {current ? <div className='cross-run-results' aria-live='polite'>
      <p><a href={current.report_url} download>Download saved comparison report</a> · SHA-256: <code>{current.sha256}</code></p>
      {(() => {
        const memPoints = extractPairedTelemetry(
          current.report.metrics.rows,
          selected,
          ['style_fidelity'],
          ['memorization_score', 'track_memorization', 'max_memorization'],
          ['vendi_score'],
        );
        const vocalPoints = extractPairedTelemetry(
          current.report.metrics.rows,
          selected,
          ['whisper_wer'],
          ['f0_pitch_stability', 'f0_stability'],
        );
        if (!memPoints.length && !vocalPoints.length) return null;
        return (
          <section className='telemetry-radar-section' aria-label='Training telemetry radar'>
            <h4>Training telemetry radar</h4>
            <TelemetryScatterChart
              title='Style Fidelity vs Track Memorization'
              xLabel='Style Fidelity'
              yLabel='Memorization'
              points={memPoints}
            />
            <TelemetryScatterChart
              title='Whisper WER vs F0 Stability'
              xLabel='Whisper WER'
              yLabel='F0 Stability'
              points={vocalPoints}
            />
          </section>
        );
      })()}
      <h4>Metrics alignment</h4><p>{current.report.metrics.note} Units and objectives: unknown.</p>
      {current.report.metrics.rows.length ? <div className='cross-run-scroll'><table><thead><tr><th>Metric</th><th>Recorded step</th>{selected.map((id) => <th key={id}>{id}</th>)}</tr></thead><tbody>
        {current.report.metrics.rows.map((row) => <tr key={`${row.metric}-${row.step}`}><th>{row.metric}</th><td>{row.step}</td>{selected.map((id) => <td key={id}>
          {cellText(row.runs[id])}{row.runs[id]?.points?.length ? <details><summary>Observations and sources</summary><pre>{JSON.stringify(row.runs[id].points, null, 2)}</pre></details> : null}
        </td>)}</tr>)}
      </tbody></table></div> : <p>No metrics with recorded steps were returned.</p>}
      <details><summary>Unplaced metrics and duplicate diagnostics ({current.report.metrics.unplaced.length} unplaced)</summary><pre>{JSON.stringify({ unplaced: current.report.metrics.unplaced, diagnostics: current.report.metrics.diagnostics, coverage: current.report.metrics.coverage }, null, 2)}</pre></details>
      <h4>Sample lineage</h4><p>{current.report.samples.note}</p>
      {current.report.samples.rows.length ? <div className='cross-run-scroll'><table><thead><tr><th>Prompt/text</th><th>Seed</th><th>Step</th><th>Match</th>{selected.map((id) => <th key={id}>{id}</th>)}</tr></thead><tbody>
        {current.report.samples.rows.map((row, index) => <tr key={index}><td className='cross-run-prompt'>{row.key.prompt}</td><td>{row.key.seed}</td><td>{row.key.step}</td><td>{row.state}</td>{selected.map((id) => <td key={id}>
          {row.runs[id]?.state ?? 'unknown'}{row.runs[id]?.items?.map((item) => {
            const artifactId = item.sample_key.artifact_id;
            const url = item.availability === 'present' ? sampleContentUrl(id, artifactId) : null;
            return <div key={artifactId}>
              {url ? <a href={url} target="_blank" rel="noopener" aria-label={`Open sample ${artifactId} from ${id}`}>Open sample</a> : null}
              <details><summary>{artifactId} ({item.availability})</summary><pre>{JSON.stringify(item.sources, null, 2)}</pre></details>
            </div>;
          })}
        </td>)}</tr>)}
      </tbody></table></div> : <p>No samples with complete matching keys were returned.</p>}
      {current.report.samples.unpaired.length ? <ul aria-label='Unpaired samples'>{current.report.samples.unpaired.map((item, index) => <li key={index}>{item.run_id} · {item.sample_key?.artifact_id ?? 'unknown sample'} · {item.reason}<details><summary>Sources</summary><pre>{JSON.stringify(item.sources, null, 2)}</pre></details></li>)}</ul> : <p>No additional unpaired samples were returned.</p>}
      <h4>Configuration differences</h4>
      {current.report.config_differences.length ? <div className='cross-run-scroll'><table><thead><tr><th>Recorded key</th><th>Comparison</th>{selected.map((id) => <th key={id}>{id}</th>)}</tr></thead><tbody>
        {current.report.config_differences.map((row) => <tr key={JSON.stringify(row.path)}><th>{row.path.join('.')}</th><td>{row.state}</td>{selected.map((id) => <td key={id}>{cellText(row.runs[id])}<details><summary>Evidence</summary><pre>{JSON.stringify(row.runs[id], null, 2)}</pre></details></td>)}</tr>)}
      </tbody></table></div> : <p>No included differences were returned; missing or truncated evidence is not equality.</p>}
      <h4>Run and dataset / adapter / base lineage</h4>
      {current.report.runs.map((run) => <details key={run.run_ref.run_id} open><summary>{run.run_ref.run_id} · revision {run.revision}</summary>
        <p>Evidence signature: <code>{run.evidence_signature}</code></p>
        <p>Configuration: {JSON.stringify(run.configuration)}</p>
        {(['dataset', 'adapter', 'base'] as const).map((name) => <div key={name}><strong>{name}: {run.lineage[name]?.state ?? 'unknown'}</strong>
          <ul>{run.lineage[name]?.fields.map((entry) => <li key={JSON.stringify(entry.path)}>{entry.path.join('.')}: {cellText(entry.value)}</li>)}</ul></div>)}
        <details><summary>Source hashes, coverage and diagnostics</summary><pre>{JSON.stringify({ sources: run.sources, pagination: run.pagination, diagnostics: run.diagnostics }, null, 2)}</pre></details>
      </details>)}
      <ul>{current.report.notes.map((note) => <li key={note}>{note}</li>)}</ul>
    </div> : null}
  </section>;
}
