import { useEffect, useRef, useState } from 'react';
import type { BoundRunArtifact, GraphNode, ReviewRef } from './studio-types';
import { fetchJson } from './studio-utils';

type PackageResponse = {
  package?: { name?: string; artifact_id?: string; content_url?: string };
  source?: { ref?: ReviewRef };
  sample_refs?: ReviewRef[];
};

type Props = {
  checkpointNode?: GraphNode | null;
  sourceArtifact?: BoundRunArtifact;
  workflow: string;
  samples: BoundRunArtifact[];
  samplesLoading?: boolean;
  samplesError?: string | null;
};

export function AdapterPackagePanel({ checkpointNode, sourceArtifact, workflow, samples, samplesLoading = false, samplesError = null }: Props) {
  const runId = String(sourceArtifact?.run_id ?? checkpointNode?.params.selected_run_id ?? '').trim();
  const artifactId = String(sourceArtifact?.artifact_id ?? checkpointNode?.params.selected_checkpoint_id ?? '').trim();
  const checkpointName = String(sourceArtifact?.name ?? checkpointNode?.params.selected_checkpoint_name ?? '').trim() || 'Selected checkpoint';
  const context = JSON.stringify([workflow, checkpointNode?.id || null, runId, artifactId]);
  const [selection, setSelection] = useState<{ context: string; keys: string[] }>({ context, keys: [] });
  const [note, setNote] = useState<{ context: string; text: string }>({ context, text: '' });
  const [busy, setBusy] = useState(false);
  const pending = useRef(false);
  const [outcome, setOutcome] = useState<{ context: string; message: string; url?: string } | null>(null);

  useEffect(() => {
    setSelection({ context, keys: [] });
    setNote({ context, text: '' });
    setOutcome(null);
  }, [context]);

  const candidates = new Map<string, BoundRunArtifact>();
  samples.forEach((sample) => {
    if (sample.kind === 'sample' && sample.run_id && sample.artifact_id) {
      candidates.set(JSON.stringify([sample.run_id, sample.artifact_id]), sample);
    }
  });
  const selectedKeys = selection.context === context ? selection.keys : [];
  const selectedRefs = selectedKeys.flatMap((key) => {
    const sample = candidates.get(key);
    return sample ? [{ run_id: sample.run_id, artifact_id: sample.artifact_id }] : [];
  });
  const stale = selectedRefs.length !== selectedKeys.length;
  const currentNote = note.context === context ? note.text : '';
  const validRunSegment = runId !== '.' && runId !== '..';
  const ready = Boolean(runId && validRunSegment && artifactId && workflow.trim()) && !busy && !samplesLoading
    && !samplesError && !stale && selectedKeys.length <= 256;

  const createPackage = async () => {
    if (!ready || pending.current) return;
    pending.current = true;
    setBusy(true);
    setOutcome(null);
    const submittedRefs = selectedRefs;
    try {
      const response = await fetchJson(`/api/runs/${encodeURIComponent(runId)}/packages`, {
        method: 'POST',
        body: JSON.stringify({
          artifact_id: artifactId,
          package_name: `${checkpointName.slice(0, 100)}-adapter`,
          workflow,
          sample_refs: submittedRefs,
          license_note: currentNote,
        }),
      }) as PackageResponse;
      const returned = response.sample_refs;
      const packageArtifactId = response.package?.artifact_id;
      const url = response.package?.content_url;
      const expectedUrl = typeof packageArtifactId === 'string' && packageArtifactId.trim() !== ''
        && packageArtifactId !== '.' && packageArtifactId !== '..' && validRunSegment
        ? `/api/runs/${encodeURIComponent(runId)}/artifacts/${encodeURIComponent(packageArtifactId)}/content`
        : null;
      if (response.source?.ref?.run_id !== runId || response.source?.ref?.artifact_id !== artifactId
          || !Array.isArray(returned) || returned.length !== submittedRefs.length
          || !returned.every((ref, index) => ref?.run_id === submittedRefs[index].run_id
            && ref?.artifact_id === submittedRefs[index].artifact_id)
          || !expectedUrl || url !== expectedUrl) {
        throw new Error('Package response did not match the submitted selection.');
      }
      setOutcome({ context, message: `Package ${response.package?.name || ''} created with ${submittedRefs.length} selected samples.`, url: expectedUrl });
    } catch (reason) {
      setOutcome({ context, message: reason instanceof Error ? reason.message : String(reason) });
    } finally {
      pending.current = false;
      setBusy(false);
    }
  };

  return (
    <div className='package-panel'>
      <div className='runtime-callout'>
        <span>Selected checkpoint</span>
        <strong>{runId && artifactId ? checkpointName : 'No explicit checkpoint selected'}</strong>
        <small>Workflow {workflow} · run {runId || '—'} · artifact {artifactId || '—'}</small>
      </div>
      <p className='review-hint'>The selected checkpoint or weights, including the selected tree if applicable, is packaged with metadata and only the checked samples. Sample relationships to the checkpoint are not independently verified. Base-model content is not separately attested.</p>
      <section className='runtime-subsection package-samples'>
        <div className='stack-toolbar'><span>Samples</span><span>{selectedKeys.length} selected</span></div>
        {samplesLoading ? <p className='review-hint'>Syncing samples; packaging is disabled.</p> : null}
        {samplesError ? <p className='review-error'>Samples are unavailable; refresh before packaging.</p> : null}
        {!samplesLoading && !samplesError && candidates.size === 0 ? <p className='review-hint'>No samples available. An empty selection includes none.</p> : null}
        {[...candidates.entries()].map(([key, sample]) => (
          <label key={key} className='package-sample-option'>
            <input
              type='checkbox'
              checked={selectedKeys.includes(key)}
              disabled={busy || samplesLoading || Boolean(samplesError) || (!selectedKeys.includes(key) && selectedKeys.length >= 256)}
              onChange={() => {
                setSelection((previous) => {
                  const keys = previous.context === context ? previous.keys : [];
                  return { context, keys: keys.includes(key) ? keys.filter((item) => item !== key) : [...keys, key] };
                });
                setOutcome(null);
              }}
            />
            <span className='package-sample-text'>{sample.name} · run {sample.run_id} · artifact {sample.artifact_id}</span>
          </label>
        ))}
        {stale ? <p className='review-error'>A selected sample is no longer available. Clear the selection before packaging.</p> : null}
        {selectedKeys.length ? <button type='button' className='package-clear-selection' disabled={busy} onClick={() => setSelection({ context, keys: [] })}>Clear selection</button> : null}
      </section>
      <label className='package-license-note'>License note (optional; not a permission grant)
        <textarea value={currentNote} disabled={busy} maxLength={2048} onChange={(event) => {
          setNote({ context, text: event.target.value });
          setOutcome(null);
        }} />
      </label>
      <p className='review-hint'>Component terms may be unknown; the manifest records declarations separately. Do not include private paths in the note. Digests establish bytes, not quality or provenance.</p>
      <button type='button' className='drawer-btn drawer-btn-primary runtime-primary-action'
        disabled={!ready} onClick={() => void createPackage()}>{busy ? 'Packaging…' : 'Create adapter package'}</button>
      {outcome?.context === context ? <p className='review-hint package-outcome'>{outcome.message}{outcome.url ? <> <a href={outcome.url}>Download package</a></> : null}</p> : null}
    </div>
  );
}
