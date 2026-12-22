import { useEffect, useRef, useState } from 'react';
import { PairedAudioPlayers } from './PairedAudioPlayers';
import {
  chosenCheckpointPath, pairedSinksForTarget, pairedTargetNodes, preflightPairedCheckpoint,
  samePairedMapping, type PairedCommit,
} from './studio-paired-checkpoint';
import {
  createPairedReview, decidePairedReview, getAudibleDelta, getPairedReview, latestPairedReview,
  PairedReviewRequestError, readPairedReviewResponse, revealPairedReview, submitTinderFeedback,
  TINDER_DEFECT_TAGS, type AudibleDeltaReport, type LatestPairedReview, type PairedAssignment,
  type TinderDefectTag, type TinderFeedbackAction,
} from './studio-paired-review-requests';
import { workflowBinding } from './studio-review-bindings';
import type { BoundRunArtifact, GraphNode, GraphSpec } from './studio-types';

type Props = {
  workflow: string;
  graph: GraphSpec;
  selectedNode: GraphNode | null;
  samples: BoundRunArtifact[];
  samplesLoading: boolean;
  samplesError: string | null;
  onRefreshSamples: () => Promise<void>;
  tabId?: string | null;
  onCommit?: PairedCommit;
};
const audioExtensions = ['.wav', '.flac', '.mp3', '.ogg', '.m4a'];
const sampleKey = (sample: BoundRunArtifact) => JSON.stringify([sample.run_id, sample.artifact_id]);
const message = (reason: unknown) => reason instanceof Error ? reason.message : String(reason);

export function PairedReviewPanel(props: Props) {
  const [revision, setRevision] = useState(0);
  const [latest, setLatest] = useState<LatestPairedReview | null>(null);
  const [assignment, setAssignment] = useState<PairedAssignment | null>(null);
  const [mode, setMode] = useState<'setup' | 'listen'>('setup');
  const [first, setFirst] = useState('');
  const [second, setSecond] = useState('');
  const [targetId, setTargetId] = useState('');
  const [sinkId, setSinkId] = useState('');
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [needsReload, setNeedsReload] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [lufsMatch, setLufsMatch] = useState(false);
  const [audibleDelta, setAudibleDelta] = useState<AudibleDeltaReport | null>(null);
  const [defectTags, setDefectTags] = useState<TinderDefectTag[]>([]);
  const [tinderNotice, setTinderNotice] = useState<string | null>(null);
  const busyRef = useRef(false);
  const mounted = useRef(false);
  const serial = useRef(0);
  const active = useRef<AbortController | null>(null);

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; serial.current += 1; active.current?.abort(); };
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    active.current?.abort();
    active.current = controller;
    const token = ++serial.current;
    const current = () => mounted.current && !controller.signal.aborted && serial.current === token;
    busyRef.current = true;
    setBusy(true);
    setProblem(null);
    setNeedsReload(false);
    setNotice(null);
    void latestPairedReview(props.workflow, controller.signal).then((result) => {
      if (!current()) return;
      setLatest(result);
      setAssignment(result.latest_assignment);
      setMode(result.latest_assignment ? 'listen' : 'setup');
      setFirst(''); setSecond(''); setTargetId(''); setSinkId('');
    }).catch((reason) => {
      if (current()) { setProblem(`Review discovery failed. ${message(reason)}`); setNeedsReload(true); }
    }).finally(() => {
      if (current()) { busyRef.current = false; setBusy(false); active.current = null; }
    });
    return () => controller.abort();
  }, [props.workflow, revision]);

  useEffect(() => {
    const id = assignment?.assignment_id;
    setAudibleDelta(null);
    setDefectTags([]);
    setTinderNotice(null);
    if (!id) {
      return;
    }
    const controller = new AbortController();
    void getAudibleDelta(id, controller.signal)
      .then((report) => {
        if (!controller.signal.aborted && mounted.current) setAudibleDelta(report);
      })
      .catch(() => {
        if (!controller.signal.aborted && mounted.current) setAudibleDelta(null);
      });
    return () => controller.abort();
  }, [assignment?.assignment_id, assignment?.mapping_version]);

  const perform = async <T,>(
    work: (signal: AbortSignal) => Promise<T>,
    success: (value: T) => void,
    kind: 'create' | 'mutation' | 'preflight' | 'open',
  ) => {
    if (busyRef.current) return;
    busyRef.current = true;
    const controller = new AbortController();
    active.current = controller;
    const token = ++serial.current;
    const current = () => mounted.current && !controller.signal.aborted && serial.current === token;
    setBusy(true); setProblem(null); setNotice(null);
    try {
      const result = await work(controller.signal);
      if (current()) success(result);
    } catch (reason) {
      if (current()) {
        const conflict = reason instanceof PairedReviewRequestError && reason.status === 409;
        const uncertainCreate = kind === 'create' && !(reason instanceof PairedReviewRequestError && reason.status === 400);
        const reload = conflict || uncertainCreate || kind === 'mutation' || kind === 'open';
        setNeedsReload(reload);
        setProblem(conflict ? 'Review changed on the server. Reload review and retry.' :
          `${message(reason)}${reload ? ' Reload review before continuing.' : ''}`);
      }
    } finally {
      if (current()) { busyRef.current = false; setBusy(false); active.current = null; }
    }
  };

  const sampleMap = new Map<string, BoundRunArtifact>();
  for (const sample of props.samples) {
    if (sample.kind === 'sample' && sample.workflow_name === props.workflow && sample.run_id && sample.artifact_id &&
        audioExtensions.some((extension) => sample.name.toLowerCase().endsWith(extension))) {
      sampleMap.set(sampleKey(sample), sample);
    }
  }
  const samples = [...sampleMap.values()];
  const installAssignment = (next: PairedAssignment, decisionChanged: boolean) => {
    setAssignment(next);
    setMode('listen');
    setFirst(''); setSecond(''); setTargetId(''); setSinkId('');
    setLatest((previous) => previous ? {
      ...previous,
      latest_assignment: previous.latest_assignment?.assignment_id === next.assignment_id ? next : previous.latest_assignment,
      latest_decision: decisionChanged || previous.latest_decision?.assignment_id === next.assignment_id
        ? next.decision_record : previous.latest_decision,
    } : previous);
  };
  const create = () => {
    const left = sampleMap.get(first);
    const right = sampleMap.get(second);
    if (!left || !right || first === second) return;
    void perform((signal) => createPairedReview([
      { run_id: left.run_id, artifact_id: left.artifact_id },
      { run_id: right.run_id, artifact_id: right.artifact_id },
    ], { signal }), (next) => {
      setLatest((previous) => ({
        scope: 'project-local', workflow: props.workflow, latest_assignment: next,
        latest_decision: previous?.latest_decision || null,
      }));
      setAssignment(next); setMode('listen'); setFirst(''); setSecond(''); setTargetId(''); setSinkId('');
    }, 'create');
  };
  const decide = (label: string | null) => {
    if (!assignment) return;
    void perform(async (signal) => {
      const next = await decidePairedReview(assignment.assignment_id, label, assignment.version, signal);
      if (!samePairedMapping(assignment, next)) throw new Error('Blind label order changed; reload review.');
      return next;
    }, (next) => installAssignment(next, true), 'mutation');
  };
  const exportPreference = () => {
    if (!assignment?.revealed || !assignment.choice_label) return;
    void perform(async (signal) => {
      const response = await fetch('/api/reviews/export-preference', {
        method: 'POST', signal, headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ assignment_id: assignment.assignment_id, expected_version: assignment.version }),
      });
      if (!response.ok) await readPairedReviewResponse(response);
      return response.blob();
    }, (blob) => {
      const link = document.createElement('a');
      link.href = URL.createObjectURL(blob);
      link.download = 'preferences.jsonl';
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    }, 'preflight');
  };
  const reveal = () => {
    if (!assignment || assignment.revealed) return;
    void perform(async (signal) => {
      const next = await revealPairedReview(assignment.assignment_id, assignment.version, signal);
      if (!samePairedMapping(assignment, next)) throw new Error('Blind label order changed; reload review.');
      return next;
    }, (next) => installAssignment(next, false), 'mutation');
  };
  const open = (id: string) => void perform((signal) => getPairedReview(id, signal),
    (next) => installAssignment(next, false), 'open');

  const toggleDefectTag = (tag: TinderDefectTag) => {
    setDefectTags((current) => current.includes(tag) ? current.filter((item) => item !== tag) : [...current, tag]);
  };

  const sendTinderFeedback = (action: TinderFeedbackAction) => {
    if (!assignment?.choice_label) return;
    const choice = assignment.choice_label;
    void perform(
      (signal) => submitTinderFeedback({
        assignment_id: assignment.assignment_id,
        choice_label: choice,
        defect_tags: defectTags,
        action,
        steps: 15,
      }, signal),
      (result) => {
        if (result.online_training_plan) {
          setTinderNotice(
            `Planned ${result.online_training_plan.steps}-step ${result.online_training_plan.method} (${result.defect_tags.join(', ') || 'no defect tags'}).`,
          );
        } else {
          setTinderNotice(`Saved Tinder A/B feedback (${result.defect_tags.join(', ') || 'clean choice'}).`);
        }
      },
      'preflight',
    );
  };

  const targets = pairedTargetNodes(props.graph, props.selectedNode);
  const target = targets.find((node) => node.id === targetId) || null;
  const sinks = target ? pairedSinksForTarget(props.graph, target.id) : [];
  const sink = sinks.find((node) => node.id === sinkId) || null;
  let unavailable: string | null = null;
  if (assignment?.revealed) {
    try { chosenCheckpointPath(assignment); } catch (reason) { unavailable = message(reason); }
  }
  const useCheckpoint = () => {
    if (!assignment || !target || !sink || !props.tabId || !props.onCommit) return;
    const graph = JSON.parse(JSON.stringify(props.graph)) as GraphSpec;
    const tabId = props.tabId;
    const commit = props.onCommit;
    void perform((signal) => preflightPairedCheckpoint({
      assignment, graph, targetNodeId: target.id, sinkNodeId: sink.id, signal,
    }), (result) => {
      if (!commit({ ...result, tabId })) {
        throw new Error('The tab or graph changed during preflight; no selection was applied. Retry with the current graph.');
      }
      setNotice('Checkpoint applied in this tab. Unsaved: open Workflow settings → Save, then Workflow library → Saved to reopen it. The paired decision was saved separately.');
    }, 'preflight');
  };
  const choiceIndex = assignment?.labels.findIndex((item) => item.label === assignment.choice_label) ?? -1;
  const choiceName = choiceIndex === 0 ? 'A' : choiceIndex === 1 ? 'B' : null;
  const chosen = assignment?.decision_record?.chosen_checkpoint || null;

  return (
    <section className='runtime-subsection paired-review' aria-label='Paired review'>
      <div className='stack-toolbar'>
        <strong>Paired blind review</strong>
        <button type='button' className='text-button' disabled={busy} onClick={() => setRevision((value) => value + 1)}>Reload review</button>
      </div>
      <p className='review-hint'>The server checks recorded prompt and seed. Individual ratings and best sample remain in Activity.</p>
      {busy ? <p role='status'>Working…</p> : null}
      {problem ? <div className='review-error' role='alert'>{problem}</div> : null}
      {notice ? <p className='review-hint' role='status'>{notice}</p> : null}
      {mode === 'setup' ? <>
        <p className='review-hint'>Choose two indexed audio references. After creation, their order is hidden and the server assigns stable A/B labels.</p>
        {props.samplesError ? <div className='review-error'>{props.samplesError}</div> : null}
        <button type='button' className='text-button' disabled={props.samplesLoading} onClick={() => void props.onRefreshSamples()}>Refresh candidates</button>
        {!samples.length && !props.samplesLoading ? <p className='review-hint'>No indexed audio candidates are available in this workflow scope.</p> : null}
        <label className='drawer-field'><span>Candidate 1</span>
          <select aria-label='Candidate 1' value={first} onChange={(event) => setFirst(event.target.value)}>
            <option value=''>Select a run and artifact</option>
            {samples.map((sample) => <option key={sampleKey(sample)} value={sampleKey(sample)}>{sample.run_id} · {sample.artifact_id}</option>)}
          </select>
        </label>
        <label className='drawer-field'><span>Candidate 2</span>
          <select aria-label='Candidate 2' value={second} onChange={(event) => setSecond(event.target.value)}>
            <option value=''>Select a run and artifact</option>
            {samples.map((sample) => <option key={sampleKey(sample)} value={sampleKey(sample)}>{sample.run_id} · {sample.artifact_id}</option>)}
          </select>
        </label>
        <button type='button' className='drawer-btn drawer-btn-primary' onClick={create}
          disabled={busy || needsReload || props.samplesLoading || Boolean(props.samplesError) || !first || !second || first === second}>Create blind pair</button>
      </> : assignment ? <>
        <PairedAudioPlayers
          assignment={assignment}
          orderedLabels={[assignment.labels[0].label, assignment.labels[1].label]}
          onChoose={decide}
          disabled={busy || needsReload}
          lufsMatch={lufsMatch}
          onToggleLufsMatch={setLufsMatch}
          audibleDelta={audibleDelta}
        />
        <div className='runtime-subsection tinder-rl-controls' aria-label='Tinder RL feedback'>
          <strong>Tinder RL &amp; defect tags</strong>
          <div className='stack-toolbar' role='group' aria-label='Defect tags'>
            {TINDER_DEFECT_TAGS.map((tag) => {
              const active = defectTags.includes(tag);
              return (
                <button
                  key={tag}
                  type='button'
                  className='text-button'
                  aria-pressed={active}
                  disabled={busy || needsReload}
                  onClick={() => toggleDefectTag(tag)}
                >
                  {active ? `✓ ${tag}` : tag}
                </button>
              );
            })}
          </div>
          <div className='stack-toolbar'>
            <button
              type='button'
              className='text-button'
              disabled={busy || needsReload || !assignment.choice_label}
              onClick={() => sendTinderFeedback('save')}
            >
              Save Tinder feedback
            </button>
            <button
              type='button'
              className='drawer-btn'
              disabled={busy || needsReload || !assignment.choice_label}
              onClick={() => sendTinderFeedback('online_flow_dpo')}
            >
              15 шагов Online Flow-DPO
            </button>
            <button
              type='button'
              className='drawer-btn'
              disabled={busy || needsReload || !assignment.choice_label}
              onClick={() => sendTinderFeedback('anti_artifact_slider')}
            >
              15 шагов Anti-Artifact Slider
            </button>
          </div>
          {tinderNotice ? <p className='review-hint' role='status'>{tinderNotice}</p> : null}
        </div>
        <div className='stack-toolbar'>
          <button type='button' className='text-button' disabled={busy || needsReload || !assignment.choice_label} onClick={() => decide(null)}>Clear choice</button>
          {assignment.revealed && assignment.choice_label ?
            <button type='button' className='text-button' disabled={busy || needsReload} onClick={exportPreference}>Export preference JSONL</button> : null}
          {!assignment.revealed ? <button type='button' className='drawer-btn' disabled={busy || needsReload || !assignment.choice_label} onClick={reveal}>Reveal checkpoint</button> : null}
          <button type='button' className='text-button' disabled={busy || needsReload} onClick={() => {
            setAssignment(null); setMode('setup'); setFirst(''); setSecond(''); setNotice(null);
          }}>Start new pair</button>
        </div>
        {latest?.latest_decision && latest.latest_decision.assignment_id !== assignment.assignment_id ?
          <button type='button' className='text-button' disabled={busy || needsReload} onClick={() => open(latest.latest_decision!.assignment_id)}>Open latest decision</button> : null}
        {latest?.latest_assignment && latest.latest_assignment.assignment_id !== assignment.assignment_id ?
          <button type='button' className='text-button' disabled={busy || needsReload} onClick={() => open(latest.latest_assignment!.assignment_id)}>Open latest pair</button> : null}
        {assignment.revealed ? <section className='runtime-subsection'>
          <h3>Revealed checkpoint</h3>
          {chosen ? <>
            <p>Chosen {choiceName || 'sample'}: <strong data-testid='paired-choice-kind'>{chosen.kind}</strong></p>
            {chosen.path ? <p>Checkpoint path: <code data-testid='paired-choice-path'>{chosen.path}</code></p> : null}
            {chosen.label ? <p>Recorded label: {chosen.label}</p> : null}
            {chosen.step !== null ? <p>Recorded step: {chosen.step}</p> : null}
            {chosen.identity ? <p>Recorded identity: <code>{chosen.identity}</code></p> : null}
          </> : <p>Chosen checkpoint metadata is unavailable.</p>}
          <p className='review-hint'>Checkpoint provenance is recorded, not weight or quality attestation.</p>
          {unavailable ? <p className='review-error'>{unavailable}</p> : !props.tabId || !props.onCommit ?
            <p className='review-error'>Unavailable: an editor tab is required to apply this checkpoint.</p> : !targets.length ?
              <p className='review-error'>Unavailable: no applicable Checkpoint Stack is in this graph.</p> : <>
                <label className='drawer-field'><span>Checkpoint Stack target</span>
                  <select aria-label='Checkpoint Stack target' value={targetId} onChange={(event) => { setTargetId(event.target.value); setSinkId(''); setNotice(null); }}>
                    <option value=''>Select a target</option>
                    {targets.map((node) => <option key={node.id} value={node.id}>{node.id} · {workflowBinding(props.graph, node)}</option>)}
                  </select>
                </label>
                {target && !sinks.length ? <p className='review-error'>Unavailable: no unambiguous inference sink is wired to this stack.</p> : null}
                {target && sinks.length ? <label className='drawer-field'><span>Inference sink</span>
                  <select aria-label='Inference sink' value={sinkId} onChange={(event) => setSinkId(event.target.value)}>
                    <option value=''>Select a sink</option>
                    {sinks.map((node) => <option key={node.id} value={node.id}>{node.id} · {node.type}</option>)}
                  </select>
                </label> : null}
                <button type='button' className='drawer-btn' disabled={busy || needsReload || !target || !sink} onClick={useCheckpoint}>Use checkpoint</button>
              </>}
        </section> : null}
      </> : null}
    </section>
  );
}
