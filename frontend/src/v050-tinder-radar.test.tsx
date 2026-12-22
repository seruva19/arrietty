import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { CrossRunComparison } from './CrossRunComparison';
import { PairedAudioPlayers } from './PairedAudioPlayers';
import { PairedReviewPanel } from './PairedReviewPanel';
import { StudioRightDrawer } from './StudioRightDrawer';
import { WorkspaceControlPanel } from './WorkspaceControlPanel';
import type { AudibleDeltaReport, PairedAssignment } from './studio-paired-review-requests';
import type { CatalogNodeType, GraphCatalog, GraphNode, GraphSpec } from './studio-types';

vi.mock('./studio-utils', async (importOriginal) => {
  const actual = await importOriginal<typeof import('./studio-utils')>();
  return {
    ...actual,
    fetchJson: vi.fn(),
  };
});

import { fetchJson } from './studio-utils';

const id = `b-${'a'.repeat(32)}`;
const labelA = `l-${'1'.repeat(32)}`;
const labelB = `l-${'2'.repeat(32)}`;
const axes = {
  prompt_id: 'rock-ballad',
  seed: '12345',
  suite_id: null,
  suite_revision: null,
  source_case_id: null,
  source_case_revision: null,
  prompt_revision: null,
};
const blindDecision = {
  kind: 'paired_review_decision' as const,
  version: 1 as const,
  decision_id: `d-${'9'.repeat(32)}`,
  assignment_id: id,
  mapping_version: 1,
  assignment_version: 2,
  choice_label: labelA,
  common_axes: axes,
  candidates: null,
  chosen_ref: null,
  chosen_checkpoint: null,
  scope: { kind: 'paired_review_scope' },
  status: 'selected' as const,
  created_at: '2026-12-19T20:00:00Z',
  visibility: 'blind' as const,
};
const baseAssignment: PairedAssignment = {
  scope: 'project-local',
  mode: 'paired',
  assignment_id: id,
  mapping_version: 1,
  version: 2,
  revealed: false,
  choice_label: labelA,
  choice_version: 2,
  common_axes: axes,
  decision_record: blindDecision,
  labels: [
    { label: labelA, content_url: `/api/reviews/blind/${id}/content/${labelA}` },
    { label: labelB, content_url: `/api/reviews/blind/${id}/content/${labelB}` },
  ],
};

const passDelta: AudibleDeltaReport = {
  assignment_id: id,
  labels: [labelA, labelB],
  target_lufs: -18.0,
  band_delta_db: { low: 0.4, mid: 0.9, high: 3.1 },
  max_abs_band_delta_db: 3.1,
  spectral_centroid_delta_hz: 640.0,
  stereo_width_delta: 0.08,
  audible_pass: true,
  below_audible_threshold: false,
  warning: null,
};

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.mocked(fetchJson).mockReset();
});

describe('v0.5.0 Studio Tinder RL, LUFS & Telemetry Radar', () => {
  it('toggles LUFS -18 playback URLs and renders Audible Delta PASS / BELOW THRESHOLD badges', () => {
    const onToggle = vi.fn();
    const { container, rerender } = render(
      <PairedAudioPlayers
        assignment={baseAssignment}
        orderedLabels={[labelA, labelB]}
        onChoose={vi.fn()}
        lufsMatch={false}
        onToggleLufsMatch={onToggle}
        audibleDelta={passDelta}
      />,
    );
    expect(screen.getByTestId('audible-delta-badge').textContent).toContain('Audible Delta PASS');
    expect(container.querySelectorAll('audio')[0].getAttribute('src')).toBe(`/api/reviews/blind/${id}/content/${labelA}`);
    fireEvent.click(screen.getByRole('button', { name: 'LUFS -18 OFF' }));
    expect(onToggle).toHaveBeenCalledWith(true);

    rerender(
      <PairedAudioPlayers
        assignment={baseAssignment}
        orderedLabels={[labelA, labelB]}
        onChoose={vi.fn()}
        lufsMatch={true}
        onToggleLufsMatch={onToggle}
        audibleDelta={{ ...passDelta, audible_pass: false, below_audible_threshold: true, max_abs_band_delta_db: 0.4 }}
      />,
    );
    expect(screen.getByTestId('audible-delta-badge').textContent).toContain('Audible Delta BELOW THRESHOLD');
    expect(container.querySelectorAll('audio')[0].getAttribute('src')).toBe(`/api/reviews/blind/${id}/content/${labelA}?lufs=1`);
  });

  it('submits Tinder defect tags and queues 15-step Online Flow-DPO / Anti-Artifact Slider', async () => {
    const posted: unknown[] = [];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === '/api/reviews/paired/latest') {
        return new Response(JSON.stringify({
          scope: 'project-local',
          workflow: 'wf-v050',
          latest_assignment: baseAssignment,
          latest_decision: null,
        }), { status: 200, headers: { 'Content-Type': 'application/json' } });
      }
      if (url.endsWith('/audible-delta')) {
        return new Response(JSON.stringify(passDelta), { status: 200, headers: { 'Content-Type': 'application/json' } });
      }
      if (url === '/api/reviews/tinder-feedback') {
        const body = JSON.parse(String(init?.body ?? '{}'));
        posted.push(body);
        return new Response(JSON.stringify({
          saved: true,
          assignment_id: id,
          choice_label: labelA,
          defect_tags: body.defect_tags,
          action: body.action,
          record_source: 'reviews',
          online_training_plan: {
            status: 'planned',
            method: body.action,
            steps: body.steps,
            defect_tags: body.defect_tags,
            negative_prompts: ['metallic vocal artifacts'],
          },
        }), { status: 200, headers: { 'Content-Type': 'application/json' } });
      }
      return new Response('{}', { status: 404 });
    }));

    const graph: GraphSpec = { version: 1, name: 'wf-v050', nodes: [], edges: [] };
    render(
      <PairedReviewPanel
        workflow='wf-v050'
        graph={graph}
        selectedNode={null}
        samples={[]}
        samplesLoading={false}
        samplesError={null}
        onRefreshSamples={async () => {}}
      />,
    );

    await screen.findByTestId('audible-delta-badge');
    fireEvent.click(screen.getByRole('button', { name: 'metallic_vocal' }));
    fireEvent.click(screen.getByRole('button', { name: '15 шагов Online Flow-DPO' }));
    await waitFor(() => expect(posted).toHaveLength(1));
    expect(posted[0]).toEqual({
      assignment_id: id,
      choice_label: labelA,
      defect_tags: ['metallic_vocal'],
      action: 'online_flow_dpo',
      steps: 15,
    });
    expect(await screen.findByText(/Planned 15-step online_flow_dpo/)).toBeTruthy();
  });

  it('clears stale defect tags, notice, and audible delta when switching assignments', async () => {
    const id2 = `b-${'b'.repeat(32)}`;
    const assignment2: PairedAssignment = {
      ...baseAssignment,
      assignment_id: id2,
      decision_record: { ...blindDecision, assignment_id: id2 },
      labels: [
        { label: labelA, content_url: `/api/reviews/blind/${id2}/content/${labelA}` },
        { label: labelB, content_url: `/api/reviews/blind/${id2}/content/${labelB}` },
      ],
    };
    let resolveDelta2: ((r: Response) => void) | null = null;
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === '/api/reviews/paired/latest') {
        return new Response(JSON.stringify({
          scope: 'project-local',
          workflow: 'wf-v050',
          latest_assignment: baseAssignment,
          latest_decision: { ...blindDecision, assignment_id: id2 },
        }), { status: 200, headers: { 'Content-Type': 'application/json' } });
      }
      if (url === `/api/reviews/blind/${id2}` || url === `/api/reviews/paired/${id2}`) {
        return new Response(JSON.stringify(assignment2), { status: 200, headers: { 'Content-Type': 'application/json' } });
      }
      if (url === `/api/reviews/blind/${id}/audible-delta`) {
        return new Response(JSON.stringify(passDelta), { status: 200, headers: { 'Content-Type': 'application/json' } });
      }
      if (url === `/api/reviews/blind/${id2}/audible-delta`) {
        return await new Promise<Response>((resolve) => { resolveDelta2 = resolve; });
      }
      if (url === '/api/reviews/tinder-feedback') {
        return new Response(JSON.stringify({
          saved: true, assignment_id: id, choice_label: labelA, defect_tags: ['metallic_vocal'], action: 'save', record_source: 'reviews',
        }), { status: 200, headers: { 'Content-Type': 'application/json' } });
      }
      return new Response('{}', { status: 404 });
    }));

    const graph: GraphSpec = { version: 1, name: 'wf-v050', nodes: [], edges: [] };
    render(
      <PairedReviewPanel
        workflow='wf-v050'
        graph={graph}
        selectedNode={null}
        samples={[]}
        samplesLoading={false}
        samplesError={null}
        onRefreshSamples={async () => {}}
      />,
    );
    await screen.findByTestId('audible-delta-badge');
    fireEvent.click(screen.getByRole('button', { name: 'metallic_vocal' }));
    fireEvent.click(screen.getByRole('button', { name: 'Save Tinder feedback' }));
    expect(await screen.findByText(/Saved Tinder A\/B feedback/)).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Open latest decision' }));
    await waitFor(() => {
      expect(screen.queryByTestId('audible-delta-badge')).toBeNull();
      expect(screen.queryByText(/Saved Tinder A\/B feedback/)).toBeNull();
      expect(screen.getByRole('button', { name: 'metallic_vocal' }).getAttribute('aria-pressed')).toBe('false');
    });
    if (resolveDelta2) {
      (resolveDelta2 as (r: Response) => void)(new Response(JSON.stringify({ ...passDelta, assignment_id: id2 }), { status: 200 }));
    }
  });

  it('renders Memorization/Vendi and Whisper WER/F0 radar charts in CrossRunComparison', async () => {
    const hash = 'a'.repeat(64);
    vi.mocked(fetchJson).mockImplementation(async (url: string) => {
      if (url === '/api/runs') {
        return [{ run_id: 'run-1', status: 'completed' }, { run_id: 'run-2', status: 'completed' }];
      }
      if (url.startsWith('/api/run-comparisons/evidence/')) {
        const runId = decodeURIComponent(url.split('/').pop() ?? '');
        return { schema: 'arrietty-comparison-evidence/1', run_id: runId, revision: 1 };
      }
      if (url === '/api/run-comparisons') {
        return {
          report_id: hash,
          sha256: hash,
          report_url: `/api/run-comparisons/${hash}/download`,
          report: {
            schema: 'arrietty-cross-run-comparison/1',
            run_ids: ['run-1', 'run-2'],
            runs: [],
            metrics: {
              rows: [
                { metric: 'style_fidelity', step: 100, runs: { 'run-1': { state: 'recorded', value: 0.78 }, 'run-2': { state: 'recorded', value: 0.85 } } },
                { metric: 'memorization_score', step: 100, runs: { 'run-1': { state: 'recorded', value: 0.42 }, 'run-2': { state: 'recorded', value: 0.51 } } },
                { metric: 'vendi_score', step: 100, runs: { 'run-1': { state: 'recorded', value: 5.4 }, 'run-2': { state: 'recorded', value: 4.9 } } },
                { metric: 'whisper_wer', step: 100, runs: { 'run-1': { state: 'recorded', value: 0.14 }, 'run-2': { state: 'recorded', value: 0.09 } } },
                { metric: 'f0_pitch_stability', step: 100, runs: { 'run-1': { state: 'recorded', value: 0.88 }, 'run-2': { state: 'recorded', value: 0.93 } } },
              ],
              unplaced: [],
              diagnostics: [],
              note: 'Aligned metrics.',
              coverage: {},
            },
            samples: { rows: [], unpaired: [], note: 'No samples.' },
            config_differences: [],
            notes: [],
          },
        };
      }
      throw new Error(`Unexpected URL ${url}`);
    });

    const node: GraphNode = {
      id: 'cmp-1',
      type: 'cross_run_comparison',
      position: { x: 0, y: 0 },
      params: { selected_run_ids: JSON.stringify(['run-1', 'run-2']) },
    };
    const nodeType: CatalogNodeType = {
      type: 'cross_run_comparison',
      title: 'Cross-run Comparison',
      category: 'Observe',
      fields: [{ key: 'selected_run_ids', label: 'Selected runs', kind: 'string', default: '' }],
    };

    render(<CrossRunComparison node={node} nodeType={nodeType} onParamChange={vi.fn()} />);
    const btn = await screen.findByRole('button', { name: 'Generate comparison' });
    await waitFor(() => expect((btn as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(btn);
    expect(await screen.findByLabelText('Training telemetry radar')).toBeTruthy();
    expect(screen.getByLabelText('Style Fidelity vs Track Memorization scatter plot')).toBeTruthy();
    expect(screen.getByLabelText('Whisper WER vs F0 Stability scatter plot')).toBeTruthy();
  });

  it('triggers Auto-Fit под мою GPU and applies returned VRAM profile to model_optimization node', async () => {
    vi.mocked(fetchJson).mockImplementation(async (url: string, init?: RequestInit) => {
      if (url === '/api/workspace/hardware/vram-autofit' && init?.method === 'POST') {
        return {
          backend: 'acemusic_flash',
          tier: '16gb',
          vram_gb: 16.0,
          run_mode: 'train',
          profile: {
            quantization_mode: 'fp8_scaled',
            quantize_frozen_only: true,
            gradient_checkpointing: true,
            phase_offload_mode: 'cpu',
            offload_encoder: true,
            block_swap_resident_fraction: 0.65,
            block_swap_pin_memory: true,
            batch_size: 1,
            grad_accum: 4,
            lora_rank: 16,
            optimizer_type: 'adamw8bit',
          },
        };
      }
      throw new Error(`Unexpected URL ${url}`);
    });

    const applied: Array<Record<string, unknown>> = [];
    const optNode: GraphNode = {
      id: 'opt-1',
      type: 'model_optimization',
      position: { x: 0, y: 0 },
      params: { quantization_mode: 'none', gradient_checkpointing: false },
    };

    render(
      <WorkspaceControlPanel
        node={optNode}
        backendHint='acemusic_flash'
        onApplyParams={(patch) => applied.push(patch)}
      />,
    );

    fireEvent.click(screen.getByRole('button', { name: 'Auto-Fit под мою GPU' }));
    expect(await screen.findByText(/Auto-Fit \(16gb, 16\.0 GB, train\): quant=fp8_scaled/)).toBeTruthy();
    expect(applied).toHaveLength(1);
    expect(applied[0]).toMatchObject({
      quantization_mode: 'fp8_scaled',
      gradient_checkpointing: true,
      offload_encoder: true,
      block_swap_resident_fraction: 0.65,
    });
  });

  it('requires explicit sink selection on ambiguous multi-sink workflows and forwards sink run_mode + target_component', async () => {
    const requests: Array<Record<string, unknown>> = [];
    vi.mocked(fetchJson).mockImplementation(async (url: string, init?: RequestInit) => {
      if (url === '/api/workspace/hardware/vram-autofit' && init?.method === 'POST') {
        const payload = JSON.parse(String(init.body ?? '{}')) as Record<string, unknown>;
        requests.push(payload);
        return {
          backend: String(payload.backend),
          tier: '16gb',
          vram_gb: 16.0,
          run_mode: String(payload.run_mode),
          profile: {
            quantization_mode: payload.run_mode === 'generate' ? 'int8' : 'fp8_scaled',
            quantize_frozen_only: true,
            gradient_checkpointing: payload.run_mode === 'train',
            phase_offload_mode: 'cpu',
            offload_encoder: payload.run_mode === 'train',
            block_swap_resident_fraction: 0.65,
            block_swap_pin_memory: true,
            precompute_vae_latents: true,
            precompute_conditioning_embeddings: true,
            batch_size: 1,
            grad_accum: 4,
            lora_rank: 16,
            optimizer_type: 'adamw8bit',
          },
        };
      }
      throw new Error(`Unexpected URL ${url}`);
    });

    const applied: Array<{ patch: Record<string, unknown>; target?: unknown }> = [];
    const optNode: GraphNode = {
      id: 'opt-2',
      type: 'model_optimization',
      position: { x: 0, y: 0 },
      params: { quantization_mode: 'none' },
    };
    const sinks = [
      { nodeId: 'train-1', label: 'ACE Flash Train', backend: 'acemusic_flash', runMode: 'train' as const, targetComponent: 'dit' },
      { nodeId: 'gen-1', label: 'DiffRhythm2 Generate', backend: 'diffrhythm2', runMode: 'generate' as const },
    ];

    render(
      <WorkspaceControlPanel
        node={optNode}
        sinkTargets={sinks}
        ambiguousSink={true}
        onApplyParams={(patch, target) => applied.push({ patch, target })}
      />,
    );

    const btn = screen.getByRole('button', { name: 'Auto-Fit под мою GPU' }) as HTMLButtonElement;
    expect(btn.disabled).toBe(true);

    const select = screen.getByLabelText('Auto-Fit target sink') as HTMLSelectElement;
    fireEvent.change(select, { target: { value: 'gen-1' } });
    expect(btn.disabled).toBe(false);
    fireEvent.click(btn);
    expect(await screen.findByText(/Auto-Fit \(16gb, 16\.0 GB, generate\): quant=int8/)).toBeTruthy();
    expect(requests[0]).toEqual({ backend: 'diffrhythm2', run_mode: 'generate' });
    expect(applied[0].patch).not.toHaveProperty('precompute_vae_latents');
    expect(applied[0].target).toMatchObject({ nodeId: 'gen-1', backend: 'diffrhythm2', runMode: 'generate' });

    fireEvent.change(select, { target: { value: 'train-1' } });
    fireEvent.click(btn);
    expect(await screen.findByText(/Auto-Fit \(16gb, 16\.0 GB, train\): quant=fp8_scaled/)).toBeTruthy();
    expect(requests[1]).toEqual({ backend: 'acemusic_flash', run_mode: 'train', target_component: 'dit' });
    expect(applied[1].patch).toMatchObject({ precompute_vae_latents: true, precompute_conditioning_embeddings: true });
    expect(applied[1].target).toMatchObject({ nodeId: 'train-1', backend: 'acemusic_flash', runMode: 'train', targetComponent: 'dit' });
  });

  it('reads training_target from connected acemusic_policy node and writes vae_latents/conditioning_embeddings to connected precompute_cache node', async () => {
    const requests: Array<Record<string, unknown>> = [];
    vi.mocked(fetchJson).mockImplementation(async (url: string, init?: RequestInit) => {
      if (url === '/api/workspace/hardware/vram-autofit' && init?.method === 'POST') {
        const payload = JSON.parse(String(init.body ?? '{}')) as Record<string, unknown>;
        requests.push(payload);
        return {
          backend: String(payload.backend),
          tier: '16gb',
          vram_gb: 16.0,
          run_mode: String(payload.run_mode),
          profile: {
            quantization_mode: 'fp8_scaled',
            quantize_frozen_only: true,
            gradient_checkpointing: true,
            phase_offload_mode: 'cpu',
            offload_encoder: true,
            block_swap_resident_fraction: 0.65,
            block_swap_pin_memory: true,
            precompute_vae_latents: true,
            precompute_conditioning_embeddings: true,
            batch_size: 1,
            grad_accum: 4,
            lora_rank: 16,
            optimizer_type: 'adamw8bit',
          },
        };
      }
      throw new Error(`Unexpected URL ${url}`);
    });

    const optNodeType: CatalogNodeType = {
      type: 'model_optimization',
      title: 'Model Optimization',
      category: 'training',
      role: 'runtime_modifier',
      backend: null,
      fields: [
        { key: 'quantization_mode', label: 'Quantization', kind: 'select', default: 'none' },
        { key: 'quantize_frozen_only', label: 'Frozen only', kind: 'boolean', default: true },
        { key: 'gradient_checkpointing', label: 'GC', kind: 'boolean', default: false },
        { key: 'phase_offload_mode', label: 'Phase offload', kind: 'select', default: 'none' },
        { key: 'offload_encoder', label: 'Offload encoder', kind: 'boolean', default: false },
        { key: 'block_swap_resident_fraction', label: 'Block swap', kind: 'number', default: 1.0 },
        { key: 'block_swap_pin_memory', label: 'Pin memory', kind: 'boolean', default: true },
      ],
      inputs: [],
      outputs: [{ key: 'optimization', label: 'optimization', kind: 'optimization' }],
    };
    const policyNodeType: CatalogNodeType = {
      type: 'acemusic_flash_policy',
      title: 'ACE Music Flash Policy',
      category: 'training',
      role: 'conditioning_policy',
      backend: 'acemusic_flash',
      fields: [{ key: 'training_target', label: 'Training Target', kind: 'select', default: 'lm' }],
      inputs: [],
      outputs: [{ key: 'acemusic_policy', label: 'ACE Music policy', kind: 'acemusic_policy' }],
    };
    const precomputeNodeType: CatalogNodeType = {
      type: 'precompute_cache',
      title: 'Precompute Cache',
      category: 'training',
      role: 'cache_policy',
      backend: null,
      fields: [
        { key: 'vae_latents', label: 'VAE Latents', kind: 'boolean', default: false },
        { key: 'conditioning_embeddings', label: 'Conditioning', kind: 'boolean', default: false },
      ],
      inputs: [],
      outputs: [{ key: 'cache', label: 'precompute cache', kind: 'precompute_cache' }],
    };
    const trainerNodeType: CatalogNodeType = {
      type: 'training_acemusic_flash',
      title: 'ACE Music Flash Trainer',
      category: 'training',
      role: 'training_sink',
      backend: 'acemusic_flash',
      fields: [],
      inputs: [
        { key: 'acemusic_policy', label: 'policy', kind: 'acemusic_policy' },
        { key: 'precompute_cache', label: 'cache', kind: 'precompute_cache' },
        { key: 'optimization', label: 'opt', kind: 'optimization' },
      ],
      outputs: [],
    };

    const optNode: GraphNode = {
      id: 'opt-1',
      type: 'model_optimization',
      position: { x: 0, y: 0 },
      // Deliberate stale/conflicting training_target on the optimization node must NEVER override acemusic_policy.
      params: { quantization_mode: 'none', training_target: 'lm' },
    };
    const policyNode: GraphNode = {
      id: 'acemusic-policy',
      type: 'acemusic_flash_policy',
      position: { x: 0, y: 100 },
      params: { training_target: 'dit' },
    };
    const precomputeNode: GraphNode = {
      id: 'precompute-cache',
      type: 'precompute_cache',
      position: { x: 0, y: 200 },
      params: { vae_latents: false, conditioning_embeddings: false },
    };
    const trainerNode: GraphNode = {
      id: 'trainer-1',
      type: 'training_acemusic_flash',
      position: { x: 300, y: 100 },
      params: {},
    };
    const graph: GraphSpec = {
      version: 1,
      name: 'ACE Flash DiT Graph',
      nodes: [optNode, policyNode, precomputeNode, trainerNode],
      edges: [
        // Place optimization edge FIRST to verify explicit acemusic_policy precedence over edge order.
        { source: 'opt-1', source_port: 'optimization', target: 'trainer-1', target_port: 'optimization' },
        { source: 'precompute-cache', source_port: 'cache', target: 'trainer-1', target_port: 'precompute_cache' },
        { source: 'acemusic-policy', source_port: 'acemusic_policy', target: 'trainer-1', target_port: 'acemusic_policy' },
      ],
    };
    const catalog: GraphCatalog = {
      version: 1,
      node_types: [optNodeType, policyNodeType, precomputeNodeType, trainerNodeType],
      templates: [],
      saved_workflows: [],
    };
    const paramUpdates: Array<{ nodeId: string; values: Record<string, unknown> }> = [];

    render(
      <StudioRightDrawer
        mode="inspector"
        open={true}
        pinned={true}
        graph={graph}
        catalog={catalog}
        runs={[]}
        selectedRunId={null}
        selectedNode={optNode}
        selectedNodeType={optNodeType}
        setMode={vi.fn()}
        setOpen={vi.fn()}
        setPinned={vi.fn()}
        setSelectedRunId={vi.fn()}
        onParamChange={vi.fn()}
        onParamsChange={(nodeId, values) => paramUpdates.push({ nodeId, values })}
        saveWorkflow={vi.fn()}
        validateGraph={vi.fn()}
        autoAlignGraph={vi.fn()}
        autoAlignAndFitGraph={vi.fn()}
        onGraphNameChange={vi.fn()}
        openTemplate={vi.fn(async () => {})}
        loadSavedWorkflow={vi.fn(async () => {})}
        launchGraph={vi.fn()}
        isLaunching={false}
        isWorkflowLoading={false}
        onReplaceGraph={vi.fn()}
        onMergeSubgraph={vi.fn()}
      />,
    );

    fireEvent.click(screen.getByRole('button', { name: 'Auto-Fit под мою GPU' }));
    expect(await screen.findByText(/Auto-Fit \(16gb, 16\.0 GB, train\): quant=fp8_scaled/)).toBeTruthy();

    // Must read training_target='dit' from connected acemusic_flash_policy node.
    expect(requests).toEqual([{ backend: 'acemusic_flash', run_mode: 'train', target_component: 'dit' }]);

    // Must write model_optimization params to opt-1 and precompute params to precompute-cache (NOT trainer-1).
    const optUpdate = paramUpdates.find((u) => u.nodeId === 'opt-1');
    const cacheUpdate = paramUpdates.find((u) => u.nodeId === 'precompute-cache');
    const trainerUpdate = paramUpdates.find((u) => u.nodeId === 'trainer-1');
    expect(optUpdate?.values).toMatchObject({ quantization_mode: 'fp8_scaled', gradient_checkpointing: true });
    expect(cacheUpdate?.values).toMatchObject({ vae_latents: true, conditioning_embeddings: true });
    expect(trainerUpdate).toBeUndefined();
  });
});
