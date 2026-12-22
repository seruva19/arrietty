import { act, renderHook } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from './studio-api-errors';
import { collectLocalProblems, returnedProblems } from './studio-graph-problems';
import type { CatalogNodeType, GraphSpec } from './studio-types';
import * as studioUtils from './studio-utils';
import { GRAPH_VERSION } from './studio-version';
import { useGraphValidation } from './useGraphValidation';

const source: CatalogNodeType = {
  type: 'source', title: 'Source', category: 'data',
  fields: [{ key: 'run_id', label: 'Run ID', kind: 'string', default: '' }],
};
const job: CatalogNodeType = {
  type: 'job', title: 'Job', category: 'execution',
  inputs: [{ key: 'input', label: 'Input', kind: 'data' }],
  fields: [
    { key: 'path', label: 'Input path', kind: 'path', default: '', required: true },
    { key: 'steps', label: 'Steps', kind: 'integer', default: 0, min: 1 },
    { key: 'hidden', label: 'Hidden', kind: 'string', default: '', required: true },
    { key: 'enabled', label: 'Enabled', kind: 'boolean', default: false, required: true },
    { key: 'zero', label: 'Zero', kind: 'number', default: 0, required: true, min: 0 },
    { key: 'run_id', label: 'Run ID', kind: 'string', default: '', required: true },
    { key: 'choice', label: 'Choice', kind: 'select', default: '', required: true, options: ['one'] },
    { key: 'suite', label: 'Suite', kind: 'prompt_suite', default: null },
  ],
};
const types = new Map([[source.type, source], [job.type, job]]);
const graph: GraphSpec = {
  version: GRAPH_VERSION, name: 'Demo',
  nodes: [
    { id: 'src', type: 'source', params: { run_id: 'run-1' }, position: { x: 0, y: 0 } },
    { id: 'job-1', type: 'job', hidden_fields: ['hidden'], params: {
      suite: { version: 1, suite_id: '', cases: [], adapter_strengths: [] },
    }, position: { x: 100, y: 0 } },
  ],
  edges: [{ source: 'src', source_port: 'run', target: 'job-1', target_port: 'input' }],
};

afterEach(() => { vi.restoreAllMocks(); });

describe('graph validation', () => {
  it('resolves a structured port target without inspecting the message text', () => {
    const [problem] = returnedProblems({ issues: [{ message: 'A required connection is missing', node_id: 'job-1', port_key: 'input' }] }, graph, types);
    expect(problem.target).toEqual({ nodeId: 'job-1', portKey: 'input' });
  });
  it('targets unique node-level structured and explicit compiler errors without guessing ambiguous locations', () => {
    const problems = returnedProblems({ issues: [
      { message: 'A node-level issue', node_id: 'job-1', node_type: 'job' },
      { message: 'Unknown node', node_id: 'missing' },
      { message: 'Conflicting type', node_id: 'job-1', node_type: 'source' },
      { message: 'Conflicting aliases', node_id: 'job-1', nodeId: 'src' },
      { message: 'Unknown field', node_id: 'job-1', field: 'absent' },
      'Node job-1 requires path.',
      'Node job-1 cannot connect to src.',
      'job-1 has a problem.',
    ] }, graph, types);
    expect(problems[0].target).toEqual({ nodeId: 'job-1' });
    expect(problems.slice(1, 5).every((item) => item.target === undefined)).toBe(true);
    expect(problems[5].target).toEqual({ nodeId: 'job-1' });
    expect(problems[6].target).toBeUndefined();
    expect(problems[7].target).toBeUndefined();
    const duplicate = { ...graph, nodes: [...graph.nodes, { ...graph.nodes[1] }] };
    expect(returnedProblems({ issues: [{ message: 'Ambiguous', node_id: 'job-1' }] }, duplicate, types)[0].target).toBeUndefined();
  });

  it('collects all field issues and respects hidden, defaulted and connected values', () => {
    const problems = collectLocalProblems(graph, types);
    expect(problems.filter((item) => item.target?.fieldKey === 'path')).toHaveLength(1);
    expect(problems.filter((item) => item.target?.fieldKey === 'steps')).toHaveLength(1);
    expect(problems.filter((item) => item.target?.fieldKey === 'suite')).toHaveLength(3);
    for (const key of ['hidden', 'enabled', 'zero', 'run_id', 'choice']) {
      expect(problems.some((item) => item.target?.fieldKey === key)).toBe(false);
    }
    const broken: GraphSpec = {
      ...graph,
      nodes: [graph.nodes[0], { ...graph.nodes[0] }],
      edges: [{ source: 'missing-source', source_port: 'out', target: 'missing-target', target_port: 'in' }],
    };
    const structural = collectLocalProblems(broken, types).map((item) => item.message);
    expect(structural.some((message) => message.includes('Duplicate node ID'))).toBe(true);
    expect(structural.some((message) => message.includes('missing-source'))).toBe(true);
    expect(structural.some((message) => message.includes('missing-target'))).toBe(true);
  });

  it('appends multiple structured issues and compiler warnings to local issues', async () => {
    vi.spyOn(studioUtils, 'fetchJson').mockResolvedValue({
      graph, yaml: 'yaml',
      issues: [
        { severity: 'error', message: 'Structured issue', node_id: 'job-1', field: 'path' },
        { severity: 'error', message: 'Unknown location', node_id: 'missing', field: 'path' },
      ],
      diagnostics: [
        { severity: 'warning', message: 'Warning one', node_id: 'job-1', field: 'steps' },
        { severity: 'warning', message: 'Warning two', node_id: 'job-1', field: 'path' },
      ],
    });
    const { result } = renderHook(() => useGraphValidation(graph, types, 'tab-a'));
    await act(async () => { await result.current.validate(); });
    expect(result.current.phase).toBe('complete');
    expect(result.current.problems.filter((item) => item.severity === 'warning')).toHaveLength(2);
    expect(result.current.problems.find((item) => item.message.includes('Structured issue'))?.target)
      .toEqual({ nodeId: 'job-1', fieldKey: 'path' });
    expect(result.current.problems.find((item) => item.message.includes('Unknown location'))?.target).toBeUndefined();
    expect(result.current.problems.filter((item) => item.target?.fieldKey === 'suite')).toHaveLength(3);
    const doubled = { ...graph, nodes: [...graph.nodes, { ...graph.nodes[1], id: 'job-2' }] };
    const ambiguous = returnedProblems({ diagnostics: [{ severity: 'warning', message: 'Review path', node_type: 'job', field: 'path' }] }, doubled, types);
    expect(ambiguous[0].target).toBeUndefined();
  });

  it('exposes managed workflow previews as informational validation notices', () => {
    const previews = returnedProblems({ diagnostics: [
      { kind: 'parameter_sweep_preview', severity: 'info', message: 'Parameter Sweep will launch 4 of 8 allowed child runs.' },
      { kind: 'audio_chain_preview', severity: 'info', message: 'Audio chain will launch 2 child runs across 2 stages.' },
      { severity: 'info', message: 'Internal compiler trace' },
    ] }, graph, types);
    expect(previews.map(({ severity, message }) => [severity, message])).toEqual([
      ['info', 'Parameter Sweep will launch 4 of 8 allowed child runs.'],
      ['info', 'Audio chain will launch 2 child runs across 2 stages.'],
    ]);
  });

  it('preserves actionable warning messages and targets without exposing capability evidence', async () => {
    const promptType: CatalogNodeType = {
      type: 'generation_prompt', title: 'Generation prompt', category: 'evaluation',
      fields: [
        { key: 'lyrics', label: 'Lyrics', kind: 'string', default: '' },
        { key: 'style_prompt', label: 'Style prompt', kind: 'string', default: '' },
      ],
    };
    const promptTypes = new Map([[promptType.type, promptType]]);
    const warningGraph: GraphSpec = {
      version: GRAPH_VERSION, name: 'Warnings', edges: [],
      nodes: [{ id: 'generation-prompt', type: promptType.type, params: {}, position: { x: 0, y: 0 } }],
    };
    const diagnostics = [
      {
        code: 'prompt_field_unsupported', severity: 'warning',
        message: "Backend 'musicgen' declares generic prompt field 'lyrics' unsupported. Review or remove it.",
        backend: 'musicgen', operation: 'generate', node_id: 'generation-prompt',
        node_type: promptType.type, field: 'lyrics', config_path: 'eval.lyrics', status: 'unsupported',
        capability: { evidence: [{ source: 'not-for-ui', symbol: 'unsupported-evidence' }] },
      },
      {
        code: 'prompt_field_unknown', severity: 'warning',
        message: "Support for generic prompt field 'style_prompt' on backend 'yue2' is unknown. Check documented inputs or remove the field.",
        backend: 'yue2', operation: 'generate', node_id: 'generation-prompt',
        node_type: promptType.type, field: 'style_prompt', config_path: 'eval.style_prompt', status: 'unknown',
        capability: { evidence: [{ source: 'not-for-ui', symbol: 'unknown-evidence' }] },
      },
    ];
    const fetchJson = vi.spyOn(studioUtils, 'fetchJson').mockResolvedValue({ graph: warningGraph, yaml: 'yaml', diagnostics });
    const { result } = renderHook(() => useGraphValidation(warningGraph, promptTypes, 'tab-a'));

    await act(async () => { await result.current.validate(); });

    expect(result.current.phase).toBe('complete');
    expect(result.current.open).toBe(true);
    const warnings = result.current.problems.filter((item) => item.severity === 'warning');
    expect(warnings).toHaveLength(2);
    for (const diagnostic of diagnostics) {
      const warning = warnings.find((item) => item.message.includes(diagnostic.message));
      expect(warning?.target).toEqual({ nodeId: 'generation-prompt', fieldKey: diagnostic.field });
    }
    expect(warnings.map((item) => item.message).join(' ')).not.toContain('not-for-ui');
    expect(fetchJson).toHaveBeenCalledOnce();
    expect(fetchJson.mock.calls[0][0]).toBe('/api/graphs/compile');
    const init = fetchJson.mock.calls[0][1] as RequestInit;
    expect(init.method).toBe('POST');
    expect(JSON.parse(String(init.body))).toEqual({ graph: warningGraph, check_training_inputs: true });
    expect(init.signal?.aborted).toBe(false);
  });

  it('completes successfully when optional diagnostics are absent', async () => {
    const clean: GraphSpec = { ...graph, nodes: [graph.nodes[0]], edges: [] };
    vi.spyOn(studioUtils, 'fetchJson').mockResolvedValue({ graph: clean, yaml: 'yaml' });
    const { result } = renderHook(() => useGraphValidation(clean, types, 'tab-a'));
    await act(async () => { await result.current.validate(); });
    expect(result.current.phase).toBe('complete');
    expect(result.current.isValidating).toBe(false);
    expect(result.current.problems).toHaveLength(0);
  });

  it('safely handles malformed optional diagnostics and context', async () => {
    const clean: GraphSpec = { ...graph, nodes: [graph.nodes[0]], edges: [] };
    const malformed = [
      null, [], 'warning',
      { severity: 'warning', message: 12 },
      { severity: 'warning', message: '  ' },
      { severity: 'error', message: 'not an advisory warning' },
      {
        code: 'prompt_field_unknown', severity: 'warning', message: 'Review the supplied value.',
        backend: { invalid: true }, field: ['invalid'], node_id: 42,
        capability: { evidence: [{ source: 'not-for-ui' }] },
      },
    ];
    vi.spyOn(studioUtils, 'fetchJson')
      .mockResolvedValueOnce({ graph: clean, yaml: 'yaml', diagnostics: malformed })
      .mockResolvedValueOnce({ graph: clean, yaml: 'yaml', diagnostics: { invalid: true } });
    const { result } = renderHook(() => useGraphValidation(clean, types, 'tab-a'));

    await act(async () => { await result.current.validate(); });
    expect(result.current.phase).toBe('complete');
    const warnings = result.current.problems.filter((item) => item.severity === 'warning');
    expect(warnings).toHaveLength(1);
    expect(warnings[0].message).toContain('Review the supplied value.');
    expect(warnings[0].message).not.toContain('not-for-ui');
    expect(warnings[0].target).toBeUndefined();
    // Malformed entries are skipped entirely: no placeholder warnings and no
    // cross-severity leakage from the advisory channel.
    expect(result.current.problems).toHaveLength(1);

    await act(async () => { await result.current.validate(); });
    expect(result.current.phase).toBe('complete');
    expect(result.current.problems.filter((item) => item.severity === 'warning')).toHaveLength(0);
    expect(result.current.problems).toHaveLength(0);
  });

  it('surfaces a generic compile failure in the validation problems', async () => {
    const clean: GraphSpec = { ...graph, nodes: [graph.nodes[0]], edges: [] };
    vi.spyOn(studioUtils, 'fetchJson').mockRejectedValue(new Error('compile failed'));
    const { result } = renderHook(() => useGraphValidation(clean, types, 'tab-a'));
    await act(async () => { await result.current.validate(); });
    expect(result.current.phase).toBe('failed');
    expect(result.current.isValidating).toBe(false);
    expect(result.current.problems.some((item) => item.severity === 'error' && item.message.includes('compile failed'))).toBe(true);
  });

  it('preserves API issues, the first compile error and warnings on failure', async () => {
    const error = new ApiError(422, 'compile_failed', 'First compile failure.', null, {
      node_id: 'job-1',
      field_key: 'path',
      issues: [
        { message: 'Bad path', node_id: 'job-1', field: 'path' },
        { msg: 'Bad steps', loc: ['graph', 'nodes', 1, 'params', 'steps'] },
        { message: 'Hidden field', node_id: 'job-1', field: 'hidden' },
      ],
      diagnostics: [{ severity: 'warning', message: 'Backend advisory', node_id: 'job-1', field: 'steps' }],
    });
    vi.spyOn(studioUtils, 'fetchJson').mockRejectedValue(error);
    const { result } = renderHook(() => useGraphValidation(graph, types, 'tab-a'));
    await act(async () => { await result.current.validate(); });
    expect(result.current.phase).toBe('failed');
    expect(result.current.problems.find((item) => item.message.includes('Bad path'))?.target)
      .toEqual({ nodeId: 'job-1', fieldKey: 'path' });
    expect(result.current.problems.find((item) => item.message.includes('Bad steps'))?.target)
      .toEqual({ nodeId: 'job-1', fieldKey: 'steps' });
    expect(result.current.problems.find((item) => item.message.includes('Hidden field'))?.target).toBeUndefined();
    expect(result.current.problems.find((item) => item.message.includes('First compile failure.'))?.target)
      .toEqual({ nodeId: 'job-1', fieldKey: 'path' });
    expect(result.current.problems.some((item) => item.severity === 'warning' && item.message.includes('Backend advisory'))).toBe(true);
  });

  it('successfully validates through compile only, with no run or launch POST', async () => {
    const clean: GraphSpec = { ...graph, nodes: [graph.nodes[0]], edges: [] };
    const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(
      JSON.stringify({ graph: clean, yaml: 'yaml', diagnostics: [] }),
      { status: 200, headers: { 'Content-Type': 'application/json' } },
    ));
    const { result } = renderHook(() => useGraphValidation(clean, types, 'tab-a'));
    await act(async () => { await result.current.validate(); });
    expect(result.current.phase).toBe('complete');
    expect(result.current.problems).toHaveLength(0);
    expect(fetch).toHaveBeenCalledOnce();
    expect(fetch.mock.calls[0][0]).toBe('/api/graphs/compile');
    expect(fetch.mock.calls[0][1]?.method).toBe('POST');
    expect(fetch.mock.calls.some(([url, init]) => String(url).startsWith('/api/runs') && init?.method === 'POST')).toBe(false);
    expect(fetch.mock.calls.some(([url]) => String(url) === '/api/graphs/launch')).toBe(false);
  });

  it('aborts the previous validation and ignores its late failure for the same graph', async () => {
    const clean: GraphSpec = { ...graph, nodes: [graph.nodes[0]], edges: [] };
    let rejectFirst!: (reason: unknown) => void;
    let resolveSecond!: (value: unknown) => void;
    const firstResponse = new Promise<unknown>((_resolve, reject) => { rejectFirst = reject; });
    const secondResponse = new Promise<unknown>((resolve) => { resolveSecond = resolve; });
    const fetchJson = vi.spyOn(studioUtils, 'fetchJson')
      .mockReturnValueOnce(firstResponse)
      .mockReturnValueOnce(secondResponse);
    const { result } = renderHook(() => useGraphValidation(clean, types, 'tab-a'));
    let first!: Promise<void>;
    let second!: Promise<void>;
    act(() => { first = result.current.validate(); second = result.current.validate(); });
    expect((fetchJson.mock.calls[0][1] as RequestInit).signal?.aborted).toBe(true);
    expect((fetchJson.mock.calls[1][1] as RequestInit).signal?.aborted).toBe(false);
    await act(async () => {
      resolveSecond({ graph: clean, yaml: 'yaml', diagnostics: [{ severity: 'warning', message: 'Latest warning' }] });
      await second;
    });
    expect(result.current.phase).toBe('complete');
    expect(result.current.problems.some((item) => item.message.includes('Latest warning'))).toBe(true);
    await act(async () => { rejectFirst(new Error('Stale compile error')); await first; });
    expect(result.current.phase).toBe('complete');
    expect(result.current.problems.some((item) => item.message.includes('Latest warning'))).toBe(true);
    expect(result.current.problems.some((item) => item.message.includes('Stale compile error'))).toBe(false);
  });

  it('aborts and ignores stale replies after a semantic edit and a tab change', async () => {
    let resolveFirst!: (value: unknown) => void;
    let resolveSecond!: (value: unknown) => void;
    const first = new Promise<unknown>((resolve) => { resolveFirst = resolve; });
    const second = new Promise<unknown>((resolve) => { resolveSecond = resolve; });
    const fetchJson = vi.spyOn(studioUtils, 'fetchJson').mockReturnValueOnce(first).mockReturnValueOnce(second);
    const { result, rerender } = renderHook(
      ({ currentGraph, tabId }: { currentGraph: GraphSpec; tabId: string }) => useGraphValidation(currentGraph, types, tabId),
      { initialProps: { currentGraph: graph, tabId: 'tab-a' } },
    );
    let attempt!: Promise<void>;
    act(() => { attempt = result.current.validate(); });
    expect(result.current.isValidating).toBe(true);
    const changed: GraphSpec = { ...graph, nodes: graph.nodes.map((node) => node.id === 'job-1'
      ? { ...node, params: { ...node.params, path: 'changed' } } : node) };
    rerender({ currentGraph: changed, tabId: 'tab-a' });
    expect((fetchJson.mock.calls[0][1] as RequestInit).signal?.aborted).toBe(true);
    expect(result.current.phase).toBe('idle');
    await act(async () => { resolveFirst({ graph, yaml: 'old' }); await attempt; });
    expect(result.current.phase).toBe('idle');
    expect(result.current.problems).toHaveLength(0);

    act(() => { attempt = result.current.validate(); });
    rerender({ currentGraph: changed, tabId: 'tab-b' });
    expect((fetchJson.mock.calls[1][1] as RequestInit).signal?.aborted).toBe(true);
    await act(async () => { resolveSecond({ graph: changed, yaml: 'old' }); await attempt; });
    expect(result.current.phase).toBe('idle');
    rerender({ currentGraph: changed, tabId: 'tab-a' });
    expect(result.current.phase).toBe('idle');
    expect(result.current.problems).toHaveLength(0);
  });

  it('keeps results across coordinate-only changes but clears them across tabs', async () => {
    vi.spyOn(studioUtils, 'fetchJson').mockResolvedValue({ graph, yaml: 'yaml' });
    const { result, rerender } = renderHook(
      ({ currentGraph, tabId }: { currentGraph: GraphSpec; tabId: string }) => useGraphValidation(currentGraph, types, tabId),
      { initialProps: { currentGraph: graph, tabId: 'tab-a' } },
    );
    await act(async () => { await result.current.validate(); });
    const moved = { ...graph, nodes: graph.nodes.map((node) => ({ ...node, position: { x: 500, y: 500 } })) };
    rerender({ currentGraph: moved, tabId: 'tab-a' });
    expect(result.current.phase).toBe('complete');
    rerender({ currentGraph: moved, tabId: 'tab-b' });
    expect(result.current.phase).toBe('idle');
    rerender({ currentGraph: moved, tabId: 'tab-a' });
    expect(result.current.phase).toBe('idle');
  });

  it('sends the selected sink and invalidates validation when it changes', async () => {
    const fetchJson = vi.spyOn(studioUtils, 'fetchJson').mockResolvedValue({ graph, yaml: 'yaml' });
    const { result, rerender } = renderHook(({ sink }) => useGraphValidation(graph, types, 'tab-a', sink), {
      initialProps: { sink: 'first' },
    });
    await act(async () => { await result.current.validate(); });
    expect(JSON.parse(String(fetchJson.mock.calls[0][1]?.body)).sink_node_id).toBe('first');
    expect(result.current.phase).toBe('complete');
    rerender({ sink: 'second' });
    expect(result.current.phase).toBe('idle');
    await act(async () => { await result.current.validate(); });
    expect(JSON.parse(String(fetchJson.mock.calls[1][1]?.body)).sink_node_id).toBe('second');
  });
});
