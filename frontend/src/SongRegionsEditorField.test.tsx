import { useEffect } from 'react';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { NodeInspector } from './NodeInspector';
import { NodeFieldEditor } from './NodeFieldEditor';
import { fieldIssue } from './studio-field-validation';
import type { CatalogNodeType, FieldSpec } from './studio-types';
import { useStudioTabs } from './useStudioTabs';
import { GRAPH_VERSION } from './studio-version';

const field: FieldSpec = { key: 'song_regions', label: 'Song regions', kind: 'song_regions', default: null, required: true };
const regionsNodeType: CatalogNodeType = { type: 'song_regions_node', title: 'Song regions', category: 'data', fields: [field] };
const ignoreStatus = () => {};
let contexts: Array<{ close: ReturnType<typeof vi.fn> }> = [];
let decode: () => Promise<AudioBuffer>;

function responseJson(value: unknown) {
  return { ok: true, json: async () => value };
}

function mockFetch(input: RequestInfo | URL) {
  const url = String(input);
  if (url.includes('/api/files')) return Promise.resolve(responseJson({ directory: '/', entries: [] }));
  if (url.includes('/source-info')) {
    const parsed = new URL(url, 'http://localhost');
    const ref = JSON.parse(parsed.searchParams.get('audio_ref') || '{}') as Record<string, unknown>;
    return Promise.resolve(responseJson({ audio_ref: { ...ref, sample_rate_hz: 8000, channels: 1 }, frames: 40000, sample_rate_hz: 8000, channels: 1, duration_ns: 5000000000, duration_sec: '5', duration_is_exact: true, size_bytes: 1 }));
  }
  if (url.includes('/source-audio')) {
    let done = false;
    return Promise.resolve({ ok: true, headers: { get: () => '1' }, body: { getReader: () => ({
      read: async () => done ? { done: true } : (done = true, { done: false, value: new Uint8Array([1]) }),
      cancel: async () => undefined, releaseLock: () => undefined,
    }) } });
  }
  throw new Error(`Unexpected request ${url}`);
}

function Harness({ initial = null }: { initial?: unknown }) {
  const { graph, openGraphInNewTab, updateGraph, canUndo, undo } = useStudioTabs(ignoreStatus);
  useEffect(() => {
    openGraphInNewTab({ version: GRAPH_VERSION, name: 'Regions', edges: [], nodes: [{
      id: 'regions-node', type: regionsNodeType.type, params: { song_regions: initial }, position: { x: 0, y: 0 },
    }] }, 'Opened regions');
  }, [initial, openGraphInNewTab]);
  const node = graph.nodes[0];
  if (!node) return null;
  const value = node.params.song_regions;
  const setValue = (next: unknown) => updateGraph((current) => ({
    ...current, nodes: current.nodes.map((entry) => ({ ...entry, params: { ...entry.params, song_regions: next } })),
  }));
  return <>
    <button type='button' disabled={!canUndo} onClick={undo}>Undo graph change</button>
    <div data-testid='primary'><NodeInspector node={node} nodeType={regionsNodeType} onParamChange={(_id, _field, next) => setValue(next)} /></div>
    <div data-testid='peer'><NodeFieldEditor field={field} value={value} onChange={setValue} /></div>
    <output data-testid='value'>{JSON.stringify(value)}</output>
    <output data-testid='issue'>{fieldIssue(field, value) || ''}</output>
  </>;
}

function state() { return JSON.parse(screen.getByTestId('value').textContent || 'null') as { source_id: string; parent_id: string; regions: Array<Record<string, unknown>> }; }
function row(container: HTMLElement, index: number) { return within(within(container).getByRole('group', { name: `Region ${index}` })); }

function audioBufferFixture(samples = new Float32Array([0, 0.5, 1, 0])): AudioBuffer {
  const sampleRate = 8000;
  return {
    length: samples.length,
    duration: samples.length / sampleRate,
    numberOfChannels: 1,
    sampleRate,
    getChannelData: () => samples,
    copyFromChannel(destination, _channelNumber, bufferOffset = 0) {
      destination.set(samples.subarray(bufferOffset, bufferOffset + destination.length));
    },
    copyToChannel(source, _channelNumber, bufferOffset = 0) {
      samples.set(source, bufferOffset);
    },
  };
}

beforeEach(() => {
  contexts = [];
  decode = async () => audioBufferFixture();
  class AudioContextMock {
    sampleRate = 8000;
    close = vi.fn(async () => undefined);
    constructor() { contexts.push(this); }
    decodeAudioData() { return decode(); }
  }
  vi.stubGlobal('AudioContext', AudioContextMock);
  vi.stubGlobal('fetch', vi.fn(mockFetch));
  vi.spyOn(HTMLMediaElement.prototype, 'play').mockImplementation(async () => undefined);
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => undefined);
  vi.spyOn(HTMLMediaElement.prototype, 'load').mockImplementation(() => undefined);
});

afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.restoreAllMocks(); });

describe('Song regions editor', () => {
  it('loads a source, shares row edits, keeps invalid drafts visible and preserves IDs', async () => {
    render(<Harness />);
    const primaryElement = screen.getByTestId('primary');
    const peerElement = screen.getByTestId('peer');
    const primary = within(primaryElement);
    fireEvent.change(primary.getByLabelText('Source audio'), { target: { value: 'source.wav' } });
    fireEvent.click(primary.getByRole('button', { name: 'Load source' }));
    await waitFor(() => expect(state()?.source_id).toMatch(/^source-/));
    await waitFor(() => expect(primary.getByRole('button', { name: 'Add region' })).not.toHaveProperty('disabled', true));
    const sourceId = state().source_id;
    const parentId = state().parent_id;
    fireEvent.click(primary.getByRole('button', { name: 'Add region' }));
    const firstId = state().regions[0].region_id;
    expect(state().regions[0].end_ns).toBeGreaterThan(Number(state().regions[0].start_ns));
    const short = row(primaryElement, 1).getByText(/^ID: /);
    expect(short.title).toContain(firstId);
    expect(short.textContent).toHaveLength(12);
    fireEvent.change(row(primaryElement, 1).getByLabelText('Start (seconds)'), { target: { value: '1.000000001' } });
    fireEvent.change(row(primaryElement, 1).getByLabelText('End (seconds)'), { target: { value: '2.5' } });
    expect(state().regions[0].start_ns).toBe(1000000001);
    expect((row(peerElement, 1).getByLabelText('Start (seconds)') as HTMLInputElement).value).toBe('1.000000001');
    fireEvent.click(within(peerElement).getByRole('button', { name: 'Add region' }));
    fireEvent.change(row(peerElement, 2).getByLabelText('Start (seconds)'), { target: { value: '3' } });
    fireEvent.change(row(peerElement, 2).getByLabelText('End (seconds)'), { target: { value: '4' } });
    const firstMarker = primary.getByRole('button', { name: 'Select region 1 on timeline' });
    const secondMarker = primary.getByRole('button', { name: 'Select region 2 on timeline' });
    fireEvent.click(firstMarker);
    expect(document.activeElement).toBe(primary.getByRole('group', { name: 'Region 1' }));
    expect(row(primaryElement, 1).getByRole('button', { name: 'Select region' }).getAttribute('aria-pressed')).toBe('true');
    fireEvent.click(row(primaryElement, 2).getByRole('button', { name: 'Select region' }));
    expect(firstMarker.getAttribute('aria-pressed')).toBe('false');
    expect(secondMarker.getAttribute('aria-pressed')).toBe('true');
    const secondId = state().regions[1].region_id;
    expect(secondId).not.toBe(firstId);
    fireEvent.change(row(primaryElement, 1).getByLabelText('Start (seconds)'), { target: { value: '1.1234567890' } });
    expect(primary.getByRole('alert').className).toContain('song-regions-error');
    expect(state().regions[0].start_ns).toBeNull();
    expect(screen.getByTestId('issue').textContent).toMatch(/nine decimal/i);
    expect((row(peerElement, 1).getByLabelText('Start (seconds)') as HTMLInputElement).value).toBe('1.1234567890');
    fireEvent.change(row(peerElement, 1).getByLabelText('Start (seconds)'), { target: { value: '1.25' } });
    expect(state().regions[0].region_id).toBe(firstId);
    expect(state().source_id).toBe(sourceId);
    expect(state().parent_id).toBe(parentId);
    fireEvent.click(row(peerElement, 1).getByRole('button', { name: 'Remove region 1' }));
    expect(state().regions.map((item) => item.region_id)).toEqual([secondId]);
  });

  it('marks the playhead and stops a mocked media audition at its end', async () => {
    render(<Harness />);
    const primaryElement = screen.getByTestId('primary');
    const primary = within(primaryElement);
    fireEvent.change(primary.getByLabelText('Source audio'), { target: { value: 'source.wav' } });
    fireEvent.click(primary.getByRole('button', { name: 'Load source' }));
    await waitFor(() => expect(primary.getByRole('button', { name: 'Add region' })).not.toHaveProperty('disabled', true));
    const audio = primary.getByTestId('song-regions-audio') as HTMLAudioElement;
    fireEvent.loadedMetadata(audio);
    fireEvent.click(primary.getByRole('button', { name: 'Add region' }));
    audio.currentTime = 1.2346;
    fireEvent.timeUpdate(audio);
    fireEvent.click(row(primaryElement, 1).getByRole('button', { name: 'Mark start' }));
    expect(state().regions[0].start_sec).toBe('1.235');
    fireEvent.change(row(primaryElement, 1).getByLabelText('End (seconds)'), { target: { value: '2.5' } });
    const pause = vi.mocked(HTMLMediaElement.prototype.pause);
    pause.mockClear();
    fireEvent.click(row(primaryElement, 1).getByRole('button', { name: 'Audition region' }));
    await waitFor(() => expect(HTMLMediaElement.prototype.play).toHaveBeenCalled());
    expect(audio.currentTime).toBe(1.235);
    audio.currentTime = 2.6;
    fireEvent.timeUpdate(audio);
    expect(pause).toHaveBeenCalled();
    expect(audio.currentTime).toBe(2.5);
  });

  it('closes stale decode contexts and does not apply their result after source replacement', async () => {
    let resolveOld: ((audio: AudioBuffer) => void) | undefined;
    decode = () => new Promise((resolve) => { resolveOld = resolve; });
    render(<Harness />);
    const primary = within(screen.getByTestId('primary'));
    fireEvent.change(primary.getByLabelText('Source audio'), { target: { value: 'first.wav' } });
    fireEvent.click(primary.getByRole('button', { name: 'Load source' }));
    await waitFor(() => expect(contexts.length).toBeGreaterThan(0));
    const oldContexts = [...contexts];
    const oldSource = state().source_id;
    fireEvent.click(primary.getByRole('button', { name: 'Add region' }));
    const previous = state();
    fireEvent.click(primary.getByRole('button', { name: 'Replace source and clear regions' }));
    fireEvent.click(primary.getByRole('button', { name: 'Keep current draft' }));
    expect(state().source_id).toBe(oldSource);
    fireEvent.change(primary.getByLabelText('Source audio'), { target: { value: 'second.wav' } });
    fireEvent.click(primary.getByRole('button', { name: 'Replace source and clear regions' }));
    expect(state().source_id).toBe(oldSource);
    fireEvent.click(primary.getByRole('button', { name: 'Reset regions and load source' }));
    await waitFor(() => expect(state().source_id).not.toBe(oldSource));
    await waitFor(() => oldContexts.forEach((context) => expect(context.close).toHaveBeenCalled()));
    resolveOld?.(audioBufferFixture(new Float32Array(4)));
    expect(state().regions).toEqual([]);
    fireEvent.click(screen.getByRole('button', { name: 'Undo graph change' }));
    expect(state()).toEqual(previous);
    await waitFor(() => expect(primary.getByLabelText('Source audio')).toHaveProperty('value', 'first.wav'));
  });
});
