// @vitest-environment jsdom
import { act } from 'react-dom/test-utils';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AdapterPackagePanel } from './AdapterPackagePanel';
import type { BoundRunArtifact, GraphNode } from './studio-types';
import { fetchJson } from './studio-utils';

vi.mock('./studio-utils', () => ({ fetchJson: vi.fn() }));

function checkpoint(run = 'train', artifact = 'checkpoint-1'): GraphNode {
  return { id: 'stack', type: 'checkpoint_index', position: { x: 0, y: 0 }, params: {
    selected_run_id: run, selected_checkpoint_id: artifact, selected_checkpoint_name: 'step-1',
  } };
}

function sample(run: string, artifact: string): BoundRunArtifact {
  return { run_id: run, artifact_id: artifact, name: `${artifact}.wav`, kind: 'sample',
    relative_path: `samples/${artifact}.wav`, size_bytes: 1, modified_at: 0,
    run_label: run, workflow_name: 'Evaluation' };
}

function response(run: string, artifact: string, refs: { run_id: string; artifact_id: string }[], packageId = 'package') {
  return { source: { ref: { run_id: run, artifact_id: artifact } }, sample_refs: refs,
    package: { name: 'release.zip', artifact_id: packageId,
      content_url: `/api/runs/${encodeURIComponent(run)}/artifacts/${encodeURIComponent(packageId)}/content` } };
}

describe('AdapterPackagePanel', () => {
  let container: HTMLDivElement;
  let root: Root;
  const request = vi.mocked(fetchJson);
  const first = sample('train', 'first');
  const second = sample('eval-run', 'second');

  function render(node = checkpoint(), items = [first, second], workflow = 'Evaluation', loading = false) {
    act(() => root.render(<AdapterPackagePanel checkpointNode={node} workflow={workflow} samples={items} samplesLoading={loading} />));
  }
  function button(text: string): HTMLButtonElement {
    const found = [...container.querySelectorAll('button')].find((item) => item.textContent?.includes(text));
    if (!found) throw new Error(`Missing button ${text}`);
    return found;
  }
  function boxes() {
    return [...container.querySelectorAll<HTMLInputElement>('input[type=checkbox]')];
  }

  beforeEach(() => {
    container = document.createElement('div');
    document.body.appendChild(container);
    root = createRoot(container);
    request.mockReset();
  });
  afterEach(() => {
    act(() => root.unmount());
    container.remove();
  });

  it('sends only the checked cross-run sample and the current checkpoint', async () => {
    const selected = [{ run_id: 'eval-run', artifact_id: 'second' }];
    request.mockResolvedValue(response('train', 'checkpoint-1', selected) as never);
    render();
    expect(boxes().every((box) => !box.checked)).toBe(true);
    act(() => boxes()[1].click());
    await act(async () => { button('Create adapter package').click(); await Promise.resolve(); });
    expect(request).toHaveBeenCalledTimes(1);
    const [url, init] = request.mock.calls[0] as [string, RequestInit];
    expect(url).toBe('/api/runs/train/packages');
    expect(JSON.parse(String(init.body))).toEqual({ artifact_id: 'checkpoint-1', package_name: 'step-1-adapter',
      workflow: 'Evaluation', sample_refs: selected, license_note: '' });
    expect(container.textContent).toContain('checkpoint-1');
    expect(container.textContent).toContain('1 selected samples');
    expect(container.querySelector('a')?.getAttribute('href')).toBe('/api/runs/train/artifacts/package/content');
  });

  it('describes selected content without asserting base-model absence', () => {
    render();
    expect(container.textContent).toContain('selected tree if applicable');
    expect(container.textContent).toContain('only the checked samples');
    expect(container.textContent).toContain('Base-model content is not separately attested.');
    expect(container.textContent).not.toContain('No base model is included');
  });

  it('uses encoded run and returned package artifact components', async () => {
    const run = 'train #/1';
    const packageId = 'package #/1';
    request.mockResolvedValue(response(run, 'checkpoint-1', [], packageId) as never);
    render(checkpoint(run), []);
    await act(async () => { button('Create adapter package').click(); await Promise.resolve(); });
    const [postUrl] = request.mock.calls[0] as [string, RequestInit];
    expect(postUrl).toBe('/api/runs/train%20%23%2F1/packages');
    expect(container.querySelector('a')?.getAttribute('href'))
      .toBe('/api/runs/train%20%23%2F1/artifacts/package%20%23%2F1/content');
  });

  it.each([
    ['foreign run', 'package', '/api/runs/foreign/artifacts/package/content'],
    ['different artifact', 'package', '/api/runs/train/artifacts/other/content'],
    ['query-modified route', 'package', '/api/runs/train/artifacts/package/content?download=1'],
    ['foreign origin', 'package', 'https://example.invalid/api/runs/train/artifacts/package/content'],
    ['missing URL', 'package', undefined],
    ['missing artifact ID', undefined, '/api/runs/train/artifacts/package/content'],
    ['empty artifact ID', '', '/api/runs/train/artifacts//content'],
    ['whitespace artifact ID', '  ', '/api/runs/train/artifacts/%20%20/content'],
    ['dot-segment artifact ID', '..', '/api/runs/train/artifacts/../content'],
  ])('rejects %s download references', async (_case, packageId, url) => {
    request.mockResolvedValue({
      ...response('train', 'checkpoint-1', []),
      package: { name: 'release.zip', artifact_id: packageId, content_url: url },
    } as never);
    render();
    await act(async () => { button('Create adapter package').click(); await Promise.resolve(); });
    expect(container.textContent).toContain('Package response did not match the submitted selection.');
    expect(container.querySelector('a')).toBeNull();
    expect(button('Create adapter package').disabled).toBe(false);
  });

  it('rejects a source mismatch even with an otherwise valid download', async () => {
    request.mockResolvedValue(response('train', 'other-checkpoint', []) as never);
    render();
    await act(async () => { button('Create adapter package').click(); await Promise.resolve(); });
    expect(container.textContent).toContain('Package response did not match the submitted selection.');
    expect(container.querySelector('a')).toBeNull();
  });

  it('rejects a returned sample selection mismatch', async () => {
    request.mockResolvedValue(response('train', 'checkpoint-1', [{ run_id: 'eval-run', artifact_id: 'second' }]) as never);
    render();
    await act(async () => { button('Create adapter package').click(); await Promise.resolve(); });
    expect(container.textContent).toContain('Package response did not match the submitted selection.');
    expect(container.querySelector('a')).toBeNull();
  });

  it('shows export errors without a download and clears busy', async () => {
    request.mockRejectedValue(new Error('Export unavailable'));
    render();
    await act(async () => { button('Create adapter package').click(); await Promise.resolve(); });
    expect(container.textContent).toContain('Export unavailable');
    expect(container.querySelector('a')).toBeNull();
    expect(button('Create adapter package').disabled).toBe(false);
  });

  it('blocks dot-segment source runs', () => {
    render(checkpoint('..'));
    expect(button('Create adapter package').disabled).toBe(true);
    act(() => button('Create adapter package').click());
    expect(request).not.toHaveBeenCalled();
  });

  it('blocks unavailable selections, clears them explicitly, and sends an empty list', async () => {
    request.mockResolvedValue(response('train', 'checkpoint-1', []) as never);
    render();
    act(() => boxes()[0].click());
    render(checkpoint(), [second]);
    expect(container.textContent).toContain('no longer available');
    expect(button('Create adapter package').disabled).toBe(true);
    act(() => button('Clear selection').click());
    await act(async () => { button('Create adapter package').click(); await Promise.resolve(); });
    const [, init] = request.mock.calls[0] as [string, RequestInit];
    expect(JSON.parse(String(init.body)).sample_refs).toEqual([]);
  });

  it('clears selection on context changes and remains busy until the old request finishes', async () => {
    let finish!: (value: unknown) => void;
    const pending = new Promise((resolve) => { finish = resolve; });
    request.mockReturnValue(pending as never);
    render();
    act(() => button('Create adapter package').click());
    render(checkpoint('new-run', 'checkpoint-2'), [first, second], 'New workflow');
    expect(button('Packaging').disabled).toBe(true);
    expect(boxes().every((box) => !box.checked)).toBe(true);
    await act(async () => { finish(response('train', 'checkpoint-1', [])); await pending; });
    expect(container.textContent).not.toContain('created with');
    expect(button('Create adapter package').disabled).toBe(false);
    expect(container.textContent).toContain('checkpoint-2');
    render(checkpoint('new-run', 'checkpoint-2'), [first, second], 'New workflow', true);
    expect(button('Create adapter package').disabled).toBe(true);
  });
});
