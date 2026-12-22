import { useState, type ComponentProps } from 'react';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { StudioChrome } from './StudioChrome';
import { catColors, createEmptyGraph, makeEditorTab } from './studio-model';
import { STUDIO_TERMS } from './studio-terms';
import { workflowTabStatus } from './studio-workflow-state';

afterEach(cleanup);

it("keeps pinned Nodes open on add and synchronizes the filtered preview", () => {
  const props = chromeProps(createEmptyGraph('Example'));
  const a = { type: "a", title: "Alpha", category: "data" };
  const b = { type: "b", title: "Beta", category: "data" };
  function Catalog({ query }: { query: string }) {
    const [open, setOpen] = useState(true);
    const [pin, setPin] = useState(false);
    return <StudioChrome {...props} sidebarOpen={open} sidebarPinned={pin} setSidebarPinned={setPin}
      setSidebarOpen={setOpen} sidebarQuery={query} sidebarGroups={new Map([["data", query ? [b] : [a, b]]])}
      onSidebarNodeAdd={node => { props.onSidebarNodeAdd(node); setOpen(false); }} />;
  }
  const { rerender } = render(<Catalog query="" />);
  fireEvent.click(screen.getByLabelText("Pin Nodes"));
  fireEvent.click(screen.getByTitle("Alpha"));
  expect(screen.getByLabelText("Add Alpha to canvas")).toBeTruthy();
  rerender(<Catalog query="Beta" />);
  fireEvent.click(screen.getByLabelText("Add Beta to canvas"));
  expect(props.onSidebarNodeAdd).toHaveBeenCalledWith(b);
  expect(screen.getByRole("button", { name: "Pin Nodes" }).getAttribute("aria-pressed")).toBe("true");
  fireEvent.doubleClick(screen.getByTitle("Beta"));
  expect(props.onSidebarNodeAdd).toHaveBeenCalledTimes(2);
});

it('describes workflow, template, run and validate on existing controls', () => {
  const props = chromeProps(createEmptyGraph('Example'));
  const graph = props.graph;
  const { rerender } = render(<StudioChrome {...props} />);
  expect(screen.getByRole('button', { name: 'Validate' }).getAttribute('aria-description')).toBe(STUDIO_TERMS.validate);
  expect(screen.getByRole('button', { name: 'Run' }).getAttribute('aria-description')).toBe(STUDIO_TERMS.run);
  const workflowTab = screen.getByRole('tab', { name: 'Example — local draft' });
  expect(workflowTab.getAttribute('aria-description')).toContain(`${STUDIO_TERMS.workflow} ${STUDIO_TERMS.template}`);
  expect(workflowTab.getAttribute('title')).toContain('Local draft');
  expect(screen.getByRole('button', { name: 'Tools' }).getAttribute('aria-description')).toContain(STUDIO_TERMS.template);
  expect(screen.getByRole('button', { name: 'New workflow tab' }).getAttribute('aria-description'))
    .toContain(STUDIO_TERMS.workflow);
  expect(screen.queryByRole('button', { name: 'Idle' })).toBeNull();
  rerender(<StudioChrome {...props} runActivity={{ ...props.runActivity, activeNodeTitle: 'Long-running training node' }} />);
  expect(screen.getByRole('button', { name: 'Active: Long-running training node' }).getAttribute('title'))
    .toBe('Active: Long-running training node');

  const outputs = ['left', 'right'].map((id) => ({ id, type: 'generator', position: { x: 0, y: 0 }, params: {} }));
  const nodeTypeMap = new Map([['generator', { type: 'generator', title: 'Generate', category: 'core', role: 'inference_sink' }]]);
  const onRunOutputChange = vi.fn();
  const multiOutputProps = { ...props, graph: { ...graph, nodes: outputs }, nodeTypeMap, runOutputs: outputs, onRunOutputChange };
  rerender(<StudioChrome {...multiOutputProps} />);
  const run = screen.getByRole('button', { name: 'Run' });
  expect(run).toHaveProperty('disabled', true);
  expect(screen.getByRole('button', { name: 'Validate' })).toHaveProperty('disabled', true);
  fireEvent.change(screen.getByRole('combobox', { name: 'Run output' }), { target: { value: 'right' } });
  expect(onRunOutputChange).toHaveBeenCalledWith('right');
  rerender(<StudioChrome {...multiOutputProps} runOutputId="right" />);
  fireEvent.click(run);
  expect(props.launchGraph).toHaveBeenCalledWith('right');
  rerender(<StudioChrome {...multiOutputProps} activeTabId="another-tab" />);
  expect(run).toHaveProperty('disabled', true);
});

it('visibly and accessibly distinguishes template, saved, restored draft and unsaved tabs', () => {
  const base = createEmptyGraph('Base');
  const template = makeEditorTab({ ...base, name: 'Template copy' }, 'template-tab', 'template');
  const saved = makeEditorTab({ ...base, name: 'Saved copy' }, 'saved-tab', 'saved');
  saved.workflowId = 'saved-copy';
  const restored = makeEditorTab({ ...base, name: 'Restored copy' }, 'restored-tab', 'draft');
  restored.restoredDraft = true;
  const dirty = makeEditorTab({ ...base, name: 'Dirty copy' }, 'dirty-tab', 'saved');
  dirty.workflowId = 'dirty-copy';
  dirty.graph = { ...dirty.graph, name: 'Dirty copy edited' };
  const props = chromeProps(dirty.graph, {
    tabs: [template, saved, restored, dirty], activeTabId: 'dirty-tab',
  });
  render(<StudioChrome {...props} />);

  const expectations: Array<[typeof template, string, string, string]> = [
    [template, 'Template copy', 'built-in template copy', 'Template'],
    [saved, 'Saved copy', 'saved workflow', 'Saved'],
    [restored, 'Restored copy', 'restored local draft', 'Restored draft'],
    [dirty, 'Dirty copy edited', 'unsaved changes', 'Unsaved'],
  ];
  for (const [tab, name, accessible, badge] of expectations) {
    const button = screen.getByRole('tab', { name: `${name} — ${accessible}` });
    expect(button.querySelector('.workflow-tab-label')?.textContent).toBe(name);
    expect(button.querySelector('.workflow-tab-state')?.textContent).toBe(badge);
    expect(button.closest('.workflow-tab')?.getAttribute('data-workflow-state')).toBe(workflowTabStatus(tab).kind);
    expect(button.getAttribute('title')).toContain(name);
  }
  expect(screen.getByRole('tab', { name: 'Template copy — built-in template copy' }).getAttribute('aria-description'))
    .toContain('built-in template');
  expect(screen.getByRole('tab', { name: 'Dirty copy edited — unsaved changes' }).getAttribute('aria-description'))
    .toContain('Unsaved changes since the last explicit save');
});

function chromeProps(
  graph: ReturnType<typeof createEmptyGraph>,
  overrides: Partial<ComponentProps<typeof StudioChrome>> = {},
): ComponentProps<typeof StudioChrome> {
  return {
    graph, tabs: [makeEditorTab(graph, 'tab')], activeTabId: 'tab',
    sidebarPinned: false, sidebarOpen: false, canvasToolbarOpen: false, rightPanelVisible: false,
    sidebarQuery: '', sidebarGroups: new Map(), sidebarGroupColors: catColors,
    collapsedCats: new Set(), sidebarGrouping: 'type', theme: 'midnight', selectedRun: null,
    statusMessage: 'Idle', runStatus: 'idle', runProgress: '0%', progressNum: 0, isLaunching: false,
    runActivity: { stageLabel: 'Idle', activeNodeTitle: null } as ComponentProps<typeof StudioChrome>['runActivity'],
    setSidebarPinned: vi.fn(), setSidebarOpen: vi.fn(), setCanvasToolbarOpen: vi.fn(),
    onToggleRightPanel: vi.fn(), setSidebarQuery: vi.fn(), toggleCategory: vi.fn(),
    collapseAllGroups: vi.fn(), expandAllGroups: vi.fn(), setSidebarGrouping: vi.fn(),
    onThemeChange: vi.fn(), validateGraph: vi.fn(), launchGraph: vi.fn(), stopRun: vi.fn(),
    createTab: vi.fn(), setActiveTabId: vi.fn(), closeTab: vi.fn(), onSidebarNodeAdd: vi.fn(),
    onSidebarNodeDragStart: vi.fn(), onSidebarNodeDragEnd: vi.fn(), onActiveNodeClick: vi.fn(),
    ...overrides,
  };
}
