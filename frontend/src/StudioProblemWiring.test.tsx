import { useState } from 'react';
import { fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { StudioShell } from './StudioShell';
import type { StudioShellProps } from './studio-shell-types';
import type { GraphSpec } from './studio-types';
import { GRAPH_VERSION } from './studio-version';

vi.mock('./StudioWorkspace', () => ({ StudioWorkspace: () => null }));

const graph: GraphSpec = {
  version: GRAPH_VERSION, name: 'Demo', nodes: [{ id: 'node-a', type: 'demo', params: {}, position: { x: 0, y: 0 } }], edges: [],
};

describe('shell validation wiring', () => {
  it('opens and closes recent events from the keyboard and exposes complete messages', async () => {
    const message = 'A long status message with details';
    const props = {
      graph, catalog: { version: 8, node_types: [], templates: [], saved_workflows: [] },
      tabs: [{ id: 'tab-a', graph, selectedNodeId: null }], activeTabId: 'tab-a',
      sidebarPinned: false, sidebarOpen: false, canvasToolbarOpen: false,
      rightPanelOpen: false, rightPanelPinned: false, rightPanelMode: 'workflow',
      sidebarQuery: '', sidebarGroups: new Map(), sidebarGroupColors: {}, collapsedCats: new Set(), sidebarGrouping: 'type',
      theme: 'midnight', selectedRun: null, statusMessage: message,
      statusFeed: [{ id: 'event-1', level: 'info', message, timestamp: '2026-12-01T10:00:00Z' }],
      errorToast: null, runStatus: 'idle', runProgress: '0%', progressNum: 0, isLaunching: false,
      runActivity: { stageLabel: 'Idle', activeNodeId: null, activeNodeTitle: null },
      loadingMessage: null, isWorkflowLoading: false,
    } as unknown as StudioShellProps;
    const { container } = render(<StudioShell {...props} />);
    const trigger = screen.getByRole('button', { name: 'Recent events' });
    expect(trigger.getAttribute('aria-expanded')).toBe('false');
    expect(screen.queryByRole('region', { name: 'Recent events' })).toBeNull();
    const user = userEvent.setup();
    trigger.focus();
    await user.keyboard('{Enter}');
    expect(trigger.getAttribute('aria-expanded')).toBe('true');
    expect(screen.getByRole('region', { name: 'Recent events' })).toBeTruthy();
    expect(container.querySelector('.status-bar-main .status-chip-message')?.getAttribute('title')).toBe(message);
    expect(within(screen.getByRole('region', { name: 'Recent events' })).getByTitle(message)).toBeTruthy();
    await user.keyboard('{Escape}');
    expect(trigger.getAttribute('aria-expanded')).toBe('false');
    expect(screen.queryByRole('region', { name: 'Recent events' })).toBeNull();
    await user.keyboard(' ');
    expect(trigger.getAttribute('aria-expanded')).toBe('true');
    await user.click(trigger);
    expect(trigger.getAttribute('aria-expanded')).toBe('false');
  });

  it('wires the rendered Validate button and retains issues when the panel collapses', () => {
    const validateGraph = vi.fn();
    const onSelectProblem = vi.fn();
    const target = { nodeId: 'node-a', fieldKey: 'path' };
    const props = {
      graph, catalog: { version: 8, node_types: [], templates: [], saved_workflows: [] },
      tabs: [{ id: 'tab-a', graph, selectedNodeId: null }], activeTabId: 'tab-a',
      sidebarPinned: false, sidebarOpen: false, canvasToolbarOpen: false,
      rightPanelOpen: false, rightPanelPinned: false, rightPanelMode: 'workflow',
      sidebarQuery: '', sidebarGroups: new Map(), sidebarGroupColors: {}, collapsedCats: new Set(), sidebarGrouping: 'type',
      theme: 'midnight', selectedRun: null, statusMessage: 'Ready', statusFeed: [], errorToast: null,
      runStatus: 'idle', runProgress: '0%', progressNum: 0, isLaunching: false,
      runActivity: { stageLabel: 'Idle', activeNodeId: null, activeNodeTitle: null },
      loadingMessage: null, isWorkflowLoading: false, validateGraph, onSelectProblem,
      validationPhase: 'complete', isValidating: false,
      problems: [
        { id: 'one', severity: 'error', message: 'Missing input', target },
        { id: 'two', severity: 'warning', message: 'Unmapped warning' },
      ],
    } as unknown as StudioShellProps;
    function Harness() {
      const [open, setOpen] = useState(true);
      return <StudioShell {...props} problemsOpen={open} onToggleProblems={() => setOpen((current) => !current)} />;
    }
    const { container } = render(<Harness />);
    fireEvent.click(screen.getByRole('button', { name: 'Validate' }));
    expect(validateGraph).toHaveBeenCalledOnce();
    expect(screen.getByRole('region', { name: 'Validation problems' })).toBeTruthy();
    expect(container.querySelector('.app-layout')?.classList.contains('problems-open')).toBe(true);
    fireEvent.click(screen.getByRole('button', { name: /Missing input/ }));
    expect(onSelectProblem).toHaveBeenCalledWith(target);
    expect(screen.getByText('Unmapped warning').closest('button')).toBeNull();
    const toggle = screen.getByRole('button', { name: /^Problems:/ });
    expect(toggle.getAttribute('aria-label')).toContain('1 error, 1 warning');
    fireEvent.click(toggle);
    expect(document.getElementById('studio-problems-body')?.hasAttribute('hidden')).toBe(true);
    fireEvent.click(toggle);
    expect(screen.getByText('Missing input')).toBeTruthy();
    expect(screen.getByText('Unmapped warning')).toBeTruthy();
  });
});
