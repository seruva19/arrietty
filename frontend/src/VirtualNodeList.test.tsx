import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { VirtualNodeList } from './VirtualNodeList';
import { catColors, groupByCategory, groupByModel } from './studio-model';
import type { CatalogNodeType } from './studio-types';

afterEach(cleanup);

function listProps(groups: Map<string, CatalogNodeType[]>) {
  return {
    groups, groupColors: catColors, collapsed: new Set<string>(), query: '',
    grouping: 'type' as const, visible: true, selected: null,
    onToggleCategory: vi.fn(), onSelectNode: vi.fn(),
    onDragStart: vi.fn(), onDragEnd: vi.fn(),
  };
}

describe('VirtualNodeList backend groups', () => {
  it('uses stable category controls, readable backend labels and node-only set sizes', () => {
    const catalog: CatalogNodeType[] = [
      { type: 'model_lumina', title: 'Lumina-T2Music Model', category: 'model', role: 'model_source', backend: 'lumina_t2music' },
      { type: 'runtime_lumina', title: 'Runtime Profile', category: 'runtime', backend: 'lumina_t2music' },
      { type: 'trainer_lumina', title: 'A Trainer', category: 'trainer', backend: 'lumina_t2music' },
      { type: 'checkpointing', title: 'Checkpointing', category: 'trainer' },
      { type: 'sampler_lumina', title: 'A Sampler', category: 'sampler', backend: 'lumina_t2music' },
    ];
    const nodes = catalog.filter((node) => node.category !== 'model');
    const props = listProps(groupByCategory(nodes, catalog));
    const { container, rerender } = render(<VirtualNodeList {...props} />);
    expect([...container.querySelectorAll('.sidebar-backend-header')].map((element) => element.textContent))
      .toEqual(['Shared (1)', 'Lumina-T2Music (1)', 'Lumina-T2Music (1)', 'Lumina-T2Music (1)']);
    const items = screen.getAllByRole('listitem');
    expect(items).toHaveLength(4);
    expect(items.map((item) => item.getAttribute('aria-posinset'))).toEqual(['1', '2', '3', '4']);
    expect(items.every((item) => item.getAttribute('aria-setsize') === '4')).toBe(true);

    const trainerHeader = screen.getByRole('button', { name: /^Trainer 2/ });
    fireEvent.click(trainerHeader);
    expect(props.onToggleCategory).toHaveBeenCalledWith('trainer');
    act(() => trainerHeader.focus());
    fireEvent.keyDown(trainerHeader, { key: 'ArrowDown' });
    expect(document.activeElement?.textContent).toContain('Checkpointing');
    fireEvent.click(screen.getByRole('button', { name: /^Checkpointing/ }));
    expect(props.onSelectNode).toHaveBeenCalledWith(nodes.find((node) => node.type === 'checkpointing'));

    rerender(<VirtualNodeList {...props} collapsed={new Set(['trainer'])} />);
    expect(screen.getByRole('button', { name: /^Trainer 2/ }).getAttribute('aria-expanded')).toBe('false');
    expect(screen.getAllByRole('listitem')).toHaveLength(2);
    expect(screen.getAllByRole('listitem').every((item) => item.getAttribute('aria-setsize') === '2')).toBe(true);

    const trainer = nodes.find((node) => node.type === 'trainer_lumina')!;
    rerender(<VirtualNodeList {...props} groups={groupByCategory([trainer], catalog)} query='Trainer' />);
    expect(container.querySelector('.sidebar-backend-header')?.textContent).toBe('Lumina-T2Music (1)');
    expect(screen.getAllByRole('listitem')[0].getAttribute('aria-setsize')).toBe('1');

    rerender(<VirtualNodeList {...props} groups={groupByModel(nodes, catalog)} grouping='model' />);
    expect(container.querySelectorAll('.sidebar-backend-header')).toHaveLength(0);
    expect(screen.getByRole('button', { name: /^Lumina-T2Music 3/ })).toBeTruthy();
    expect(screen.getAllByRole('listitem')).toHaveLength(4);
  });

  it('virtualizes, pins focused and dragged nodes, and navigates to the actual last node', () => {
    const nodes: CatalogNodeType[] = Array.from({ length: 100 }, (_, index) => ({
      type: `node_${index}`, title: `Node ${index}`, category: 'runtime',
    }));
    const props = listProps(groupByCategory(nodes));
    const { container } = render(<VirtualNodeList {...props} />);
    const region = screen.getByRole('region', { name: /Node library results/ });
    const first = screen.getByText('Node 0').closest('button')!;
    expect(screen.queryByText('Node 99')).toBeNull();
    expect(screen.getAllByRole('listitem').length).toBeLessThan(100);
    expect(screen.getAllByRole('listitem').every((item) => item.getAttribute('aria-setsize') === '100')).toBe(true);

    act(() => first.focus());
    region.scrollTop = 3000;
    fireEvent.scroll(region);
    expect(container.contains(first)).toBe(true);
    fireEvent.dragStart(first);
    act(() => first.blur());
    fireEvent.scroll(region);
    expect(container.contains(first)).toBe(true);
    fireEvent.dragEnd(first);
    expect(container.contains(first)).toBe(false);

    act(() => region.focus());
    fireEvent.keyDown(region, { key: 'End' });
    expect(document.activeElement?.textContent).toContain('Node 99');
    const last = screen.getByText('Node 99').closest('[role="listitem"]');
    expect(last?.getAttribute('aria-posinset')).toBe('100');
    expect(last?.getAttribute('aria-setsize')).toBe('100');
  });
});

it("reserves header space for filtered results and keeps the header mounted on scroll", () => {
  const nodes = Array.from({ length: 60 }, (_, i) => ({ type: String(i), title: "Data " + i, category: "data" }));
  const { container, rerender } = render(<VirtualNodeList {...listProps(groupByCategory(nodes, nodes))} />);
  const region = screen.getByRole("region");
  fireEvent.scroll(region, { target: { scrollTop: 650 } });
  const header = () => container.querySelector<HTMLElement>(".sidebar-category")!.parentElement!;
  expect(header().style.top).toBe("650px");
  rerender(<VirtualNodeList {...listProps(groupByCategory(nodes.slice(0, 1), nodes))} query="Data 0" />);
  expect(parseFloat(screen.getByRole("listitem").style.top) - parseFloat(header().style.top)).toBeGreaterThanOrEqual(30);
});
