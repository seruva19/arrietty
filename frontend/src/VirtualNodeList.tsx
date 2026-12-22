import {
  useCallback, useLayoutEffect, useMemo, useRef, useState,
  type DragEvent, type KeyboardEvent as ReactKeyboardEvent, type ReactNode,
} from 'react';
import { ChevronIcon } from './studio-icons';
import { ReleaseReadinessBadges } from './ReleaseReadinessBadges';
import type { CatalogNodeType } from './studio-types';
import {
  CategoryGroups, catColors, categoryLabel, groupByBackend, isBackendGroupedCategory,
  type SidebarGrouping,
} from './studio-ui';

const PADDING = 6;
const HEADER_ESTIMATE = 30;
const NODE_ESTIMATE = 60;
const FALLBACK_HEIGHT = 360;
const OVERSCAN = 4;

type Row =
  | { kind: 'category'; key: string; category: string; count: number; collapsed: boolean }
  | { kind: 'backend'; key: string; label: string; count: number }
  | { kind: 'node'; key: string; node: CatalogNodeType; nodePosition: number; backendLabel: string | undefined };

type Props = {
  groups: Map<string, CatalogNodeType[]>;
  groupColors: Record<string, string>;
  collapsed: Set<string>;
  query: string;
  grouping: SidebarGrouping;
  visible: boolean;
  selected: CatalogNodeType | null;
  onToggleCategory: (category: string) => void;
  onAddNode?: (node: CatalogNodeType) => void;
  onSelectNode: (node: CatalogNodeType) => void;
  onDragStart: (event: DragEvent, node: CatalogNodeType) => void;
  onDragEnd: () => void;
};

function indexAt(positions: number[], offset: number): number {
  const count = positions.length - 1;
  if (!count) return 0;
  let low = 0;
  let high = count;
  while (low < high) {
    const middle = Math.floor((low + high + 1) / 2);
    if (positions[middle] <= offset) low = middle;
    else high = middle - 1;
  }
  return Math.min(low, count - 1);
}

function MeasuredRow({ rowKey, index, nodePosition, nodeCount, top, measurementEpoch, register, measure, children }: {
  rowKey: string;
  index: number;
  nodePosition: number | undefined;
  nodeCount: number;
  top: number;
  measurementEpoch: number;
  register: (key: string, element: HTMLDivElement | null) => void;
  measure: (key: string, height: number) => void;
  children: ReactNode;
}) {
  const rowRef = useRef<HTMLDivElement | null>(null);
  const bind = useCallback((element: HTMLDivElement | null) => {
    rowRef.current = element;
    register(rowKey, element);
  }, [register, rowKey]);

  useLayoutEffect(() => {
    const element = rowRef.current;
    if (!element) return;
    const update = () => measure(rowKey, element.getBoundingClientRect().height);
    update();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(update);
    observer.observe(element);
    return () => observer.disconnect();
  }, [measurementEpoch, measure, rowKey]);

  return <div
    ref={bind}
    className='sidebar-virtual-row'
    data-virtual-index={index}
    role={nodePosition === undefined ? 'presentation' : 'listitem'}
    aria-posinset={nodePosition}
    aria-setsize={nodePosition === undefined ? undefined : nodeCount}
    style={{ position: 'absolute', left: PADDING, right: PADDING, top }}
  >{children}</div>;
}

export function VirtualNodeList({
  groups, groupColors, collapsed, query, grouping, visible, selected,
  onToggleCategory, onSelectNode, onAddNode, onDragStart, onDragEnd,
}: Props) {
  const listRef = useRef<HTMLDivElement | null>(null);
  const elements = useRef(new Map<string, HTMLDivElement>());
  const heights = useRef(new Map<string, number>());
  const widthRef = useRef(0);
  const pendingFocus = useRef<string | null>(null);
  const [revision, setRevision] = useState(0);
  const [measurementEpoch, setMeasurementEpoch] = useState(0);
  const [viewport, setViewport] = useState({ scrollTop: 0, height: FALLBACK_HEIGHT });
  const [focusedKey, setFocusedKey] = useState<string | null>(null);
  const [draggedKey, setDraggedKey] = useState<string | null>(null);

  const { rows, nodeCount } = useMemo(() => {
    const result: Row[] = [];
    let nodeCount = 0;
    const labelNodes = groups instanceof CategoryGroups
      ? groups.labelNodes : [...groups.values()].flat();
    const addNode = (category: string, node: CatalogNodeType, backendLabel?: string) => {
      result.push({
        kind: 'node', key: JSON.stringify(['node', category, node.type]),
        node, nodePosition: ++nodeCount, backendLabel,
      });
    };
    for (const [category, nodes] of groups) {
      const isCollapsed = collapsed.has(category);
      result.push({
        kind: 'category', key: JSON.stringify(['category', category]),
        category, count: nodes.length, collapsed: isCollapsed,
      });
      if (isCollapsed) continue;
      if (grouping === 'type' && isBackendGroupedCategory(category)) {
        for (const backend of groupByBackend(nodes, labelNodes)) {
          result.push({
            kind: 'backend', key: JSON.stringify(['backend', category, backend.backend]),
            label: backend.label, count: backend.nodes.length,
          });
          for (const node of backend.nodes) addNode(category, node, backend.label);
        }
      } else {
        for (const node of nodes) addNode(category, node);
      }
    }
    return { rows: result, nodeCount };
  }, [groups, collapsed, grouping]);
  const rowIndex = useMemo(() => new Map(rows.map((row, index) => [row.key, index] as const)), [rows]);
  const positions = useMemo(() => {
    const result = [PADDING];
    for (const row of rows) {
      const height = heights.current.get(row.key) ?? (row.kind === 'node' ? NODE_ESTIMATE : HEADER_ESTIMATE);
      result.push(result[result.length - 1] + height);
    }
    return result;
  }, [rows, revision]);
  const totalHeight = positions[positions.length - 1] + PADDING;

  const refreshViewport = useCallback(() => {
    const element = listRef.current;
    if (!element) return;
    const width = element.clientWidth;
    if (width > 0 && widthRef.current > 0 && width !== widthRef.current) {
      heights.current.clear();
      setRevision((current) => current + 1);
      setMeasurementEpoch((current) => current + 1);
    }
    if (width > 0) widthRef.current = width;
    const height = element.clientHeight || FALLBACK_HEIGHT;
    const scrollTop = element.scrollTop;
    setViewport((current) => current.height === height && current.scrollTop === scrollTop
      ? current : { height, scrollTop });
  }, []);

  useLayoutEffect(() => {
    refreshViewport();
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(refreshViewport);
    if (observer && listRef.current) observer.observe(listRef.current);
    window.addEventListener('resize', refreshViewport);
    return () => {
      observer?.disconnect();
      window.removeEventListener('resize', refreshViewport);
    };
  }, [refreshViewport]);

  useLayoutEffect(() => {
    pendingFocus.current = null;
    setFocusedKey(null);
    if (listRef.current) listRef.current.scrollTop = 0;
    refreshViewport();
  }, [query, grouping, refreshViewport]);

  useLayoutEffect(() => {
    refreshViewport();
  }, [selected?.type, visible, refreshViewport]);

  useLayoutEffect(() => {
    const element = listRef.current;
    if (!element) return;
    const maximum = Math.max(0, totalHeight - (element.clientHeight || FALLBACK_HEIGHT));
    if (element.scrollTop > maximum) {
      element.scrollTop = maximum;
      refreshViewport();
    }
  }, [totalHeight, viewport.height, refreshViewport]);

  useLayoutEffect(() => {
    if (focusedKey && !rowIndex.has(focusedKey)) {
      setFocusedKey(null);
      if (visible && document.activeElement === document.body) listRef.current?.focus({ preventScroll: true });
    }
  }, [focusedKey, rowIndex, visible]);

  const register = useCallback((key: string, element: HTMLDivElement | null) => {
    if (element) elements.current.set(key, element);
    else elements.current.delete(key);
  }, []);
  const measure = useCallback((key: string, height: number) => {
    if (!Number.isFinite(height) || height <= 0) return;
    const previous = heights.current.get(key);
    if (previous !== undefined && Math.abs(previous - height) < 0.25) return;
    heights.current.set(key, height);
    setRevision((current) => current + 1);
  }, []);

  useLayoutEffect(() => {
    const key = pendingFocus.current;
    if (!visible) {
      pendingFocus.current = null;
      return;
    }
    if (!key) return;
    const button = elements.current.get(key)?.querySelector<HTMLButtonElement>('button');
    if (button) {
      pendingFocus.current = null;
      button.focus({ preventScroll: true });
    }
  });

  function focusIndex(index: number) {
    const row = rows[index];
    const element = listRef.current;
    if (!row || row.kind === 'backend' || !element) return;
    const height = element.clientHeight || viewport.height;
    const maximum = Math.max(0, totalHeight - height);
    let scrollTop = element.scrollTop;
    if (positions[index] < scrollTop) scrollTop = positions[index];
    else if (positions[index + 1] > scrollTop + height) scrollTop = positions[index + 1] - height;
    element.scrollTop = Math.max(0, Math.min(maximum, scrollTop));
    const actualTop = element.scrollTop;
    pendingFocus.current = row.key;
    setFocusedKey(row.key);
    setViewport((current) => current.height === height && current.scrollTop === actualTop
      ? current : { height, scrollTop: actualTop });
    const button = elements.current.get(row.key)?.querySelector<HTMLButtonElement>('button');
    if (button) {
      pendingFocus.current = null;
      button.focus({ preventScroll: true });
    }
  }

  function nextFocusable(start: number, direction: 1 | -1): number {
    for (let index = start; index >= 0 && index < rows.length; index += direction) {
      if (rows[index].kind !== 'backend') return index;
    }
    return -1;
  }

  function onKeyDown(event: ReactKeyboardEvent<HTMLDivElement>) {
    if (event.altKey || event.ctrlKey || event.metaKey || !rows.length) return;
    const target = event.target instanceof Element ? event.target.closest<HTMLElement>('[data-virtual-index]') : null;
    const current = target ? Number(target.dataset.virtualIndex) : -1;
    if (!target || !Number.isInteger(current)) {
      let next = -1;
      if (event.key === 'ArrowDown' || event.key === 'Home') next = nextFocusable(0, 1);
      else if (event.key === 'ArrowUp' || event.key === 'End') next = nextFocusable(rows.length - 1, -1);
      if (next >= 0) {
        event.preventDefault();
        focusIndex(next);
      }
      return;
    }
    let next: number;
    if (event.key === 'Tab') {
      const direction: 1 | -1 = event.shiftKey ? -1 : 1;
      next = nextFocusable(current + direction, direction);
    } else if (event.key === 'ArrowDown') next = nextFocusable(current + 1, 1);
    else if (event.key === 'ArrowUp') next = nextFocusable(current - 1, -1);
    else if (event.key === 'Home') next = nextFocusable(0, 1);
    else if (event.key === 'End') next = nextFocusable(rows.length - 1, -1);
    else return;
    if (next < 0) {
      if (event.key !== 'Tab') event.preventDefault();
      return;
    }
    event.preventDefault();
    focusIndex(next);
  }

  const maximum = Math.max(0, totalHeight - viewport.height);
  const scrollTop = Math.max(0, Math.min(viewport.scrollTop, maximum));
  const first = rows.length ? Math.max(0, indexAt(positions, scrollTop) - OVERSCAN) : 0;
  const end = rows.length ? Math.min(rows.length, indexAt(positions, scrollTop + viewport.height) + OVERSCAN + 1) : 0;
  const rendered = new Set<number>();
  for (let index = first; index < end; index += 1) rendered.add(index);
  for (const key of [focusedKey, draggedKey]) {
    const index = key === null ? undefined : rowIndex.get(key);
    if (index !== undefined) rendered.add(index);
  }
  // Keep the current header mounted even after it leaves the overscan window.
  let sticky = rows.length ? indexAt(positions, scrollTop) : -1;
  while (sticky >= 0 && rows[sticky].kind !== 'category') sticky--;
  let nextHeader = sticky + 1;
  while (nextHeader < rows.length && rows[nextHeader].kind !== 'category') nextHeader++;
  if (sticky >= 0) rendered.add(sticky);
  const renderedIndices = [...rendered].sort((left, right) => left - right);

  return <div
    ref={listRef}
    className='sidebar-nodes'
    role='region'
    aria-label='Node library results. Use arrow keys, Home or End to navigate.'
    tabIndex={-1}
    onScroll={refreshViewport}
    onKeyDown={onKeyDown}
    onFocus={(event) => {
      const rowElement = (event.target as HTMLElement).closest<HTMLElement>('[data-virtual-index]');
      if (!rowElement || !event.currentTarget.contains(rowElement)) return;
      const index = Number(rowElement.dataset.virtualIndex);
      if (Number.isInteger(index) && rows[index]) setFocusedKey(rows[index].key);
    }}
    onBlur={(event) => {
      if (!(event.relatedTarget instanceof Node) || !event.currentTarget.contains(event.relatedTarget)) {
        setFocusedKey(null);
      }
    }}
  >
    <div className='sidebar-virtual-content' role='list' aria-label='Node categories and types' style={{ height: totalHeight }}>
      {renderedIndices.map((index) => {
        const row = rows[index];
        let content: ReactNode;
        if (row.kind === 'category') {
          content = <div className={`sidebar-category ${row.collapsed ? 'collapsed' : ''}`}>
            <button type='button' className='sidebar-category-header' onClick={() => onToggleCategory(row.category)} aria-expanded={!row.collapsed}
              aria-label={`${grouping === 'type' ? categoryLabel(row.category) : row.category} ${row.count}`}>
              <span className='sidebar-category-dot' style={{ background: groupColors[row.category] || catColors[row.category] || '#6b7280' }} aria-hidden='true' />
              <span>{grouping === 'type' ? categoryLabel(row.category) : row.category}</span>
              <span className='sidebar-category-count'>{row.count}</span>
              <ChevronIcon className='sidebar-category-arrow' />
            </button>
          </div>;
        } else if (row.kind === 'backend') {
          // The model label is also included in each node's accessible text, so
          // it remains available when this virtualized subheader is unmounted.
          content = <div
            className='sidebar-node-meta sidebar-backend-header'
            aria-hidden='true'
            style={{ padding: '4px 8px 4px 18px', fontWeight: 600 }}
          >{row.label} ({row.count})</div>;
        } else {
          const node = row.node;
          content = <button
            type='button'
            className='sidebar-node-item'
            draggable
            onDragStart={(event) => { setDraggedKey(row.key); onDragStart(event, node); }}
            onDragEnd={() => { setDraggedKey(null); onDragEnd(); }}
            onFocus={() => onSelectNode(node)}
            onDoubleClick={() => onAddNode?.(node)}
            onClick={() => onSelectNode(node)}
            aria-pressed={selected?.type === node.type}
            title={node.description || node.title}
          >
            <span className='sidebar-node-item-dot' style={{ background: catColors[node.category] || '#6b7280' }} aria-hidden='true' />
            <span className='sidebar-node-copy'>
              <span className='sidebar-node-title'>{node.title}</span>
              <span className='sidebar-node-meta'>{row.backendLabel || (node.backend ? String(node.backend).replace('shao', 'Shao') : node.category)}</span>
              {node.release_readiness ? <ReleaseReadinessBadges readiness={node.release_readiness} compact /> : null}
            </span>
          </button>;
        }
        return <MeasuredRow
          key={row.key}
          rowKey={row.key}
          index={index}
          nodePosition={row.kind === 'node' ? row.nodePosition : undefined}
          nodeCount={nodeCount}
          top={index === sticky
            ? Math.min(scrollTop, positions[nextHeader] - (positions[index + 1] - positions[index]))
            : positions[index]}
          measurementEpoch={measurementEpoch}
          register={register}
          measure={measure}
        >{content}</MeasuredRow>;
      })}
    </div>
  </div>;
}
