import { useState } from "react";
import type { GraphNode, GraphSpec } from "./studio-types";

type Version = { id: string; createdAt: string; graph: GraphSpec };
type Subgraph = { id: string; name: string; source?: string; createdAt?: string; nodes: GraphNode[]; edges: GraphSpec["edges"] };
const VERSION_KEY = "arrietty:workflow-versions";
const SUBGRAPH_KEY = "arrietty:subgraphs";

function readList<T>(key: string): T[] {
  try {
    const value = JSON.parse(localStorage.getItem(key) || "[]");
    return Array.isArray(value) ? value : [];
  } catch {
    return [];
  }
}

function versionDiff(version: GraphSpec, current: GraphSpec) {
  const currentNodes = new Map(current.nodes.map((node) => [node.id, node]));
  const versionNodeIds = new Set(version.nodes.map((node) => node.id));
  const addedNodes = version.nodes.filter((node) => !currentNodes.has(node.id)).length;
  const removedNodes = current.nodes.filter((node) => !versionNodeIds.has(node.id)).length;
  const changed = version.nodes.filter((node) => {
    const previous = currentNodes.get(node.id);
    return previous && (previous.type !== node.type || JSON.stringify(previous.params) !== JSON.stringify(node.params));
  }).length;
  const edgeKey = (edge: GraphSpec["edges"][number]) => JSON.stringify([edge.source, edge.source_port, edge.target, edge.target_port]);
  const currentEdges = new Set(current.edges.map(edgeKey));
  const versionEdges = new Set(version.edges.map(edgeKey));
  const addedLinks = [...versionEdges].filter((edge) => !currentEdges.has(edge)).length;
  const removedLinks = [...currentEdges].filter((edge) => !versionEdges.has(edge)).length;
  return `Nodes +${addedNodes} / −${removedNodes} · Links +${addedLinks} / −${removedLinks} · ${changed} node settings changed`;
}

function formatLibraryDate(value: string | undefined) {
  if (!value) return null;
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? null : date.toLocaleString();
}

function libraryDateLabel(value: string | undefined) {
  const formatted = formatLibraryDate(value);
  return formatted ? `Date: ${formatted}` : "Date not recorded";
}

function subgraphProvenance(subgraph: Subgraph) {
  const source = subgraph.source?.trim();
  return `${source ? `Source: ${source}` : "Source not recorded"} / ${libraryDateLabel(subgraph.createdAt)}`;
}

function subgraphSummary(subgraph: Subgraph) {
  return `${subgraphProvenance(subgraph)} / ${subgraph.nodes.length} nodes, ${subgraph.edges.length} links`;
}

export function WorkflowLibraryPanel({ graph, selectedNodeId, onReplace, onMerge }: {
  graph: GraphSpec;
  selectedNodeId: string | null;
  onReplace: (graph: GraphSpec) => void;
  onMerge: (nodes: GraphNode[], edges: GraphSpec["edges"]) => void;
}) {
  const [versions, setVersions] = useState<Version[]>(() => readList(VERSION_KEY));
  const [subgraphs, setSubgraphs] = useState<Subgraph[]>(() => readList(SUBGRAPH_KEY));
  const [query, setQuery] = useState("");
  const [preview, setPreview] = useState<Version | Subgraph | null>(null);
  const [error, setError] = useState<string | null>(null);
  const persist = <T,>(key: string, next: T[], commit: (value: T[]) => void) => {
    try {
      localStorage.setItem(key, JSON.stringify(next));
      commit(next);
      setError(null);
    } catch {
      setError("Browser storage is unavailable. The library was not updated.");
    }
  };
  const filter = query.trim().toLowerCase();
  const matches = (...values: (string | undefined)[]) => values.some((value) => value?.toLowerCase().includes(filter));
  const matchingVersions = versions.filter((version) => matches(version.graph.name, version.createdAt, new Date(version.createdAt).toLocaleString()));
  const matchingSubgraphs = subgraphs.filter((subgraph) => matches(subgraph.name, subgraph.source, subgraph.createdAt));
  const saveVersion = () => persist(VERSION_KEY, [
    { id: crypto.randomUUID(), createdAt: new Date().toISOString(), graph: structuredClone(graph) },
    ...versions,
  ], setVersions);
  const saveSubgraph = () => {
    if (!selectedNodeId) return;
    const ids = new Set([selectedNodeId]);
    graph.edges.forEach((edge) => {
      if (edge.source === selectedNodeId) ids.add(edge.target);
      if (edge.target === selectedNodeId) ids.add(edge.source);
    });
    const nodes = graph.nodes.filter((node) => ids.has(node.id));
    const edges = graph.edges.filter((edge) => ids.has(edge.source) && ids.has(edge.target));
    persist(SUBGRAPH_KEY, [{
      id: crypto.randomUUID(), name: `${graph.name} / ${selectedNodeId}`, source: graph.name,
      createdAt: new Date().toISOString(), nodes, edges,
    }, ...subgraphs], setSubgraphs);
  };
  function libraryRow(item: Version | Subgraph) {
    const snapshot = "graph" in item;
    const name = snapshot ? item.graph.name : item.name;
    const date = formatLibraryDate(item.createdAt) ?? "Date not recorded";
    const expanded = preview === item;
    return (
      <div key={(snapshot ? "version-" : "branch-") + item.id}>
        <button type="button" className="workflow-library-row" aria-expanded={expanded}
          onClick={() => setPreview(expanded ? null : item)}>
          <span>{name}</span>
          <small>{snapshot ? date : subgraphSummary(item)}</small>
          <span aria-hidden="true">{expanded ? "↑" : "→"}</span>
        </button>
        {expanded ? (
          <div className="runtime-callout" role="group" aria-label="Library item preview">
            <strong>{name}</strong>
            <small>{snapshot ? date + " / " + versionDiff(item.graph, graph) : subgraphSummary(item)}</small>
            <div className="drawer-actions">
              <button type="button" className="drawer-btn" onClick={() => {
                if (snapshot) onReplace(structuredClone(item.graph));
                else onMerge(structuredClone(item.nodes), structuredClone(item.edges));
                setPreview(null);
              }}>{snapshot ? "Restore into current workflow" : "Insert branch"}</button>
              <button type="button" className="drawer-btn drawer-btn-subtle" onClick={() => setPreview(null)}>Cancel</button>
            </div>
          </div>
        ) : null}
      </div>
    );
  }

  return (
    <>
      <section className="drawer-card workflow-library">
        <div className="drawer-section-header"><h2>Versions &amp; subgraphs</h2></div>
        <p className="review-hint">A snapshot saves the whole workflow. A branch saves the selected node and its direct neighbors.</p>
        <div className="drawer-actions drawer-actions--grid">
          <button type="button" className="drawer-btn drawer-btn-primary" onClick={saveVersion}>Snapshot version</button>
          <button type="button" className="drawer-btn" disabled={!selectedNodeId} onClick={saveSubgraph}>Save branch</button>
        </div>
        {error ? <p role="alert">{error}</p> : null}
      </section>
      <section className="drawer-card workflow-library">
        <label className="drawer-list-search-label">
          Search versions and branches
          <input className="drawer-list-search" type="search" value={query}
            onChange={(event) => { setQuery(event.currentTarget.value); setPreview(null); }} />
        </label>
        {!matchingVersions.length && !matchingSubgraphs.length ? <p className="drawer-empty">No matching versions or branches.</p> : null}
        {matchingVersions.length ? <h3>Snapshots</h3> : null}
        {matchingVersions.map(libraryRow)}
        {matchingSubgraphs.length ? <h3>Branches</h3> : null}
        {matchingSubgraphs.map(libraryRow)}
      </section>
    </>
  );
}
