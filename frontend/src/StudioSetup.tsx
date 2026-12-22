import { NodeFieldEditor } from "./NodeFieldEditor";
import type { CatalogNodeType, FieldSpec, GraphSpec } from "./studio-types";

const sinkRoles = new Set(["training_sink", "inference_sink", "evaluation_sink"]);

export function resolveSetupSink(graph: GraphSpec, catalog: ReadonlyMap<string, CatalogNodeType>, selectedId?: string) {
  const sinks = graph.nodes.filter((node) => sinkRoles.has(catalog.get(node.type)?.role || ""));
  if (selectedId !== undefined) return sinks.find((node) => node.id === selectedId) || null;
  if (sinks.length === 1) return sinks[0];
  const trainers = sinks.filter((node) => catalog.get(node.type)?.role === "training_sink");
  return trainers.length === 1 ? trainers[0] : null;
}

export function resolveSetup(graph: GraphSpec, catalog: ReadonlyMap<string, CatalogNodeType>, selectedId?: string) {
  const nodes = new Map(graph.nodes.map((node) => [node.id, node]));
  if (nodes.size !== graph.nodes.length || graph.nodes.some((node) => !catalog.has(node.type))) return null;
  const sink = resolveSetupSink(graph, catalog, selectedId);
  if (!sink) return null;
  const sinkSpec = catalog.get(sink.type)!;
  if (sinkSpec.role !== "training_sink" && sinkSpec.role !== "inference_sink") return null;

  const incoming = new Map<string, string[]>();
  const outgoing = new Map<string, string[]>();
  const indegree = new Map(graph.nodes.map((node) => [node.id, 0]));
  for (const edge of graph.edges) {
    if (!nodes.has(edge.source) || !nodes.has(edge.target)) return null;
    const source = catalog.get(nodes.get(edge.source)!.type)!;
    const target = catalog.get(nodes.get(edge.target)!.type)!;
    if (!source.outputs?.some((port) => port.key === edge.source_port)
      || !target.inputs?.some((port) => port.key === edge.target_port)) return null;
    incoming.set(edge.target, [...(incoming.get(edge.target) || []), edge.source]);
    outgoing.set(edge.source, [...(outgoing.get(edge.source) || []), edge.target]);
    indegree.set(edge.target, indegree.get(edge.target)! + 1);
  }
  const ready = graph.nodes.filter((node) => indegree.get(node.id) === 0).map((node) => node.id);
  let visited = 0;
  while (ready.length) {
    const id = ready.pop()!;
    visited += 1;
    for (const target of outgoing.get(id) || []) {
      const count = indegree.get(target)! - 1;
      indegree.set(target, count);
      if (count === 0) ready.push(target);
    }
  }
  if (visited !== nodes.size) return null;

  const ancestors = new Set([sink.id]);
  const pending = [sink.id];
  while (pending.length) {
    const id = pending.pop()!;
    const role = catalog.get(nodes.get(id)!.type)?.role;
    // The compiler detaches the training side of checkpoint stacks for inference.
    if (sinkSpec.role === "inference_sink" && role === "checkpoint_collection") continue;
    for (const source of incoming.get(id) || []) {
      const sourceRole = catalog.get(nodes.get(source)!.type)?.role || "";
      if (!ancestors.has(source) && !sinkRoles.has(sourceRole)) {
        ancestors.add(source);
        pending.push(source);
      }
    }
  }
  const models = graph.nodes.filter((node) => ancestors.has(node.id) && catalog.get(node.type)?.role === "model_source");
  if (models.length !== 1 || !catalog.get(models[0].type)?.setup) return null;
  const modelBackend = catalog.get(models[0].type)?.backend;
  if (sinkSpec.backend && modelBackend && sinkSpec.backend !== modelBackend) return null;

  // Training output targets are downstream of the trainer. Do not cross into
  // another runnable branch while finding them.
  const downstream = new Set([sink.id]);
  const queue = [sink.id];
  while (queue.length) {
    const id = queue.pop()!;
    for (const target of outgoing.get(id) || []) {
      const role = catalog.get(nodes.get(target)!.type)?.role || "";
      if (!downstream.has(target) && !sinkRoles.has(role)) {
        downstream.add(target);
        queue.push(target);
      }
    }
  }

  const exclusions = sinkSpec.setup?.exclude_fields_by_role || {};
  const resolved = graph.nodes.flatMap((node, index) => {
    const spec = catalog.get(node.type)!;
    if (!spec.setup || (!ancestors.has(node.id) && !(downstream.has(node.id) && spec.role === "output_policy"))) return [];
    const hidden = new Set([...(node.hidden_fields || []), ...(exclusions[spec.role || ""] || [])]);
    const byKey = new Map((spec.fields || []).map((field) => [field.key, field]));
    const fields: FieldSpec[] = spec.setup.fields.flatMap((key) => {
      const field = byKey.get(key);
      return field && !hidden.has(key) ? [field] : [];
    });
    return fields.length ? [{ node, title: spec.title, fields, order: spec.setup.order, index }] : [];
  });
  resolved.sort((a, b) => a.order - b.order || a.index - b.index);
  return resolved.length ? resolved : null;
}

export function StudioSetup({
  groups,
  onParamChange,
  workflowName,
  onLaunch,
  isLaunching = false,
  onOpenGraph,
}: {
  groups: NonNullable<ReturnType<typeof resolveSetup>>;
  onParamChange: (nodeId: string, field: FieldSpec, value: unknown) => void;
  workflowName?: string;
  onLaunch?: () => void;
  isLaunching?: boolean;
  onOpenGraph?: () => void;
}) {
  const summaryRows = groups.flatMap(({ title, node, fields }) =>
    fields.slice(0, 2).map((field) => ({
      key: `${node.id}.${field.key}`,
      section: title,
      label: field.label,
      value: node.params[field.key],
    })),
  );

  return (
    <section className="studio-setup nokey" aria-label="Workflow setup">
      <div className="studio-setup-layout">
        <div className="studio-setup-composer">
          <header className="studio-setup-hero">
            <span className="studio-setup-eyebrow">Guided Composer</span>
            <h2>{workflowName || "Workflow Setup"}</h2>
            <p>Configure the essential parameters below or switch to Graph view for full node-level routing.</p>
          </header>
          {groups.map(({ node, title, fields }, index) => (
            <fieldset key={node.id} className="studio-setup-fields">
              <legend>
                <span className="studio-setup-step">{String(index + 1).padStart(2, "0")}</span>
                <span>{title}</span>
              </legend>
              {fields.map((field) => (
                <NodeFieldEditor key={field.key} field={field} value={node.params[field.key]} params={node.params}
                  onChange={(value) => onParamChange(node.id, field, value)} />
              ))}
            </fieldset>
          ))}
        </div>

        <aside className="studio-setup-stage" aria-label="Output Stage and summary">
          <div className="studio-setup-stage-card">
            <div className="output-stage-head">
              <span className="output-stage-eyebrow">
                <span className={`output-stage-led ${isLaunching ? "output-stage-led--live" : "output-stage-led--ready"}`} aria-hidden="true" />
                Output Stage
              </span>
              <span className="output-stage-mode-pill">{isLaunching ? "RUNNING" : "STANDBY"}</span>
            </div>
            <div className={`output-stage-wave ${isLaunching ? "output-stage-wave--live" : ""}`} aria-hidden="true">
              {[24, 52, 74, 44, 88, 66, 94, 58, 78, 42, 64, 36].map((height, idx) => (
                <span key={idx} className="output-stage-wave-bar is-lora" style={{ height: `${height}%` }} />
              ))}
            </div>
            <dl className="studio-setup-summary">
              {summaryRows.slice(0, 6).map((row) => (
                <div key={row.key} className="studio-setup-summary-row">
                  <dt>{row.label}</dt>
                  <dd>{row.value !== undefined && row.value !== null && row.value !== "" ? String(row.value).slice(0, 48) : "—"}</dd>
                </div>
              ))}
            </dl>
            {onLaunch || onOpenGraph ? (
              <div className="studio-setup-stage-actions">
                {onLaunch ? (
                  <button type="button" className="studio-setup-run-btn" disabled={isLaunching} onClick={onLaunch}>
                    {isLaunching ? "Starting…" : "▶ Run workflow"}
                  </button>
                ) : null}
                {onOpenGraph ? (
                  <button type="button" className="studio-setup-graph-btn" onClick={onOpenGraph}>
                    Inspect patch graph
                  </button>
                ) : null}
              </div>
            ) : null}
          </div>
        </aside>
      </div>
    </section>
  );
}
