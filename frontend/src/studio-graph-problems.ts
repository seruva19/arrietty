import { userErrorMessage } from './studio-api-errors';
import { identifyGraphErrorTarget, type GraphErrorTarget } from './studio-error-focus';
import { fieldIssue, validatePromptSuite, validateSongRegions } from './studio-field-validation';
import type { CatalogNodeType, FieldSpec, GraphNode, GraphSpec } from './studio-types';
import { nodeControlSupport, nodeControlSupportHint } from './studio-node-controls';

export type GraphProblem = {
  id: string;
  severity: string;
  message: string;
  target?: GraphErrorTarget;
};

export type ValidationPhase = 'idle' | 'validating' | 'complete' | 'failed';

/** Ignore editor-only coordinates and selection, but include validation-relevant catalog data. */
export function graphSemanticKey(graph: GraphSpec, types: Map<string, CatalogNodeType>, tabId: string | null): string {
  return JSON.stringify([
    tabId, graph.version, graph.name,
    graph.nodes.map((node) => {
      const type = types.get(node.type);
      return [
        node.id, node.type, node.params, node.hidden_fields || [], node.control_state || 'active',
        node.hide_unused_optional_ports ?? null, type?.title, type?.fields, type?.inputs, type?.outputs, type?.control,
      ];
    }),
    graph.edges.map((edge) => [edge.source, edge.source_port, edge.target, edge.target_port]),
  ]);
}

function record(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown> : null;
}

function text(value: unknown): string | null {
  return typeof value === 'string' && value.trim() ? value.trim() : null;
}

function blank(value: unknown): boolean {
  return value === null || value === undefined || (typeof value === 'string' && !value.trim());
}

/** Only expose a field target when both its node and visible field are unique. */
export function knownFieldTarget(
  graph: GraphSpec, types: Map<string, CatalogNodeType>, nodeId: string, fieldKey: string,
): GraphErrorTarget | null {
  const nodes = graph.nodes.filter((node) => node.id === nodeId);
  if (nodes.length !== 1 || nodes[0].hidden_fields?.includes(fieldKey)) return null;
  const fields = (types.get(nodes[0].type)?.fields || []).filter((field) => field.key === fieldKey);
  return fields.length === 1 ? { nodeId, fieldKey } : null;
}

function bindingStem(key: string): string {
  for (const suffix of ['_path', '_id', '_ref', '_selector', '_value']) {
    if (key.endsWith(suffix)) return key.slice(0, -suffix.length);
  }
  return key;
}

/** Runtime-bound values cannot be inferred solely from an empty editor control. */
function suppliedByConnection(
  graph: GraphSpec, types: Map<string, CatalogNodeType>, node: GraphNode, field: FieldSpec,
): boolean {
  const incoming = graph.edges.flatMap((edge) => {
    if (edge.target !== node.id) return [];
    const sources = graph.nodes.filter((source) => source.id === edge.source);
    return sources.length === 1 ? [{ edge, source: sources[0] }] : [];
  });
  if (field.kind === 'select' && incoming.length) return true;
  return incoming.some(({ edge, source }) => {
    if (bindingStem(field.key) === bindingStem(edge.target_port)) return true;
    if (field.kind !== 'path' && !field.key.endsWith('_id')) return false;
    const sourceField = types.get(source.type)?.fields?.find((item) => item.key === field.key);
    return !blank(source.params[field.key] ?? sourceField?.default);
  });
}

/** Collect existing field checks and unambiguous structural graph errors, without compiling locally. */
export function collectLocalProblems(graph: GraphSpec, types: Map<string, CatalogNodeType>): GraphProblem[] {
  const problems: GraphProblem[] = [];
  const add = (message: string, target?: GraphErrorTarget | null) => {
    problems.push({ id: `local-${problems.length}`, severity: 'error', message, ...(target ? { target } : {}) });
  };
  if (!graph.nodes.length) add('Workflow has no nodes.');
  const counts = new Map<string, number>();
  for (const node of graph.nodes) counts.set(node.id, (counts.get(node.id) || 0) + 1);
  for (const [id, count] of counts) if (count > 1) add(`Duplicate node ID: ${id}.`);
  graph.edges.forEach((edge, index) => {
    if (!counts.has(edge.source)) add(`Link ${index + 1}: source node ${edge.source} is missing.`);
    if (!counts.has(edge.target)) add(`Link ${index + 1}: target node ${edge.target} is missing.`);
  });
  for (const node of graph.nodes) {
    const type = types.get(node.type);
    if (!type) {
      if (types.size) add(`Unknown node type ${node.type} on node ${node.id}.`);
      continue;
    }
    const controlState = node.control_state || 'active';
    if (!['active', 'bypassed', 'muted'].includes(controlState)) {
      add(`${type.title || node.type} (${node.id}) has invalid control_state ${String(node.control_state)}.`, { nodeId: node.id });
    } else if (controlState !== 'active') {
      const support = nodeControlSupport(type);
      const action = controlState === 'bypassed' ? 'bypass' : 'mute';
      if (!support[action]) {
        add(`${type.title || node.type} (${node.id}) does not support ${action}. ${nodeControlSupportHint(action)}`, { nodeId: node.id });
      }
    }
    for (const field of type.fields || []) {
      if (node.hidden_fields?.includes(field.key)) continue;
      // Match nodeFieldIssues: nullish values use defaults, including false and zero.
      const value = node.params[field.key] ?? field.default;
      const metadata = field as FieldSpec & { runtime_bound?: boolean; runtimeBound?: boolean };
      if (blank(value) && (metadata.runtime_bound === true || metadata.runtimeBound === true)) continue;
      if (blank(value) && suppliedByConnection(graph, types, node, field)) continue;
      // An unpopulated dynamic selector has no local options from which to infer a required value.
      if (blank(value) && field.kind === 'select' && !field.options?.length) continue;
      const issues = field.kind === 'prompt_suite' && value != null
        ? validatePromptSuite(value).issues
        : field.kind === 'song_regions' && value != null
          ? validateSongRegions(value)
          : (() => {
            const message = fieldIssue(field, value);
            return message ? [{ path: '', message }] : [];
          })();
      for (const issue of issues) {
        const location = issue.path ? ` (${issue.path})` : '';
        add(`${type.title || node.type} (${node.id}) · ${field.label || field.key}${location}: ${issue.message}`,
          knownFieldTarget(graph, types, node.id, field.key));
      }
    }
  }
  return problems;
}

function identifierChar(value: string | undefined): boolean {
  return Boolean(value) && /[a-z0-9_-]/i.test(value || '');
}

function mentionsIdentifier(message: string, value: string): boolean {
  if (!value) return false;
  const haystack = message.toLowerCase();
  const needle = value.toLowerCase();
  let from = 0;
  while (from < haystack.length) {
    const index = haystack.indexOf(needle, from);
    if (index < 0) return false;
    if (!identifierChar(haystack[index - 1]) && !identifierChar(haystack[index + needle.length])) return true;
    from = index + 1;
  }
  return false;
}

function explicitlyNames(message: string, labels: string[], value: string): boolean {
  const haystack = message.toLowerCase();
  for (const label of labels) {
    for (const separator of [' ', ': ', ':', '=', '= ']) {
      for (const quote of ['', "'", String.fromCharCode(34), String.fromCharCode(96)]) {
        const needle = `${label}${separator}${quote}${value}`.toLowerCase();
        let from = 0;
        while (from < haystack.length) {
          const index = haystack.indexOf(needle, from);
          if (index < 0) break;
          if (!identifierChar(haystack[index - 1]) && !identifierChar(haystack[index + needle.length])) return true;
          from = index + 1;
        }
      }
    }
  }
  return false;
}

/** Text alone is actionable only when it explicitly and uniquely names a node. */
function messageTarget(message: string, graph: GraphSpec, types: Map<string, CatalogNodeType>): GraphErrorTarget | null {
  const candidate = identifyGraphErrorTarget(message, graph, types);
  if (!candidate) return null;
  const nodes = graph.nodes.filter((node) => mentionsIdentifier(message, node.id));
  if (nodes.length !== 1 || nodes[0].id !== candidate.nodeId) return null;
  if (!explicitlyNames(message, ['node', 'node_id', 'node id'], candidate.nodeId)) return null;
  if (!candidate.fieldKey) return { nodeId: candidate.nodeId };
  const fields = (types.get(nodes[0].type)?.fields || []).filter((field) => mentionsIdentifier(message, field.key));
  if (fields.length !== 1 || fields[0].key !== candidate.fieldKey) return null;
  if (!explicitlyNames(message, ['field', 'field_key', 'parameter', 'param'], candidate.fieldKey)) {
    return { nodeId: candidate.nodeId };
  }
  return knownFieldTarget(graph, types, candidate.nodeId, candidate.fieldKey);
}

function alias(value: Record<string, unknown>, keys: string[]): { present: boolean; value: string | null } {
  const values = keys.filter((key) => key in value).map((key) => text(value[key]));
  if (!values.length) return { present: false, value: null };
  const distinct = new Set(values.filter((item): item is string => item !== null));
  return { present: true, value: values.every(Boolean) && distinct.size === 1 ? values[0] : null };
}

function locationTarget(location: unknown, graph: GraphSpec, types: Map<string, CatalogNodeType>): GraphErrorTarget | null {
  if (!Array.isArray(location)) return null;
  let found: GraphErrorTarget | null = null;
  for (let index = 0; index + 3 < location.length; index += 1) {
    const nodeIndex = location[index + 1];
    const field = location[index + 3];
    if (location[index] !== 'nodes' || typeof nodeIndex !== 'number' || !Number.isInteger(nodeIndex)
      || location[index + 2] !== 'params' || typeof field !== 'string') continue;
    const node = graph.nodes[nodeIndex];
    if (!node || found) return null;
    found = knownFieldTarget(graph, types, node.id, field);
    if (!found) return null;
  }
  return found;
}

function structuredTarget(
  value: Record<string, unknown>, message: string, graph: GraphSpec, types: Map<string, CatalogNodeType>,
): GraphErrorTarget | null {
  const node = alias(value, ['node_id', 'nodeId']);
  const field = alias(value, ['field', 'field_key', 'fieldKey']);
  const type = alias(value, ['node_type', 'nodeType']);
  const port = alias(value, ['port_key', 'portKey']);
  if ((node.present && !node.value) || (field.present && !field.value) || (type.present && !type.value)) return null;
  const compatible = (target: GraphErrorTarget) => {
    const targetNode = graph.nodes.find((item) => item.id === target.nodeId);
    return (!node.value || node.value === target.nodeId)
      && (!field.value || field.value === target.fieldKey)
      && (!type.value || type.value === targetNode?.type);
  };
  if (port.present) {
    const nodes = graph.nodes.filter((item) => item.id === node.value);
    if (nodes.length !== 1 || !port.value || field.present || 'loc' in value) return null;
    const target = { nodeId: nodes[0].id, portKey: port.value };
    const inputs = types.get(nodes[0].type)?.inputs;
    return compatible(target) && inputs?.some((input) => input.key === port.value) ? target : null;
  }
  if ('loc' in value) {
    const target = locationTarget(value.loc, graph, types);
    return target && compatible(target) ? target : null;
  }
  if (node.value && field.value) {
    const target = knownFieldTarget(graph, types, node.value, field.value);
    return target && compatible(target) ? target : null;
  }
  if (!node.value && type.value && field.value) {
    const nodes = graph.nodes.filter((item) => item.type === type.value);
    if (nodes.length !== 1) return null;
    const target = knownFieldTarget(graph, types, nodes[0].id, field.value);
    return target && compatible(target) ? target : null;
  }
  const target = messageTarget(message, graph, types);
  if (target) return compatible(target) ? target : null;
  if (!node.value || field.present) return null;
  const nodes = graph.nodes.filter((item) => item.id === node.value);
  const nodeTarget = nodes.length === 1 ? { nodeId: nodes[0].id } : null;
  return nodeTarget && compatible(nodeTarget) ? nodeTarget : null;
}

function readProblems(
  input: unknown, source: string, defaultSeverity: string, graph: GraphSpec, types: Map<string, CatalogNodeType>,
  advisoryOnly = false,
): GraphProblem[] {
  const problems: GraphProblem[] = [];
  const add = (severity: string, message: string, target: GraphErrorTarget | null) => {
    problems.push({ id: `${source}-${problems.length}`, severity, message, ...(target ? { target } : {}) });
  };
  const visit = (entry: unknown, path: string, depth: number): void => {
    if (depth > 8) {
      if (!advisoryOnly) add(defaultSeverity, 'Validation issue without a readable message.', null);
      return;
    }
    if (Array.isArray(entry)) {
      entry.forEach((item) => visit(item, path, depth + 1));
      return;
    }
    if (typeof entry === 'string') {
      if (advisoryOnly) return;
      const message = text(entry);
      if (message) add(defaultSeverity, path ? `[${path}] ${message}` : message, messageTarget(message, graph, types));
      return;
    }
    const value = record(entry);
    if (!value) return;
    const message = text(value.message) || text(value.msg);
    const issueKeys = ['severity', 'code', 'node_id', 'nodeId', 'node_type', 'field', 'field_key', 'loc'];
    if (!message && !issueKeys.some((key) => key in value)) {
      const before = problems.length;
      Object.entries(value).forEach(([key, child]) => visit(child, path ? `${path}.${key}` : key, depth + 1));
      if (problems.length > before) return;
    }
    const rawSeverity = text(value.severity)?.toLowerCase() || defaultSeverity;
    const severity = rawSeverity === 'warn' ? 'warning' : rawSeverity;
    const executionPreview = severity === 'info' &&
      (value.kind === 'parameter_sweep_preview' || value.kind === 'audio_chain_preview');
    if (advisoryOnly && (!message || (severity !== 'warning' && !executionPreview))) return;
    const human = message || 'Validation issue without a readable message.';
    const context: string[] = [];
    for (const [key, label] of [
      ['backend', 'backend'], ['node_id', 'node'], ['node_type', 'node type'],
      ['field', 'field'], ['config_path', 'config'],
    ]) {
      const item = text(value[key]);
      if (item) context.push(`${label}: ${item}`);
    }
    if (Array.isArray(value.loc)) {
      const location = value.loc.filter((item) => typeof item === 'string' || typeof item === 'number').join('.');
      if (location) context.push(`location: ${location}`);
    }
    if (path) context.push(path);
    const hint = text(value.hint);
    const readable = hint && hint !== human ? `${human} Hint: ${hint}` : human;
    add(severity, context.length ? `[${context.join(', ')}] ${readable}` : readable,
      structuredTarget(value, human, graph, types));
  };
  visit(input, '', 0);
  return problems;
}

export function returnedProblems(payload: unknown, graph: GraphSpec, types: Map<string, CatalogNodeType>): GraphProblem[] {
  const value = record(payload);
  if (!value) return [];
  return [
    ...readProblems(value.issues, 'api-issue', 'error', graph, types),
    ...readProblems(value.diagnostics, 'diagnostic', 'warning', graph, types, true),
  ];
}

export function failedProblems(error: unknown, graph: GraphSpec, types: Map<string, CatalogNodeType>): GraphProblem[] {
  const value = record(error);
  const fields = record(value?.fields);
  const message = userErrorMessage(error);
  const target = value ? structuredTarget(value, message, graph, types) : messageTarget(message, graph, types);
  return [
    ...readProblems(value?.issues ?? fields?.issues, 'api-issue', 'error', graph, types),
    { id: 'compile-error', severity: 'error', message, ...(target ? { target } : {}) },
    ...readProblems(value?.diagnostics ?? fields?.diagnostics, 'diagnostic', 'warning', graph, types, true),
  ];
}
