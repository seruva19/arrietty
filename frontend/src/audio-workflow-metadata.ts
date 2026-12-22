import {
  ARRANGE_IMPORTABLE_EXTENSIONS,
  MAX_BROWSER_INSPECT_BYTES,
  MAX_EMBEDDED_WORKFLOW_BYTES,
  SUPPORTED_WORKFLOW_MEDIA_EXTENSIONS,
  WorkflowMetadataError,
  decodeWorkflowPayload,
  readEmbeddedPayloadBytes,
} from "./audio-workflow-binary";
import { requireCurrentGraph } from "./studio-graph-format";
import type { FieldSpec, GraphCatalog, GraphNode, GraphSpec } from "./studio-types";

export {
  ARRANGE_IMPORTABLE_EXTENSIONS,
  MAX_BROWSER_INSPECT_BYTES,
  MAX_EMBEDDED_WORKFLOW_BYTES,
  SUPPORTED_WORKFLOW_MEDIA_EXTENSIONS,
  WorkflowMetadataError,
  decodeWorkflowPayload,
  readEmbeddedPayloadBytes,
};

export const ENVELOPE_FORMAT = "arrietty-audio-workflow";
export const ENVELOPE_FORMAT_VERSION = 1;
export const WORKFLOW_JSON_SUFFIX = ".workflow.json";

export type WorkflowEmbedMode = "full" | "portable" | "off";

export type AudioWorkflowEnvelope = {
  format: typeof ENVELOPE_FORMAT;
  format_version: typeof ENVELOPE_FORMAT_VERSION;
  embed_mode: WorkflowEmbedMode;
  graph: GraphSpec;
  backend?: string | null;
  model_variant?: string | null;
  effective_seed?: number | null;
  portable_paths_redacted?: boolean;
  redacted_path_fields?: string[];
  [key: string]: unknown;
};

export type DroppedFileInspection =
  | {
      kind: "workflow";
      fileName: string;
      source: "audio" | "json";
      graph: GraphSpec;
      envelope: AudioWorkflowEnvelope | null;
      unknownNodeTypes: string[];
      redactedPathFields: string[];
      embedMode: WorkflowEmbedMode | null;
      backend: string | null;
      effectiveSeed: number | null;
    }
  | {
      kind: "plain_media";
      fileName: string;
      file: File;
      extension: string;
      mediaKind: "audio" | "midi";
      arrangeSupported: boolean;
    }
  | { kind: "unsupported"; fileName: string; reason: string }
  | { kind: "error"; fileName: string; message: string };

export type MidiDropTarget = { node: GraphNode; nodeTitle: string; field: FieldSpec; isMultiline: boolean };

const MIDI_PATH_PARAM_KEYS = new Set([
  "midi_paths", "midi_path", "input_midi", "midi_source", "prompt_midi",
  "primer_midi", "prime_midi", "melody_midi", "condition_midi", "source_midi_path", "score_path",
]);
const VALID_EMBED_MODES = new Set<string>(["full", "portable", "off"]);
const utf8Decoder = new TextDecoder("utf-8", { fatal: true });

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

export function getFileExtension(name: string): string {
  const base = name.split(/[\\/]/).pop() ?? name;
  const dot = base.lastIndexOf(".");
  return dot > 0 ? base.slice(dot).toLowerCase() : "";
}

export function isWorkflowJsonFileName(name: string): boolean {
  return name.toLowerCase().endsWith(WORKFLOW_JSON_SUFFIX);
}

export function isSupportedWorkflowMediaName(name: string): boolean {
  return SUPPORTED_WORKFLOW_MEDIA_EXTENSIONS.has(getFileExtension(name));
}

export function portableArtifactDownloadName(name: string): string {
  const base = name.split(/[\\/]/).pop() ?? name;
  const dot = base.lastIndexOf(".");
  return dot <= 0 ? `${base}.portable` : `${base.slice(0, dot)}.portable${base.slice(dot)}`;
}

export function validateWorkflowEnvelope(raw: unknown): AudioWorkflowEnvelope {
  if (!isRecord(raw)) throw new WorkflowMetadataError("Invalid workflow envelope: expected an object.");
  if (raw.format !== ENVELOPE_FORMAT) {
    throw new WorkflowMetadataError(`Unsupported workflow envelope format: ${String(raw.format)}`);
  }
  if (typeof raw.format_version !== "number" || raw.format_version !== ENVELOPE_FORMAT_VERSION) {
    throw new WorkflowMetadataError(`Unsupported workflow envelope version: ${String(raw.format_version)}`);
  }
  if (typeof raw.embed_mode !== "string" || !VALID_EMBED_MODES.has(raw.embed_mode)) {
    throw new WorkflowMetadataError(`Invalid workflow embed_mode: ${String(raw.embed_mode)}`);
  }
  const graph = requireCurrentGraph(raw.graph);
  return {
    ...raw,
    format: ENVELOPE_FORMAT,
    format_version: ENVELOPE_FORMAT_VERSION,
    embed_mode: raw.embed_mode as WorkflowEmbedMode,
    graph,
  };
}

function unknownTypesForGraph(graph: GraphSpec, catalog: GraphCatalog): string[] {
  const known = new Set((catalog.node_types ?? []).map((entry) => entry.type));
  if (known.size === 0) return [];
  const unknown = new Set<string>();
  for (const node of graph.nodes) if (!known.has(node.type)) unknown.add(node.type);
  return Array.from(unknown).sort();
}

function buildWorkflowResult(
  fileName: string,
  source: "audio" | "json",
  graph: GraphSpec,
  envelope: AudioWorkflowEnvelope | null,
  catalog: GraphCatalog,
): DroppedFileInspection {
  const redactedPathFields =
    envelope && Array.isArray(envelope.redacted_path_fields)
      ? envelope.redacted_path_fields.filter((entry): entry is string => typeof entry === "string")
      : [];
  return {
    kind: "workflow",
    fileName,
    source,
    graph,
    envelope,
    unknownNodeTypes: unknownTypesForGraph(graph, catalog),
    redactedPathFields,
    embedMode: envelope?.embed_mode ?? null,
    backend: typeof envelope?.backend === "string" ? envelope.backend : null,
    effectiveSeed: typeof envelope?.effective_seed === "number" ? envelope.effective_seed : null,
  };
}

function readBlobBytes(file: File): Promise<Uint8Array> {
  if (typeof file.arrayBuffer === "function") {
    return file.arrayBuffer().then((buf) => new Uint8Array(buf));
  }
  return new Promise<Uint8Array>((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new WorkflowMetadataError("Failed to read dropped file."));
    reader.onload = () =>
      reader.result instanceof ArrayBuffer
        ? resolve(new Uint8Array(reader.result))
        : reject(new WorkflowMetadataError("Unexpected file reader result."));
    reader.readAsArrayBuffer(file);
  });
}

export async function inspectDroppedFile(file: File, catalog: GraphCatalog): Promise<DroppedFileInspection> {
  const fileName = file.name || "dropped-file";
  if (file.size > MAX_BROWSER_INSPECT_BYTES) {
    return { kind: "error", fileName, message: `File "${fileName}" exceeds the 256 MiB inspection limit.` };
  }
  if (isWorkflowJsonFileName(fileName)) {
    if (file.size > MAX_EMBEDDED_WORKFLOW_BYTES) {
      return { kind: "error", fileName, message: `Workflow JSON "${fileName}" exceeds the 2 MiB limit.` };
    }
    try {
      const parsed: unknown = JSON.parse(utf8Decoder.decode(await readBlobBytes(file)));
      if (isRecord(parsed) && parsed.format === ENVELOPE_FORMAT) {
        const envelope = validateWorkflowEnvelope(parsed);
        return buildWorkflowResult(fileName, "json", envelope.graph, envelope, catalog);
      }
      return buildWorkflowResult(fileName, "json", requireCurrentGraph(parsed), null, catalog);
    } catch (err) {
      return { kind: "error", fileName, message: err instanceof Error ? err.message : "Invalid workflow JSON file." };
    }
  }
  const ext = getFileExtension(fileName);
  if (!SUPPORTED_WORKFLOW_MEDIA_EXTENSIONS.has(ext)) {
    return {
      kind: "unsupported",
      fileName,
      reason: "Supported drops: .wav, .flac, .mp3, .ogg, .opus, .mid/.midi, or .workflow.json.",
    };
  }
  try {
    const payload = readEmbeddedPayloadBytes(await readBlobBytes(file), ext);
    if (payload === null) {
      return {
        kind: "plain_media",
        fileName,
        file,
        extension: ext,
        mediaKind: ext === ".mid" || ext === ".midi" ? "midi" : "audio",
        arrangeSupported: ARRANGE_IMPORTABLE_EXTENSIONS.has(ext),
      };
    }
    const jsonBytes = await decodeWorkflowPayload(payload);
    const envelope = validateWorkflowEnvelope(JSON.parse(utf8Decoder.decode(jsonBytes)));
    return buildWorkflowResult(fileName, "audio", envelope.graph, envelope, catalog);
  } catch (err) {
    return {
      kind: "error",
      fileName,
      message: err instanceof Error ? err.message : "Could not inspect embedded workflow metadata.",
    };
  }
}

export function findMidiDropTargets(graph: GraphSpec, catalog: GraphCatalog): MidiDropTarget[] {
  const typeMap = new Map((catalog.node_types ?? []).map((entry) => [entry.type, entry]));
  const targets: MidiDropTarget[] = [];
  for (const node of graph.nodes) {
    const spec = typeMap.get(node.type);
    const field = spec?.fields?.find(
      (entry) => (entry.kind === "path" || entry.kind === "multiline") && MIDI_PATH_PARAM_KEYS.has(entry.key),
    );
    if (!spec || !field) continue;
    targets.push({
      node,
      nodeTitle: spec.title || node.type,
      field,
      isMultiline: field.kind === "multiline" || field.key === "midi_paths",
    });
  }
  return targets;
}

export function appendMidiPathValue(existing: unknown, uploadedPath: string, isMultiline: boolean): string {
  if (!isMultiline) return uploadedPath;
  const current = typeof existing === "string" ? existing.trim() : "";
  if (!current) return uploadedPath;
  const lines = current.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  return lines.includes(uploadedPath) ? lines.join("\n") : [...lines, uploadedPath].join("\n");
}
