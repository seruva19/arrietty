import { useEffect, useRef, useState } from "react";
import { ServerPathField } from "./ServerPathField";
import type { CatalogNodeType, FieldSpec, GraphNode } from "./studio-types";
import { fetchJson } from "./studio-utils";
import "./DatasetFolderBuilder.css";

type Props = {
  node: GraphNode;
  nodeType: CatalogNodeType;
  onParamChange: (nodeId: string, field: FieldSpec, value: unknown) => void;
};
type Row = { audio_path: string; lyrics_path: string; caption: string; duration_sec: number | string };
type Diagnostic = { path: string; severity: "error" | "warning"; message: string };
type Preview = {
  source_dir: string;
  policy: { recursive: boolean; instrumental: boolean };
  rows: Row[];
  diagnostics: Diagnostic[];
  counts: { audio_files: number; errors: number; warnings: number };
  can_save: boolean;
  source_digest: string;
};
type Saved = { manifest_path: string; count: number; source_digest: string };
type Action = { kind: "preview" | "save"; controller: AbortController };

function selectedValue(node: GraphNode, nodeType: CatalogNodeType, key: string): string {
  const field = nodeType.fields?.find((item) => item.key === key);
  const value = node.params[key] ?? field?.default ?? "";
  return typeof value === "string" ? value.trim() : String(value).trim();
}

function checkedPreview(value: Preview, recursive: boolean, instrumental: boolean): Preview {
  if (!value || typeof value.source_dir !== "string" || !value.policy ||
      value.policy.recursive !== recursive || value.policy.instrumental !== instrumental ||
      !Array.isArray(value.rows) || !Array.isArray(value.diagnostics) || !value.counts ||
      typeof value.source_digest !== "string" || !/^[0-9a-f]{64}$/.test(value.source_digest) ||
      typeof value.can_save !== "boolean" || value.counts.audio_files !== value.rows.length ||
      !Number.isInteger(value.counts.errors) || !Number.isInteger(value.counts.warnings) ||
      !value.rows.every((row) => row && typeof row.audio_path === "string" &&
        typeof row.lyrics_path === "string" && typeof row.caption === "string" &&
        (typeof row.duration_sec === "string" || typeof row.duration_sec === "number")) ||
      !value.diagnostics.every((item) => item && typeof item.path === "string" &&
        typeof item.message === "string" && (item.severity === "error" || item.severity === "warning")) ||
      value.counts.errors !== value.diagnostics.filter((item) => item.severity === "error").length ||
      value.counts.warnings !== value.diagnostics.filter((item) => item.severity === "warning").length ||
      value.can_save !== (value.rows.length > 0 && value.counts.errors === 0)) {
    throw new Error("The server returned an invalid preview. Please try again.");
  }
  return value;
}

export function DatasetFolderBuilder({ node, nodeType, onParamChange }: Props) {
  const [folder, setFolder] = useState("");
  const [recursive, setRecursive] = useState(false);
  const [instrumental, setInstrumental] = useState(false);
  const [preview, setPreview] = useState<{ key: string; value: Preview } | null>(null);
  const [busy, setBusy] = useState<"preview" | "save" | null>(null);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const action = useRef<Action | null>(null);
  const generation = useRef(0);
  const mounted = useRef(false);
  const field = nodeType.fields?.find((item) => item.key === "manifest_csv" && item.kind === "path");
  const key = JSON.stringify([node.id, folder.trim(), recursive, instrumental]);
  const context = JSON.stringify([node.id, node.type, node.params, nodeType.type, nodeType.fields]);
  const live = useRef({ key, context, node, field, onParamChange });
  live.current = { key, context, node, field, onParamChange };
  const current = preview?.key === key ? preview.value : null;
  const competing = ["dataset_json", "yue_jsonl"].filter((name) => selectedValue(node, nodeType, name));
  const audioOverride = Boolean(selectedValue(node, nodeType, "audio_dir"));

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      generation.current += 1;
      action.current?.controller.abort();
      action.current = null;
    };
  }, []);

  function invalidate() {
    generation.current += 1;
    setPreview(null);
    setError("");
    setNotice("");
    if (action.current?.kind === "preview") {
      action.current.controller.abort();
      action.current = null;
      setBusy(null);
    }
  }

  async function runPreview() {
    if (action.current || !folder.trim()) return;
    const request: Action = { kind: "preview", controller: new AbortController() };
    const version = ++generation.current;
    const requestKey = key;
    action.current = request;
    setBusy("preview");
    setPreview(null);
    setError("");
    setNotice("");
    try {
      const result = await fetchJson<Preview>("/api/dataset-folder/preview", {
        method: "POST", signal: request.controller.signal,
        body: JSON.stringify({ source_dir: folder.trim(), recursive, instrumental }),
      });
      if (!mounted.current || action.current !== request || request.controller.signal.aborted ||
          generation.current !== version || live.current.key !== requestKey) return;
      setPreview({ key: requestKey, value: checkedPreview(result, recursive, instrumental) });
    } catch (reason) {
      if (mounted.current && action.current === request && !request.controller.signal.aborted) {
        setError(reason instanceof Error ? reason.message : String(reason));
      }
    } finally {
      if (action.current === request) {
        action.current = null;
        if (mounted.current) setBusy(null);
      }
    }
  }

  async function save() {
    if (action.current || !current?.can_save || !field || competing.length || audioOverride) return;
    const request: Action = { kind: "save", controller: new AbortController() };
    const requestKey = key;
    const requestContext = context;
    const version = generation.current;
    const selected = current;
    action.current = request;
    setBusy("save");
    setError("");
    setNotice("");
    try {
      const result = await fetchJson<Saved>("/api/dataset-folder/create", {
        method: "POST", signal: request.controller.signal,
        body: JSON.stringify({ source_dir: folder.trim(), recursive, instrumental, source_digest: selected.source_digest }),
      });
      if (!mounted.current || action.current !== request || request.controller.signal.aborted) return;
      if (!result || typeof result.manifest_path !== "string" || !result.manifest_path.trim() ||
          result.source_digest !== selected.source_digest || result.count !== selected.counts.audio_files) {
        throw new Error("The server returned an invalid saved manifest. Please preview again.");
      }
      setPreview(null);
      if (generation.current !== version || live.current.key !== requestKey ||
          live.current.context !== requestContext || !live.current.field) {
        setNotice(`Manifest saved at ${result.manifest_path}, but settings changed and it was not selected. Review the settings and preview again.`);
        return;
      }
      try {
        live.current.onParamChange(live.current.node.id, live.current.field, result.manifest_path);
        setNotice(`Manifest saved and selected: ${result.manifest_path} (${result.count} audio files).`);
      } catch {
        setError(`Manifest saved at ${result.manifest_path}, but it could not be selected. Select it manually.`);
      }
    } catch (reason) {
      if (mounted.current && action.current === request && !request.controller.signal.aborted) {
        setPreview(null);
        setError(reason instanceof Error ? reason.message : String(reason));
      }
    } finally {
      if (action.current === request) {
        action.current = null;
        if (mounted.current) setBusy(null);
      }
    }
  }

  return (
    <section className="dataset-folder-builder nodrag nopan nowheel" aria-label="Build manifest from folder">
      <strong>Build a manifest from a folder</strong>
      <p>Preview checks files without changing them or starting a job. Saving creates a new manifest and selects it for this node.</p>
      <small>Folder preview limits: 4,096 entries, 16 subfolder levels, 512 MiB per audio file, 1 MiB per text sidecar, and 2 GiB total input. These are not a model capability or data-size guarantee; canonical CSV training is unchanged.</small>
      <fieldset disabled={busy === "save"}>
        <legend>Folder and options</legend>
        <label className="dataset-folder-builder-path">
          <span>Source folder</span>
          <ServerPathField selection="folder" value={folder} invalid={false} onChange={(value) => { invalidate(); setFolder(value); }} />
        </label>
        <label className="dataset-folder-builder-option"><input type="checkbox" checked={recursive} onChange={(event) => { invalidate(); setRecursive(event.target.checked); }} /> Include subfolders</label>
        <label className="dataset-folder-builder-option"><input type="checkbox" checked={instrumental} onChange={(event) => { invalidate(); setInstrumental(event.target.checked); }} /> Instrumental</label>
        <small>Caption JSON or caption text takes precedence. Plain text is lyrics unless Instrumental is selected.</small>
        <button type="button" className="drawer-btn" disabled={Boolean(busy) || !folder.trim()} onClick={() => void runPreview()}>{busy === "preview" ? "Previewing…" : "Preview"}</button>
      </fieldset>
      {error ? <p className="dataset-folder-builder-error" role="alert">{error}</p> : null}
      {notice ? <p className="dataset-folder-builder-notice" role="status">{notice}</p> : null}
      {competing.length ? <p className="dataset-folder-builder-error">Clear Dataset JSON and YuE JSONL in Source before saving. They are not changed automatically.</p> : null}
      {audioOverride ? <p className="dataset-folder-builder-error">Clear Audio Dir Override in Source before saving; it can replace the manifest selection.</p> : null}
      {!field ? <p className="dataset-folder-builder-error">This node does not have a manifest field.</p> : null}
      {current ? <div className="dataset-folder-builder-results" aria-live="polite">
        <p>{current.counts.audio_files} audio files · {current.counts.errors} errors · {current.counts.warnings} warnings</p>
        <p>Folder: {current.source_dir}</p>
        {current.diagnostics.length ? <ul aria-label="File diagnostics">
          {current.diagnostics.map((item, index) => <li key={`${item.path}-${index}`}>
            <strong>{item.severity === "error" ? "Error" : "Warning"}: {item.path}</strong><span>{item.message}</span>
          </li>)}
        </ul> : <p>No file issues found.</p>}
        {current.rows.length ? <ul aria-label="Preview files">
          {current.rows.map((row) => <li key={row.audio_path}>
            <strong>{row.audio_path}</strong><span>Caption: {row.caption || "—"}</span>
            {row.lyrics_path ? <span>Lyrics: {row.lyrics_path}</span> : null}
            <span>Duration: {row.duration_sec === "" ? "unavailable" : `${row.duration_sec} s`}</span>
          </li>)}
        </ul> : null}
      </div> : null}
      <button type="button" className="drawer-btn drawer-btn-primary" disabled={Boolean(busy) || !current?.can_save || !field || competing.length > 0 || audioOverride} onClick={() => void save()}>{busy === "save" ? "Saving…" : "Save manifest"}</button>
    </section>
  );
}
