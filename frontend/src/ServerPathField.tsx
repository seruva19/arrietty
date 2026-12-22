import { useCallback, useEffect, useId, useRef, useState } from "react";
import { fetchJson } from "./studio-utils";

type BrowseEntry = { name: string; path: string; is_dir: boolean };
type BrowsePayload = {
  root: string;
  directory: string;
  entries: BrowseEntry[];
  offset?: number;
  next_offset?: number | null;
  total?: number;
};

type ServerPathFieldProps = {
  label?: string;
  value: string;
  selection?: "file" | "folder" | "any";
  describedBy?: string;
  invalid: boolean;
  onChange: (value: string) => void;
};

function trimPathEnd(path: string): string {
  return path.replace(/[\/]+$/, "");
}

function sameServerPath(left: string, right: string): boolean {
  return trimPathEnd(left).replace(/\//g, "\\").toLowerCase() === trimPathEnd(right).replace(/\//g, "\\").toLowerCase();
}

function parentServerPath(path: string): string | null {
  const trimmed = trimPathEnd(path);
  if (!trimmed || trimmed === "/" || /^[A-Za-z]:$/.test(trimmed)) return null;
  const index = Math.max(trimmed.lastIndexOf("/"), trimmed.lastIndexOf("\\"));
  if (index < 0) return null;
  if (index === 0) return trimmed.startsWith("/") ? "/" : null;
  const parent = trimmed.slice(0, index);
  return /^[A-Za-z]:$/.test(parent) ? parent + "\\" : parent;
}

export function ServerPathField({ value, label, describedBy, invalid, onChange, selection = "any" }: ServerPathFieldProps) {
  const listId = useId();
  const rootRef = useRef<HTMLSpanElement | null>(null);
  const requestSequence = useRef(0);
  const browseController = useRef<AbortController | null>(null);
  const [isOpen, setIsOpen] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [directory, setDirectory] = useState("");
  const [root, setRoot] = useState("");
  const [entries, setEntries] = useState<BrowseEntry[]>([]);
  const [browseError, setBrowseError] = useState("");
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState("");
  const [auditionPath, setAuditionPath] = useState("");
  const [search, setSearch] = useState("");
  const [page, setPage] = useState({ query: "", offset: 0, next: null as number | null, total: 0 });

  const closeBrowser = useCallback(() => {
    requestSequence.current += 1;
    browseController.current?.abort();
    browseController.current = null;
    setIsOpen(false);
    setIsLoading(false);
  }, []);

  const browse = useCallback(async (path: string, query = "", offset = 0) => {
    const request = ++requestSequence.current;
    browseController.current?.abort();
    const controller = new AbortController();
    browseController.current = controller;
    setIsOpen(true);
    setIsLoading(true);
    setBrowseError("");
    setSearch(query);
    setEntries([]);
    try {
      const payload = await fetchJson<BrowsePayload>(`/api/files?path=${encodeURIComponent(path)}${query ? `&q=${encodeURIComponent(query)}` : ""}${offset ? `&offset=${offset}` : ""}`, { signal: controller.signal });
      if (requestSequence.current !== request) return;
      setRoot(payload.root);
      setDirectory(payload.directory);
      setEntries(payload.entries);
      setPage({ query, offset: payload.offset ?? offset, next: payload.next_offset ?? null, total: payload.total ?? payload.entries.length });
    } catch (reason) {
      if (requestSequence.current !== request || controller.signal.aborted) return;
      setRoot("");
      setDirectory("");
      setEntries([]);
      setBrowseError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      if (browseController.current === controller) browseController.current = null;
      if (requestSequence.current === request && !controller.signal.aborted) setIsLoading(false);
    }
  }, []);

  useEffect(() => () => {
    requestSequence.current += 1;
    browseController.current?.abort();
    browseController.current = null;
  }, []);

  useEffect(() => {
    if (!isOpen) return;
    const closeOnOutsidePointer = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) closeBrowser();
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.isComposing || event.defaultPrevented) return;
      event.preventDefault();
      event.stopPropagation();
      closeBrowser();
      rootRef.current?.querySelector<HTMLButtonElement>(".path-field-browse")?.focus();
    };
    document.addEventListener("pointerdown", closeOnOutsidePointer, true);
    window.addEventListener("keydown", escape, true);
    return () => {
      document.removeEventListener("pointerdown", closeOnOutsidePointer, true);
      window.removeEventListener("keydown", escape, true);
    };
  }, [closeBrowser, isOpen]);

  const filter = search.trim().toLowerCase();
  const visibleEntries = entries.filter((entry) => entry.name.toLowerCase().includes(filter));
  const parent = directory && root && !sameServerPath(directory, root) ? parentServerPath(directory) : null;
  const chooseEntry = (entry: BrowseEntry) => {
    if (entry.is_dir) {
      void browse(entry.path);
      return;
    }
    if (selection === "folder") return;
    onChange(entry.path);
    closeBrowser();
  };
  const acceptsMedia = selection !== "folder";
  const canAudition = acceptsMedia && /\.(wav|mp3)$/i.test(value);

  async function upload(file: File) {
    if (uploading) return;
    setUploadError("");
    setUploading(true);
    try {
      const { path } = await fetchJson<{ path: string }>(`/api/files/upload?name=${encodeURIComponent(file.name)}`, {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: file,
      });
      onChange(path);
      closeBrowser();
    } catch (reason) {
      setUploadError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setUploading(false);
    }
  }

  return (
    <span
      className="path-field"
      ref={rootRef}
      onDragOver={(event) => {
        if (acceptsMedia && event.dataTransfer.types.includes("Files")) {
          event.preventDefault();
          event.stopPropagation();
        }
      }}
      onDrop={(event) => {
        const files = event.dataTransfer.files;
        if (!acceptsMedia || !files.length) return;
        event.preventDefault();
        event.stopPropagation();
        if (files.length === 1) void upload(files[0]);
        else setUploadError("Drop one WAV, MP3 or MIDI file.");
      }}
    >
      <span className="path-field-row">
        <input
          type="text"
          value={value}
          readOnly={uploading}
          spellCheck={false}
        aria-label={label}
        aria-invalid={invalid}
          aria-describedby={describedBy}
          placeholder="Server path"
          onChange={(event) => {
            onChange(event.target.value);
            if (isOpen) closeBrowser();
          }}
        />
        <button
          type="button"
          className="drawer-btn drawer-btn-subtle path-field-browse"
          aria-haspopup="listbox"
          aria-expanded={isOpen}
          aria-controls={isOpen ? listId : undefined}
          disabled={uploading}
          onClick={() => {
            if (isOpen) closeBrowser();
            else void browse(value);
          }}
        >Browse</button>
      </span>
      {canAudition ? (
        auditionPath === value ? (
          <audio aria-label={`Audition ${label || "audio"}`} controls preload="none"
            style={{ width: "100%" }} src={`/api/files/audition?path=${encodeURIComponent(value)}`} />
        ) : (
          <button type="button" className="drawer-btn drawer-btn-subtle" onClick={() => setAuditionPath(value)}>Audition</button>
        )
      ) : null}
      {uploading ? <span role="status">Uploading…</span> : null}
      {uploadError ? <span role="alert">{uploadError}</span> : null}
      {isOpen ? (
        <span className="path-browser">
          <span className="path-browser-toolbar">
            <span className="path-browser-directory" title={directory}>{directory || "Server files"}</span>
            {parent ? <button type="button" className="path-browser-nav" onClick={() => void browse(parent)}>Up</button> : null}
            {directory && selection !== "file" ? <button type="button" className="path-browser-use" onClick={() => { onChange(directory); closeBrowser(); }}>Use folder</button> : null}
          </span>
          <span className="path-browser-toolbar path-browser-search">
            <input type="search" aria-label="Search this folder" value={search}
              onChange={(event) => {
                const value = event.currentTarget.value;
                setSearch(value);
                if (!value && page.query) void browse(directory);
              }}
              onKeyDown={(event) => {
                if (event.key !== "Enter") return;
                event.preventDefault();
                event.stopPropagation();
                void browse(directory, search.trim());
              }} />
            <button type="button" className="path-browser-nav" onClick={() => void browse(directory, search.trim())}>Search</button>
            <button type="button" className="path-browser-nav" aria-label="Close file browser" onClick={closeBrowser}>×</button>
          </span>
          {isLoading ? <span className="path-browser-status" role="status">Loading…</span> : null}
          {browseError ? <span className="path-browser-status path-browser-error" role="alert">{browseError}</span> : null}
          {!isLoading && !browseError && visibleEntries.length === 0 ? <span className="path-browser-status">{filter ? "No matching entries." : "This folder is empty."}</span> : null}
          {!isLoading && !browseError && visibleEntries.length > 0 ? (
            <span className="path-browser-list" id={listId} role="listbox" aria-label={`Files in ${directory}`}>
              {visibleEntries.map((entry) => (
                <button
                  type="button"
                  role="option"
                  aria-selected={entry.path === value}
                  disabled={selection === "folder" && !entry.is_dir}
                  key={entry.path}
                  className={`path-browser-option${entry.is_dir ? " path-browser-option--dir" : ""}`}
                  title={entry.path}
                  onClick={() => chooseEntry(entry)}
                >
                  <span className="path-browser-kind">{entry.is_dir ? "Folder" : "File"}</span>
                  <span className="path-browser-name">{entry.name}</span>
                </button>
              ))}
            </span>
          ) : null}
          {!isLoading && !browseError && (page.offset > 0 || page.next !== null) ? (
            <span className="path-browser-toolbar">
              <button type="button" disabled={!page.offset} onClick={() => void browse(directory, page.query, Math.max(0, page.offset - 200))}>Previous</button>
              <span>{page.offset + 1}-{page.offset + entries.length} of {page.total}</span>
              <button type="button" disabled={page.next === null} onClick={() => {
                if (page.next !== null) void browse(directory, page.query, page.next);
              }}>Next</button>
            </span>
          ) : null}
        </span>
      ) : null}
    </span>
  );
}
