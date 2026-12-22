import { useEffect, useRef, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { createPortal } from "react-dom";
import type { DroppedFileInspection, MidiDropTarget } from "./audio-workflow-metadata";
import "./StudioDropOverlay.css";

export type PlainMediaDrop = Extract<DroppedFileInspection, { kind: "plain_media" }>;

export type WorkflowImportNotice = {
  id: number;
  fileName: string;
  workflowName: string;
  backend: string | null;
  effectiveSeed: number | null;
  embedMode: string | null;
  redactedPathFields: string[];
  unknownNodeTypes: string[];
};

type StudioDropOverlayProps = {
  dragActive: boolean;
  plainMedia: PlainMediaDrop | null;
  importNotice?: WorkflowImportNotice | null;
  midiTargets: MidiDropTarget[];
  uploading: boolean;
  uploadError: string | null;
  onCancel: () => void;
  onDismissNotice?: () => void;
  onJumpToNode?: (nodeId: string) => void;
  onAddAudioInput: () => void;
  onOpenInArrange: () => void;
  onAttachMidi: (target: MidiDropTarget) => void;
  onUploadWorkspace: () => void;
};

const FOCUSABLE = "button:not([disabled])";

export function StudioDropOverlay({
  dragActive,
  plainMedia,
  importNotice = null,
  midiTargets,
  uploading,
  uploadError,
  onCancel,
  onDismissNotice,
  onJumpToNode,
  onAddAudioInput,
  onOpenInArrange,
  onAttachMidi,
  onUploadWorkspace,
}: StudioDropOverlayProps) {
  const dialogRef = useRef<HTMLDivElement>(null);
  const cancelRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (plainMedia) cancelRef.current?.focus();
  }, [plainMedia]);

  const handleKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === "Escape") {
      if (uploading) return;
      event.stopPropagation();
      event.preventDefault();
      onCancel();
      return;
    }
    if (event.key !== "Tab" || !dialogRef.current) return;
    const items = [...dialogRef.current.querySelectorAll<HTMLElement>(FOCUSABLE)];
    if (!items.length) return;
    const first = items[0];
    const last = items[items.length - 1];
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  };

  if (!dragActive && !plainMedia && !importNotice) return null;

  const noticeHasWarnings = Boolean(
    importNotice && (importNotice.redactedPathFields.length > 0 || importNotice.unknownNodeTypes.length > 0),
  );
  const noticeMeta: string[] = [];
  if (importNotice) {
    if (importNotice.backend) noticeMeta.push(importNotice.backend);
    if (importNotice.effectiveSeed !== null) noticeMeta.push(`seed ${importNotice.effectiveSeed}`);
    if (importNotice.embedMode) noticeMeta.push(importNotice.embedMode);
  }

  return createPortal(
    <>
      {importNotice && !plainMedia ? (
        <div
          className={`studio-drop-notice ${noticeHasWarnings ? "studio-drop-notice--warning" : "studio-drop-notice--success"}`}
          role={noticeHasWarnings ? "alert" : "status"}
          aria-live={noticeHasWarnings ? "assertive" : "polite"}
          data-testid="studio-drop-notice"
        >
          <div className="studio-drop-notice-head">
            <div className="studio-drop-notice-title-row">
              <strong className="studio-drop-notice-title">
                {importNotice.redactedPathFields.length > 0
                  ? "Portable workflow imported — relink external paths"
                  : importNotice.unknownNodeTypes.length > 0
                    ? "Workflow imported with unknown node types"
                    : "Embedded workflow imported"}
              </strong>
              {noticeMeta.length > 0 ? (
                <span className="studio-drop-notice-meta">{noticeMeta.join(" · ")}</span>
              ) : null}
            </div>
            {onDismissNotice ? (
              <button
                type="button"
                className="studio-drop-notice-close"
                aria-label="Dismiss import notice"
                onClick={onDismissNotice}
              >
                ×
              </button>
            ) : null}
          </div>
          <p className="studio-drop-notice-sub">
            Opened <strong>{importNotice.workflowName}</strong> from <code>{importNotice.fileName}</code> in a new tab (not running).
          </p>
          {importNotice.redactedPathFields.length > 0 ? (
            <div className="studio-drop-notice-warning">
              <span>External paths were shortened for sharing. Click a field to locate its node:</span>
              <div className="studio-drop-notice-chips">
                {importNotice.redactedPathFields.map((field) => {
                  const nodeId = field.split(".")[0] || field;
                  return onJumpToNode ? (
                    <button
                      key={field}
                      type="button"
                      className="studio-drop-notice-chip"
                      onClick={() => onJumpToNode(nodeId)}
                    >
                      {field}
                    </button>
                  ) : (
                    <span key={field} className="studio-drop-notice-chip studio-drop-notice-chip--static">
                      {field}
                    </span>
                  );
                })}
              </div>
            </div>
          ) : null}
          {importNotice.unknownNodeTypes.length > 0 ? (
            <p className="studio-drop-notice-warning">
              Unknown node type(s): <code>{importNotice.unknownNodeTypes.join(", ")}</code>
            </p>
          ) : null}
        </div>
      ) : null}

      {dragActive && !plainMedia ? (
        <div className="studio-drop-scrim" aria-hidden="true" data-testid="studio-drop-scrim">
          <div className="studio-drop-frame">
            <h2 className="studio-drop-frame-title">Drop audio, MIDI, or workflow file</h2>
            <p className="studio-drop-frame-copy">
              Audio with an embedded Arrietty workflow opens in a new tab without running.
              Plain media asks before uploading.
            </p>
          </div>
        </div>
      ) : null}

      {plainMedia ? (
        <div
          className="studio-drop-modal-backdrop"
          onMouseDown={(event) => {
            if (!uploading && event.target === event.currentTarget) onCancel();
          }}
        >
          <div
            ref={dialogRef}
            className="studio-drop-modal nokey"
            role="dialog"
            aria-modal="true"
            aria-labelledby="studio-drop-modal-title"
            aria-describedby="studio-drop-modal-desc"
            tabIndex={-1}
            onKeyDown={handleKeyDown}
          >
            <h2 id="studio-drop-modal-title" className="studio-drop-modal-title">
              Import {plainMedia.mediaKind === "midi" ? "MIDI" : "audio"} file
            </h2>
            <p className="studio-drop-modal-file">{plainMedia.fileName}</p>
            <p id="studio-drop-modal-desc" className="studio-drop-modal-desc">
              No embedded Arrietty workflow was found in this file. Nothing has been uploaded yet.
              Choose how you want to use it:
            </p>

            {uploadError ? (
              <div className="studio-drop-modal-error" role="alert">
                {uploadError}
              </div>
            ) : null}

            <div className="studio-drop-modal-actions">
              {plainMedia.mediaKind === "audio" ? (
                <>
                  <button
                    type="button"
                    className="drawer-btn drawer-btn-primary"
                    disabled={uploading}
                    onClick={onAddAudioInput}
                  >
                    {uploading ? "Uploading…" : "Add as Audio Input node"}
                  </button>
                  <button
                    type="button"
                    className="drawer-btn"
                    disabled={uploading || !plainMedia.arrangeSupported}
                    onClick={onOpenInArrange}
                  >
                    Open in Arrange
                  </button>
                  {!plainMedia.arrangeSupported ? (
                    <p className="studio-drop-modal-note">
                      Arrange supports WAV, FLAC, and MIDI files ({plainMedia.extension.toUpperCase().slice(1)} can still be added as an Audio Input node).
                    </p>
                  ) : null}
                </>
              ) : (
                <>
                  {midiTargets.map((target) => (
                    <button
                      key={`${target.node.id}:${target.field.key}`}
                      type="button"
                      className="drawer-btn drawer-btn-primary"
                      disabled={uploading}
                      onClick={() => onAttachMidi(target)}
                    >
                      {uploading ? "Uploading…" : `Attach to MIDI Input (${target.nodeTitle})`}
                    </button>
                  ))}
                  <button
                    type="button"
                    className={midiTargets.length ? "drawer-btn" : "drawer-btn drawer-btn-primary"}
                    disabled={uploading || !plainMedia.arrangeSupported}
                    onClick={onOpenInArrange}
                  >
                    Open in Arrange
                  </button>
                  {midiTargets.length === 0 ? (
                    <button
                      type="button"
                      className="drawer-btn"
                      disabled={uploading}
                      onClick={onUploadWorkspace}
                    >
                      {uploading ? "Uploading…" : "Upload to Workspace"}
                    </button>
                  ) : null}
                </>
              )}
            </div>

            <div className="studio-drop-modal-footer">
              <button
                ref={cancelRef}
                type="button"
                className="drawer-btn"
                disabled={uploading}
                onClick={onCancel}
              >
                Cancel
              </button>
            </div>
          </div>
        </div>
      ) : null}
    </>,
    document.body,
  );
}
