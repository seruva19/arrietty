import { useEffect, useRef, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { createPortal } from "react-dom";
import {
  formatConnectionEndpoint,
  type ConnectionReplacementConfirmationData,
  type ConnectionReplacementEndpoint,
} from "./studio-connection-replacement";

type ConnectionReplacementConfirmationProps = {
  confirmation: ConnectionReplacementConfirmationData;
  onCancel: () => void;
  onAccept: () => void;
};

const FOCUSABLE = "button:not([disabled])";

function routeText(source: ConnectionReplacementEndpoint, target: ConnectionReplacementEndpoint) {
  return `${formatConnectionEndpoint(source)} → ${formatConnectionEndpoint(target)}`;
}

export function ConnectionReplacementConfirmation({
  confirmation,
  onCancel,
  onAccept,
}: ConnectionReplacementConfirmationProps) {
  const dialogRef = useRef<HTMLDivElement>(null);
  const cancelRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    cancelRef.current?.focus();
  }, []);

  const trapFocus = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === "Escape") {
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

  return createPortal(
    <div
      className="connection-replacement-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onCancel();
      }}
    >
      <div
        ref={dialogRef}
        className="connection-replacement-dialog nokey"
        role="dialog"
        aria-modal="true"
        aria-labelledby="connection-replacement-title"
        aria-describedby="connection-replacement-description"
        tabIndex={-1}
        onKeyDown={trapFocus}
      >
        <h2 id="connection-replacement-title">Replace the existing link?</h2>
        <p id="connection-replacement-description">
          This input accepts one incoming link. Replacing it disconnects the current source.
          {confirmation.action.kind === "add-node"
            ? ` The replacement also adds ${confirmation.replacementSource.nodeTitle} to the canvas.`
            : ""}
        </p>
        <dl className="connection-replacement-endpoints">
          <div className="connection-replacement-route">
            <dt>Current link</dt>
            <dd>{routeText(confirmation.existingSource, confirmation.target)}</dd>
          </div>
          <div className="connection-replacement-route connection-replacement-route--incoming">
            <dt>Replacement</dt>
            <dd>{routeText(confirmation.replacementSource, confirmation.target)}</dd>
          </div>
        </dl>
        <div className="connection-replacement-actions">
          <button ref={cancelRef} type="button" className="drawer-btn" onClick={onCancel}>Keep existing link</button>
          <button type="button" className="drawer-btn drawer-btn-primary" onClick={onAccept}>Replace link</button>
        </div>
      </div>
    </div>,
    document.body,
  );
}
