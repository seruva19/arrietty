import { useEffect, useLayoutEffect, useMemo, useReducer, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { createPortal } from "react-dom";
import type { FieldSpec } from "../studio-types";
import { ScoreEditor } from "./ScoreEditor";
import { createEditorState, editorReducer } from "./score-editor-state";
import { createScore, noteCount, parseScore, scoreFromValue, serializeScore, type Score } from "./score-model";
import { ScoreSynth } from "./score-synth";
import {
  exportScoreRequest,
  importScoreRequest,
  saveExport,
  validateScoreRequest,
  type ScoreExportFormat,
  type ScoreValidation,
} from "./score-requests";

export const SCORE_TARGET_LABELS: Record<string, string> = {
  midi: "MIDI",
  musicxml: "MusicXML",
  abc: "ABC",
  composers_assistant: "Composer's Assistant",
  anticipatory: "Anticipatory",
  nnsvs: "NNSVS",
  themetransformer: "Theme Transformer",
  yue2: "YuE2",
};

type ScoreFieldProps = {
  field: FieldSpec;
  value: unknown;
  params?: Record<string, unknown>;
  variant: "node" | "inspector";
  onChange: (value: string) => void;
  startExpanded?: boolean;
};

function valueText(value: unknown): string {
  if (typeof value === "string") return value;
  if (value && typeof value === "object") return JSON.stringify(value);
  return "";
}

const FOCUSABLE = "button:not([disabled]), input:not([disabled]):not([type='hidden']):not([hidden]), select:not([disabled]), [tabindex='0']";

/** A `score` node field: a compact piano roll in place, the full editor in a dialog, and the backend check. */
export function ScoreField({ field, value, params, variant, onChange, startExpanded = false }: ScoreFieldProps) {
  const initial = useMemo(() => scoreFromValue(value), []); // eslint-disable-line react-hooks/exhaustive-deps
  const [state, dispatch] = useReducer(editorReducer, initial.score, createEditorState);
  const [loadError, setLoadError] = useState<string | null>(initial.error);
  const [expanded, setExpanded] = useState(startExpanded);
  const [validation, setValidation] = useState<ScoreValidation | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const emitted = useRef(valueText(value));
  const observed = useRef(valueText(value));
  const baseline = useRef<Score>(initial.score);
  const synthRef = useRef<ScoreSynth | null>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const returnFocus = useRef<HTMLElement | null>(null);
  const editorButton = useRef<HTMLButtonElement>(null);
  if (!synthRef.current && ScoreSynth.available()) synthRef.current = new ScoreSynth();
  const target = field.score?.target || "midi";
  const targetLabel = SCORE_TARGET_LABELS[target] || target;
  const incomingText = valueText(value);
  const scoreContext = JSON.stringify(Object.fromEntries(Object.entries(params || {})
    .filter(([key, item]) => key !== field.key && ["string", "number", "boolean"].includes(typeof item))));
  const draftRevision = useRef(0);

  useLayoutEffect(() => {
    draftRevision.current += 1;
    setValidation(null);
    return () => { draftRevision.current += 1; };
  }, [state.score, incomingText, target, scoreContext]);

  useEffect(() => () => synthRef.current?.dispose(), []);

  // Apply external values before emitting edits. Both the canvas and inspector can edit the same
  // parameter; emitting the old editor state while accepting their new value would overwrite it.
  useEffect(() => {
    const incoming = valueText(value);
    const changed = incoming !== observed.current;
    observed.current = incoming;
    if (changed && incoming !== emitted.current) {
      emitted.current = incoming;
      const parsed = scoreFromValue(incoming);
      setLoadError(parsed.error);
      setValidation(null);
      baseline.current = parsed.score;
      dispatch({ type: "replace", score: parsed.score, record: false });
      return;
    }
    // Every committed edit is written back as canonical score text.
    if (state.score === baseline.current) return;
    baseline.current = state.score;
    const text = serializeScore(state.score);
    if (text === emitted.current) return;
    emitted.current = text;
    setLoadError(null);
    setValidation(null);
    onChange(text);
  }, [value, state.score, onChange]);

  useEffect(() => {
    if (!expanded) return;
    dialogRef.current?.focus();
  }, [expanded]);

  const open = () => {
    returnFocus.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    setExpanded(true);
  };
  const close = () => {
    setExpanded(false);
    setTimeout(() => (returnFocus.current ?? editorButton.current)?.focus(), 0);
  };

  const clear = () => {
    const blank = createScore();
    baseline.current = blank;
    emitted.current = "";
    setValidation(null);
    setLoadError(null);
    dispatch({ type: "replace", score: blank, record: true });
    onChange("");
  };

  const run = async (label: string, action: (isCurrent: () => boolean) => Promise<void>) => {
    const revision = draftRevision.current;
    const isCurrent = () => draftRevision.current === revision;
    setBusy(label);
    setMessage(null);
    try {
      await action(isCurrent);
    } catch (error) {
      if (isCurrent()) setMessage((error as Error).message || "The request failed");
    } finally {
      setBusy(null);
    }
  };

  const validate = () => run(`Checking with ${targetLabel}…`, async (isCurrent) => {
    const result = await validateScoreRequest(serializeScore(state.score), target, JSON.parse(scoreContext));
    if (isCurrent()) setValidation(result);
  });

  const importFile = (file: File) => run(`Reading ${file.name}…`, async (isCurrent) => {
    const result = await importScoreRequest(file);
    if (!isCurrent()) {
      setMessage(`Import skipped because the score changed. Select ${file.name} again to import it.`);
      return;
    }
    dispatch({ type: "replace", score: parseScore(result.score), record: true });
    setMessage(result.warnings.length ? `Imported ${file.name}: ${result.warnings.join("; ")}` : `Imported ${file.name}`);
  });

  const exportFile = (format: ScoreExportFormat) => run("Exporting…", async () => {
    const result = await exportScoreRequest(serializeScore(state.score), format);
    saveExport(result);
    setMessage(`Exported ${result.filename}`);
  });

  const trapFocus = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    const key = event.key.toLowerCase();
    if ((event.ctrlKey || event.metaKey) && (key === "z" || key === "y")) {
      event.stopPropagation();
      if (!event.defaultPrevented && event.target === event.currentTarget) {
        event.preventDefault();
        dispatch({ type: key === "y" || event.shiftKey ? "redo" : "undo" });
      }
      return;
    }
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      close();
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

  const { score } = state;
  const count = noteCount(score);
  const summary = `${count} note${count === 1 ? "" : "s"} · ${score.bars} bar${score.bars === 1 ? "" : "s"} · ${score.tempo} BPM · ${score.meter[0]}/${score.meter[1]} · ${score.key}`;
  const failed = validation?.checks.filter((check) => check.status === "failed").length || 0;
  const hasValue = Boolean(valueText(value).trim());

  return (
    <div className={`score-field score-field--${variant} ${variant === "node" ? "node-field" : "inspector-field"} nodrag nowheel nokey`}>
      <div className="score-field-head">
        <span className={variant === "node" ? "node-field-label" : "inspector-field-heading"}>{field.label}</span>
        <span className="score-field-summary">{hasValue ? summary : "no score drawn"}</span>
      </div>
      {loadError ? <small className="score-field-error" role="alert">The saved score could not be read ({loadError}); editing starts a new score.</small> : null}
      {expanded ? (
        <div className="score-field-away">Editing in the full editor.</div>
      ) : (
        <ScoreEditor
          label={field.label}
          state={state}
          dispatch={dispatch}
          density="compact"
          synth={synthRef.current}
          options={field.score}
          targetLabel={targetLabel}
          message={message}
          busy={busy}
          onExpand={open}
        />
      )}
      <div className="score-field-actions">
        <button ref={editorButton} type="button" className="score-button" onClick={expanded ? close : open}>{expanded ? "Close editor" : "Open editor"}</button>
        <button type="button" className="score-button" onClick={validate} disabled={Boolean(busy) || !count}>Check for {targetLabel}</button>
        {hasValue ? <button type="button" className="score-button" onClick={clear}>Clear</button> : null}
        {validation ? (
          <span className={`score-field-verdict ${validation.ok ? "is-ok" : "is-failed"}`} role="status">
            {validation.ok ? `Ready for ${targetLabel}` : `${failed} check${failed === 1 ? "" : "s"} failed`}
          </span>
        ) : null}
      </div>
      {validation && !validation.ok && !expanded ? (
        <ul className="score-checks score-checks--inline">
          {validation.checks.filter((check) => check.status === "failed").map((check) => <li key={check.id} className="score-check score-check--failed"><strong>{check.label}</strong> {check.detail}</li>)}
        </ul>
      ) : null}
      {field.help ? <small className={variant === "node" ? "node-field-help" : "score-field-help"}>{field.help}</small> : null}
      {expanded
        ? createPortal(
          <div className="score-modal-backdrop" onMouseDown={(event) => event.target === event.currentTarget && close()}>
            <div ref={dialogRef} className="score-modal nokey" role="dialog" aria-modal="true" aria-label={`${field.label} editor`} tabIndex={-1} onKeyDown={trapFocus}>
              <ScoreEditor
                label={field.label}
                state={state}
                dispatch={dispatch}
                density="full"
                synth={synthRef.current}
                options={field.score}
                targetLabel={targetLabel}
                validation={validation}
                busy={busy}
                message={message}
                onClose={close}
                onImport={importFile}
                onExport={exportFile}
                onValidate={validate}
              />
            </div>
          </div>,
          document.body,
        )
        : null}
    </div>
  );
}
