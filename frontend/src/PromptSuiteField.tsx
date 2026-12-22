import { useEffect, useRef, useState } from "react";
import type { FieldSpec, PromptSuiteValue } from "./studio-types";
import { fieldIssue, isPromptSuiteObject, parsePromptSuiteJson, validatePromptSuite } from "./studio-field-validation";
import { ServerPathField } from "./ServerPathField";

type PromptSuiteFieldProps = {
  field: FieldSpec;
  value: unknown;
  variant: "node" | "inspector";
  onChange: (value: unknown) => void;
};

let identifierSequence = 0;

function newIdentifier(prefix: "suite" | "case", existing: Set<string>): string {
  let nonce: string;
  try {
    nonce = globalThis.crypto?.randomUUID?.() || Date.now().toString(36);
  } catch {
    nonce = Date.now().toString(36);
  }
  identifierSequence += 1;
  const base = `${prefix}-${nonce}-${identifierSequence.toString(36)}`;
  let candidate = base;
  let suffix = 2;
  while (existing.has(candidate)) {
    candidate = `${base}-${suffix}`;
    suffix += 1;
  }
  return candidate;
}

function own(value: Record<string, unknown>, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(value, key);
}

function read(value: Record<string, unknown>, key: string, fallback: unknown): unknown {
  return own(value, key) ? value[key] : fallback;
}

function jsonDisplay(value: unknown): string {
  try {
    return JSON.stringify(value) ?? String(value);
  } catch {
    return String(value);
  }
}

function textDisplay(value: unknown, nullIsEmpty = false): string {
  if (value === undefined || (nullIsEmpty && value === null)) return "";
  return typeof value === "string" ? value : jsonDisplay(value);
}

function listDisplay(value: unknown): string {
  if (Array.isArray(value)) return value.map((item) => jsonDisplay(item)).join(", ");
  if (value === undefined) return "";
  return typeof value === "string" ? value : jsonDisplay(value);
}

function numberDisplay(value: unknown): string {
  if (value === null || value === undefined) return "";
  return typeof value === "string" ? value : jsonDisplay(value);
}

const INTEGER_TOKEN = /^-?(?:0|[1-9][0-9]*)$/;
const DECIMAL_TOKEN = /^-?(?:(?:0|[1-9][0-9]*)(?:[.][0-9]+)?|[.][0-9]+)(?:[eE][+-]?[0-9]+)?$/;

function numberToken(raw: string, integer: boolean): number | null {
  const token = raw.trim();
  if (!(integer ? INTEGER_TOKEN : DECIMAL_TOKEN).test(token)) return null;
  const number = Number(token);
  if (!Number.isFinite(number) || (integer && !Number.isSafeInteger(number))) return null;
  return number === 0 ? 0 : number;
}

// Invalid drafts deliberately stay invalid under the backend's existing keys.
// This keeps every token visible and makes nodeFieldIssues block validation.
function listDraft(raw: string, integer: boolean): unknown {
  if (raw === "") return [];
  const values: number[] = [];
  for (const token of raw.split(",")) {
    const number = numberToken(token, integer);
    if (number === null) return raw;
    values.push(number);
  }
  return values;
}

function seedDraft(raw: string): unknown { return listDraft(raw, true); }
function strengthDraft(raw: string): unknown { return listDraft(raw, false); }
function optionalIntegerDraft(raw: string): unknown {
  if (raw === "") return null;
  return numberToken(raw, true) ?? raw;
}
function optionalNumberDraft(raw: string): unknown {
  if (raw === "") return null;
  return numberToken(raw, false) ?? raw;
}

function sameValue(left: unknown, right: unknown): boolean {
  if (Object.is(left, right)) return true;
  try { return JSON.stringify(left) === JSON.stringify(right); } catch { return false; }
}

type TextControlProps = {
  label: string;
  value: string;
  issue?: string;
  multiline?: boolean;
  onChange: (value: string) => void;
};

function TextControl({ label, value, issue, multiline, onChange }: TextControlProps) {
  return (
    <label className="prompt-suite-control">
      <span>{label}</span>
      {multiline ? (
        <textarea aria-label={label} aria-invalid={Boolean(issue)} rows={2} value={value} onChange={(event) => onChange(event.target.value)} />
      ) : (
        <input aria-label={label} aria-invalid={Boolean(issue)} type="text" value={value} onChange={(event) => onChange(event.target.value)} />
      )}
      {issue ? <small className="prompt-suite-error">{issue}</small> : null}
    </label>
  );
}

type DraftControlProps = {
  label: string;
  value: unknown;
  issue?: string;
  format: (value: unknown) => string;
  parse: (raw: string) => unknown;
  inputMode: "numeric" | "decimal";
  placeholder?: string;
  onChange: (value: unknown) => void;
};

function DraftControl({ label, value, issue, format, parse, inputMode, placeholder, onChange }: DraftControlProps) {
  const [text, setText] = useState(() => format(value));
  const lastValue = useRef(value);
  useEffect(() => {
    if (!sameValue(lastValue.current, value)) setText(format(value));
    lastValue.current = value;
  }, [value, format]);
  return (
    <label className="prompt-suite-control">
      <span>{label}</span>
      <input
        aria-label={label}
        aria-invalid={Boolean(issue)}
        type="text"
        inputMode={inputMode}
        placeholder={placeholder}
        value={text}
        onChange={(event) => {
          const raw = event.target.value;
          const next = parse(raw);
          setText(raw);
          lastValue.current = next;
          onChange(next);
        }}
      />
      {issue ? <small className="prompt-suite-error">{issue}</small> : null}
    </label>
  );
}

function BudgetSummary({ suite }: { suite: PromptSuiteValue | null }) {
  if (!suite) return <p className="prompt-suite-budget">Per-checkpoint renders: unknown until the suite is valid.</p>;
  const seeds = suite.cases.reduce((total, item) => total + item.seeds.length, 0);
  const count = seeds * suite.adapter_strengths.length;
  const exact = Number.isSafeInteger(seeds) && Number.isSafeInteger(count);
  let requested = "unknown (one or more durations are unset)";
  if (!exact) {
    requested = "unknown (count exceeds the exact integer range)";
  } else if (suite.cases.every((item) => item.duration_seconds !== null)) {
    const seconds = suite.cases.reduce(
      (total, item) => total + (item.duration_seconds ?? 0) * item.seeds.length * suite.adapter_strengths.length,
      0,
    );
    requested = Number.isFinite(seconds) ? `${seconds} seconds` : "unknown (duration exceeds the finite range)";
  }
  return (
    <div className="prompt-suite-budget">
      <p><strong>Per-checkpoint prompt × seed × strength:</strong> {suite.cases.length} prompts; {exact ? seeds : "unknown"} seeds across prompts × {suite.adapter_strengths.length} adapter strengths = {exact ? count : "unknown"} renders per checkpoint.</p>
      <p>Requested audio duration per checkpoint: {requested}. This is not execution time.</p>
    </div>
  );
}

export function PromptSuiteField({ field, value, variant, onChange }: PromptSuiteFieldProps) {
  const resolved = value ?? field.default ?? null;
  const validation = resolved === null ? null : validatePromptSuite(resolved);
  const issue = fieldIssue(field, resolved);
  const suite = isPromptSuiteObject(resolved) ? resolved : null;
  const [jsonText, setJsonText] = useState("");
  const [activeCase, setActiveCase] = useState(0);
  const [jsonError, setJsonError] = useState<string | null>(null);
  let rows: unknown[] | null = null;
  if (suite) {
    if (Array.isArray(suite.cases)) rows = suite.cases;
    else if (!own(suite, "cases")) rows = [];
  }
  const issueFor = (path: string) => validation?.issues.find((item) => item.path === path)?.message;

  const createSuite = () => onChange({
    version: 1,
    suite_id: newIdentifier("suite", new Set<string>()),
    cases: [],
    adapter_strengths: [1],
  });
  const updateSuite = (key: string, next: unknown) => {
    if (suite) onChange({ ...suite, [key]: next });
  };
  const updateCase = (index: number, key: string, next: unknown) => {
    if (!suite || !rows) return;
    onChange({
      ...suite,
      cases: rows.map((row, rowIndex) => rowIndex === index && isPromptSuiteObject(row) ? { ...row, [key]: next } : row),
    });
  };
  const addCase = (copy?: Record<string, unknown>) => {
    if (!suite || !rows) return;
    const ids = new Set<string>();
    rows.forEach((row) => {
      if (isPromptSuiteObject(row) && typeof row.id === "string") ids.add(row.id);
    });
    setActiveCase(rows.length);
    onChange({
      ...suite,
      cases: [...rows, {
        style_prompt: "", lyrics: "", reference_audio: null,
        seeds: [], duration_seconds: null, steps: null, cfg_strength: null,
        ...copy, id: newIdentifier("case", ids),
      }],
    });
  };
  const removeCase = (index: number) => {
    if (!suite || !rows) return;
    setActiveCase((selected) => Math.max(0, Math.min(selected - Number(index < selected), rows.length - 2)));
    onChange({ ...suite, cases: rows.filter((_, rowIndex) => rowIndex !== index) });
  };
  const importJson = () => {
    const result = parsePromptSuiteJson(jsonText);
    if (!result.suite) {
      setJsonError(`Last import failed: ${result.issues[0]?.message || "Invalid suite."} The current suite was not changed.`);
      return;
    }
    onChange(result.suite);
    setActiveCase(0);
    setJsonText(JSON.stringify(result.suite, null, 2));
    setJsonError(null);
  };
  const exportJson = () => {
    if (!validation?.suite) {
      setJsonError(`Export requires a valid suite. ${issue || "Create a suite first."}`);
      return;
    }
    setJsonText(JSON.stringify(validation.suite, null, 2));
    setJsonError(null);
  };
  const loadCurrentJson = () => {
    try {
      const serialized = JSON.stringify(resolved, null, 2);
      if (serialized === undefined) throw new Error("Not JSON");
      setJsonText(serialized);
      setJsonError(null);
    } catch {
      setJsonError("The current value cannot be displayed as JSON.");
    }
  };

  return (
    <section className={`prompt-suite prompt-suite--${variant} nodrag nopan nowheel`} data-field-key={field.key} aria-label={field.label}>
      <div className="prompt-suite-heading">{field.label}{field.required ? <em>required</em> : null}</div>
      {field.help ? <p className="prompt-suite-note">{field.help}</p> : null}
      <p className="prompt-suite-note">Supported prompt inputs and adapter strengths depend on the connected backend. CFG controls guidance for each case; adapter strength is separate.</p>
      <p className="prompt-suite-note">Validate the workflow to see render counts. Generation is available for compatible backends and settings.</p>
      {issue ? <p className="prompt-suite-error is-warning" role="alert">Suite needs attention: {issue}</p> : null}

      {resolved === null ? (
        <button type="button" className="drawer-btn drawer-btn-primary" onClick={createSuite}>Create suite</button>
      ) : !suite ? (
        <div>
          <p className="prompt-suite-error">Current value is not a suite object: <code>{jsonDisplay(resolved)}</code></p>
          <button type="button" className="drawer-btn drawer-btn-primary" onClick={createSuite}>Replace with new suite</button>
        </div>
      ) : (
        <>
          <TextControl label="Suite ID" value={textDisplay(read(suite, "suite_id", ""))} issue={issueFor("suite_id")} onChange={(next) => updateSuite("suite_id", next)} />
          <DraftControl label="Adapter strengths" value={read(suite, "adapter_strengths", [1])} issue={issueFor("adapter_strengths")} format={listDisplay} parse={strengthDraft} inputMode="decimal" placeholder="1, 0.5" onChange={(next) => updateSuite("adapter_strengths", next)} />
          {rows === null ? (
            <p className="prompt-suite-error">Cases cannot be edited as rows: <code>{jsonDisplay(suite.cases)}</code>. Repair the value through JSON import.</p>
          ) : (
            <div className="prompt-suite-cases">
              {rows.map((raw, index) => {
                const row = isPromptSuiteObject(raw) ? raw : null;
                const path = `cases.${index}`;
                const expanded = index === Math.min(activeCase, rows.length - 1);
                const summary = row && (
                  textDisplay(read(row, "style_prompt", "")).trim() ||
                  textDisplay(read(row, "lyrics", "")).trim() ||
                  textDisplay(read(row, "reference_audio", null), true).trim()
                );
                return (
                  <fieldset className="prompt-suite-case" key={index}>
                    <legend>Prompt case {index + 1}</legend>
                    <button type="button" className="drawer-btn drawer-btn-subtle" aria-expanded={expanded}
                      aria-label={`Edit case ${index + 1}`} onClick={() => setActiveCase(index)}>
                      {summary ? summary.length > 72 ? `${summary.slice(0, 69)}…` : summary : "No prompt yet"}
                    </button>
                    <div className="prompt-suite-case-fields" hidden={!expanded}>
                    {row ? (
                      <>
                        <TextControl label="Case ID" value={textDisplay(read(row, "id", ""))} issue={issueFor(`${path}.id`)} onChange={(next) => updateCase(index, "id", next)} />
                        <TextControl label="Style text" multiline value={textDisplay(read(row, "style_prompt", ""))} issue={issueFor(`${path}.style_prompt`)} onChange={(next) => updateCase(index, "style_prompt", next)} />
                        <TextControl label="Lyrics" multiline value={textDisplay(read(row, "lyrics", ""))} issue={issueFor(`${path}.lyrics`)} onChange={(next) => updateCase(index, "lyrics", next)} />
                        <div className="inspector-field">
                          <span>Reference audio path</span>
                          <ServerPathField label="Reference audio path" selection="file" value={textDisplay(read(row, "reference_audio", null), true)}
                            invalid={Boolean(issueFor(`${path}.reference_audio`))}
                            onChange={(next) => updateCase(index, "reference_audio", next || null)} />
                          {issueFor(`${path}.reference_audio`) ? <small>{issueFor(`${path}.reference_audio`)}</small> : null}
                        </div>
                        {issueFor(`${path}.conditioning`) ? <p className="prompt-suite-error">{issueFor(`${path}.conditioning`)}</p> : null}
                        <DraftControl label="Seeds" value={read(row, "seeds", [])} issue={issueFor(`${path}.seeds`)} format={listDisplay} parse={seedDraft} inputMode="numeric" placeholder="12, 34" onChange={(next) => updateCase(index, "seeds", next)} />
                        <DraftControl label="Duration (seconds)" value={read(row, "duration_seconds", null)} issue={issueFor(`${path}.duration_seconds`)} format={numberDisplay} parse={optionalNumberDraft} inputMode="decimal" placeholder="Unset" onChange={(next) => updateCase(index, "duration_seconds", next)} />
                        <DraftControl label="Steps" value={read(row, "steps", null)} issue={issueFor(`${path}.steps`)} format={numberDisplay} parse={optionalIntegerDraft} inputMode="numeric" placeholder="Unset" onChange={(next) => updateCase(index, "steps", next)} />
                        <DraftControl label="CFG strength" value={read(row, "cfg_strength", null)} issue={issueFor(`${path}.cfg_strength`)} format={numberDisplay} parse={optionalNumberDraft} inputMode="decimal" placeholder="Unset" onChange={(next) => updateCase(index, "cfg_strength", next)} />
                        {issueFor(path) ? <p className="prompt-suite-error">{issueFor(path)}</p> : null}
                      </>
                    ) : (
                      <p className="prompt-suite-error">Invalid case value: <code>{jsonDisplay(raw)}</code></p>
                    )}
                    </div>
                    {row ? <button type="button" className="drawer-btn" aria-label={`Duplicate case ${index + 1}`} onClick={() => addCase(row)}>Duplicate case</button> : null}
                    <button type="button" className="drawer-btn drawer-btn-subtle" aria-label={`Remove case ${index + 1}`} onClick={() => removeCase(index)}>Remove case</button>
                  </fieldset>
                );
              })}
            </div>
          )}
          <button type="button" className="drawer-btn" disabled={rows === null} onClick={() => addCase()}>Add case</button>
        </>
      )}

      <BudgetSummary suite={validation?.suite ?? null} />
      <details className="prompt-suite-json">
        <summary>JSON import / export</summary>
        <div className="prompt-suite-json-body">
          <p className="prompt-suite-note">Import and export require a valid suite and may reorder cases and seeds. Import replaces the suite; load the current value to repair a draft.</p>
          <label className="prompt-suite-control">
            <span>Suite JSON</span>
            <textarea aria-label="Suite JSON" rows={6} value={jsonText} onChange={(event) => setJsonText(event.target.value)} />
          </label>
          <div className="prompt-suite-actions">
            <button type="button" className="drawer-btn" onClick={importJson}>Import JSON</button>
            <button type="button" className="drawer-btn" onClick={exportJson}>Export JSON</button>
            <button type="button" className="drawer-btn" onClick={loadCurrentJson}>Load current value into JSON</button>
          </div>
          {jsonError ? <p className="prompt-suite-error" role="alert">{jsonError}</p> : null}
        </div>
      </details>
    </section>
  );
}
