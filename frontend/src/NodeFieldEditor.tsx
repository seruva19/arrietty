import { useId, useMemo } from "react";
import type { FieldSpec } from "./studio-types";
import { ServerPathField } from "./ServerPathField";
import { fieldIssue } from "./studio-field-validation";
import { CustomSelect } from "./CustomSelect";
import { ScoreField } from "./score/ScoreField";
import { PromptSuiteField } from "./PromptSuiteField";
import { SongRegionsEditorField } from "./SongRegionsEditorField";
import { noteCount, scoreFromValue } from "./score/score-model";

type NodeFieldEditorProps = {
  field: FieldSpec;
  value: unknown;
  onChange: (value: unknown) => void;
  params?: Record<string, unknown>;
  variant?: "canvas" | "inspector";
  onOpenInspector?: () => void;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value && typeof value === "object" && !Array.isArray(value));
}

function plural(count: number, singular: string): string {
  return `${count} ${singular}${count === 1 ? "" : "s"}`;
}

function compactComplexSummary(field: FieldSpec, value: unknown): string {
  const empty = value === undefined || value === null || (typeof value === "string" && !value.trim());
  if (field.kind === "score") {
    if (empty) return "No score configured";
    const parsed = scoreFromValue(value);
    if (parsed.error) return "Score needs attention";
    return `${plural(noteCount(parsed.score), "note")} · ${plural(parsed.score.bars, "bar")}`;
  }
  if (field.kind === "prompt_suite") {
    if (empty) return "No prompt suite configured";
    if (!isRecord(value)) return "Prompt suite needs attention";
    const cases = Array.isArray(value.cases) ? value.cases.length : 0;
    const strengths = Array.isArray(value.adapter_strengths) ? value.adapter_strengths.length : 0;
    return `${plural(cases, "prompt case")} · ${plural(strengths, "strength")}`;
  }
  if (field.kind === "song_regions") {
    if (empty) return "No song regions configured";
    if (!isRecord(value)) return "Song regions need attention";
    const regions = Array.isArray(value.regions) ? value.regions.length : 0;
    return plural(regions, "region");
  }
  return "";
}

export function NodeFieldEditor({ field, value, onChange, params, variant = "inspector", onOpenInspector }: NodeFieldEditorProps) {
  const id = useId();
  const resolved = value ?? field.default ?? "";
  const issue = fieldIssue(field, resolved);
  const numeric = field.kind === "number" || field.kind === "integer";
  const labelId = `${id}-label`;
  const helpId = `${id}-help`;
  const errorId = `${id}-error`;
  const describedBy = [field.help ? helpId : "", issue ? errorId : ""].filter(Boolean).join(" ") || undefined;
  const className = `inspector-field${issue ? " inspector-field--invalid" : ""}`;
  const descriptions = (
    <>
      {field.help ? <small id={helpId}>{field.help}</small> : null}
      {issue ? <small id={errorId}>{issue}</small> : null}
    </>
  );
  const canvasComplexField = variant === "canvas" && ["score", "prompt_suite", "song_regions"].includes(field.kind);
  const compactSummary = useMemo(
    () => canvasComplexField ? compactComplexSummary(field, resolved) : "",
    [canvasComplexField, field, resolved],
  );

  if (canvasComplexField) {
    return (
      <div className={className} data-field-key={field.key}>
        <span id={labelId} className="inspector-field-heading">
          {field.label}
          {field.required ? <em>required</em> : null}
        </span>
        <div className="node-complex-field">
          <span className="node-complex-field-summary" title={compactSummary}>{compactSummary}</span>
          <button
            type="button"
            className="node-complex-field-edit"
            aria-describedby={[labelId, describedBy].filter(Boolean).join(" ") || undefined}
            onClick={(event) => {
              event.stopPropagation();
              onOpenInspector?.();
            }}
          >
            Edit in Inspector
          </button>
        </div>
        {descriptions}
      </div>
    );
  }

  if (field.kind === "boolean") {
    const enabled = Boolean(resolved);
    return (
      <label className={className} data-field-key={field.key}>
        <span className="inspector-field-heading">{field.label}</span>
        <span className="inspector-toggle-row">
          <button
            type="button"
            className={`node-toggle-track ${enabled ? "active" : ""}`}
            role="switch"
            aria-label={field.label}
            aria-checked={enabled}
            aria-describedby={describedBy}
            aria-invalid={Boolean(issue)}
            onClick={() => onChange(!enabled)}
          >
            <span className="node-toggle-thumb" />
          </button>
          <span>{enabled ? "On" : "Off"}</span>
        </span>
        {descriptions}
      </label>
    );
  }

  if (field.kind === "select") {
    return (
      <label className={className} data-field-key={field.key}>
        <span className="inspector-field-heading">{field.label}</span>
        <CustomSelect
          label={field.label}
          value={String(resolved)}
          onChange={onChange}
          options={(field.options || []).map((option) => ({ value: option, label: option }))}
          describedBy={describedBy}
          invalid={Boolean(issue)}
        />
        {descriptions}
      </label>
    );
  }

  if (field.kind === "multiline") {
    return (
      <label className={className} data-field-key={field.key}>
        <span id={labelId} className="inspector-field-heading">{field.label}</span>
        <textarea
          value={String(resolved)}
          aria-labelledby={labelId}
          aria-describedby={describedBy}
          aria-invalid={Boolean(issue)}
          onChange={(event) => onChange(event.target.value)}
          rows={4}
        />
        {descriptions}
      </label>
    );
  }

  if (field.kind === "score") {
    return <ScoreField field={field} value={value} params={params} variant="inspector" onChange={(next) => onChange(next)} />;
  }

  if (field.kind === "prompt_suite") {
    return <PromptSuiteField field={field} value={value} variant="inspector" onChange={onChange} />;
  }

  if (field.kind === "song_regions") {
    return <SongRegionsEditorField field={field} value={value} variant="inspector" onChange={onChange} />;
  }

  if (field.kind === "path") {
    return (
      <label className={className} data-field-key={field.key}>
        <span className="inspector-field-heading">{field.label}</span>
        <ServerPathField
          value={String(resolved)}
          selection={["manifest_csv", "dataset_json", "yue_jsonl"].includes(field.key) ? "file"
            : ["input_dir", "output_dir", "audio_dir", "tensor_dir", "checkpoints_dir"].includes(field.key) ? "folder" : "any"}
          describedBy={describedBy}
          invalid={Boolean(issue)}
          onChange={onChange}
        />
        {descriptions}
      </label>
    );
  }

  return (
    <label className={className} data-field-key={field.key}>
      <span id={labelId} className="inspector-field-heading">
        {field.label}
        {field.required ? <em>required</em> : null}
      </span>
      <input
        type={numeric ? "number" : "text"}
        value={String(resolved)}
        min={field.min}
        max={field.max}
        step={field.step}
        spellCheck
        aria-labelledby={labelId}
        aria-invalid={Boolean(issue)}
        aria-describedby={describedBy}
        onChange={(event) => {
          const raw = event.target.value;
          onChange(numeric && raw !== "" ? Number(raw) : raw);
        }}
      />
      {descriptions}
    </label>
  );
}
