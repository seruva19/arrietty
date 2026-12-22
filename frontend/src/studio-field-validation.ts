import type { FieldSpec, PromptSuiteCase, PromptSuiteValue } from "./studio-types";

export type PromptSuiteIssue = { path: string; message: string };
export type PromptSuiteValidation = { suite: PromptSuiteValue | null; issues: PromptSuiteIssue[] };

const SUITE_KEYS = new Set(["version", "suite_id", "cases", "adapter_strengths"]);
const CASE_KEYS = new Set(["id", "style_prompt", "lyrics", "reference_audio", "seeds", "duration_seconds", "steps", "cfg_strength"]);
const MAX_EXACT_INTEGER = Number.MAX_SAFE_INTEGER;

export function isPromptSuiteObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function own(value: Record<string, unknown>, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(value, key);
}

function add(issues: PromptSuiteIssue[], path: string, message: string) {
  issues.push({ path, message });
}

function identifier(value: unknown): value is string {
  return typeof value === "string" && value.length > 0 && value.length <= 64
    && /^[A-Za-z0-9]/.test(value) && !/[^A-Za-z0-9._-]/.test(value);
}

function validText(value: string): boolean {
  for (let index = 0; index < value.length; index += 1) {
    const code = value.charCodeAt(index);
    if (code === 0) return false;
    if (code >= 0xd800 && code <= 0xdbff) {
      const next = value.charCodeAt(index + 1);
      if (!(next >= 0xdc00 && next <= 0xdfff)) return false;
      index += 1;
    } else if (code >= 0xdc00 && code <= 0xdfff) {
      return false;
    }
  }
  return true;
}

// Python str.strip() does not have exactly the same whitespace set as JS trim().
function pythonWhitespace(code: number): boolean {
  return (code >= 9 && code <= 13) || (code >= 28 && code <= 32)
    || code === 0x85 || code === 0xa0 || code === 0x1680
    || (code >= 0x2000 && code <= 0x200a) || code === 0x2028 || code === 0x2029
    || code === 0x202f || code === 0x205f || code === 0x3000;
}

function pythonStrip(value: string): string {
  let start = 0;
  let end = value.length;
  while (start < end && pythonWhitespace(value.charCodeAt(start))) start += 1;
  while (end > start && pythonWhitespace(value.charCodeAt(end - 1))) end -= 1;
  return value.slice(start, end);
}

function readText(raw: unknown, path: string, label: string, issues: PromptSuiteIssue[]): string {
  if (typeof raw !== "string") {
    add(issues, path, `${label} must be a string.`);
    return "";
  }
  if (!validText(raw)) add(issues, path, `${label} must be valid UTF-8 text without NUL.`);
  return raw;
}

function optionalFinite(raw: unknown, path: string, label: string, positive: boolean, issues: PromptSuiteIssue[]): number | null {
  if (raw === null) return null;
  if (typeof raw !== "number" || !Number.isFinite(raw) || (positive ? raw <= 0 : raw < 0)) {
    add(issues, path, `${label} must be a finite ${positive ? "positive" : "nonnegative"} number, or unset.`);
    return null;
  }
  return raw === 0 ? 0 : raw;
}

function optionalSteps(raw: unknown, path: string, label: string, issues: PromptSuiteIssue[]): number | null {
  if (raw === null) return null;
  if (typeof raw !== "number" || !Number.isSafeInteger(raw) || raw <= 0) {
    add(issues, path, `${label} must be a positive integer no larger than ${MAX_EXACT_INTEGER}, or unset.`);
    return null;
  }
  return raw;
}

/** Validate without changing the input; return the backend-normalized shape only when valid. */
export function validatePromptSuite(value: unknown): PromptSuiteValidation {
  const issues: PromptSuiteIssue[] = [];
  if (!isPromptSuiteObject(value)) {
    return { suite: null, issues: [{ path: "suite", message: "Prompt suite must be an object." }] };
  }

  const extra = Object.keys(value).filter((key) => !SUITE_KEYS.has(key)).sort();
  if (extra.length) add(issues, "suite", `Unsupported prompt suite field(s): ${extra.join(", ")}.`);
  if (typeof value.version !== "number" || !Number.isInteger(value.version) || value.version !== 1) {
    add(issues, "version", "Unsupported prompt suite version; expected integer 1.");
  }
  const suiteId = value.suite_id;
  if (!identifier(suiteId)) {
    add(issues, "suite_id", "Suite ID must be a 1–64 character ASCII identifier beginning with a letter or digit.");
  }

  const cases: PromptSuiteCase[] = [];
  const ids = new Map<string, number>();
  const rawCases = value.cases;
  if (!Array.isArray(rawCases) || rawCases.length === 0) {
    add(issues, "cases", "Add at least one prompt case.");
  } else {
    rawCases.forEach((raw: unknown, index: number) => {
      const path = `cases.${index}`;
      const label = `Case ${index + 1}`;
      if (!isPromptSuiteObject(raw)) {
        add(issues, path, `${label} must be an object.`);
        return;
      }
      const caseExtra = Object.keys(raw).filter((key) => !CASE_KEYS.has(key)).sort();
      if (caseExtra.length) add(issues, path, `${label} has unsupported field(s): ${caseExtra.join(", ")}.`);
      const id = raw.id;
      if (!identifier(id)) {
        add(issues, `${path}.id`, `${label} ID must be a 1–64 character ASCII identifier beginning with a letter or digit.`);
      } else {
        const first = ids.get(id);
        if (first !== undefined) {
          const message = `Duplicate prompt case ID: ${id}.`;
          add(issues, `cases.${first}.id`, message);
          add(issues, `${path}.id`, message);
        } else {
          ids.set(id, index);
        }
      }

      const style = readText(own(raw, "style_prompt") ? raw.style_prompt : "", `${path}.style_prompt`, `${label} style text`, issues);
      const lyrics = readText(own(raw, "lyrics") ? raw.lyrics : "", `${path}.lyrics`, `${label} lyrics`, issues);
      const referenceRaw = own(raw, "reference_audio") ? raw.reference_audio : null;
      let reference: string | null = null;
      if (referenceRaw !== null) {
        const text = readText(referenceRaw, `${path}.reference_audio`, `${label} reference audio`, issues);
        reference = pythonStrip(text) || null;
      }
      if (!pythonStrip(style) && !pythonStrip(lyrics) && reference === null) {
        add(issues, `${path}.conditioning`, `${label}: provide style text, lyrics, or a reference audio path.`);
      }

      const seeds: number[] = [];
      const rawSeeds = raw.seeds;
      if (!Array.isArray(rawSeeds) || rawSeeds.length === 0) {
        add(issues, `${path}.seeds`, `${label}: enter one or more distinct nonnegative integer seeds; booleans and strings are not seeds.`);
      } else {
        const seen = new Set<number>();
        let invalid = false;
        let unsafe = false;
        let duplicate = false;
        for (const seed of rawSeeds as unknown[]) {
          if (typeof seed !== "number" || !Number.isInteger(seed) || seed < 0) {
            invalid = true;
          } else if (!Number.isSafeInteger(seed)) {
            unsafe = true;
          } else {
            const normalized = seed === 0 ? 0 : seed;
            if (seen.has(normalized)) duplicate = true;
            seen.add(normalized);
            seeds.push(normalized);
          }
        }
        if (invalid) add(issues, `${path}.seeds`, `${label}: seeds must be nonnegative integers, not booleans or strings.`);
        if (unsafe) add(issues, `${path}.seeds`, `${label}: a seed exceeds the exact integer range (maximum ${MAX_EXACT_INTEGER}).`);
        if (duplicate) add(issues, `${path}.seeds`, `${label}: duplicate seeds are not allowed.`);
        seeds.sort((left, right) => left - right);
      }

      const duration = optionalFinite(own(raw, "duration_seconds") ? raw.duration_seconds : null, `${path}.duration_seconds`, `${label} duration`, true, issues);
      const steps = optionalSteps(own(raw, "steps") ? raw.steps : null, `${path}.steps`, `${label} steps`, issues);
      const cfg = optionalFinite(own(raw, "cfg_strength") ? raw.cfg_strength : null, `${path}.cfg_strength`, `${label} CFG strength`, false, issues);
      cases.push({
        id: typeof id === "string" ? id : "", style_prompt: style, lyrics,
        reference_audio: reference, seeds, duration_seconds: duration, steps, cfg_strength: cfg,
      });
    });
  }

  const strengths: number[] = [];
  const rawStrengths = own(value, "adapter_strengths") ? value.adapter_strengths : [1];
  if (!Array.isArray(rawStrengths) || rawStrengths.length === 0) {
    add(issues, "adapter_strengths", "Enter one or more distinct nonnegative adapter strengths.");
  } else {
    const seen = new Set<number>();
    let invalid = false;
    let duplicate = false;
    for (const strength of rawStrengths as unknown[]) {
      if (typeof strength !== "number" || !Number.isFinite(strength) || strength < 0) {
        invalid = true;
      } else {
        const normalized = strength === 0 ? 0 : strength;
        if (seen.has(normalized)) duplicate = true;
        seen.add(normalized);
        strengths.push(normalized);
      }
    }
    if (invalid) add(issues, "adapter_strengths", "Adapter strengths must be finite nonnegative numbers, not booleans or strings.");
    if (duplicate) add(issues, "adapter_strengths", "Duplicate adapter strengths are not allowed.");
    strengths.sort((left, right) => left - right);
  }

  if (issues.length) return { suite: null, issues };
  cases.sort((left, right) => left.id < right.id ? -1 : left.id > right.id ? 1 : 0);
  return {
    suite: { version: 1, suite_id: suiteId as string, cases, adapter_strengths: strengths },
    issues,
  };
}

type JsonPath = Array<string | number>;

// JSON.parse alone discards duplicate keys and the distinction between 1 and 1.0.
// Scan the already syntax-checked JSON to retain that information for import.
function inspectJson(raw: string): Map<string, string> {
  const numbers = new Map<string, string>();
  let position = 0;
  const whitespace = () => {
    while (position < raw.length) {
      const code = raw.charCodeAt(position);
      if (code !== 32 && code !== 9 && code !== 10 && code !== 13) break;
      position += 1;
    }
  };
  const readString = (): string => {
    const start = position;
    position += 1;
    while (position < raw.length) {
      const code = raw.charCodeAt(position);
      position += 1;
      if (code === 92) position += 1;
      else if (code === 34) return JSON.parse(raw.slice(start, position)) as string;
    }
    throw new Error("Invalid JSON string");
  };
  const visit = (path: JsonPath): void => {
    whitespace();
    const char = raw[position];
    if (char === "{") {
      position += 1;
      whitespace();
      if (raw[position] === "}") { position += 1; return; }
      const keys = new Set<string>();
      while (true) {
        const key = readString();
        if (keys.has(key)) throw new Error(`Duplicate JSON key: ${key}`);
        keys.add(key);
        whitespace();
        position += 1;
        visit([...path, key]);
        whitespace();
        if (raw[position] === "}") { position += 1; return; }
        position += 1;
        whitespace();
      }
    }
    if (char === "[") {
      position += 1;
      whitespace();
      if (raw[position] === "]") { position += 1; return; }
      let index = 0;
      while (true) {
        visit([...path, index]);
        index += 1;
        whitespace();
        if (raw[position] === "]") { position += 1; return; }
        position += 1;
      }
    }
    if (raw.charCodeAt(position) === 34) { readString(); return; }
    if (char === "-" || (char >= "0" && char <= "9")) {
      const start = position;
      while (position < raw.length && /[0-9eE+.-]/.test(raw[position])) position += 1;
      numbers.set(JSON.stringify(path), raw.slice(start, position));
      return;
    }
    if (char === "t") position += 4;
    else if (char === "f") position += 5;
    else position += 4;
  };
  visit([]);
  return numbers;
}

/** Strict JSON import, including duplicate keys and Python integer token types. */
export function parsePromptSuiteJson(raw: string): PromptSuiteValidation {
  let value: unknown;
  let numbers: Map<string, string>;
  try {
    value = JSON.parse(raw) as unknown;
    numbers = inspectJson(raw);
  } catch (error) {
    const message = error instanceof Error && error.message.startsWith("Duplicate JSON key:")
      ? error.message : "Invalid or too deeply nested JSON.";
    return { suite: null, issues: [{ path: "json", message }] };
  }
  const lexical: PromptSuiteIssue[] = [];
  const floatToken = (path: JsonPath) => /[.eE]/.test(numbers.get(JSON.stringify(path)) || "");
  if (floatToken(["version"])) add(lexical, "version", "Version must use the integer JSON token 1.");
  const rawCases = isPromptSuiteObject(value) ? value.cases : undefined;
  if (Array.isArray(rawCases)) {
    rawCases.forEach((entry: unknown, index: number) => {
      if (!isPromptSuiteObject(entry)) return;
      if (Array.isArray(entry.seeds)) {
        for (let seed = 0; seed < entry.seeds.length; seed += 1) {
          if (floatToken(["cases", index, "seeds", seed])) {
            add(lexical, `cases.${index}.seeds`, `Case ${index + 1}: seeds must use integer JSON tokens, not decimals or exponents.`);
            break;
          }
        }
      }
      if (floatToken(["cases", index, "steps"])) {
        add(lexical, `cases.${index}.steps`, `Case ${index + 1}: steps must use an integer JSON token.`);
      }
    });
  }
  const result = validatePromptSuite(value);
  return lexical.length ? { suite: null, issues: [...lexical, ...result.issues] } : result;
}

export function regionSecondsToNs(raw: unknown): number | null {
  if (typeof raw !== "string" || raw.length > 128 || !/^[0-9]+(?:[.][0-9]{1,9})?$/.test(raw)) return null;
  try {
    const [whole, fraction = ""] = raw.split(".");
    const ns = BigInt(whole) * BigInt(1000000000) + BigInt((fraction + "000000000").slice(0, 9));
    return ns <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(ns) : null;
  } catch { return null; }
}

export function regionNsToSeconds(ns: number): string {
  const value = BigInt(ns);
  const unit = BigInt(1000000000);
  const fraction = (value % unit).toString().padStart(9, "0").replace(/0+$/, "");
  return `${value / unit}${fraction ? `.${fraction}` : ""}`;
}

const REGION_ROOT_KEYS = new Set(["kind", "version", "producer", "coordinate_system", "audio_ref", "source_id", "parent_id", "parent_bounds", "regions", "source_parent_id", "source_parent", "region_ancestor_id"]);
const REGION_ROW_KEYS = new Set(["id", "region_id", "source_id", "parent_id", "audio_path", "start_ns", "end_ns", "start_sec", "end_sec", "source_parent_id", "source_parent", "region_ancestor_id"]);
const REGION_BOUNDS_KEYS = new Set(["start_ns", "end_ns", "start_sec", "end_sec"]);
const AUDIO_REF_KEYS = new Set(["kind", "version", "path", "artifact_id", "provenance", "sample_rate_hz", "channels"]);
const AUDIO_PROVENANCE_KEYS = new Set(["source", "transform", "model", "model_revision", "encoder", "encoder_revision"]);
const LINEAGE_KEYS = ["source_parent_id", "source_parent", "region_ancestor_id"] as const;

function regionId(value: unknown): value is string {
  return typeof value === "string" && value.length <= 512 && Boolean(value.trim()) && validText(value);
}

function regionExtras(value: Record<string, unknown>, allowed: Set<string>, path: string, issues: PromptSuiteIssue[]) {
  const extra = Object.keys(value).filter((key) => !allowed.has(key)).sort();
  if (extra.length) add(issues, path, `Unsupported field(s): ${extra.join(", ")}.`);
}

function regionLineage(value: Record<string, unknown>, path: string, issues: PromptSuiteIssue[]) {
  for (const key of LINEAGE_KEYS) {
    if (own(value, key) && (typeof value[key] !== "string" || (value[key] as string).length > 512 || !validText(value[key] as string))) {
      add(issues, `${path}.${key}`, `${key} must be valid text.`);
    }
  }
}

function checkedRegionBounds(value: unknown, path: string, issues: PromptSuiteIssue[], checkKeys: boolean): { start: number; end: number } | null {
  if (!isPromptSuiteObject(value)) {
    add(issues, path, "Bounds must be an object.");
    return null;
  }
  if (checkKeys) regionExtras(value, REGION_BOUNDS_KEYS, path, issues);
  const start = value.start_ns;
  const end = value.end_ns;
  const startText = regionSecondsToNs(value.start_sec);
  const endText = regionSecondsToNs(value.end_sec);
  if (typeof start !== "number" || !Number.isSafeInteger(start) || start < 0 || startText === null || start !== startText) {
    add(issues, `${path}.start`, "Start must be nonnegative seconds with at most nine decimal places.");
  }
  if (typeof end !== "number" || !Number.isSafeInteger(end) || end < 0 || endText === null || end !== endText) {
    add(issues, `${path}.end`, "End must be nonnegative seconds with at most nine decimal places.");
  }
  if (typeof start !== "number" || !Number.isSafeInteger(start) || start < 0 || startText === null || start !== startText ||
      typeof end !== "number" || !Number.isSafeInteger(end) || end < 0 || endText === null || end !== endText) return null;
  if (end <= start) {
    add(issues, path, "End must be later than start.");
    return null;
  }
  return { start, end };
}

/** Structural validation of the controlled draft; the server also probes the source header. */
export function validateSongRegions(value: unknown): PromptSuiteIssue[] {
  const issues: PromptSuiteIssue[] = [];
  if (!isPromptSuiteObject(value)) return [{ path: "manifest", message: "Regions must be an object." }];
  regionExtras(value, REGION_ROOT_KEYS, "manifest", issues);
  if (value.kind !== "region_manifest" || value.version !== 1 || value.producer !== "song_regions_editor" || value.coordinate_system !== "source_relative") {
    add(issues, "manifest", "Unsupported region manifest or coordinate system.");
  }
  if (!regionId(value.source_id)) add(issues, "source_id", "Source ID is required.");
  if (!regionId(value.parent_id)) add(issues, "parent_id", "Parent ID is required.");
  regionLineage(value, "manifest", issues);
  const audio = value.audio_ref;
  if (!isPromptSuiteObject(audio)) {
    add(issues, "audio_ref", "Select source audio.");
  } else {
    regionExtras(audio, AUDIO_REF_KEYS, "audio_ref", issues);
    if (audio.kind !== "audio" || audio.version !== 1 || typeof audio.path !== "string" || !audio.path.trim() || !validText(audio.path) || audio.path.includes("://")) {
      add(issues, "audio_ref", "Select a local audio reference.");
    }
    if (audio.artifact_id !== undefined && audio.artifact_id !== null && (typeof audio.artifact_id !== "string" || !validText(audio.artifact_id))) add(issues, "audio_ref.artifact_id", "Artifact ID must be text.");
    for (const key of ["sample_rate_hz", "channels"]) {
      const item = audio[key];
      if (item !== undefined && item !== null && (typeof item !== "number" || !Number.isSafeInteger(item) || item <= 0)) add(issues, `audio_ref.${key}`, `${key} must be a positive integer.`);
    }
    if (audio.provenance !== undefined && audio.provenance !== null) {
      if (!isPromptSuiteObject(audio.provenance)) add(issues, "audio_ref.provenance", "Audio provenance must be an object.");
      else {
        regionExtras(audio.provenance, AUDIO_PROVENANCE_KEYS, "audio_ref.provenance", issues);
        for (const item of Object.values(audio.provenance)) if (item !== null && (typeof item !== "string" || !validText(item))) add(issues, "audio_ref.provenance", "Audio provenance values must be text or null.");
      }
    }
  }
  const parent = value.parent_bounds === null ? null : checkedRegionBounds(value.parent_bounds, "parent_bounds", issues, true);
  if (!Array.isArray(value.regions)) {
    add(issues, "regions", "Regions must be a list.");
    return issues;
  }
  const ids = new Set<string>();
  value.regions.forEach((raw: unknown, index: number) => {
    const path = `regions.${index}`;
    if (!isPromptSuiteObject(raw)) { add(issues, path, "Region must be an object."); return; }
    regionExtras(raw, REGION_ROW_KEYS, path, issues);
    regionLineage(raw, path, issues);
    if (!regionId(raw.region_id) || raw.id !== raw.region_id) add(issues, `${path}.id`, "Region ID is missing or inconsistent.");
    else if (ids.has(raw.region_id)) add(issues, `${path}.id`, "Region IDs must be distinct.");
    else ids.add(raw.region_id);
    if (!regionId(raw.source_id) || raw.source_id !== value.source_id) add(issues, `${path}.source_id`, "Region source ID must match the source.");
    if (!regionId(raw.parent_id)) add(issues, `${path}.parent_id`, "Region parent ID is required.");
    if (typeof raw.audio_path !== "string" || !raw.audio_path.trim() || !validText(raw.audio_path)) add(issues, `${path}.audio_path`, "Region audio path is required.");
    const bounds = checkedRegionBounds(raw, path, issues, false);
    if (bounds && parent && (bounds.start < parent.start || bounds.end > parent.end)) add(issues, path, "Region is outside the parent bounds.");
  });
  return issues;
}

export function fieldIssue(field: FieldSpec, value: unknown): string | null {
  if (field.kind === "song_regions") {
    if (value === null || value === undefined) return field.required ? "Select source audio." : null;
    return validateSongRegions(value)[0]?.message ?? null;
  }
  if (field.kind === "prompt_suite") {
    if (value === null || value === undefined) return field.required ? "Create a prompt suite." : null;
    return validatePromptSuite(value).issues[0]?.message ?? null;
  }
  if (field.required && String(value ?? "").trim() === "") return "Required";
  if ((field.kind !== "number" && field.kind !== "integer") || value === "" || value === null || value === undefined) return null;
  const number = Number(value);
  if (!Number.isFinite(number)) return "Enter a number";
  if (field.kind === "integer" && !Number.isInteger(number)) return "Enter a whole number";
  if (field.min !== undefined && number < field.min) return `Minimum ${field.min}`;
  if (field.max !== undefined && number > field.max) return `Maximum ${field.max}`;
  return null;
}

export function nodeFieldIssues(fields: FieldSpec[], params: Record<string, unknown>) {
  return fields.flatMap((field) => {
    const issue = fieldIssue(field, params[field.key] ?? field.default);
    return issue ? [{ field, issue }] : [];
  });
}
