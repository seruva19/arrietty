import { ChevronIcon, CloseIcon } from "./studio-icons";
import { memo, useEffect, useId, useRef, useState, type CSSProperties, type FC } from "react";
import * as ReactFlowModule from "@xyflow/react";
import { Handle, type Node, type NodeProps, Position } from "@xyflow/react";
import type { FieldSpec, NodeControlState, NodeControlSupport, PortState } from "./studio-types";
import type { BoundRunArtifact } from "./studio-types";
import { controlStateForAction, nodeControlSupportHint, type NodeControlAction } from "./studio-node-controls";
import type { NodeTelemetry } from "./studio-node-telemetry";
import { nodeFieldIssues } from "./studio-field-validation";
import type { PreflightItem } from "./studio-preflight";
import { OutputAudio } from "./OutputAudio";
import { NodeFieldEditor } from "./NodeFieldEditor";
import { INLINE_PARAMETERS_MAX_HEIGHT } from "./studio-layout";
import { isInspectorOnlyNodeField } from "./studio-node-fields";
import { catColors, catFallbackColor, nodeRoleSilhouette } from "./studio-ui";

const rawUseUpdateNodeInternals: (() => (nodeId: string) => void) | null = (() => {
  try {
    const candidate = (ReactFlowModule as { useUpdateNodeInternals?: () => (nodeId: string) => void }).useUpdateNodeInternals;
    if (typeof candidate === "function") return candidate;
  } catch {
    // Partial @xyflow/react test mocks may omit useUpdateNodeInternals.
  }
  return null;
})();

function useSafeUpdateNodeInternals(): (nodeId: string) => void {
  if (!rawUseUpdateNodeInternals) return () => {};
  try {
    return rawUseUpdateNodeInternals();
  } catch {
    // Allow isolated ArriettyNode unit tests rendered outside ReactFlowProvider.
    return () => {};
  }
}

export type ArriettyNodeData = {
  vertical?: boolean;
  id: string;
  title: string;
  description: string;
  category: string;
  summary: string;
  styleTone: "default" | "trainer" | "terminal";
  selected: boolean;
  expandAllNodes?: boolean;
  fullHeightNodes?: boolean;
  connectionOrigin?: boolean;
  connectionCompatible?: boolean;
  connectionMuted?: boolean;
  focusMuted?: boolean;
  runActive?: boolean;
  runStageLabel?: string;
  nodeType: string;
  telemetry?: NodeTelemetry;
  latestRunId?: string | null;
  comparisonSamples?: BoundRunArtifact[];
  comparisonRunning?: boolean;
  outputProgress?: number;
  outputMessage?: string;
  targetDuration?: number;
  hiddenFields?: string[];
  inputs: PortState[];
  outputs: PortState[];
  fields: FieldSpec[];
  advancedFields: FieldSpec[];
  preflightItems?: PreflightItem[];
  params: Record<string, unknown>;
  controlState?: NodeControlState;
  controlSupport?: NodeControlSupport;
  hideUnusedOptionalPorts?: boolean;
  onToggleControl?: (nodeId: string, action: NodeControlAction) => void;
  onSetOptionalPortsHidden?: (nodeId: string, hidden: boolean) => void;
  onDelete: (nodeId: string) => void;
  onOpenInspector?: (nodeId: string) => void;
  onParamChange: (field: FieldSpec, value: unknown) => void;
  onRunComparison?: () => void;
};

export const portFallbackColor = "#9ea9a6";

export const stemPortColors: Record<string, string> = {
  vocals: "#d49a7e",
  drums: "#c9b078",
  bass: "#8fa7c4",
  other: "#9fb59a",
  instrumental: "#a89cc2",
  guitar: "#c49c8c",
  piano: "#8cb5b2",
  ac_guitar: "#c7a387",
  e_guitar: "#c98b8b",
  wind: "#8eb8a8",
  pitched_perc: "#c7b87d",
  keys: "#90a9c9",
  sitar: "#c294b3",
  sfx: "#9ea9a6",
  strings: "#a998c4",
  audio: "#a8b890",
};

export const portColors: Record<string, string> = {
  workspace: "#af9fbf",
  dataset_source: "#c1a477",
  dataset_recipe: "#c5ab82",
  dataset: "#c8b08a",
  model: "#90aabb",
  model_assets: "#9eb8c7",
  conditioning: "#87b3a5",
  adapter: "#af9fbf",
  adapter_pair: "#a796b8",
  adapter_targeting: "#a796b8",
  optimizer: "#b89fb7",
  scheduler: "#b39cc2",
  loop: "#c29f7a",
  memory: "#bc9ea8",
  runtime: "#8ca8b4",
  logging: "#82ada0",
  checkpointing: "#8eb5a0",
  output: "#87b3a5",
  artifacts: "#8ab39f",
  samples: "#c1a477",
  artifact_collection: "#8ab39f",
  checkpoint_collection: "#8eb5a0",
  sample_collection: "#c6ac80",
  audio: "#a8b890",
  metrics_stream: "#82ada0",
  cache: "#94b0c0",
  guidance: "#87b3a5",
  prompt: "#c1a477",
  lyrics: "#bc9ea8",
  sketch: "#af9fbf",
  loss: "#c29999",
  condition_dropout: "#84afa3",
  adapter_ref: "#ba9d72",
  eval_prompt: "#c4a87b",
};

const COMPACT_PROMPT_KEYS = ["style_prompt", "prompt", "caption", "lyrics"];
const COMPACT_SLIDER_SPECS: Record<string, { min: number; max: number; step: number; label: string }> = {
  cfg_ratio: { min: 0, max: 1, step: 0.05, label: "CFG Ratio" },
  guidance_scale: { min: 1, max: 16, step: 0.5, label: "Guidance Scale" },
  cfg_scale: { min: 1, max: 16, step: 0.5, label: "Guidance Scale" },
};

function findCompactPromptField(fields: FieldSpec[]): FieldSpec | null {
  for (const key of COMPACT_PROMPT_KEYS) {
    const match = fields.find((field) => field.key === key && (field.kind === "string" || field.kind === "multiline"));
    if (match) return match;
  }
  return null;
}

function findCompactSliderField(
  fields: FieldSpec[],
  category: string,
): { field: FieldSpec; min: number; max: number; step: number; label: string } | null {
  if (category !== "sampler" && category !== "runtime") return null;
  for (const [key, fallback] of Object.entries(COMPACT_SLIDER_SPECS)) {
    const match = fields.find((field) => field.key === key && field.kind === "number");
    if (match) {
      const min = typeof match.min === "number" ? match.min : fallback.min;
      const max = typeof match.max === "number" ? match.max : fallback.max;
      const step = typeof match.step === "number" && match.step > 0 ? match.step : fallback.step;
      if (max > min) {
        return { field: match, min, max, step, label: match.label || fallback.label };
      }
    }
  }
  return null;
}

function PortLabel({ port, side, offset }: { offset?: number; port: PortState; side: "in" | "out" }) {
  const portColor = stemPortColors[port.key] || portColors[port.kind] || portFallbackColor;
  const className = [
    "node-port-label",
    side === "in" ? "node-port-label--in" : "node-port-label--out",
    port.active ? "active" : "",
    port.compatible ? "compatible" : "",
    port.dimmed ? "dimmed" : "",
    port.connected ? "connected" : "",
    side === "in" && !port.connected && port.required === false ? "optional-unconnected" : "",
    side === "in" && port.required !== false && !port.connected ? "required" : "",
  ].filter(Boolean).join(" ");
  const handleClassName = [
    "node-handle",
    port.connected ? "handle-connected" : "",
    port.active ? "handle-active" : "",
    port.compatible ? "handle-compatible" : "",
    port.dimmed ? "handle-dimmed" : "",
  ].filter(Boolean).join(" ");

  return (
    <>
      <Handle
        id={port.key}
        type={side === "in" ? "target" : "source"}
        position={offset === undefined
          ? (side === "in" ? Position.Left : Position.Right)
          : (side === "in" ? Position.Top : Position.Bottom)}
        className={handleClassName}
        title={port.label}
        style={{ left: offset === undefined ? undefined : `${offset}%`, backgroundColor: portColor, "--port-color": portColor } as CSSProperties}
      />
      <span className={className} title={port.label}>
        <span className="node-port-text" data-kind={port.kind}>{port.label}</span>
        {port.connectedCount > 1 ? <span className="node-port-count">{port.connectedCount}</span> : null}
      </span>
    </>
  );
}

const ArriettyNode: FC<NodeProps<Node<ArriettyNodeData>>> = memo(({ data }) => {
  const fields = [...data.fields, ...data.advancedFields]
    .filter((field) => !isInspectorOnlyNodeField(data.nodeType, field));
  const advancedKeys = new Set(data.advancedFields.map((field) => field.key));
  const basicFields = fields.filter((field) => !advancedKeys.has(field.key));
  const advancedFields = fields.filter((field) => advancedKeys.has(field.key));
  const renderField = (field: FieldSpec) => (
  <NodeFieldEditor
    key={field.key}
    field={field.key === "target_modules" && field.kind === "string" ? { ...field, kind: "multiline" } : field}
    value={data.params[field.key]}
    params={data.params}
    variant="canvas"
    onOpenInspector={() => data.onOpenInspector?.(data.id)}
    onChange={(value) => data.onParamChange(field, value)}
  />
  );
  const [advancedExpanded, setAdvancedExpanded] = useState(false);
  const [localOptionalOpen, setLocalOptionalOpen] = useState(false);
  const updateNodeInternals = useSafeUpdateNodeInternals();
  const defaultExpanded = data.expandAllNodes ?? true;
  const [expansionOverride, setExpansionOverride] = useState<{ defaultExpanded: boolean; expanded: boolean } | null>(null);
  const expanded = expansionOverride?.defaultExpanded === defaultExpanded ? expansionOverride.expanded : defaultExpanded;
  const [helpHover, setHelpHover] = useState(false);
  const [helpFocus, setHelpFocus] = useState(false);
  const [helpPinned, setHelpPinned] = useState(false);
  const [helpDismissed, setHelpDismissed] = useState(false);
  const helpContainerRef = useRef<HTMLSpanElement | null>(null);
  const helpOpen = (helpPinned || helpHover || helpFocus) && !helpDismissed;
  useEffect(() => {
    if (!helpOpen) return;
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target;
      if (target instanceof globalThis.Node && helpContainerRef.current?.contains(target)) return;
      setHelpPinned(false);
      setHelpHover(false);
      setHelpFocus(false);
      setHelpDismissed(true);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.preventDefault();
      setHelpPinned(false);
      setHelpHover(false);
      setHelpFocus(false);
      setHelpDismissed(true);
    };
    document.addEventListener("pointerdown", onPointerDown, true);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown, true);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [helpOpen]);
  const settingsId = useId();
  const helpId = useId();
  const issues = nodeFieldIssues(fields, data.params);
  const advancedIssueCount = issues.filter(({ field }) => advancedKeys.has(field.key)).length;
  const isPortRequired = (port: PortState) => port.required !== false;
  const missingPorts = data.inputs.filter((port) => isPortRequired(port) && !port.connected).length;
  const preflightErrors = data.preflightItems?.filter((item) => item.state === "error").length ?? 0;
  const issueCount = issues.length + missingPorts;
  const color = catColors[data.category] || catFallbackColor;
  const silhouette = nodeRoleSilhouette(data.category, data.styleTone);
  const optionalUnconnectedInputs = data.inputs.filter((port) => !port.connected && !isPortRequired(port));
  const automaticHideOptional = optionalUnconnectedInputs.length > 2;
  const hideOptionalPorts = data.onSetOptionalPortsHidden
    ? (data.hideUnusedOptionalPorts ?? automaticHideOptional)
    : (automaticHideOptional && !localOptionalOpen);
  const autoRevealOptional = Boolean(data.connectionCompatible);
  const showAllInputs = !hideOptionalPorts || autoRevealOptional;
  const canToggleOptionalPorts = (optionalUnconnectedInputs.length > 0 && Boolean(data.onSetOptionalPortsHidden)) || automaticHideOptional;
  const primaryInputs = data.inputs.filter((port) => port.connected || isPortRequired(port));
  const secondaryInputs = data.inputs.filter((port) => !port.connected && !isPortRequired(port));
  const visibleInputs = showAllInputs ? [...primaryInputs, ...secondaryInputs] : primaryInputs;
  const controlState = data.controlState || "active";
  const showAudio = data.styleTone === "terminal" && data.nodeType.startsWith("inference_") && data.nodeType !== "inference_folkrnn";
  const promptKeys = COMPACT_PROMPT_KEYS.filter((key) => !data.hiddenFields?.includes(key));
  const generationPrompt = data.nodeType === "generation_prompt" && promptKeys.some((key) =>
    Object.hasOwn(data.params, key) || fields.some((field) => field.key === key));
  const compactPromptField = !expanded ? findCompactPromptField(fields) : null;
  const showPrompt = generationPrompt || Boolean(compactPromptField);
  const compactSlider = !expanded && !showPrompt ? findCompactSliderField(fields, data.category) : null;
  const compactPromptValue = (generationPrompt ? promptKeys : compactPromptField ? [compactPromptField.key] : [])
    .map((key) => data.params[key])
    .filter((value): value is string => typeof value === "string" && Boolean(value.trim()))
    .map((value) => value.trim()).join(" · ");
  const promptPreview = compactPromptValue || (generationPrompt ? "Add a style prompt or lyrics…" : data.summary)
    || "Describe style, instruments, tempo, and mood…";
  const compactSliderNumeric = compactSlider
    ? (() => {
      const raw = data.params[compactSlider.field.key] ?? compactSlider.field.default;
      const num = typeof raw === "number" ? raw : typeof raw === "string" && raw.trim() !== "" ? Number(raw) : compactSlider.min;
      return Number.isFinite(num) ? Math.max(compactSlider.min, Math.min(compactSlider.max, num)) : compactSlider.min;
    })()
    : 0;

  const visiblePortSignature = [
    String(data.vertical),
    visibleInputs.map((port) => port.key).join(","),
    data.outputs.map((port) => port.key).join(","),
    String(expanded),
    String(advancedExpanded),
  ].join("|");
  const prevPortSignatureRef = useRef<string | null>(null);
  useEffect(() => {
    if (prevPortSignatureRef.current === null) {
      prevPortSignatureRef.current = visiblePortSignature;
      return;
    }
    if (prevPortSignatureRef.current !== visiblePortSignature) {
      prevPortSignatureRef.current = visiblePortSignature;
      updateNodeInternals(data.id);
    }
  }, [data.id, visiblePortSignature, updateNodeInternals]);

  const cardClassName = [
    "node-card",
    data.vertical ? "node-card--vertical" : "",
    `cat-${data.category}`,
    `tone-${data.styleTone}`,
    `shape-${silhouette}`,
    data.selected ? "selected" : "",
    data.connectionOrigin ? "connection-origin" : "",
    data.connectionCompatible ? "connection-compatible" : "",
    data.connectionMuted ? "connection-muted" : "",
    data.focusMuted ? "focus-muted" : "",
    data.runActive ? "run-active" : "",
    controlState === "bypassed" ? "control-bypassed" : "",
    controlState === "muted" ? "control-muted" : "",
  ].filter(Boolean).join(" ");

  return (
    <div
      className={cardClassName}
      data-silhouette={silhouette}
      data-module={showAudio ? "output" : data.inputs.length ? "processor" : "source"}
      style={{ "--node-cat-color": color } as CSSProperties}
      role={data.onOpenInspector ? "group" : undefined}
      tabIndex={data.onOpenInspector ? 0 : undefined}
      aria-label={data.onOpenInspector ? `${data.title} node. Press Enter or Space to open inspector.` : undefined}
      aria-keyshortcuts={data.onOpenInspector ? "Enter Space" : undefined}
      onKeyDown={(event) => {
        if (event.target !== event.currentTarget || !data.onOpenInspector) return;
        if (event.key !== "Enter" && event.key !== " ") return;
        event.preventDefault();
        event.stopPropagation();
        data.onOpenInspector(data.id);
      }}
    >
      <div className="node-header" style={{ "--node-cat-color": color } as CSSProperties}>
        <span className="node-header-copy">
          <span
            className={`node-header-title ${data.styleTone !== "default" ? `node-header-title--${data.styleTone}` : ""}`}
          >
            {data.title}
          </span>
          {data.params?.engine === "cpu" ? (
            <span className="node-dsp-standin-badge" title="Synthetic CPU stand-in — not a neural model">
              DSP stand-in (not neural model)
            </span>
          ) : null}
        </span>
        {controlState === "bypassed" ? (
          <span
            className="node-control-state node-control-state--bypassed"
            role="img"
            aria-label="Bypassed"
            title="Bypassed — passes signal through without running this node"
          >
            ↷
          </span>
        ) : controlState === "muted" ? (
          <span className="node-control-state node-control-state--muted" title="Muted">MUTE</span>
        ) : null}
        {data.styleTone === "trainer" && !data.runActive ? <span className="node-hero-badge">Train</span> : null}
        {data.runActive && !showAudio ? (
          <span className="node-run-stage" title={data.runStageLabel || "Running"}>{data.runStageLabel || "Running"}</span>
        ) : null}
        {issueCount ? <span className="node-issue-count" aria-label={`${issueCount} configuration issue${issueCount === 1 ? "" : "s"}`}>! {issueCount}</span> : null}
        <span className="node-header-actions">
        {data.description ? (
          <span
            ref={helpContainerRef}
            className="node-help nodrag nopan"
            onMouseEnter={() => {
              setHelpHover(true);
              setHelpDismissed(false);
            }}
            onMouseLeave={() => {
              setHelpHover(false);
              if (!helpPinned) setHelpDismissed(false);
            }}
            onFocusCapture={() => {
              setHelpFocus(true);
              setHelpDismissed(false);
            }}
            onBlurCapture={() => {
              setHelpFocus(false);
              setHelpPinned(false);
            }}
          >
            <button
              type="button"
              aria-label="About this node"
              aria-describedby={helpId}
              aria-expanded={helpOpen}
              onClick={(event) => {
                event.stopPropagation();
                if (helpPinned) {
                  setHelpPinned(false);
                  setHelpHover(false);
                  setHelpFocus(false);
                  setHelpDismissed(true);
                  event.currentTarget.blur();
                } else {
                  setHelpPinned(true);
                  setHelpDismissed(false);
                }
              }}
              onKeyDown={(event) => {
                if (event.key !== "Escape") return;
                event.preventDefault();
                event.stopPropagation();
                setHelpPinned(false);
                setHelpHover(false);
                setHelpDismissed(true);
                setHelpFocus(false);
                event.currentTarget.blur();
              }}
            >?</button>
          </span>
        ) : null}
        {data.onToggleControl ? (
          <span className="node-control-toggles nodrag">
            {(["bypass", "mute"] as NodeControlAction[]).map((action) => {
              const targetState = controlStateForAction[action];
              const supported = action === "bypass" ? data.controlSupport?.bypass === true : data.controlSupport?.mute === true;
              const active = controlState === targetState;
              const label = action === "bypass" ? "Bypass" : "Mute";
              const supportedTitle = action === "bypass"
                ? "Bypass this node while preserving its live links"
                : "Mute this review or observer node";
              return (
                <button
                  key={action}
                  type="button"
                  className={`node-control node-control--${action} ${active ? "active" : ""} ${supported ? "" : "unsupported"}`}
                  aria-label={`${label} ${data.title}`}
                  aria-pressed={active}
                  disabled={!supported}
                  aria-disabled={!supported}
                  title={supported ? (active ? "Restore active execution" : supportedTitle) : `${label} unavailable: ${nodeControlSupportHint(action)}`}
                  onClick={(event) => {
                    event.stopPropagation();
                    data.onToggleControl?.(data.id, action);
                  }}
                ><span aria-hidden="true">{action === "bypass" ? "B" : "M"}</span></button>
              );
            })}
          </span>
        ) : null}
        {fields.length ? (
          <button
            type="button"
            className="node-collapse nodrag"
            onClick={(event) => {
              event.stopPropagation();
              setExpansionOverride({ defaultExpanded, expanded: !expanded });
            }}
            title={expanded ? "Collapse parameters" : "Expand parameters"}
            aria-label={expanded ? "Collapse parameters" : "Expand parameters"}
            aria-expanded={expanded}
            aria-controls={settingsId}
          >
            <ChevronIcon className="node-collapse-chevron" />
          </button>
        ) : null}
        <button
          type="button"
          className="node-delete nodrag"
          onClick={(e) => {
            e.stopPropagation();
            data.onDelete(data.id);
          }}
          title="Delete node"
          aria-label={`Delete ${data.title}`}
        >
          <CloseIcon />
        </button>
        </span>
        {data.description ? (
          <span id={helpId} role="tooltip" className={`node-help-tooltip${helpOpen ? " node-help-tooltip--open" : ""}`}>{data.description}</span>
        ) : null}
      </div>

      <div className="node-body">
        <div className={`node-ports ${showAudio ? "node-ports--hero" : ""}`}>
          {data.inputs.length > 0 ? (
            <div className="node-port-col">
              {visibleInputs.map((port, index) => (
                <div
                  key={port.key}
                  className={`node-port-row ${port.compatible ? "compatible" : ""} ${port.dimmed ? "dimmed" : ""}`}
                >
                  <PortLabel port={port} side="in" offset={data.vertical ? 100 * (index + 1) / (visibleInputs.length + 1) : undefined} />
                </div>
              ))}
              {canToggleOptionalPorts && !autoRevealOptional ? (
                <button
                  type="button"
                  className={`node-optional-toggle nodrag ${hideOptionalPorts ? "" : "node-optional-toggle--hide"}`}
                  aria-expanded={!hideOptionalPorts}
                  title={hideOptionalPorts ? "Show unused optional ports" : "Hide unused optional ports"}
                  onClick={(event) => {
                    event.stopPropagation();
                    if (data.onSetOptionalPortsHidden) {
                      data.onSetOptionalPortsHidden(data.id, !hideOptionalPorts);
                    } else {
                      setLocalOptionalOpen((current) => !current);
                    }
                  }}
                >
                  {hideOptionalPorts
                    ? `+${optionalUnconnectedInputs.length} optional inputs`
                    : "Hide unused optional ports"}
                </button>
              ) : null}
            </div>
          ) : null}
          {data.outputs.length > 0 ? (
            <div className="node-port-col node-port-col--out">
              {data.outputs.map((port, index) => (
                <div
                  key={port.key}
                  className={`node-port-row node-port-row--out ${port.compatible ? "compatible" : ""} ${port.dimmed ? "dimmed" : ""}`}
                >
                  <PortLabel port={port} side="out" offset={data.vertical ? 100 * (index + 1) / (data.outputs.length + 1) : undefined} />
                </div>
              ))}
            </div>
          ) : null}
        </div>

        {showAudio ? <OutputAudio data={data} /> : null}

        {data.nodeType === "audio_stem_mixer" ? (
          <div className="node-stem-strip" aria-label="Stem mixer bus levels">
            {([
              ["vocals", "VOC"],
              ["drums", "DRM"],
              ["bass", "BAS"],
              ["other", "OTH"],
              ["instrumental", "INS"],
              ["guitar", "GTR"],
              ["piano", "PNO"],
              ["ac_guitar", "ACG"],
              ["e_guitar", "EGT"],
              ["wind", "WND"],
              ["pitched_perc", "PRC"],
              ["keys", "KEY"],
              ["sitar", "SIT"],
              ["sfx", "SFX"],
              ["strings", "STR"],
              ["audio", "AUX"],
            ] as const)
              .filter(([key]) =>
                data.inputs.some((port) => port.key === key && port.connected)
                || Boolean(data.params[`${key}_mute`])
                || Boolean(data.params[`${key}_solo`])
                || Boolean(data.params[`${key}_invert_phase`])
                || (typeof data.params[`${key}_gain_db`] === "number" && data.params[`${key}_gain_db`] !== 0),
              )
              .map(([key, label]) => {
                const gain = typeof data.params[`${key}_gain_db`] === "number" ? (data.params[`${key}_gain_db`] as number) : 0;
                const mute = data.params[`${key}_mute`] === true;
                const solo = data.params[`${key}_solo`] === true;
                const invert = data.params[`${key}_invert_phase`] === true;
                return (
                  <span
                    key={key}
                    className={`node-stem-chip ${mute ? "node-stem-chip--muted" : ""} ${solo ? "node-stem-chip--solo" : ""}`}
                    style={{ "--chip-color": stemPortColors[key] || "#a8b890" } as CSSProperties}
                  >
                    {label} {solo ? "S" : mute ? "M" : `${gain > 0 ? "+" : ""}${gain.toFixed(1)} dB`}{invert ? " Ø" : ""}
                  </span>
                );
              })}
          </div>
        ) : null}

        {showPrompt ? (
          <button type="button"
            className="node-compact-prompt nodrag nopan"
            onClick={(event) => {
              event.stopPropagation();
              data.onOpenInspector?.(data.id);
            }}
            title={compactPromptValue || data.summary || "Click to edit prompt in Inspector"}
          >
            {promptPreview}
          </button>
        ) : null}

        {compactSlider ? (
          <div
            className="node-compact-slider nodrag nopan"
            onClick={(event) => event.stopPropagation()}
            onKeyDown={(event) => {
              const commandPalette = (event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k";
              if (!commandPalette && event.key !== "Escape") event.stopPropagation();
            }}
          >
            <div className="node-compact-slider-head">
              <span>{compactSlider.label}</span>
              <span className="node-compact-slider-value">{Number.isInteger(compactSliderNumeric) ? compactSliderNumeric : compactSliderNumeric.toFixed(2).replace(/0$/, "")}</span>
            </div>
            <input
              type="range"
              aria-label={compactSlider.label}
              min={compactSlider.min}
              max={compactSlider.max}
              step={compactSlider.step}
              value={compactSliderNumeric}
              onChange={(event) => {
                const parsed = Number(event.target.value);
                if (Number.isFinite(parsed)) data.onParamChange(compactSlider.field, parsed);
              }}
            />
          </div>
        ) : null}

        {data.nodeType === "nnsvs_score" && !(expanded && (advancedExpanded ? fields : basicFields).some(field => field.kind === "score")) ? (
          <button type="button" className="node-inline-fields-toggle nodrag nopan"
            onClick={() => data.onOpenInspector?.(data.id)}>Edit in Inspector</button>
        ) : null}
        {data.summary && (!expanded || !fields.length) && !showPrompt && !compactSlider && !showAudio ? (
          <div className="node-summary">{data.summary}</div>
        ) : null}

        {fields.length && !expanded ? (
          <button
            type="button"
            className="node-inline-fields-toggle nodrag nopan"
            aria-expanded={false}
            aria-controls={settingsId}
            onClick={(event) => {
              event.stopPropagation();
              setExpansionOverride({ defaultExpanded, expanded: true });
            }}
            title="Show editable controls directly inside this node"
          >
            Controls ({fields.length}){issues.length ? ` \u00b7 ${issues.length}` : ""}
          </button>
        ) : null}

        {fields.length ? (
          (() => {
            const isFullHeight = data.fullHeightNodes ?? true;
            return (
              <div
                id={settingsId}
                className={`node-parameters nodrag nopan${isFullHeight ? " node-parameters--full" : " nowheel"}`}
                style={isFullHeight ? undefined : { maxHeight: INLINE_PARAMETERS_MAX_HEIGHT }}
                hidden={!expanded}
                onClick={(event) => event.stopPropagation()}
                onKeyDown={(event) => {
                  const commandPalette = (event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k";
                  if (!commandPalette && event.key !== "Escape") event.stopPropagation();
                }}
              >
                {expanded ? (
                  <>
                    {basicFields.map(renderField)}
                    {advancedFields.length ? (
                      basicFields.length === 0 ? (
                        advancedFields.map(renderField)
                      ) : (
                        <div className="node-advanced-fields">
                          <button type="button" aria-expanded={advancedExpanded}
                            aria-controls={`${settingsId}-advanced`} onClick={() => setAdvancedExpanded(!advancedExpanded)}>
                            Advanced ({advancedFields.length}){advancedIssueCount ? ` \u00b7 ${advancedIssueCount} issues` : ""}
                          </button>
                          <div id={`${settingsId}-advanced`} className="nowheel" hidden={!advancedExpanded}>
                            {advancedExpanded ? advancedFields.map(renderField) : null}
                          </div>
                        </div>
                      )
                    ) : null}
                  </>
                ) : null}
              </div>
            );
          })()
        ) : null}

        {data.nodeType === "training_monitor" && data.telemetry ? (
          <div className="node-brief-status" aria-label="Training monitor status">
            <strong>{data.telemetry.status}</strong>
            <span className="node-brief-stage" title={data.telemetry.stage}>{data.telemetry.stage}</span>
            <span>{data.telemetry.currentStep}/{data.telemetry.totalSteps || "?"}</span>
          </div>
        ) : null}

        {data.nodeType === "training_preflight" && data.preflightItems ? (
          <div className={`node-brief-status ${preflightErrors ? "node-brief-status--error" : ""}`} role="status">
            {preflightErrors ? `${preflightErrors} blocker${preflightErrors === 1 ? "" : "s"}` : "Local graph checks passed"}
          </div>
        ) : null}

      </div>
    </div>
  );
});

ArriettyNode.displayName = "ArriettyNode";

export { ArriettyNode };
