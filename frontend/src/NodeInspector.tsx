import { useEffect, useMemo, useRef, useState } from "react";
import { dawSyncController } from "./dawSync";
import { NodeFieldEditor } from "./NodeFieldEditor";
import { DatasetFolderBuilder } from "./DatasetFolderBuilder";
import { CrossRunComparison } from "./CrossRunComparison";
import { EvaluationCoverage } from "./EvaluationCoverage";
import type { ArriettyNodeData } from "./ArriettyNode";
import type { CatalogNodeType, FieldSpec, GraphNode } from "./studio-types";
import { isInspectorOnlyNodeField, visibleNodeFields } from "./studio-node-fields";
import { nodeInstanceTitle } from "./studio-node-title";
import { ReleaseReadinessBadges } from "./ReleaseReadinessBadges";
import { TrainingPreflightNode } from "./TrainingPreflightNode";
import { Yue2RankSummary } from "./Yue2RankSummary";
import { InspectorInferencePreview, InspectorLiveMetrics } from "./InspectorNodeWidgets";
import { AudioVisualMonitor } from "./AudioVisualMonitor";
import { StemMixerPanel } from "./StemMixerPanel";
import { ModelEqPanel } from "./ModelEqPanel";
import { WorkspaceControlPanel, type AutoFitSinkTarget } from "./WorkspaceControlPanel";
import {
  applyNodePresetParams,
  captureNodePresetParams,
  cloneParamValue,
  deleteNodeParamPreset,
  isFieldModified,
  paramValuesEqual,
  readNodeParamPresets,
  resetNodeParams,
  upsertNodeParamPreset,
  writeNodeParamPresets,
} from "./studio-node-presets";

type NodeInspectorProps = {
  node: GraphNode | null;
  nodeType: CatalogNodeType | null;
  renderData?: ArriettyNodeData | null;
  onParamChange: (nodeId: string, field: FieldSpec, value: unknown) => void;
  onParamsChange?: (nodeId: string, values: Record<string, unknown>) => void;
  onConnectPort?: (nodeId: string, portKey: string, anchor: HTMLElement, direction: "source" | "target") => void;
  workspaceBackendHint?: string;
  workspaceRunModeHint?: "train" | "generate";
  workspaceTargetComponentHint?: string;
  workspaceSinkTargets?: AutoFitSinkTarget[];
  workspaceSinkAmbiguous?: boolean;
  onApplySinkParams?: (nodeId: string, patch: Record<string, unknown>) => void;
};

type PresetUiState = {
  nodeType: string;
  selectedName: string;
  draftName: string;
  notice: string;
};

const STEERING_CAPABLE_NODE_RE = /(?:^concept_steering_extractor$|^(?:inference|trainer)_(?:acestep|acemusic_flash|diffrhythm2|stable_audio3|open_qwen_music)$)/;

type SteeringSlotItem = {
  slot_id: string;
  label: string;
  vector_path: string;
  scale: number;
  midi_cc?: number | null;
};

function parseSteeringSlots(raw: unknown): SteeringSlotItem[] {
  if (Array.isArray(raw)) {
    return raw
      .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === "object"))
      .map((item, idx) => ({
        slot_id: String(item.slot_id || `slot_${idx + 1}`),
        label: String(item.label || `Concept ${idx + 1}`),
        vector_path: String(item.vector_path || ""),
        scale: Number.isFinite(Number(item.scale)) ? Math.max(-2, Math.min(2, Number(item.scale))) : 1.0,
        midi_cc: typeof item.midi_cc === "number" ? item.midi_cc : null,
      }));
  }
  if (typeof raw === "string" && raw.trim()) {
    try {
      return parseSteeringSlots(JSON.parse(raw));
    } catch {
      return [];
    }
  }
  return [];
}

function nextFreeSlotId(slots: SteeringSlotItem[]): { slot_id: string; label: string } {
  const used = new Set(slots.map((s) => s.slot_id));
  let n = 1;
  while (used.has(`slot_${n}`)) n += 1;
  return { slot_id: `slot_${n}`, label: `Concept ${n}` };
}

function ConceptSteeringSlotsSection({
  node,
  onParamsChange,
}: {
  node: GraphNode;
  onParamsChange?: (nodeId: string, values: Record<string, unknown>) => void;
}) {
  const slots = parseSteeringSlots(node.params.steering_slots);
  const orthogonalize = node.params.steering_orthogonalize !== false;
  const [learningSlotId, setLearningSlotId] = useState<string | null>(null);
  const slotsRef = useRef(slots);
  slotsRef.current = slots;
  const nodeIdRef = useRef(node.id);
  nodeIdRef.current = node.id;

  const updateSlots = (next: SteeringSlotItem[]) => {
    onParamsChange?.(node.id, { steering_slots: next });
  };

  useEffect(() => {
    const prefix = `steering:${node.id}:`;
    const unsub = dawSyncController.subscribe((syncState) => {
      const targetId = syncState.midiLearnTarget?.targetId || null;
      setLearningSlotId(targetId && targetId.startsWith(prefix) ? targetId.slice(prefix.length) : null);
    });
    return () => {
      unsub();
      const activeTargetId = dawSyncController.getState().midiLearnTarget?.targetId;
      if (activeTargetId && activeTargetId.startsWith(prefix)) {
        dawSyncController.cancelMidiLearn();
      }
    };
  }, [node.id]);

  const boundCcKey = slots.map((s) => `${s.slot_id}:${s.midi_cc ?? ""}`).join("|");
  useEffect(() => {
    const unsubs: Array<() => void> = [];
    for (const slot of slotsRef.current) {
      if (slot.midi_cc == null) continue;
      const slotId = slot.slot_id;
      const unsub = dawSyncController.subscribeCc(slot.midi_cc, (_val, steeringScale) => {
        const current = slotsRef.current;
        const next = current.map((item) =>
          item.slot_id === slotId ? { ...item, scale: steeringScale } : item,
        );
        onParamsChange?.(node.id, { steering_slots: next });
        if (dawSyncController.getState().oscStatus?.enabled) {
          void dawSyncController.sendOsc(`/arrietty/steering/${slotId}`, [steeringScale]);
        }
      });
      unsubs.push(unsub);
    }
    return () => {
      for (const unsub of unsubs) unsub();
    };
  }, [node.id, boundCcKey, onParamsChange]);

  const toggleMidiLearn = (slot: SteeringSlotItem, index: number) => {
    const armedNodeId = node.id;
    const targetId = `steering:${armedNodeId}:${slot.slot_id}`;
    if (learningSlotId === slot.slot_id) {
      dawSyncController.cancelMidiLearn();
      return;
    }
    dawSyncController.armMidiLearn({
      targetId,
      label: slot.label || `Slot ${index + 1}`,
      onBound: (cc) => {
        if (nodeIdRef.current !== armedNodeId) return;
        const next = slotsRef.current.map((item) =>
          item.slot_id === slot.slot_id ? { ...item, midi_cc: cc } : item,
        );
        onParamsChange?.(armedNodeId, { steering_slots: next });
      },
    });
  };

  return (
    <fieldset className="inspector-section" aria-label="Concept Steering Slots">
      <legend>Concept Steering Slots (MusicRFM)</legend>
      <div className="inspector-field-shell">
        <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12 }}>
          <input
            type="checkbox"
            checked={orthogonalize}
            onChange={(event) => onParamsChange?.(node.id, { steering_orthogonalize: event.target.checked })}
          />
          <span>QR Orthogonalize multi-slot vectors</span>
        </label>
      </div>
      {slots.map((slot, index) => {
        const isLearning = learningSlotId === slot.slot_id;
        return (
        <div
          key={slot.slot_id}
          className="inspector-field-shell"
          style={{ border: "1px solid var(--border)", borderRadius: 8, padding: 8, marginBottom: 8 }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, marginBottom: 6 }}>
            <input
              type="text"
              aria-label={`Steering slot ${index + 1} label`}
              value={slot.label}
              onChange={(event) => {
                const next = [...slots];
                next[index] = { ...slot, label: event.target.value };
                updateSlots(next);
              }}
              style={{ flex: 1, fontSize: 12 }}
            />
            <button
              type="button"
              className={`inspector-modified-badge ${isLearning ? "is-learning" : ""}`}
              title={slot.midi_cc != null ? `Bound to MIDI CC ${slot.midi_cc}. Click to re-learn.` : "Click to bind a hardware MIDI CC knob"}
              aria-pressed={isLearning}
              onClick={() => toggleMidiLearn(slot, index)}
            >
              {isLearning ? "Listening…" : slot.midi_cc != null ? `CC ${slot.midi_cc}` : "MIDI Learn"}
            </button>
            {slot.midi_cc != null ? (
              <button
                type="button"
                className="drawer-btn"
                aria-label={`Clear MIDI CC for steering slot ${index + 1}`}
                title="Unbind MIDI CC"
                onClick={() => {
                  const next = [...slots];
                  next[index] = { ...slot, midi_cc: null };
                  updateSlots(next);
                }}
              >
                Unbind
              </button>
            ) : null}
            <button
              type="button"
              className="drawer-btn"
              aria-label={`Remove steering slot ${index + 1}`}
              onClick={() => updateSlots(slots.filter((_, i) => i !== index))}
            >
              ×
            </button>
          </div>
          <input
            type="text"
            aria-label={`Steering slot ${index + 1} vector path`}
            placeholder="path/to/concept.safetensors"
            value={slot.vector_path}
            onChange={(event) => {
              const next = [...slots];
              next[index] = { ...slot, vector_path: event.target.value };
              updateSlots(next);
            }}
            style={{ width: "100%", marginBottom: 6, fontSize: 12 }}
          />
          <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12 }}>
            <span>Scale: {slot.scale.toFixed(2)}</span>
            <input
              type="range"
              aria-label={`Steering slot ${index + 1} scale`}
              min={-2}
              max={2}
              step={0.05}
              value={slot.scale}
              onChange={(event) => {
                const nextScale = Number(event.target.value);
                const next = [...slots];
                next[index] = { ...slot, scale: nextScale };
                updateSlots(next);
                if (dawSyncController.getState().oscStatus?.enabled) {
                  void dawSyncController.sendOsc(`/arrietty/steering/${slot.slot_id}`, [nextScale]);
                }
              }}
              style={{ flex: 1 }}
            />
          </label>
        </div>
        );
      })}
      <button
        type="button"
        className="drawer-btn"
        onClick={() => {
          const fresh = nextFreeSlotId(slots);
          updateSlots([
            ...slots,
            {
              slot_id: fresh.slot_id,
              label: fresh.label,
              vector_path: "",
              scale: 1.0,
              midi_cc: null,
            },
          ]);
        }}
      >
        + Add Steering Slot
      </button>
    </fieldset>
  );
}

function isAdvancedSection(section: string): boolean {
  return section.trim().toLowerCase() === "advanced";
}

export function NodeInspector({
  node,
  nodeType,
  renderData,
  onParamChange,
  onParamsChange,
  onConnectPort,
  workspaceBackendHint,
  workspaceRunModeHint,
  workspaceTargetComponentHint,
  workspaceSinkTargets,
  workspaceSinkAmbiguous,
  onApplySinkParams,
}: NodeInspectorProps) {
  const inspectorRef = useRef<HTMLDivElement>(null);
  const [filter, setFilter] = useState({ nodeId: "", query: "", changedOnly: false });
  const [sectionState, setSectionState] = useState<{ nodeId: string; overrides: Record<string, boolean>; expandAll: boolean }>({
    nodeId: "",
    overrides: {},
    expandAll: false,
  });
  const [presetRevision, setPresetRevision] = useState(0);
  const [presetUi, setPresetUi] = useState<PresetUiState>({ nodeType: "", selectedName: "", draftName: "", notice: "" });
  const query = filter.nodeId === node?.id ? filter.query : "";
  const changedOnly = filter.nodeId === node?.id && filter.changedOnly;
  const activeOverrides = sectionState.nodeId === node?.id ? sectionState.overrides : {};
  const expandAllSections = sectionState.nodeId === node?.id && sectionState.expandAll;
  const typePresets = useMemo(
    () => readNodeParamPresets().filter((preset) => preset.nodeType === node?.type),
    [node?.type, presetRevision],
  );
  useEffect(() => {
    const inspector = inspectorRef.current;
    const reveal = () => {
      setFilter({ nodeId: node?.id ?? "", query: "", changedOnly: false });
      setSectionState({ nodeId: node?.id ?? "", overrides: {}, expandAll: true });
    };
    inspector?.addEventListener("arrietty:reveal-inspector-field", reveal);
    return () => inspector?.removeEventListener("arrietty:reveal-inspector-field", reveal);
  }, [node?.id, nodeType?.type]);

  if (!node || !nodeType || node.type !== nodeType.type) {
    return <div className="drawer-empty">Select a node to edit its settings.</div>;
  }
  // Never use another selected node's live data or callbacks during a transition.
  const data = renderData?.id === node.id && renderData.nodeType === node.type ? renderData : null;
  const visibleFields = visibleNodeFields(node, nodeType);
  const allCatalogFields = nodeType.fields || [];
  const fieldByKey = new Map(allCatalogFields.map((field) => [field.key, field]));
  const modifiedFields = allCatalogFields.filter((field) => isFieldModified(node.params, field));
  const compareBase = (node.params.compare_base ?? nodeType.fields?.find((field) => field.key === "compare_base")?.default) === true;
  const sections = new Map<string, FieldSpec[]>();
  for (const field of visibleFields) {
    if (isInspectorOnlyNodeField(node.type, field)) continue;
    const section = field.section?.trim() || "General";
    sections.set(section, [...(sections.get(section) || []), field]);
  }

  const search = query.trim().toLowerCase();
  const matches = (field: FieldSpec) => {
    const changed = isFieldModified(node.params, field);
    const section = field.section?.trim() || "General";
    return (!changedOnly || changed)
      && (!search || [field.key, field.label, section].some((value) => value.toLowerCase().includes(search)));
  };
  const allSectionFields = [...sections.values()].flat();
  const matchingCount = allSectionFields.filter(matches).length;
  const denseFieldSet = allSectionFields.length > 14 && sections.size > 2;
  const nonAdvancedSections = [...sections.keys()].filter((section) => !isAdvancedSection(section));
  const defaultOpenSections = new Set(denseFieldSet ? nonAdvancedSections.slice(0, 2) : nonAdvancedSections);
  const isSectionOpen = (section: string) => {
    if (search || changedOnly || expandAllSections) return true;
    if (section in activeOverrides) return activeOverrides[section];
    return defaultOpenSections.has(section);
  };
  const toggleSection = (section: string, currentOpen: boolean) => {
    setSectionState((prev) => ({
      nodeId: node.id,
      expandAll: false,
      overrides: { ...(prev.nodeId === node.id ? prev.overrides : {}), [section]: !currentOpen },
    }));
  };
  const activePresetUi = presetUi.nodeType === node.type
    ? presetUi
    : { nodeType: node.type, selectedName: "", draftName: "", notice: "" };
  const selectedPreset = typePresets.find((preset) => preset.name === activePresetUi.selectedName) || null;
  const updatePresetUi = (updates: Partial<PresetUiState>) => {
    setPresetUi({ ...activePresetUi, ...updates, nodeType: node.type });
  };
  const commitParams = (nextParams: Record<string, unknown>) => {
    const cloned = cloneParamValue(nextParams);
    if (onParamsChange) {
      onParamsChange(node.id, cloned);
      return;
    }
    for (const [key, value] of Object.entries(cloned)) {
      const field = fieldByKey.get(key);
      const currentValue = field && !Object.hasOwn(node.params, key) ? field.default : node.params[key];
      if (paramValuesEqual(currentValue, value)) continue;
      onParamChange(node.id, field || { key, label: key, kind: "string", default: undefined }, value);
    }
  };
  const resetNode = () => commitParams(resetNodeParams(nodeType, node.params));
  const savePreset = () => {
    const name = activePresetUi.draftName.trim();
    if (!name) return;
    const preset = {
      name,
      nodeType: node.type,
      params: captureNodePresetParams(node, nodeType),
      updatedAt: new Date().toISOString(),
    };
    try {
      writeNodeParamPresets(upsertNodeParamPreset(readNodeParamPresets(), preset));
      setPresetRevision((value) => value + 1);
      setPresetUi({ nodeType: node.type, selectedName: name, draftName: name, notice: `Saved preset "${name}".` });
    } catch {
      updatePresetUi({ notice: "Preset storage is unavailable; the preset was not saved." });
    }
  };
  const applyPreset = () => {
    if (!selectedPreset) return;
    commitParams(applyNodePresetParams(nodeType, node.params, selectedPreset.params));
    updatePresetUi({ notice: `Applied preset "${selectedPreset.name}".` });
  };
  const deletePreset = () => {
    if (!selectedPreset) return;
    try {
      writeNodeParamPresets(deleteNodeParamPreset(readNodeParamPresets(), node.type, selectedPreset.name));
      setPresetRevision((value) => value + 1);
      setPresetUi({ nodeType: node.type, selectedName: "", draftName: activePresetUi.draftName, notice: `Deleted preset "${selectedPreset.name}".` });
    } catch {
      updatePresetUi({ notice: "Preset storage is unavailable; the preset was not deleted." });
    }
  };
  const hasPorts = Boolean(nodeType.inputs?.length || (onConnectPort && nodeType.outputs?.length));

  return (
    <div className="node-inspector" ref={inspectorRef} data-node-id={node.id} tabIndex={-1}>
      <header className="node-summary">
        <h3 className="node-inspector-title">{nodeInstanceTitle(node, nodeType)}</h3>
        {nodeType.description ? <p>{nodeType.description}</p> : null}
      </header>
      {nodeType.release_readiness ? <ReleaseReadinessBadges compact readiness={nodeType.release_readiness} /> : null}
      {nodeType.category === "workspace" ? (
        <WorkspaceControlPanel
          node={node}
          backendHint={workspaceBackendHint}
          runModeHint={workspaceRunModeHint}
          targetComponentHint={workspaceTargetComponentHint}
          sinkTargets={workspaceSinkTargets}
          ambiguousSink={workspaceSinkAmbiguous}
        />
      ) : null}
      {node.type === "model_optimization" ? (
        <WorkspaceControlPanel
          node={node}
          backendHint={workspaceBackendHint}
          runModeHint={workspaceRunModeHint}
          targetComponentHint={workspaceTargetComponentHint}
          sinkTargets={workspaceSinkTargets}
          ambiguousSink={workspaceSinkAmbiguous}
          onApplyParams={(patch, target) => {
            const fieldKeys = new Set((nodeType.fields ?? []).map((field) => field.key));
            const ownPatch: Record<string, unknown> = {};
            const cachePatch: Record<string, unknown> = {};
            for (const [key, value] of Object.entries(patch)) {
              if (fieldKeys.has(key)) {
                ownPatch[key] = value;
              } else if (key === "precompute_vae_latents") {
                cachePatch.vae_latents = value;
              } else if (key === "precompute_conditioning_embeddings") {
                cachePatch.conditioning_embeddings = value;
              }
            }
            if (Object.keys(ownPatch).length > 0) {
              commitParams({ ...node.params, ...ownPatch });
            }
            if (target?.precomputeCacheNodeId && onApplySinkParams && Object.keys(cachePatch).length > 0) {
              onApplySinkParams(target.precomputeCacheNodeId, cachePatch);
            }
          }}
        />
      ) : null}
      {nodeType.capabilities?.length ? (
        <div className="capability-list" aria-label="Supported inference capabilities">
          {nodeType.capabilities.map((capability) => <span key={capability}>{capability}</span>)}
        </div>
      ) : null}
      {node.type === "training_monitor" ? (
        data?.telemetry ? <InspectorLiveMetrics telemetry={data.telemetry} /> : (
          <section className="inspector-widget" aria-label="Live training telemetry">
            <h4>Live training</h4><p>Live training data is unavailable.</p>
          </section>
        )
      ) : null}
      {node.type === "training_preflight" ? (
        <section className="inspector-widget inspector-preflight" aria-label="Training preflight">
          <h4>Training preflight</h4>
          {data?.preflightItems ? <TrainingPreflightNode items={data.preflightItems} /> : <p>Preflight details are unavailable.</p>}
        </section>
      ) : null}
      {node.type.startsWith("inference_") ? (
        <InspectorInferencePreview
          available={Boolean(data)}
          samples={data?.comparisonSamples ?? []}
          running={Boolean(data?.comparisonRunning)}
          compareBase={compareBase}
          symbolic={node.type === "inference_folkrnn"}
          onRunComparison={data?.onRunComparison}
        />
      ) : null}
      {node.type === "yue2_training" ? (
        <section className="inspector-widget inspector-ranks" aria-label="Adapter rank summary">
          <Yue2RankSummary fields={visibleFields} params={node.params} />
        </section>
      ) : null}
      {node.type === "multilora_stack" ? (
        <ModelEqPanel
          key={node.id}
          node={node}
          nodeType={nodeType}
          onParamChange={onParamChange}
        />
      ) : null}
      {node.type === "audio_stem_mixer" ? (
        <StemMixerPanel
          key={node.id}
          node={node}
          nodeType={nodeType}
          inputPorts={data?.inputs}
          runId={data?.latestRunId ?? data?.comparisonSamples?.[0]?.run_id ?? null}
          onParamChange={onParamChange}
          onParamsChange={onParamsChange}
        />
      ) : null}
      {(node.type === "audio_inspector" ||
        node.type === "audio_source" ||
        node.type === "audio_postprocess" ||
        node.type === "audio_stem_mixer" ||
        node.type === "audio_eq" ||
        node.type === "audio_dynamics" ||
        node.type === "audio_time_pitch" ||
        node.type === "audio_edit_stitch" ||
        node.type === "audio_mid_side" ||
        node.type === "audio_export_bundle") && (
        (typeof node.params.path === "string" && node.params.path.trim()) || (data?.comparisonSamples?.length ?? 0) > 0
      ) ? (
        <section className="inspector-widget" aria-label="Audio visual inspection">
          <h4>Waveform &amp; Mel-Spectrogram</h4>
          <AudioVisualMonitor
            sample={data?.comparisonSamples?.find((item) => /\.(wav|flac|mp3|ogg)$/i.test(item.name || item.relative_path || "")) ?? null}
            audioPath={typeof node.params.path === "string" ? node.params.path : null}
            defaultMode="both"
          />
        </section>
      ) : null}
      {node.type === "dataset_source" ? (
        <DatasetFolderBuilder key={node.id} node={node} nodeType={nodeType} onParamChange={onParamChange} />
      ) : null}
      {node.type === "cross_run_comparison" ? (
        <CrossRunComparison key={node.id} node={node} nodeType={nodeType} onParamChange={onParamChange} />
      ) : null}
      {node.type === "evaluation_coverage_report" ? (
        <EvaluationCoverage key={node.id} node={node} nodeType={nodeType} onParamChange={onParamChange} />
      ) : null}
      {allCatalogFields.length ? (
        <details className="inspector-node-tools" aria-label="Node defaults and presets">
          <summary className="inspector-node-tools-header">
            <span className="inspector-node-tools-title">Defaults &amp; presets</span>
            <span className="inspector-node-modified-summary">
              {modifiedFields.length ? `${modifiedFields.length} modified` : "All defaults"}
            </span>
          </summary>
          <div className="inspector-preset-row">
            <label className="inspector-preset-field">
              <span>Saved preset</span>
              <select
                value={activePresetUi.selectedName}
                onChange={(event) => updatePresetUi({ selectedName: event.currentTarget.value, notice: "" })}
              >
                <option value="">{typePresets.length ? "Choose a preset…" : "No saved presets"}</option>
                {typePresets.map((preset) => <option key={preset.name} value={preset.name}>{preset.name}</option>)}
              </select>
            </label>
            <div className="inspector-preset-buttons">
              <button type="button" className="inspector-tool-btn" disabled={!selectedPreset} onClick={applyPreset}>Apply preset</button>
              <button type="button" className="inspector-tool-btn inspector-tool-btn--danger" disabled={!selectedPreset} onClick={deletePreset}>Delete preset</button>
            </div>
          </div>
          <div className="inspector-preset-row">
            <label className="inspector-preset-field">
              <span>Preset name</span>
              <input
                value={activePresetUi.draftName}
                placeholder="Name this configuration"
                onChange={(event) => updatePresetUi({ draftName: event.currentTarget.value, notice: "" })}
                onKeyDown={(event) => {
                  if (event.key === "Enter") {
                    event.preventDefault();
                    savePreset();
                  }
                }}
              />
            </label>
            <button type="button" className="inspector-tool-btn" disabled={!activePresetUi.draftName.trim()} onClick={savePreset}>Save preset</button>
          </div>
          <button type="button" className="inspector-tool-btn inspector-tool-btn--danger" onClick={resetNode}>Reset node</button>
          {activePresetUi.notice ? <p className="inspector-preset-notice" role="status">{activePresetUi.notice}</p> : null}
        </details>
      ) : null}
      {sections.size ? (
        <div className="inspector-filter">
          <label>Find settings
            <input type="search" value={query} placeholder="Name, key or section"
              onChange={(event) => setFilter({ nodeId: node.id, query: event.currentTarget.value, changedOnly })} />
          </label>
          <div className="inspector-filter-row">
            <label>
              <input type="checkbox" checked={changedOnly}
                onChange={(event) => setFilter({ nodeId: node.id, query, changedOnly: event.currentTarget.checked })} />
              Changed only
            </label>
            {denseFieldSet ? (
              <button
                type="button"
                className="inspector-section-all-btn"
                onClick={() => setSectionState({ nodeId: node.id, overrides: {}, expandAll: !expandAllSections })}
              >
                {expandAllSections ? "Compact sections" : `Expand all (${sections.size})`}
              </button>
            ) : null}
          </div>
          {!matchingCount ? <p role="status">No settings match the filters.</p> : null}
        </div>
      ) : null}
      {sections.size ? (
        [...sections.entries()].map(([section, fields]) => {
          const open = isSectionOpen(section);
          const count = fields.filter(matches).length;
          return (
            <fieldset key={section} className={`inspector-section ${!open ? "inspector-section--collapsed" : ""}`} hidden={!fields.some(matches)}>
              <legend>
                <button
                  type="button"
                  className="inspector-section-toggle"
                  aria-expanded={open}
                  onClick={() => toggleSection(section, open)}
                >
                  <span>{section}</span>
                  <span className="inspector-section-count">{count}</span>
                </button>
              </legend>
              {fields.map((field) => {
                const modified = isFieldModified(node.params, field);
                return (
                  <div key={field.key} className="inspector-field-shell" data-modified={modified ? "true" : "false"} hidden={!open || !matches(field)}>
                    {modified ? (
                      <div className="inspector-field-modified-row">
                        <span className="inspector-modified-badge" title="Modified from default">Modified</span>
                        <button
                          type="button"
                          className="inspector-field-reset"
                          aria-label={`Reset ${field.label} to default`}
                          onClick={() => onParamChange(node.id, field, cloneParamValue(field.default))}
                        >Reset</button>
                      </div>
                    ) : null}
                    <NodeFieldEditor
                      field={field.key === "target_modules" && field.kind === "string" ? { ...field, kind: "multiline" } : field}
                      value={node.params[field.key]}
                      params={node.params}
                      onChange={(value) => onParamChange(node.id, field, value)}
                    />
                  </div>
                );
              })}
            </fieldset>
          );
        })
      ) : ["dataset_source", "cross_run_comparison", "evaluation_coverage_report"].includes(node.type) ? null : (
        <div className="drawer-empty">This node has no editable settings.</div>
      )}

      {STEERING_CAPABLE_NODE_RE.test(node.type) ? (
        <ConceptSteeringSlotsSection node={node} onParamsChange={onParamsChange} />
      ) : null}

      {hasPorts ? (
        <div className="inspector-connections-footer" aria-label="Node connections">
          {nodeType.inputs?.length ? (
            <details className="inspector-section inspector-ports-section">
              <summary>Inputs <span className="inspector-section-count">{nodeType.inputs.length}</span></summary>
              <ul>
                {nodeType.inputs.map((port) => {
                  const status = data?.inputs?.find((input) => input.key === port.key);
                  return <li key={port.key} data-input-port={port.key} tabIndex={-1}>
                    {port.label}{port.required !== false ? " · Required" : ""}
                    {status ? status.connected ? " · Connected" : " · Disconnected" : ""}
                    {onConnectPort ? <button type="button" className="drawer-btn"
                      aria-label={`Connect ${port.label}`}
                      onClick={(event) => onConnectPort(node.id, port.key, event.currentTarget, "target")}>Connect…</button> : null}
                  </li>;
                })}
              </ul>
            </details>
          ) : null}
          {onConnectPort && nodeType.outputs?.length ? (
            <details className="inspector-section inspector-ports-section">
              <summary>Outputs <span className="inspector-section-count">{nodeType.outputs.length}</span></summary>
              <ul>
                {nodeType.outputs.map((port) => <li key={port.key}>
                  {port.label} <button type="button" className="drawer-btn" aria-label={`Connect from ${port.label}`}
                    onClick={(event) => onConnectPort(node.id, port.key, event.currentTarget, "source")}>Connect…</button>
                </li>)}
              </ul>
            </details>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
