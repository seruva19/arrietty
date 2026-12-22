import { useMemo, useState } from "react";
import type { CatalogNodeType, FieldSpec, GraphNode } from "./studio-types";

export const MODEL_EQ_DEPTH_BANDS = [
  { key: "sub_structure", label: "Sub" },
  { key: "structure", label: "Struct" },
  { key: "harmony", label: "Harm" },
  { key: "melody", label: "Mel" },
  { key: "timbre", label: "Timbre" },
  { key: "air", label: "Air" },
] as const;

export const MODEL_EQ_LAYER_TYPES = [
  { key: "self_attn", label: "Self" },
  { key: "cross_attn", label: "Cross" },
  { key: "mlp", label: "MLP" },
] as const;

export type ModelEqBands = Record<string, number>;

export const MODEL_EQ_PRESETS: Record<string, { label: string; values: ModelEqBands }> = {
  flat: {
    label: "Flat",
    values: {
      sub_structure: 1.0, structure: 1.0, harmony: 1.0, melody: 1.0, timbre: 1.0, air: 1.0,
      self_attn: 1.0, cross_attn: 1.0, mlp: 1.0,
    },
  },
  tight_structure: {
    label: "Tight Structure",
    values: {
      sub_structure: 1.35, structure: 1.25, harmony: 1.0, melody: 0.9, timbre: 0.85, air: 0.8,
      self_attn: 1.15, cross_attn: 1.0, mlp: 0.9,
    },
  },
  rich_harmony: {
    label: "Rich Harmony",
    values: {
      sub_structure: 0.9, structure: 1.0, harmony: 1.4, melody: 1.3, timbre: 1.05, air: 0.95,
      self_attn: 1.05, cross_attn: 1.2, mlp: 1.0,
    },
  },
  bright_air: {
    label: "Bright Air",
    values: {
      sub_structure: 0.85, structure: 0.9, harmony: 1.0, melody: 1.1, timbre: 1.3, air: 1.45,
      self_attn: 0.95, cross_attn: 1.0, mlp: 1.2,
    },
  },
};

export function parseModelEqBands(raw: unknown): ModelEqBands {
  const base = { ...MODEL_EQ_PRESETS.flat.values };
  if (raw == null || raw === "") return base;
  let parsed: unknown = raw;
  if (typeof raw === "string") {
    try {
      parsed = JSON.parse(raw);
    } catch {
      return base;
    }
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return base;
  for (const key of Object.keys(base)) {
    const value = (parsed as Record<string, unknown>)[key];
    if (typeof value === "number" && Number.isFinite(value)) {
      base[key] = Math.min(2.0, Math.max(0.0, value));
    }
  }
  return base;
}

type ModelEqPanelProps = {
  node: GraphNode;
  nodeType: CatalogNodeType;
  onParamChange: (nodeId: string, field: FieldSpec, value: unknown) => void;
};

export function ModelEqPanel({ node, nodeType, onParamChange }: ModelEqPanelProps) {
  const [notice, setNotice] = useState("");
  const eqField = useMemo(
    () =>
      nodeType.fields?.find((f) => f.key === "block_eq_bands") || {
        key: "block_eq_bands",
        label: "Model EQ bands (JSON)",
        kind: "string" as const,
        default: "",
      },
    [nodeType.fields],
  );
  const exportField = useMemo(
    () =>
      nodeType.fields?.find((f) => f.key === "multilora_export_path") || {
        key: "multilora_export_path",
        label: "Export merged weights",
        kind: "path" as const,
        default: "",
      },
    [nodeType.fields],
  );
  const bands = useMemo(() => parseModelEqBands(node.params.block_eq_bands), [node.params.block_eq_bands]);

  const commitBands = (next: ModelEqBands, status?: string) => {
    onParamChange(node.id, eqField, JSON.stringify(next));
    if (status) setNotice(status);
  };

  const setBand = (key: string, value: number) => {
    const clamped = Math.round(Math.min(2.0, Math.max(0.0, value)) * 100) / 100;
    commitBands({ ...bands, [key]: clamped });
    if (notice) setNotice("");
  };

  const applyPreset = (presetKey: string) => {
    const preset = MODEL_EQ_PRESETS[presetKey];
    if (!preset) return;
    commitBands({ ...preset.values }, `Applied "${preset.label}" preset.`);
  };

  const handleExport = () => {
    const existing = typeof node.params.multilora_export_path === "string"
      ? node.params.multilora_export_path.trim()
      : "";
    const target = existing || "exports/model_eq_lora.safetensors";
    if (!existing) {
      onParamChange(node.id, exportField, target);
    }
    onParamChange(node.id, eqField, JSON.stringify(bands));
    setNotice(`Staged EQ curve config for adapter export -> ${target} (runs on export/train)`);
  };

  return (
    <section className="inspector-widget model-eq-panel" aria-label="Model EQ block weight shaping">
      <div className="model-eq-header">
        <h4>Model EQ</h4>
        <button type="button" className="inspector-tool-btn" onClick={() => applyPreset("flat")}>
          Reset
        </button>
      </div>
      <div className="model-eq-presets" role="group" aria-label="Model EQ presets">
        {Object.entries(MODEL_EQ_PRESETS).map(([key, preset]) => (
          <button
            key={key}
            type="button"
            className="model-eq-preset-btn"
            onClick={() => applyPreset(key)}
          >
            {preset.label}
          </button>
        ))}
      </div>
      <div className="model-eq-bands" role="group" aria-label="Depth band gains">
        {MODEL_EQ_DEPTH_BANDS.map(({ key, label }) => {
          const value = bands[key] ?? 1.0;
          return (
            <label key={key} className="model-eq-band">
              <span className="model-eq-value">{value.toFixed(2)}×</span>
              <input
                type="range"
                className="model-eq-slider"
                min={0}
                max={2}
                step={0.05}
                value={value}
                aria-label={`${label} band gain`}
                onChange={(e) => setBand(key, Number(e.target.value))}
              />
              <span className="model-eq-label">{label}</span>
            </label>
          );
        })}
      </div>
      <div className="model-eq-layer-types" role="group" aria-label="Layer type multipliers">
        {MODEL_EQ_LAYER_TYPES.map(({ key, label }) => {
          const value = bands[key] ?? 1.0;
          return (
            <label key={key} className="model-eq-layer-row">
              <span>{label}</span>
              <input
                type="range"
                min={0}
                max={2}
                step={0.05}
                value={value}
                aria-label={`${label} multiplier`}
                onChange={(e) => setBand(key, Number(e.target.value))}
              />
              <span className="model-eq-value">{value.toFixed(2)}×</span>
            </label>
          );
        })}
      </div>
      <div className="model-eq-footer">
        <button type="button" className="inspector-tool-btn model-eq-export-btn" onClick={handleExport}>
          Stage EQ export config
        </button>
        {notice ? <span className="model-eq-notice" role="status">{notice}</span> : null}
      </div>
    </section>
  );
}
