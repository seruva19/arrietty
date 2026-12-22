import type { BackendSummary, CatalogNodeType, GraphSpec } from "./studio-types";
import { deepClone, fetchJson } from "./studio-utils";

export type GpuConcreteProfileId = "cpu" | "8gb" | "12gb" | "16gb" | "24gb";
export type GpuProfileId = "auto" | GpuConcreteProfileId;

export type GpuProfileDefaults = {
  device: "cpu" | "cuda";
  precision: "fp32" | "bf16";
  quantization_mode: "none" | "int8" | "nf4";
  gradient_checkpointing: boolean;
  block_swap_resident_fraction: number;
  batch_size: number;
};

export type GpuProfileSpec = {
  id: GpuConcreteProfileId;
  label: string;
  short_label: string;
  vram_gb: number;
  description: string;
  defaults: GpuProfileDefaults;
};

export type BackendGpuFit = {
  min_vram_gb: number;
  fit_source?: "measured" | "estimated" | "cpu_only" | "unknown";
  verified_on_gpu?: boolean;
  cpu_only: boolean;
  low_vram_capable: boolean;
  measured_peak_gb: number | null;
  quant_modes: string[];
  swap_modes: string[];
  supports_nf4: boolean;
  supports_int8: boolean;
  supports_gc: boolean;
};

export type GpuProfileResponse = {
  detected: boolean;
  device_name: string | null;
  vram_gb: number;
  source: string;
  cuda_device?: string | null;
  recommended_profile: GpuConcreteProfileId;
  profiles: Record<GpuConcreteProfileId, GpuProfileSpec>;
  backend_fit: Record<string, BackendGpuFit>;
};

export const GPU_PROFILE_STORAGE_KEY = "arrietty-gpu-profile";

export const GPU_PROFILE_ORDER: readonly GpuProfileId[] = ["auto", "8gb", "12gb", "16gb", "24gb", "cpu"];

export const DEFAULT_GPU_PROFILES: Record<GpuConcreteProfileId, GpuProfileSpec> = {
  cpu: {
    id: "cpu",
    label: "CPU Only",
    short_label: "CPU",
    vram_gb: 0,
    description: "CPU-safe defaults for lightweight local audio/MIDI and analysis workflows.",
    defaults: {
      device: "cpu",
      precision: "fp32",
      quantization_mode: "int8",
      gradient_checkpointing: false,
      block_swap_resident_fraction: 1.0,
      batch_size: 1,
    },
  },
  "8gb": {
    id: "8gb",
    label: "8 GB VRAM",
    short_label: "8 GB",
    vram_gb: 8,
    description: "NF4 frozen weights, gradient checkpointing, and 50% block swap for 8 GB GPUs.",
    defaults: {
      device: "cuda",
      precision: "bf16",
      quantization_mode: "nf4",
      gradient_checkpointing: true,
      block_swap_resident_fraction: 0.5,
      batch_size: 1,
    },
  },
  "12gb": {
    id: "12gb",
    label: "12 GB VRAM",
    short_label: "12 GB",
    vram_gb: 12,
    description: "NF4 frozen weights, gradient checkpointing, and 75% resident blocks for 12 GB GPUs.",
    defaults: {
      device: "cuda",
      precision: "bf16",
      quantization_mode: "nf4",
      gradient_checkpointing: true,
      block_swap_resident_fraction: 0.75,
      batch_size: 1,
    },
  },
  "16gb": {
    id: "16gb",
    label: "16 GB VRAM",
    short_label: "16 GB",
    vram_gb: 16,
    description: "INT8 frozen weights and gradient checkpointing with full GPU residency for 16 GB GPUs.",
    defaults: {
      device: "cuda",
      precision: "bf16",
      quantization_mode: "int8",
      gradient_checkpointing: true,
      block_swap_resident_fraction: 1.0,
      batch_size: 2,
    },
  },
  "24gb": {
    id: "24gb",
    label: "24 GB+ VRAM",
    short_label: "24 GB+",
    vram_gb: 24,
    description: "Full-speed BF16 defaults without quantization or offloading for 24 GB+ GPUs.",
    defaults: {
      device: "cuda",
      precision: "bf16",
      quantization_mode: "none",
      gradient_checkpointing: false,
      block_swap_resident_fraction: 1.0,
      batch_size: 4,
    },
  },
};

export function isGpuProfileId(value: string | null | undefined): value is GpuProfileId {
  return value === "auto" || value === "cpu" || value === "8gb" || value === "12gb" || value === "16gb" || value === "24gb";
}

export function readStoredGpuProfile(): GpuProfileId {
  if (typeof window === "undefined") return "auto";
  try {
    const raw = window.localStorage.getItem(GPU_PROFILE_STORAGE_KEY);
    return isGpuProfileId(raw) ? raw : "auto";
  } catch {
    return "auto";
  }
}

export function persistGpuProfile(profile: GpuProfileId): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(GPU_PROFILE_STORAGE_KEY, profile);
  } catch {
    // Ignore storage quota or private-mode errors.
  }
}

export function resolveEffectiveGpuProfile(
  selected: GpuProfileId,
  info: GpuProfileResponse | null | undefined,
): GpuConcreteProfileId | null {
  if (selected !== "auto") return selected;
  return info?.recommended_profile ?? null;
}

export function gpuProfileShortLabel(
  profile: GpuProfileId,
  info: GpuProfileResponse | null | undefined,
): string {
  const specs = info?.profiles ?? DEFAULT_GPU_PROFILES;
  if (profile === "auto") {
    const rec = info?.recommended_profile;
    return rec ? `Auto (${specs[rec]?.short_label ?? rec})` : "Auto";
  }
  return specs[profile]?.short_label ?? profile;
}

export function gpuProfileTooltip(
  profile: GpuProfileId,
  info: GpuProfileResponse | null | undefined,
): string {
  const effective = resolveEffectiveGpuProfile(profile, info);
  const specs = info?.profiles ?? DEFAULT_GPU_PROFILES;
  const spec = effective ? specs[effective] : null;
  const hw = info?.detected && info.device_name
    ? `Detected: ${info.device_name} (${info.vram_gb.toFixed(1)} GiB)`
    : info
      ? "No CUDA GPU detected (CPU fallback)"
      : "Auto-detecting GPU hardware";
  return spec ? `${hw} · ${spec.label}: ${spec.description}` : hw;
}

function parseVramLabelGb(label: string | undefined): number | null {
  if (!label) return null;
  const gbMatch = label.match(/(\d+(?:\.\d+)?)\s*(?:gb|gib)/i);
  if (gbMatch) return Number.parseFloat(gbMatch[1]);
  const mbMatch = label.match(/(\d+(?:\.\d+)?)\s*(?:mb|mib)/i);
  if (mbMatch) return Number.parseFloat(mbMatch[1]) / 1024;
  return null;
}

export function backendFitsGpuProfile(
  backend: string,
  effectiveProfile: GpuConcreteProfileId | null,
  backendFit: Record<string, BackendGpuFit> | undefined,
  summary?: BackendSummary,
): boolean {
  if (!effectiveProfile) return true;
  const fit = backendFit?.[backend];
  if (effectiveProfile === "cpu") {
    return fit ? fit.cpu_only : false;
  }
  const budgetGb = DEFAULT_GPU_PROFILES[effectiveProfile].vram_gb;
  if (fit) {
    return fit.cpu_only || fit.min_vram_gb <= budgetGb;
  }
  const parsed = parseVramLabelGb(summary?.vram_label);
  return parsed === null ? true : parsed <= budgetGb;
}

type StageInfo = { backend: string | null; mode: "train" | "generate"; nonNativeEngine: boolean };

function nodeStageTarget(node: GraphSpec["nodes"][number]): { backend: string; mode: "train" | "generate" } | null {
  if (node.type.startsWith("trainer_")) {
    return { backend: node.type.slice("trainer_".length), mode: "train" };
  }
  if (node.type.startsWith("inference_")) {
    return { backend: node.type.slice("inference_".length), mode: "generate" };
  }
  return null;
}

function isNonNativeEngineParam(params: Record<string, unknown> | undefined | null): boolean {
  if (!params || typeof params !== "object") return false;
  const engine = params.engine;
  if (typeof engine === "string" && engine.trim().length > 0) {
    return engine.trim().toLowerCase() !== "native";
  }
  return false;
}

function resolveNodeStages(graph: GraphSpec): Map<string, StageInfo> {
  const nodeById = new Map(graph.nodes.map((node) => [node.id, node]));
  const execTargets = new Map<string, { backend: string; mode: "train" | "generate" }>();
  for (const node of graph.nodes) {
    const info = nodeStageTarget(node);
    if (info) execTargets.set(node.id, info);
  }

  const outgoingTargets = new Map<string, string[]>();
  const incomingNodes = new Map<string, Array<GraphSpec["nodes"][number]>>();
  for (const tid of execTargets.keys()) incomingNodes.set(tid, []);

  for (const edge of graph.edges ?? []) {
    if (!execTargets.has(edge.target)) continue;
    const list = outgoingTargets.get(edge.source) ?? [];
    list.push(edge.target);
    outgoingTargets.set(edge.source, list);
    const srcNode = nodeById.get(edge.source);
    if (srcNode) {
      incomingNodes.get(edge.target)?.push(srcNode);
    }
  }

  const targetNonNative = new Map<string, boolean>();
  for (const tid of execTargets.keys()) {
    const targetNode = nodeById.get(tid);
    const upstream = incomingNodes.get(tid) ?? [];
    const nonNative =
      isNonNativeEngineParam(targetNode?.params) ||
      upstream.some((node) => isNonNativeEngineParam(node.params));
    targetNonNative.set(tid, nonNative);
  }

  const uniqueBackends = new Set(Array.from(execTargets.values(), (entry) => entry.backend));
  const allTargetIds = Array.from(execTargets.keys());

  const summarize = (targetIds: string[]): StageInfo => {
    if (!targetIds.length) return { backend: null, mode: "generate", nonNativeEngine: false };
    const trainIds = targetIds.filter((tid) => execTargets.get(tid)?.mode === "train");
    const chosen = trainIds.length ? trainIds : targetIds;
    const primary = execTargets.get(chosen[0]);
    if (!primary) return { backend: null, mode: "generate", nonNativeEngine: false };
    return {
      backend: primary.backend,
      mode: primary.mode,
      nonNativeEngine: chosen.some((tid) => targetNonNative.get(tid) === true),
    };
  };

  const resolved = new Map<string, StageInfo>();
  for (const node of graph.nodes) {
    if (execTargets.has(node.id)) {
      resolved.set(node.id, summarize([node.id]));
      continue;
    }
    const direct = outgoingTargets.get(node.id);
    if (direct && direct.length > 0) {
      resolved.set(node.id, summarize(direct));
      continue;
    }
    if (node.type.startsWith("runtime_")) {
      const rtBackend = node.type.slice("runtime_".length);
      const matched = allTargetIds.filter((tid) => execTargets.get(tid)?.backend === rtBackend);
      if (matched.length > 0) {
        resolved.set(node.id, summarize(matched));
      } else {
        resolved.set(node.id, {
          backend: rtBackend,
          mode: "generate",
          nonNativeEngine: isNonNativeEngineParam(node.params),
        });
      }
      continue;
    }
    if (uniqueBackends.size === 1 && allTargetIds.length > 0) {
      resolved.set(node.id, summarize(allTargetIds));
    } else {
      resolved.set(node.id, { backend: null, mode: "generate", nonNativeEngine: false });
    }
  }
  return resolved;
}

export function applyGpuProfileToGraph(
  graph: GraphSpec,
  selectedProfile: GpuProfileId,
  info: GpuProfileResponse | null | undefined,
  nodeTypeMap?: ReadonlyMap<string, CatalogNodeType>,
): { graph: GraphSpec; appliedProfile: GpuConcreteProfileId | null; changedCount: number } {
  const effective = resolveEffectiveGpuProfile(selectedProfile, info);
  if (!effective) {
    return { graph, appliedProfile: null, changedCount: 0 };
  }
  const spec = info?.profiles?.[effective] ?? DEFAULT_GPU_PROFILES[effective];
  const defaults = spec.defaults;
  const updated = deepClone(graph);
  const nodeStages = resolveNodeStages(updated);

  let changedCount = 0;

  for (const node of updated.nodes) {
    const params = node.params;
    if (!params || typeof params !== "object") continue;
    const stage = nodeStages.get(node.id) ?? { backend: null, mode: "generate" as const, nonNativeEngine: false };
    const fit = stage.backend ? info?.backend_fit?.[stage.backend] : undefined;
    const preserveCpu = Boolean(fit?.cpu_only || stage.nonNativeEngine);

    // Fail closed when hardware/backend capability metadata is pending or unavailable.
    const allowQuant = Boolean(fit && !preserveCpu && fit.quant_modes.includes(stage.mode));
    const allowSwap = Boolean(fit && !preserveCpu && fit.swap_modes.includes(stage.mode));
    const allowGc = Boolean(fit && !preserveCpu && fit.supports_gc && stage.mode === "train");

    const def = nodeTypeMap?.get(node.type);
    const fieldMap = new Map((def?.fields ?? []).map((field) => [field.key, field]));

    const hasKey = (key: string) => key in params || fieldMap.has(key);
    const canSet = (key: string, value: unknown) => {
      if (!hasKey(key)) return false;
      const field = fieldMap.get(key);
      if (field && Array.isArray(field.options) && field.options.length > 0 && !field.options.includes(String(value))) {
        return false;
      }
      return true;
    };
    const assign = (key: string, value: unknown) => {
      if (params[key] !== value) {
        params[key] = value;
        changedCount += 1;
      }
    };

    if (allowQuant && hasKey("quantization_mode")) {
      let targetQ = defaults.quantization_mode;
      if (targetQ === "nf4" && fit && !fit.supports_nf4) {
        targetQ = fit.supports_int8 ? "int8" : "none";
      } else if (targetQ === "int8" && fit && !fit.supports_int8) {
        targetQ = "none";
      }
      if (canSet("quantization_mode", targetQ)) {
        assign("quantization_mode", targetQ);
      }
    }

    if (allowGc && hasKey("gradient_checkpointing")) {
      assign("gradient_checkpointing", Boolean(defaults.gradient_checkpointing));
    }

    if (allowSwap && hasKey("block_swap_resident_fraction")) {
      assign("block_swap_resident_fraction", Number(defaults.block_swap_resident_fraction));
    }

    if ("batch_size" in params && typeof params.batch_size === "number" && Number.isInteger(params.batch_size)) {
      const targetBs = defaults.batch_size;
      const nextBs = targetBs <= 2
        ? Math.min(params.batch_size, targetBs)
        : Math.max(1, Math.min(params.batch_size, targetBs));
      assign("batch_size", nextBs);
    }

    if ("device" in params && canSet("device", defaults.device)) {
      const allowDeviceChange = Boolean(fit) && !(preserveCpu && defaults.device !== "cpu");
      if (allowDeviceChange) {
        assign("device", defaults.device);
      }
    }

    if ("precision" in params && canSet("precision", defaults.precision)) {
      const keepCpuPrecision = preserveCpu && params.device === "cpu" && defaults.precision !== "fp32";
      if (Boolean(fit) && !keepCpuPrecision) {
        assign("precision", defaults.precision);
      }
    }
  }

  return { graph: updated, appliedProfile: effective, changedCount };
}

export function fetchGpuProfile(signal?: AbortSignal): Promise<GpuProfileResponse> {
  return fetchJson<GpuProfileResponse>("/api/system/gpu-profile", { signal });
}
