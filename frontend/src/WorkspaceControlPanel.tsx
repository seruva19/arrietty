import { useCallback, useEffect, useState, type ReactNode } from "react";
import type { CustomNodesStatus, GraphNode } from "./studio-types";
import { fetchJson } from "./studio-utils";

type LoadState<T> = {
  data: T | null;
  loading: boolean;
  error: string | null;
  reload: () => Promise<void>;
  setData: (value: T) => void;
};

type HardwareStatus = {
  platform: string;
  python_version: string;
  cpu_count: number;
  cuda: {
    available: boolean;
    error?: string;
    devices?: Array<{
      index: number;
      name: string;
      total_memory_bytes?: number;
      free_memory_bytes?: number;
      allocated_memory_bytes?: number;
    }>;
  };
};

type CacheStatus = {
  checkpoints_bytes: number;
  hf_cache_bytes: number;
  prune_scopes: string[];
};

type CachePrunePlan = {
  dry_run: boolean;
  candidate_count: number;
  candidate_bytes: number;
  removed_files: number;
  removed_bytes: number;
  errors: string[];
};

type WatchStatus = {
  inbox_dir: string;
  outbox_dir: string;
  config: { enabled: boolean; auto_launch_mode: string };
  detected_count: number;
  errors: string[];
  new_count?: number;
};

type EnvironmentStatus = {
  install_status: string;
  install_error?: string | null;
  environment_bytes: number;
  disk_free_bytes: number;
  hf_token_present: boolean;
};

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error || "Workspace request failed.");
}

function useWorkspaceResource<T>(url: string, dependencies: readonly unknown[] = []): LoadState<T> {
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const reload = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await fetchJson<T>(url));
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }, [url]);
  useEffect(() => {
    void reload();
  }, [reload, ...dependencies]);
  return { data, loading, error, reload, setData };
}

function formatBytes(value: unknown): string {
  const bytes = Number(value || 0);
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  const index = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  return `${(bytes / 1024 ** index).toFixed(index ? 1 : 0)} ${units[index]}`;
}

function boolParam(node: GraphNode, key: string, fallback: boolean): boolean {
  const value = node.params[key];
  return typeof value === "boolean" ? value : fallback;
}

function numberParam(node: GraphNode, key: string, fallback: number): number {
  const value = Number(node.params[key]);
  return Number.isFinite(value) ? value : fallback;
}

function PanelShell({ title, children, error, loading }: {
  title: string;
  children: ReactNode;
  error?: string | null;
  loading?: boolean;
}) {
  return (
    <section className="inspector-widget workspace-control-panel" aria-label={title}>
      <h4>{title}</h4>
      {children}
      {loading ? <p role="status">Updating…</p> : null}
      {error ? <p role="alert" className="workspace-control-error">{error}</p> : null}
    </section>
  );
}

function CustomNodesPanel() {
  const resource = useWorkspaceResource<CustomNodesStatus>("/api/custom-nodes/status");
  const [acting, setActing] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const scan = async () => {
    setActing(true);
    setMessage(null);
    try {
      resource.setData(await fetchJson<CustomNodesStatus>("/api/custom-nodes/reload", { method: "POST" }));
    } catch (error) {
      setMessage(errorMessage(error));
    } finally {
      setActing(false);
    }
  };
  return (
    <PanelShell title="Custom nodes" error={resource.error} loading={resource.loading}>
      <p><strong>Path:</strong> {resource.data?.directory || "workspace/custom_nodes"}</p>
      <p><strong>Loaded:</strong> {resource.data?.loaded_count ?? 0} · revision {resource.data?.revision ?? 0}</p>
      {resource.data?.errors?.length ? (
        <ul className="workspace-control-errors">
          {resource.data.errors.slice(0, 3).map((item) => <li key={`${item.file}:${item.error}`}>{item.file}: {item.error}</li>)}
        </ul>
      ) : null}
      <button type="button" className="inspector-tool-btn" disabled={acting} onClick={() => void scan()}>
        {acting ? "Scanning…" : "Scan / Reload Now"}
      </button>
      {message ? <p role="alert">{message}</p> : null}
    </PanelShell>
  );
}

interface AutoFitVramProfile {
  quantization_mode: string;
  quantize_frozen_only: boolean;
  gradient_checkpointing: boolean;
  phase_offload_mode: string;
  offload_encoder: boolean;
  block_swap_resident_fraction: number;
  block_swap_pin_memory: boolean;
  precompute_vae_latents?: boolean;
  precompute_conditioning_embeddings?: boolean;
  batch_size: number;
  grad_accum: number;
  lora_rank: number;
  optimizer_type: string;
}

interface AutoFitVramResponse {
  backend: string;
  tier: string;
  vram_gb: number;
  run_mode: string;
  detected_gpu?: string | null;
  vram_source?: string;
  profile: AutoFitVramProfile;
}

export type AutoFitSinkTarget = {
  nodeId: string;
  label: string;
  backend: string;
  runMode: "train" | "generate";
  targetComponent?: string;
  precomputeCacheNodeId?: string;
};

function AutoFitVramWidget({
  backendHint,
  runModeHint,
  targetComponentHint,
  sinkTargets,
  ambiguousSink,
  detectedVramGb,
  onApplyParams,
}: {
  backendHint?: string;
  runModeHint?: "train" | "generate";
  targetComponentHint?: string;
  sinkTargets?: AutoFitSinkTarget[];
  ambiguousSink?: boolean;
  detectedVramGb?: number;
  onApplyParams?: (patch: Record<string, unknown>, target?: AutoFitSinkTarget) => void;
}) {
  const [fitting, setFitting] = useState(false);
  const [response, setResponse] = useState<AutoFitVramResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [precomputeNotice, setPrecomputeNotice] = useState<string | null>(null);
  const [selectedSinkId, setSelectedSinkId] = useState<string>("");

  const activeSink =
    sinkTargets && sinkTargets.length > 0
      ? sinkTargets.find((item) => item.nodeId === selectedSinkId) ||
        (!ambiguousSink ? sinkTargets[0] : undefined)
      : undefined;

  const needsSinkSelection = Boolean(ambiguousSink && sinkTargets && sinkTargets.length > 1 && !activeSink);
  const resolvedBackend = activeSink?.backend || backendHint || "acemusic_flash";
  const resolvedRunMode: "train" | "generate" = activeSink?.runMode || runModeHint || "train";
  const resolvedTargetComponent = activeSink?.targetComponent ?? targetComponentHint;

  const runAutoFit = async () => {
    if (needsSinkSelection) {
      setError("Select a target training or generation sink first.");
      return;
    }
    setFitting(true);
    setError(null);
    try {
      const body: Record<string, unknown> = {
        backend: resolvedBackend,
        run_mode: resolvedRunMode,
      };
      if (resolvedTargetComponent) {
        body.target_component = resolvedTargetComponent;
      }
      if (typeof detectedVramGb === "number" && Number.isFinite(detectedVramGb) && detectedVramGb > 0) {
        body.vram_gb = detectedVramGb;
      }
      const result = await fetchJson<AutoFitVramResponse>("/api/workspace/hardware/vram-autofit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      setResponse(result);
      if (onApplyParams && result.profile) {
        const patch: Record<string, unknown> = {
          quantization_mode: result.profile.quantization_mode,
          quantize_frozen_only: result.profile.quantize_frozen_only,
          gradient_checkpointing: result.profile.gradient_checkpointing,
          phase_offload_mode: result.profile.phase_offload_mode,
          offload_encoder: result.profile.offload_encoder,
          block_swap_resident_fraction: result.profile.block_swap_resident_fraction,
          block_swap_pin_memory: result.profile.block_swap_pin_memory,
        };
        const wantsPrecompute =
          resolvedRunMode === "train" &&
          (Boolean(result.profile.precompute_vae_latents) || Boolean(result.profile.precompute_conditioning_embeddings));
        if (resolvedRunMode === "train") {
          if (typeof result.profile.precompute_vae_latents === "boolean") {
            patch.precompute_vae_latents = result.profile.precompute_vae_latents;
          }
          if (typeof result.profile.precompute_conditioning_embeddings === "boolean") {
            patch.precompute_conditioning_embeddings = result.profile.precompute_conditioning_embeddings;
          }
        }
        if (wantsPrecompute && activeSink && !activeSink.precomputeCacheNodeId) {
          setPrecomputeNotice(
            "Connect a Precompute Cache node to this trainer sink to apply VAE/conditioning precomputation."
          );
        } else {
          setPrecomputeNotice(null);
        }
        onApplyParams(patch, activeSink);
      }
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setFitting(false);
    }
  };
  return (
    <div className="vram-autofit-widget">
      {sinkTargets && sinkTargets.length > 1 ? (
        <label className="drawer-field">
          <span>Target workflow sink</span>
          <select
            aria-label="Auto-Fit target sink"
            value={selectedSinkId || (!ambiguousSink && activeSink ? activeSink.nodeId : "")}
            onChange={(event) => setSelectedSinkId(event.target.value)}
          >
            {ambiguousSink ? <option value="">Select sink…</option> : null}
            {sinkTargets.map((sink) => (
              <option key={sink.nodeId} value={sink.nodeId}>
                {sink.label} ({sink.backend} · {sink.runMode})
              </option>
            ))}
          </select>
        </label>
      ) : null}
      <button type="button" className="inspector-tool-btn" disabled={fitting || needsSinkSelection} onClick={() => void runAutoFit()}>
        {fitting ? "Auto-Fit…" : "Auto-Fit под мою GPU"}
      </button>
      {error ? <p role="alert">{error}</p> : null}
      {precomputeNotice ? <p role="note">{precomputeNotice}</p> : null}
      {response ? (
        <p role="status">
          Auto-Fit ({response.tier}, {response.vram_gb.toFixed(1)} GB, {resolvedRunMode}): quant={response.profile.quantization_mode},
          {" "}GC={response.profile.gradient_checkpointing ? "on" : "off"},
          {" "}offload={response.profile.offload_encoder ? "encoder" : response.profile.phase_offload_mode},
          {" "}swap={Math.round(response.profile.block_swap_resident_fraction * 100)}%,
          {" "}rank={response.profile.lora_rank}, batch={response.profile.batch_size}×{response.profile.grad_accum}, opt={response.profile.optimizer_type}.
        </p>
      ) : null}
    </div>
  );
}

function HardwareGuardPanel({
  backendHint,
  runModeHint,
  targetComponentHint,
  sinkTargets,
  ambiguousSink,
}: {
  backendHint?: string;
  runModeHint?: "train" | "generate";
  targetComponentHint?: string;
  sinkTargets?: AutoFitSinkTarget[];
  ambiguousSink?: boolean;
}) {
  const resource = useWorkspaceResource<HardwareStatus>("/api/workspace/hardware");
  const [flushing, setFlushing] = useState(false);
  const [flushMessage, setFlushMessage] = useState<string | null>(null);
  const flush = async () => {
    setFlushing(true);
    setFlushMessage(null);
    try {
      const result = await fetchJson<{ python_objects_collected: number }>("/api/workspace/hardware/flush-vram", { method: "POST" });
      setFlushMessage(`Released Python garbage (${result.python_objects_collected} objects).`);
      await resource.reload();
    } catch (error) {
      setFlushMessage(errorMessage(error));
    } finally {
      setFlushing(false);
    }
  };
  const device = resource.data?.cuda.devices?.[0];
  const detectedVramGb = device?.total_memory_bytes ? device.total_memory_bytes / (1024 ** 3) : undefined;
  return (
    <PanelShell title="Hardware & VRAM" error={resource.error} loading={resource.loading}>
      <p><strong>Host:</strong> {resource.data?.platform || "-"} · {resource.data?.cpu_count ?? "-"} CPU threads</p>
      <p><strong>CUDA:</strong> {resource.data?.cuda.available ? "available" : "unavailable"}{device?.name ? ` · ${device.name}` : ""}</p>
      {device?.total_memory_bytes ? (
        <p><strong>VRAM:</strong> {formatBytes(device.allocated_memory_bytes)} used / {formatBytes(device.total_memory_bytes)} total</p>
      ) : null}
      {resource.data?.cuda.error ? <p>{resource.data.cuda.error}</p> : null}
      <div className="inspector-preset-buttons">
        <button type="button" className="inspector-tool-btn" disabled={flushing} onClick={() => void flush()}>
          {flushing ? "Flushing…" : "Flush VRAM"}
        </button>
      </div>
      <AutoFitVramWidget
        backendHint={backendHint}
        runModeHint={runModeHint}
        targetComponentHint={targetComponentHint}
        sinkTargets={sinkTargets}
        ambiguousSink={ambiguousSink}
        detectedVramGb={detectedVramGb}
      />
      {flushMessage ? <p role="status">{flushMessage}</p> : null}
    </PanelShell>
  );
}

function PythonEnvironmentStatus({ backend, requested }: { backend: string; requested: string }) {
  const resource = useWorkspaceResource<EnvironmentStatus>(`/api/environments/${encodeURIComponent(backend)}`, [backend]);
  const [message, setMessage] = useState<string | null>(null);
  const [preparing, setPreparing] = useState(false);
  const prepare = async () => {
    setPreparing(true);
    setMessage(null);
    try {
      await fetchJson(`/api/environments/${encodeURIComponent(backend)}/prepare`, { method: "POST" });
      setMessage("Environment prepared and verified.");
      await resource.reload();
    } catch (error) {
      setMessage(errorMessage(error));
    } finally {
      setPreparing(false);
    }
  };
  return (
    <PanelShell title="Python environment" error={resource.error} loading={resource.loading}>
      <p><strong>Backend:</strong> {backend}{requested === "auto" ? " (auto)" : ""}</p>
      <p><strong>Status:</strong> {resource.data?.install_status || "unknown"} · environment {formatBytes(resource.data?.environment_bytes)}</p>
      <p><strong>Disk free:</strong> {formatBytes(resource.data?.disk_free_bytes)} · HF token {resource.data?.hf_token_present ? "present" : "missing"}</p>
      {resource.data?.install_error ? <p role="alert">{resource.data.install_error}</p> : null}
      <button type="button" className="inspector-tool-btn" disabled={preparing} onClick={() => void prepare()}>
        {preparing ? "Preparing…" : "Prepare / Verify"}
      </button>
      {message ? <p role="status">{message}</p> : null}
    </PanelShell>
  );
}

function PythonEnvironmentPanel({ node, backendHint }: { node: GraphNode; backendHint?: string }) {
  const requested = String(node.params.backend || "auto").trim() || "auto";
  const backend = requested === "auto" ? backendHint || "" : requested;
  if (!backend) {
    return (
      <PanelShell title="Python environment">
        <p>Backend is automatic; add or select a trainer/inference sink in this workflow to resolve it.</p>
      </PanelShell>
    );
  }
  return <PythonEnvironmentStatus backend={backend} requested={requested} />;
}

function WeightsCachePanel({ node }: { node: GraphNode }) {
  const resource = useWorkspaceResource<CacheStatus>("/api/workspace/cache/status");
  const [plan, setPlan] = useState<CachePrunePlan | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [acting, setActing] = useState(false);
  const limit = numberParam(node, "cache_limit_gb", 0);
  const prune = async (dryRun: boolean) => {
    setActing(true);
    setMessage(null);
    try {
      const result = await fetchJson<CachePrunePlan>("/api/workspace/cache/prune", {
        method: "POST",
        body: JSON.stringify({ limit_gb: limit, dry_run: dryRun }),
      });
      setPlan(result);
      setMessage(dryRun
        ? `Preview: ${result.candidate_count} cache file(s), ${formatBytes(result.candidate_bytes)}.`
        : `Pruned ${result.removed_files} file(s), ${formatBytes(result.removed_bytes)}.`);
      await resource.reload();
    } catch (error) {
      setMessage(errorMessage(error));
    } finally {
      setActing(false);
    }
  };
  return (
    <PanelShell title="Weights & cache" error={resource.error} loading={resource.loading}>
      <p><strong>Checkpoints:</strong> {formatBytes(resource.data?.checkpoints_bytes)} · HF cache {formatBytes(resource.data?.hf_cache_bytes)}</p>
      <p><strong>Policy:</strong> limit {limit || "auto"} GiB · offline {boolParam(node, "hf_hub_offline", false) ? "on" : "off"}</p>
      <div className="inspector-preset-buttons">
        <button type="button" className="inspector-tool-btn" disabled={acting} onClick={() => void prune(true)}>
          Preview / Prune Cache
        </button>
        {plan?.dry_run && plan.candidate_count ? (
          <button type="button" className="inspector-tool-btn inspector-tool-btn--danger" disabled={acting} onClick={() => void prune(false)}>
            Apply prune
          </button>
        ) : null}
      </div>
      {message ? <p role="status">{message}</p> : null}
    </PanelShell>
  );
}

function WatchFolderPanel() {
  const resource = useWorkspaceResource<WatchStatus>("/api/workspace/watch/status");
  const [acting, setActing] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const scan = async () => {
    setActing(true);
    setMessage(null);
    try {
      const result = await fetchJson<WatchStatus>("/api/workspace/watch/scan", { method: "POST" });
      resource.setData(result);
      setMessage(`Scan complete: ${result.new_count ?? 0} new file(s).`);
    } catch (error) {
      setMessage(errorMessage(error));
    } finally {
      setActing(false);
    }
  };
  return (
    <PanelShell title="Watch folder" error={resource.error} loading={resource.loading}>
      <p><strong>Inbox:</strong> {resource.data?.inbox_dir || "workspace/watch_inbox"}</p>
      <p><strong>Detected:</strong> {resource.data?.detected_count ?? 0} file(s) · watcher {resource.data?.config.enabled ? "enabled" : "disabled"}</p>
      {resource.data?.errors?.length ? <p role="alert">{resource.data.errors[0]}</p> : null}
      <button type="button" className="inspector-tool-btn" disabled={acting} onClick={() => void scan()}>
        {acting ? "Scanning…" : "Scan Inbox Now"}
      </button>
      {message ? <p role="status">{message}</p> : null}
    </PanelShell>
  );
}

function SeedRecipePanel({ node }: { node: GraphNode }) {
  return (
    <PanelShell title="Seed & recipe">
      <p><strong>Mode:</strong> {String(node.params.seed_mode || "fixed")} · master seed {String(node.params.master_seed ?? 42)}</p>
      <p><strong>Recipe metadata:</strong> {boolParam(node, "embed_recipe_metadata", true) ? "embedded in each run" : "disabled"}</p>
      <p><strong>Deterministic algorithms:</strong> {boolParam(node, "deterministic_algorithms", false) ? "requested" : "off"}</p>
    </PanelShell>
  );
}

function MonitorLoudnessPanel({ node }: { node: GraphNode }) {
  return (
    <PanelShell title="Monitor & loudness">
      <p><strong>Target:</strong> {numberParam(node, "target_lufs", -14).toFixed(1)} LUFS · export {String(node.params.export_format || "wav24")}</p>
      <p><strong>Normalize on export:</strong> {boolParam(node, "normalize_on_export", false) ? "on" : "off"} · A/B level match {boolParam(node, "ab_level_match", true) ? "on" : "off"}</p>
    </PanelShell>
  );
}

export function WorkspaceControlPanel({
  node,
  backendHint,
  runModeHint,
  targetComponentHint,
  sinkTargets,
  ambiguousSink,
  onApplyParams,
}: {
  node: GraphNode;
  backendHint?: string;
  runModeHint?: "train" | "generate";
  targetComponentHint?: string;
  sinkTargets?: AutoFitSinkTarget[];
  ambiguousSink?: boolean;
  onApplyParams?: (patch: Record<string, unknown>, target?: AutoFitSinkTarget) => void;
}) {
  if (node.type === "custom_nodes") return <CustomNodesPanel />;
  if (node.type === "hardware_guard") {
    return (
      <HardwareGuardPanel
        backendHint={backendHint}
        runModeHint={runModeHint}
        targetComponentHint={targetComponentHint}
        sinkTargets={sinkTargets}
        ambiguousSink={ambiguousSink}
      />
    );
  }
  if (node.type === "model_optimization") {
    return (
      <PanelShell title="Golden VRAM Wizard">
        <AutoFitVramWidget
          backendHint={backendHint}
          runModeHint={runModeHint}
          targetComponentHint={targetComponentHint}
          sinkTargets={sinkTargets}
          ambiguousSink={ambiguousSink}
          onApplyParams={onApplyParams}
        />
      </PanelShell>
    );
  }
  if (node.type === "python_environment") return <PythonEnvironmentPanel node={node} backendHint={backendHint} />;
  if (node.type === "weights_cache") return <WeightsCachePanel node={node} />;
  if (node.type === "seed_recipe") return <SeedRecipePanel node={node} />;
  if (node.type === "watch_folder") return <WatchFolderPanel />;
  if (node.type === "monitor_loudness") return <MonitorLoudnessPanel node={node} />;
  return null;
}
