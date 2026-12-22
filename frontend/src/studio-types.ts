export type FieldKind = "string" | "path" | "number" | "integer" | "boolean" | "select" | "multiline" | "score" | "prompt_suite" | "song_regions";

export type AudioRefValue = {
  kind: "audio";
  version: 1;
  path: string;
  artifact_id?: string | null;
  provenance?: {
    source?: string | null; transform?: string | null; model?: string | null;
    model_revision?: string | null; encoder?: string | null; encoder_revision?: string | null;
  } | null;
  sample_rate_hz?: number | null;
  channels?: number | null;
};

export type RegionBounds = { start_ns: number; end_ns: number; start_sec: string; end_sec: string };
export type RegionLineage = { source_parent_id?: string; source_parent?: string; region_ancestor_id?: string };
export type SongRegion = RegionBounds & RegionLineage & {
  id: string; region_id: string; source_id: string; parent_id: string; audio_path: string;
};
export type RegionManifest = RegionLineage & {
  kind: "region_manifest"; version: 1; producer: "song_regions_editor";
  coordinate_system: "source_relative"; audio_ref: AudioRefValue;
  source_id: string; parent_id: string; parent_bounds: RegionBounds | null; regions: SongRegion[];
};

/** Normalized version 1 PromptSuite values. Drafts in graph params may be invalid. */
export type PromptSuiteCase = {
  id: string;
  style_prompt: string;
  lyrics: string;
  reference_audio: string | null;
  seeds: number[];
  duration_seconds: number | null;
  steps: number | null;
  cfg_strength: number | null;
};

export type PromptSuiteValue = {
  version: 1;
  suite_id: string;
  cases: PromptSuiteCase[];
  adapter_strengths: number[];
};

/** What a `score` field hands its backend; mirrors `score_field` in src/arrietty/score_backends.py. */
export type ScoreFieldOptions = {
  target: string;
  format: "midi" | "musicxml" | "abc" | "yue2_abc";
  monophonic?: boolean;
  lyrics?: boolean;
};

export type PortSpec = {
  key: string;
  label: string;
  kind: string;
  required?: boolean;
  multi?: boolean;
  allowed_source_types?: string[];
  allowed_source_roles?: string[];
  allowed_source_backends?: string[];
};

export type PortState = PortSpec & {
  connected: boolean;
  connectedCount: number;
  active?: boolean;
  compatible?: boolean;
  dimmed?: boolean;
};

export type NodeControlState = "active" | "bypassed" | "muted";

export type NodeControlSupport = {
  bypass: boolean;
  mute: boolean;
};

export type FieldSpec = {
  key: string;
  label: string;
  kind: FieldKind;
  section?: string;
  default: unknown;
  options?: string[];
  help?: string;
  min?: number;
  max?: number;
  step?: number;
  required?: boolean;
  score?: ScoreFieldOptions;
};

export type ReleaseReadiness = {
  /** Operational implementation scope; it does not represent execution evidence. */
  support: "implemented" | "limited" | "experimental";
  gated: boolean;
  non_commercial: boolean;
  license_status: "standard" | "non_commercial" | "conditional";
  license_note: string;
  note: string;
  terms?: string;
};

export type CatalogNodeType = {
  type: string;
  title: string;
  category: string;
  description?: string;
  role?: string;
  backend?: string | null;
  singleton?: boolean;
  ui_hidden?: boolean;
  canvas?: { x: number; y: number };
  inputs?: PortSpec[];
  outputs?: PortSpec[];
  summary_fields?: string[];
  fields?: FieldSpec[];
  control?: NodeControlSupport;
  setup?: {
    order: number;
    fields: string[];
    exclude_fields_by_role?: Record<string, string[]>;
  };
  capabilities?: string[];
  release_readiness?: ReleaseReadiness;
};

export type GraphNode = {
  id: string;
  type: string;
  params: Record<string, unknown>;
  hidden_fields?: string[];
  control_state?: NodeControlState;
  hide_unused_optional_ports?: boolean;
  position: { x: number; y: number };
  selected?: boolean;
  dragging?: boolean;
  width?: number;
  height?: number;
  measured?: {
    width: number;
    height: number;
  };
};

export type GraphEdge = {
  source: string;
  source_port: string;
  target: string;
  target_port: string;
};

export type GraphSpec = {
  version: number;
  name: string;
  nodes: GraphNode[];
  edges: GraphEdge[];
};

export type GraphTemplateDescriptor = {
  id: string;
  name: string;
  backend: string;
  mode: "training" | "inference" | null;
  variant: string | null;
};

export type GraphTemplate = GraphTemplateDescriptor & { graph: GraphSpec };

export type SavedWorkflowDescriptor = {
  name: string;
  slug: string;
};

export type SavedWorkflow = SavedWorkflowDescriptor & { graph: GraphSpec };

export type BackendTrainingSummary = {
  kind: "lora" | "full_finetune" | "adapter" | "scratch" | "native_training";
  status: "supported" | "experimental" | "unsupported" | "unverified";
  label: string;
};

export type PlatformSummary = {
  status: "release_target" | "conditional" | "unverified";
  note: string;
};

/** Compact catalog projection; detailed evidence remains on the model card. */
export type BackendSummary = {
  display_name: string;
  task: { group: string; subtask?: string; label: string };
  upstream_search: string[];
  training: BackendTrainingSummary[];
  license_status: ReleaseReadiness["license_status"];
  license_note: string;
  non_commercial: boolean;
  gated: boolean;
  vram_label: string;
  platforms?: { linux: PlatformSummary; windows: PlatformSummary };
};

export type CustomNodesStatus = {
  directory: string;
  directory_exists: boolean;
  revision: number;
  last_scan_at?: string | null;
  config: {
    auto_scan_custom_nodes: boolean;
    hot_reload_custom_nodes: boolean;
    poll_interval_seconds: number;
    strict_validation: boolean;
  };
  loaded_count: number;
  loaded_nodes?: Array<{ type: string; title: string; category: string; source_file: string }>;
  errors?: Array<{ file: string; error: string }>;
};

/** The HTTP catalog contains descriptors, not workflow graph bodies. */
export type GraphCatalog = {
  version: number;
  node_types: CatalogNodeType[];
  templates: GraphTemplateDescriptor[];
  saved_workflows: SavedWorkflowDescriptor[];
  backend_summary?: Record<string, BackendSummary>;
  custom_nodes?: CustomNodesStatus;
};

/** Shape of the retained internal full-catalog producer. */
export type FullGraphCatalog = Omit<GraphCatalog, "templates" | "saved_workflows"> & {
  templates: Array<{ name: string; graph: GraphSpec }>;
  saved_workflows: SavedWorkflow[];
};

/** Advisory compile messages; capability evidence is opaque to the status display. */
export type CompileDiagnostic = {
  code: string;
  severity: "warning";
  message: string;
  backend?: string;
  operation?: string;
  node_id?: string | null;
  node_type?: string | null;
  field?: string;
  feature?: string;
  config_path?: string;
  status?: string;
  capability?: unknown;
};

export type CompiledGraph = {
  graph: GraphSpec;
  yaml: string;
  diagnostics?: CompileDiagnostic[];
  workspace?: Record<string, unknown>;
};

export type GraphLaunchResponse = Partial<RunRecord> & {
  run_id: string;
  generated_config_path?: string;
  graph_path?: string | null;
  diagnostics?: CompileDiagnostic[];
};

export type StatusLevel = "info" | "success" | "warning" | "error";

export type StatusEntry = {
  id: string;
  level: StatusLevel;
  message: string;
  timestamp: string;
  source?: string;
  runId?: string | null;
  kind?: string | null;
  payload?: Record<string, unknown>;
};

export type StatusMeta = {
  source?: string;
  runId?: string | null;
  kind?: string | null;
  timestamp?: string;
  payload?: Record<string, unknown>;
};

export type PushStatus = (message: string, level?: StatusLevel, meta?: StatusMeta) => void;

export type RunEvent = {
  index: number;
  timestamp: string;
  level: string;
  kind: string;
  message: string;
  payload: Record<string, unknown>;
};

export type RunRecord = {
  run_id: string;
  project_name: string;
  model_variant?: string;
  config_path?: string;
  output_dir: string;
  sample_dir?: string;
  dataset_json?: string;
  tensor_dir?: string;
  workflow_name?: string | null;
  graph_path?: string | null;
  sink_node_id?: string | null;
  workflow_id?: string | null;
  passport?: {
    workflow: string;
    variant: string;
    dataset: Record<string, string>;
    sink: string | null;
    output: string;
    requested_output?: string | null;
    dsp_standin?: boolean;
  };
  backend?: string;
  run_mode?: string;
  status: string;
  started_at?: string | null;
  finished_at?: string | null;
  stage: string;
  current_step: number;
  total_steps: number;
  latest_metrics: Record<string, unknown>;
  error?: string | null;
};

export type RunArtifact = {
  artifact_id: string;
  kind: "sample" | "checkpoint" | "adapter" | "weights" | "report" | string;
  name: string;
  relative_path: string;
  path?: string;
  size_bytes: number;
  is_directory?: boolean;
  modified_at: number;
  epoch?: number | null;
  step?: number | null;
  sweep_id?: string;
  sweep_label?: string;
};

export type BoundRunArtifact = RunArtifact & {
  run_id: string;
  run_label: string;
  workflow_name: string;
};

export type ArtifactIndex = {
  version: number;
  run_dir: string;
  artifacts: RunArtifact[];
};

export type MetricPoint = {
  index: number;
  timestamp: string;
  kind: string;
  message: string;
  metrics: Record<string, number>;
};

export type ReviewRef = { run_id: string; artifact_id: string };
export type ReviewSource = "user" | "legacy";
export type ReviewValue = 1 | 2 | 3 | 4 | 5 | null;
export type ReviewRatingRecord = ReviewRef & {
  workflow: string;
  version: number;
  value: ReviewValue;
  source: ReviewSource | null;
  updated_at: string | null;
};
export type ReviewBestRecord = {
  workflow: string;
  version: number;
  run_id: string | null;
  artifact_id: string | null;
  source: ReviewSource | null;
  updated_at: string | null;
};
export type SampleReviewView = {
  rating: ReviewValue;
  best: boolean;
  available: boolean;
  loading: boolean;
  saving: boolean;
  error: string | null;
};

export type BoundMetricPoint = MetricPoint & { run_id: string };
export type BoundRunEvent = RunEvent & { run_id: string };

export type NodeAvailability = {
  existingNodeId: string | null;
  blocked: boolean;
  note: string;
};

export type CommandResult = {
  nodeType: CatalogNodeType;
  existingNodeId: string | null;
  blocked: boolean;
  note: string;
};
