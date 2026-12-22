import { CloseIcon } from "./studio-icons";
import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import type { GraphCatalog, GraphSpec, GraphTemplateDescriptor } from "./studio-types";
import { TemplateBrowser } from "./TemplateBrowser";
import { StudioEnvironments } from "./StudioEnvironments";
import { fetchJson } from "./studio-utils";
import {
  DEFAULT_GPU_PROFILES,
  GPU_PROFILE_ORDER,
  gpuProfileShortLabel,
  gpuProfileTooltip,
  type GpuProfileId,
  type GpuProfileResponse,
} from "./gpu-profiles";

type DoctorDependency = {
  installed: boolean;
  version?: string | null;
};

type DoctorReport = {
  python: string;
  python_version?: string;
  executable: string;
  torch_version: string | null;
  cuda_version: string | null;
  cuda_available: boolean;
  gpu_count: number;
  gpu_name: string | null;
  dependencies: Record<string, DoctorDependency>;
};

export type GoldenRecipeSummary = {
  id: string;
  title: string;
  description: string;
  recommended_clips: string;
  requires_checkpoint?: boolean;
};

const FALLBACK_GOLDEN_RECIPES: GoldenRecipeSummary[] = [
  {
    id: "style_genre",
    title: "Style / Genre",
    description: "15-50 tracks · bar-slicer, Prodigy/Muon, Min-SNR, Memorization Radar.",
    recommended_clips: "15-50 tracks",
  },
  {
    id: "artist_vocal",
    title: "Artist Vocal",
    description: "5-15 vocal clips · stem-masked vocal loss, Phased REPA -> stereo MR-STFT, Whisper WER + F0.",
    recommended_clips: "5-15 clips",
  },
  {
    id: "instrument_stem",
    title: "Instrument / Stem",
    description: "8-30 stem tracks · stem-dropout, Model EQ v2 causal probing, svd_orthogonal LoRA.",
    recommended_clips: "8-30 tracks",
  },
  {
    id: "rl_polish",
    title: "RL Artifact Polish",
    description: "Post-training MixGRPO 4-step window + diversity dispersion + anti-artifact slider.",
    recommended_clips: "Checkpoint + 8-20 prompts",
    requires_checkpoint: true,
  },
];

const TIER1_RECIPE_BACKENDS = [
  { id: "acestep", label: "ACE-Step 1.5" },
  { id: "acemusic_flash", label: "ACE-Music Flash" },
  { id: "open_qwen_music", label: "Open-Qwen-Music" },
  { id: "diffrhythm2", label: "DiffRhythm 2" },
  { id: "yue2", label: "YuE 2" },
  { id: "stable_audio3", label: "Stable Audio 3" },
];

const RECIPE_VRAM_TIERS = [12, 16, 24, 32, 40];

type HubTab = "recipes" | "models" | "saved";

function StudioDoctorPanel() {
  const [open, setOpen] = useState(false);
  const [report, setReport] = useState<DoctorReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const runDoctor = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const data = await fetchJson<DoctorReport>("/api/system/doctor");
      setReport(data);
    } catch (reason) {
      setError(String(reason));
    } finally {
      setLoading(false);
    }
  }, []);

  const depEntries = report ? Object.entries(report.dependencies || {}) : [];
  const installedCount = depEntries.filter(([, status]) => status?.installed).length;
  const missingDeps = depEntries.filter(([, status]) => !status?.installed).map(([name]) => name);

  return (
    <details
      className="studio-environments studio-doctor"
      open={open}
      onToggle={(event) => {
        const nextOpen = event.currentTarget.open;
        setOpen(nextOpen);
        if (nextOpen && !report && !loading) {
          void runDoctor();
        }
      }}
    >
      <summary>System Doctor</summary>
      <section aria-label="System Doctor">
        <div className="studio-env-actions">
          <button
            type="button"
            className="drawer-btn"
            disabled={loading}
            onClick={() => void runDoctor()}
          >
            {loading ? "Checking…" : report ? "Refresh Doctor" : "Run Doctor"}
          </button>
        </div>
        {error ? <p role="alert">{error}</p> : null}
        {loading && !report ? <p role="status">Running environment diagnostics…</p> : null}
        {report ? (
          <dl className="studio-env-summary-grid">
            <dt>Python</dt>
            <dd>{report.python_version || report.python}</dd>
            <dt>PyTorch / CUDA</dt>
            <dd>
              {report.torch_version ? `torch ${report.torch_version}` : "torch not installed"}
              {report.cuda_available
                ? ` · CUDA ${report.cuda_version ?? "ready"} (${report.gpu_name ?? `${report.gpu_count} GPU`})`
                : " · CPU only"}
            </dd>
            <dt>Dependencies</dt>
            <dd>
              {installedCount} / {depEntries.length} installed
              {missingDeps.length ? ` (missing: ${missingDeps.join(", ")})` : " (all core optional checks ready)"}
            </dd>
          </dl>
        ) : null}
      </section>
    </details>
  );
}

type FirstRunChooserProps = {
  catalog: GraphCatalog;
  openingLabel: string | null;
  errorMessage?: string | null;
  canDismiss?: boolean;
  gpuProfile?: GpuProfileId;
  gpuProfileInfo?: GpuProfileResponse | null;
  onGpuProfileChange?: (profile: GpuProfileId) => void;
  onOpen: (template: GraphTemplateDescriptor) => void;
  onOpenRecipeGraph?: (graph: GraphSpec, title: string) => void;
  onOpenSaved?: (slug: string) => void;
  onBlank: () => void;
};

/** Full-viewport non-modal slide-out Workflows & Hub panel (topbar and left rail remain live). */
export function FirstRunChooser({
  catalog,
  openingLabel,
  errorMessage,
  canDismiss = false,
  gpuProfile = "auto",
  gpuProfileInfo = null,
  onGpuProfileChange,
  onOpen,
  onOpenRecipeGraph,
  onOpenSaved,
  onBlank,
}: FirstRunChooserProps) {
  const panelRef = useRef<HTMLElement | null>(null);
  const titleId = useId();
  const [activeTab, setActiveTab] = useState<HubTab>("models");
  const [showAllSaved, setShowAllSaved] = useState(false);
  const [recipes, setRecipes] = useState<GoldenRecipeSummary[]>(FALLBACK_GOLDEN_RECIPES);
  const [recipeBackend, setRecipeBackend] = useState("acestep");
  const [recipeVramGb, setRecipeVramGb] = useState(24);
  const [recipeError, setRecipeError] = useState<string | null>(null);
  const [launchingRecipeId, setLaunchingRecipeId] = useState<string | null>(null);

  const isOpening = Boolean(openingLabel) || Boolean(launchingRecipeId);
  const savedWorkflows = catalog.saved_workflows;
  const visibleSaved = showAllSaved ? savedWorkflows : savedWorkflows.slice(0, 8);
  const modelCount = new Set(catalog.templates.map((t) => t.backend || t.name)).size;

  useEffect(() => {
    if (activeTab !== "recipes") return;
    let cancelled = false;
    void fetchJson<{ recipes?: GoldenRecipeSummary[] }>("/api/studio/recipes")
      .then((data) => {
        if (!cancelled && Array.isArray(data.recipes) && data.recipes.length > 0) {
          setRecipes(data.recipes);
        }
      })
      .catch(() => {
        // Offline / unit-test fallback already populated
      });
    return () => {
      cancelled = true;
    };
  }, [activeTab]);

  useLayoutEffect(() => {
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const panel = panelRef.current;
    panel?.focus();
    return () => {
      if (!panel?.contains(document.activeElement)) return;
      if (previous?.isConnected) previous.focus();
      if (document.activeElement !== previous) {
        document.querySelector<HTMLElement>('.workflow-tablist [role="tab"][aria-selected="true"]')?.focus();
      }
    };
  }, []);

  const handleInstantiateRecipe = useCallback(async (recipe: GoldenRecipeSummary) => {
    setRecipeError(null);
    setLaunchingRecipeId(recipe.id);
    try {
      const response = await fetchJson<{ graph?: GraphSpec }>("/api/studio/recipes/instantiate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          recipe_id: recipe.id,
          backend_id: recipeBackend,
          vram_gb: recipeVramGb,
        }),
      });
      if (response.graph && onOpenRecipeGraph) {
        onOpenRecipeGraph(response.graph, `${recipe.title} (${recipeBackend})`);
      }
    } catch (err) {
      setRecipeError(err instanceof Error ? err.message : String(err));
    } finally {
      setLaunchingRecipeId(null);
    }
  }, [onOpenRecipeGraph, recipeBackend, recipeVramGb]);

  return (
    <aside
      ref={panelRef}
      className="studio-start studio-start--slideout"
      role="complementary"
      aria-labelledby={titleId}
      tabIndex={-1}
      onKeyDown={(event) => {
        if (event.key === "Escape" && !event.defaultPrevented && !event.nativeEvent.isComposing) {
          event.preventDefault();
          event.stopPropagation();
          onBlank();
        }
      }}
    >
      <header className="studio-start-header sidebar-panel-header">
        <div className="studio-start-brand-block">
          <h1 id={titleId} className="sidebar-panel-title">Start a workflow</h1>
          <nav className="studio-hub-tabs" role="tablist" aria-label="Workflows and Hub sections">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "recipes"}
              className={`studio-hub-tab ${activeTab === "recipes" ? "is-active" : ""}`}
              onClick={() => setActiveTab("recipes")}
            >
              Recipes ({recipes.length})
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "models"}
              className={`studio-hub-tab ${activeTab === "models" ? "is-active" : ""}`}
              onClick={() => setActiveTab("models")}
            >
              Models ({modelCount})
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "saved"}
              className={`studio-hub-tab ${activeTab === "saved" ? "is-active" : ""}`}
              onClick={() => setActiveTab("saved")}
            >
              Saved ({savedWorkflows.length})
            </button>
          </nav>
        </div>
        <div className="studio-start-actions sidebar-panel-actions">
          {onGpuProfileChange ? (
            <label
              className="topbar-gpu-profile"
              title={gpuProfileTooltip(gpuProfile, gpuProfileInfo)}
            >
              <span className="topbar-gpu-profile-tag" aria-hidden="true">GPU</span>
              <select
                className="topbar-gpu-profile-select"
                aria-label="Model Hub GPU profile"
                value={gpuProfile}
                onChange={(event) => onGpuProfileChange(event.target.value as GpuProfileId)}
              >
                {GPU_PROFILE_ORDER.map((id) => (
                  <option key={id} value={id}>
                    {id === "auto"
                      ? gpuProfileShortLabel("auto", gpuProfileInfo)
                      : (gpuProfileInfo?.profiles?.[id] ?? DEFAULT_GPU_PROFILES[id]).short_label}
                  </option>
                ))}
              </select>
            </label>
          ) : null}
          <button type="button" className="sidebar-panel-action-btn studio-start-blank" onClick={onBlank}>
            {canDismiss ? "Return to workflow" : "Start with blank canvas"}
          </button>
          <button
            type="button"
            className="drawer-close drawer-close--left studio-start-close"
            onClick={onBlank}
            aria-label="Close Model Hub"
            aria-keyshortcuts="Escape"
            title="Close Model Hub (Esc)"
          >
            <CloseIcon />
          </button>
        </div>
      </header>

      {openingLabel ? (
        <p className="studio-start-message" role="status">
          {openingLabel} You can choose another template or start blank.
        </p>
      ) : null}
      {!openingLabel && errorMessage ? (
        <p className="studio-start-error" role="alert">
          {errorMessage} Try again or start blank.
        </p>
      ) : null}

      {activeTab === "recipes" ? (
        <section className="studio-hub-recipes" aria-label="Golden Recipes">
          <div className="studio-hub-recipe-controls">
            <label>
              <span>Backend</span>
              <select
                aria-label="Recipe backend"
                value={recipeBackend}
                onChange={(event) => setRecipeBackend(event.target.value)}
              >
                {TIER1_RECIPE_BACKENDS.map((item) => (
                  <option key={item.id} value={item.id}>{item.label}</option>
                ))}
              </select>
            </label>
            <label>
              <span>VRAM</span>
              <select
                aria-label="Recipe VRAM tier"
                value={recipeVramGb}
                onChange={(event) => setRecipeVramGb(Number(event.target.value))}
              >
                {RECIPE_VRAM_TIERS.map((gb) => (
                  <option key={gb} value={gb}>{gb} GB</option>
                ))}
              </select>
            </label>
          </div>
          {recipeError ? <p className="studio-start-error" role="alert">{recipeError}</p> : null}
          <div className="studio-hub-recipe-grid">
            {recipes.map((recipe) => (
              <article key={recipe.id} className="studio-hub-recipe-card">
                <div className="studio-hub-recipe-card-head">
                  <strong>{recipe.title}</strong>
                  <span className="studio-hub-recipe-clips">{recipe.recommended_clips}</span>
                </div>
                <p>{recipe.description}</p>
                <button
                  type="button"
                  className="drawer-btn"
                  disabled={isOpening}
                  onClick={() => void handleInstantiateRecipe(recipe)}
                >
                  {launchingRecipeId === recipe.id ? "Building…" : `Open ${recipe.title}`}
                </button>
              </article>
            ))}
          </div>
        </section>
      ) : null}

      {activeTab === "saved" ? (
        <section className="studio-hub-saved" aria-label="Saved workflows">
          {onOpenSaved && savedWorkflows.length > 0 ? (
            <div className="recent-cassettes-strip">
              {savedWorkflows.map(({ slug, name }) => (
                <button
                  key={slug}
                  type="button"
                  className="recent-cassette-card"
                  disabled={isOpening}
                  onClick={() => onOpenSaved(slug)}
                  title={`Open saved workflow ${name}`}
                >
                  <span className="recent-cassette-reels" aria-hidden="true">◉━◉</span>
                  <span className="recent-cassette-name">{name}</span>
                </button>
              ))}
            </div>
          ) : (
            <p className="studio-start-message">No saved workflows yet. Save a patch to see it here.</p>
          )}
        </section>
      ) : null}

      {activeTab === "models" ? (
        <>
          {onOpenSaved && savedWorkflows.length > 0 ? (
            <section className="recent-cassettes" aria-label="Saved workflows">
              <span className="recent-cassettes-label">Saved Workflows</span>
              <div className="recent-cassettes-strip">
                {visibleSaved.map(({ slug, name }) => (
                  <button
                    key={slug}
                    type="button"
                    className="recent-cassette-card"
                    disabled={isOpening}
                    onClick={() => onOpenSaved(slug)}
                    title={`Open saved workflow ${name}`}
                  >
                    <span className="recent-cassette-reels" aria-hidden="true">◉━◉</span>
                    <span className="recent-cassette-name">{name}</span>
                  </button>
                ))}
                {savedWorkflows.length > 8 ? (
                  <button
                    type="button"
                    className="recent-cassette-card recent-cassette-card--more"
                    onClick={() => setShowAllSaved((current) => !current)}
                  >
                    {showAllSaved ? "Show fewer" : `Show all (${savedWorkflows.length})`}
                  </button>
                ) : null}
              </div>
            </section>
          ) : null}
          <StudioDoctorPanel />
          {catalog.backend_summary ? <StudioEnvironments backends={catalog.backend_summary} /> : null}
          <TemplateBrowser
            catalog={catalog}
            surface="chooser"
            gpuProfile={gpuProfile}
            gpuProfileInfo={gpuProfileInfo}
            onOpen={onOpen}
          />
        </>
      ) : null}
    </aside>
  );
}
