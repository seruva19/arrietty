import { useId, useMemo, useRef, useState } from "react";
import type { BackendSummary, GraphCatalog, GraphTemplateDescriptor } from "./studio-types";
import {
  DEFAULT_GPU_PROFILES,
  resolveEffectiveGpuProfile,
  type BackendGpuFit,
  type GpuProfileId,
  type GpuProfileResponse,
} from "./gpu-profiles";
import {
  collectSubtaskCounts,
  collectTaskCounts,
  collectTemplateTasks,
  filterTemplateGroups,
  includesReview,
  workflowLabel,
  UNKNOWN_TASK,
  type GpuFitFilterContext,
  type TemplateFilters,
  type TemplateGroup,
} from "./template-browser-logic";

const LIBRARY_PAGE_SIZE = 12;
const CHOOSER_PAGE_SIZE = 18;

function licenseLabel(status: BackendSummary["license_status"] | undefined): string {
  if (status === "standard") return "Standard license";
  if (status === "conditional") return "Conditional license";
  if (status === "non_commercial") return "Non-commercial license";
  return "License unknown";
}

function WorkflowRows({ group, onOpen }: { group: TemplateGroup; onOpen: TemplateBrowserProps["onOpen"] }) {
  const rows = group.templates.map((template) => {
    const label = workflowLabel(template, group.name);
    const mode = template.mode === "training" ? "Train" : template.mode === "inference" ? "Generate" : "Workflow";
    return { template, label, mode, review: includesReview(template) };
  });
  const suffixFromName = (name: string) => {
    const trimmed = name.replace(/(?:·\s*|-\s*)?>\s*/g, " — ").trim();
    const withoutModel = trimmed.toLowerCase().startsWith(group.name.toLowerCase())
      ? trimmed.slice(group.name.length)
      : trimmed;
    return withoutModel
      .replace(/^[—–\-:\s]+/, "")
      .replace(/^(?:inference|training)\s*[—–\-:]\s*/i, "")
      .replace(/\b(?:inference|training)(?:\s*\+?\s*review)?$|\breview$/i, "")
      .replace(/^[—–\-:\s]+|[—–\-:\s]+$/g, "")
      .trim();
  };
  const keySuffixes = new Map<string, Set<string>>();
  const taggedRows = rows.map((row) => {
    const paired = row.review && rows.some((other) => other.label === row.label && other.mode === row.mode && !other.review);
    const tag = paired ? "A/B Compare" : row.mode;
    const key = JSON.stringify([row.label, tag]);
    const suffix = suffixFromName(row.template.name);
    const suffixes = keySuffixes.get(key) ?? new Set<string>();
    suffixes.add(suffix.toLowerCase());
    keySuffixes.set(key, suffixes);
    return { ...row, paired, tag, key, suffix };
  });
  const seen = new Map<string, number>();
  return (
    <ul className="template-choices" aria-label="Workflows">
      {taggedRows.map(({ template, label, review, paired, tag, key, suffix }) => {
        let candidate = label;
        if ((keySuffixes.get(key)?.size ?? 0) > 1 && suffix && suffix.toLowerCase() !== label.toLowerCase()) {
          candidate = `${label} · ${suffix}`;
        }
        const finalKey = JSON.stringify([candidate, tag]);
        const index = (seen.get(finalKey) ?? 0) + 1;
        seen.set(finalKey, index);
        const title = index === 1 ? candidate : candidate + " · #" + index;
        return (
          <li key={template.id}>
            <button type="button" className="template-choice" onClick={() => onOpen(template)}
              title={paired ? "Compare base vs LoRA / checkpoints" : undefined}
              aria-label={"Open " + (!group.summary && !review ? template.name : group.name) + " — " + title + " · " + tag}>
              <span className="template-choice-name">{title}</span>
              <span className="template-choice-meta">{tag}</span>
              <span aria-hidden="true">→</span>
            </button>
          </li>
        );
      })}
    </ul>
  );
}

function PlatformBadges({ platforms }: { platforms: BackendSummary["platforms"] }) {
  if (!platforms) return null;
  const label = (status: typeof platforms.linux.status) => status.replace(/_/g, " ");
  return (
    <details className="template-platform">
      <summary aria-label={`Platform details, Linux: ${label(platforms.linux.status)}, Windows: ${label(platforms.windows.status)}`}>
        <span className="template-badge">Linux: {label(platforms.linux.status)}</span>{" "}
        <span className="template-badge">Windows: {label(platforms.windows.status)}</span>
      </summary>
      <p className="template-training">Linux: {platforms.linux.note}</p>
      <p className="template-training">Windows: {platforms.windows.note}</p>
    </details>
  );
}

type TemplateBrowserProps = {
  catalog: GraphCatalog;
  surface: "chooser" | "library";
  onOpen: (template: GraphTemplateDescriptor) => void;
  gpuProfile?: GpuProfileId;
  gpuProfileInfo?: GpuProfileResponse | null;
};

function TechnicalDetails({ group, compact = false }: { group: TemplateGroup; compact?: boolean }) {
  const { summary } = group;
  return (
    <details className="template-details">
      <summary>Technical details</summary>
      <p>Backend: <code>{group.backend}</code></p>
      {!compact && summary?.task.group ? (
        <p>{summary.task.group}{summary.task.subtask ? ` · ${summary.task.subtask}` : ""}</p>
      ) : null}
      <p>{compact ? null : licenseLabel(summary?.license_status) + ". "}{summary?.license_note}</p>
      <PlatformBadges platforms={summary?.platforms} />
      {summary?.training.map((item, index) => (
        <p key={`${item.kind}-${index}`}>Training: {item.kind.replace(/_/g, " ")} ({item.status}). {item.label}</p>
      ))}
      <p>{compact ? null : "VRAM: " + (summary?.vram_label || "Unknown") + ". "}Measurements cover listed smoke cases only.
        They do not establish minimum or full-training requirements.</p>
    </details>
  );
}

function ModelCartridgeCard({
  group,
  fit,
  onOpen,
}: {
  group: TemplateGroup;
  fit?: BackendGpuFit;
  onOpen: (template: GraphTemplateDescriptor) => void;
}) {
  const { summary, name } = group;
  const platforms = summary?.platforms;
  const restrictions = [
    summary?.non_commercial || summary?.license_status === "non_commercial" ? "Non-commercial"
      : summary?.license_status === "conditional" ? "Conditional license" : null,
    summary?.gated ? "Gated" : null,
    platforms && platforms.linux.status !== "release_target" ? "Linux " + platforms.linux.status : null,
    platforms && platforms.windows.status !== "release_target" ? "Windows " + platforms.windows.status : null,
  ].filter(Boolean).join(" · ");

  return (
    <section className="template-model template-model--cartridge" role="group" aria-label={name + " templates"}>
      <h3 title={name}>{name}</h3>
      {summary?.task.subtask ? (
        <p className="template-model-subtask" title={`${summary.task.group} · ${summary.task.subtask}`}>
          {summary.task.subtask}
        </p>
      ) : null}
      <p className="template-model-description" title={summary?.task.label}>
        {summary?.task.label || summary?.task.group || "Task description unavailable."}
      </p>
      {fit && !fit.cpu_only ? (
        <p className="template-gpu-verification">
          <span
            className={`template-badge ${fit.verified_on_gpu ? "template-badge--verified" : "template-badge--estimated"}`}
            title={
              fit.verified_on_gpu
                ? "Verified with recorded GPU smoke measurement."
                : "No recorded GPU smoke receipt yet; VRAM fit is estimated."
            }
          >
            {fit.verified_on_gpu ? "Verified on GPU" : "Unverified / Estimated"}
          </span>
        </p>
      ) : null}
      {restrictions ? <p className="template-restrictions" title={restrictions}>{restrictions}</p> : null}
      <div className="template-workflows">
        <h4>Workflows</h4>
        <WorkflowRows group={group} onOpen={onOpen} />
      </div>
      <TechnicalDetails group={group} />
    </section>
  );
}

export function TemplateBrowser({
  catalog,
  surface,
  onOpen,
  gpuProfile = "auto",
  gpuProfileInfo = null,
}: TemplateBrowserProps) {
  const radioId = useId();
  const searchRef = useRef<HTMLInputElement>(null);
  const resultsRef = useRef<HTMLDivElement>(null);
  const pageSize = surface === "chooser" ? CHOOSER_PAGE_SIZE : LIBRARY_PAGE_SIZE;
  const [filters, setFilters] = useState<TemplateFilters>(() => ({
    query: "", task: "all", subtask: "all", license: "all", mode: surface === "chooser" ? "inference" : "all",
    excludeNonCommercial: false, excludeGated: false, includeCompare: false, fitsGpu: false, verifiedOnGpu: false,
  }));
  const [visibleCount, setVisibleCount] = useState(pageSize);
  const effectiveGpuProfile = resolveEffectiveGpuProfile(gpuProfile, gpuProfileInfo);
  const gpuFitContext = useMemo<GpuFitFilterContext | undefined>(() => {
    if (!effectiveGpuProfile && !gpuProfileInfo?.backend_fit) return undefined;
    return { effectiveProfile: effectiveGpuProfile, backendFit: gpuProfileInfo?.backend_fit };
  }, [effectiveGpuProfile, gpuProfileInfo?.backend_fit]);
  const gpuFitLabel = effectiveGpuProfile
    ? `Fits my GPU (${(gpuProfileInfo?.profiles?.[effectiveGpuProfile] ?? DEFAULT_GPU_PROFILES[effectiveGpuProfile]).short_label})`
    : "Fits my GPU";
  const tasks = useMemo(() => collectTemplateTasks(catalog), [catalog]);
  const taskCounts = useMemo(() => collectTaskCounts(catalog, filters, gpuFitContext), [catalog, filters, gpuFitContext]);
  const subtaskCounts = useMemo(() => collectSubtaskCounts(catalog, filters, gpuFitContext), [catalog, filters, gpuFitContext]);
  const groups = useMemo(() => filterTemplateGroups(catalog, filters, gpuFitContext), [catalog, filters, gpuFitContext]);
  const visible = groups.slice(0, visibleCount);
  const status = !catalog.templates.length
    ? "No templates available yet."
    : !groups.length
      ? "No matching templates. Adjust the filters or search."
      : `Showing ${visible.length} of ${groups.length} models.`;

  function update<K extends keyof TemplateFilters>(key: K, value: TemplateFilters[K]) {
    setFilters((current) => ({
      ...current,
      [key]: value,
      ...(key === "task" || key === "mode" ? { subtask: "all" } : {}),
    }));
    setVisibleCount(pageSize);
  }

  function handleResultsKeyDown(event: React.KeyboardEvent<HTMLDivElement>) {
    if (!(event.target instanceof HTMLButtonElement) || !event.target.matches(".template-choice, .template-more")) return;
    if (event.key === "Escape" && surface === "library") {
      event.preventDefault();
      event.stopPropagation();
      searchRef.current?.focus();
      return;
    }
    if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) return;
    const choices = [...event.currentTarget.querySelectorAll<HTMLButtonElement>(".template-choice, .template-more")];
    const current = choices.indexOf(event.target);
    const next = event.key === "Home" ? 0 : event.key === "End" ? choices.length - 1
      : Math.max(0, Math.min(choices.length - 1, current + (event.key === "ArrowDown" ? 1 : -1)));
    event.preventDefault();
    choices[next]?.focus();
  }

  if (surface === "chooser") {
    return (
      <section className="template-browser template-browser--chooser" aria-label="Templates">
        <div className="template-hub-topbar">
          <fieldset className="template-browser-mode template-hub-segment">
            <legend className="template-sr-only">What would you like to do?</legend>
            <label className={filters.mode === "inference" ? "active" : ""}>
              <input
                type="radio"
                name={`template-mode-${radioId}`}
                checked={filters.mode === "inference"}
                onChange={() => {
                  setFilters((current) => ({ ...current, mode: "inference", task: "all", subtask: "all" }));
                  setVisibleCount(pageSize);
                }}
              />
              Generate
            </label>
            <label className={filters.mode === "training" ? "active" : ""}>
              <input
                type="radio"
                name={`template-mode-${radioId}`}
                checked={filters.mode === "training"}
                onChange={() => {
                  setFilters((current) => ({ ...current, mode: "training", task: "all", subtask: "all" }));
                  setVisibleCount(pageSize);
                }}
              />
              Train
            </label>
          </fieldset>
          <label className="template-browser-search template-hub-search">
            <span className="template-sr-only">Search templates</span>
            <input
              ref={searchRef}
              type="search"
              value={filters.query}
              onChange={(event) => update("query", event.target.value)}
              onKeyDown={(event) => {
                if (event.key !== "ArrowDown" || event.nativeEvent.isComposing) return;
                const first = resultsRef.current?.querySelector<HTMLButtonElement>(".template-choice");
                if (!first) return;
                event.preventDefault();
                first.focus();
              }}
              placeholder="Search 100+ models, tasks, variants, upstreams…"
            />
          </label>
        </div>

        <div className="template-hub-layout">
          <aside className="template-hub-rail" aria-label="Model categories and filters">
            <div className="template-hub-rail-section">
              <div className="template-hub-rail-heading">Categories</div>
              <div className="template-hub-task-list" role="group" aria-label="Task categories">
                <button
                  type="button"
                  className={`template-hub-task-btn ${filters.task === "all" ? "active" : ""}`}
                  aria-pressed={filters.task === "all"}
                  onClick={() => update("task", "all")}
                >
                  <span>All models</span>
                  <span className="template-hub-task-count">{taskCounts.total}</span>
                </button>
                {taskCounts.items.map((item) => (
                  <button
                    key={item.task}
                    type="button"
                    className={`template-hub-task-btn ${filters.task === item.task ? "active" : ""}`}
                    aria-pressed={filters.task === item.task}
                    onClick={() => update("task", item.task)}
                  >
                    <span>{item.label}</span>
                    <span className="template-hub-task-count">{item.count}</span>
                  </button>
                ))}
              </div>
            </div>

            <div className="template-hub-rail-section">
              <div className="template-hub-rail-heading">Filters</div>
              <div className="template-hub-chips">
                {effectiveGpuProfile ? (
                  <label
                    className={`template-hub-chip ${filters.fitsGpu ? "active" : ""}`}
                    title="Filter models whose low-VRAM / inference requirements fit your active GPU profile"
                  >
                    <input
                      type="checkbox"
                      checked={Boolean(filters.fitsGpu)}
                      onChange={(event) => update("fitsGpu", event.target.checked)}
                    />
                    <span>{gpuFitLabel}</span>
                  </label>
                ) : null}
                {gpuProfileInfo?.backend_fit ? (
                  <label
                    className={`template-hub-chip ${filters.verifiedOnGpu ? "active" : ""}`}
                    title="Show only models with recorded GPU smoke verification receipts"
                  >
                    <input
                      type="checkbox"
                      checked={Boolean(filters.verifiedOnGpu)}
                      onChange={(event) => update("verifiedOnGpu", event.target.checked)}
                    />
                    <span>Verified on GPU</span>
                  </label>
                ) : null}
                <label className={`template-hub-chip ${filters.excludeNonCommercial ? "active" : ""}`}>
                  <input
                    type="checkbox"
                    checked={filters.excludeNonCommercial}
                    onChange={(event) => update("excludeNonCommercial", event.target.checked)}
                  />
                  <span>Exclude non-commercial</span>
                </label>
                <label className={`template-hub-chip ${filters.excludeGated ? "active" : ""}`}>
                  <input
                    type="checkbox"
                    checked={filters.excludeGated}
                    onChange={(event) => update("excludeGated", event.target.checked)}
                  />
                  <span>Exclude gated</span>
                </label>
                <label
                  className={`template-hub-chip ${filters.includeCompare ? "active" : ""}`}
                  title="Show base vs LoRA / checkpoint A/B comparison workflows"
                >
                  <input
                    type="checkbox"
                    checked={Boolean(filters.includeCompare)}
                    onChange={(event) => update("includeCompare", event.target.checked)}
                  />
                  <span>Include A/B Compare</span>
                </label>
              </div>
              <label className="template-hub-select">
                <span>License status</span>
                <select value={filters.license} onChange={(event) => update("license", event.target.value as TemplateFilters["license"])}>
                  <option value="all">All licenses</option>
                  <option value="standard">Standard</option>
                  <option value="conditional">Conditional</option>
                  <option value="non_commercial">Non-commercial license</option>
                  <option value="unknown">Unknown</option>
                </select>
              </label>
            </div>
          </aside>

          <div className="template-hub-main">
            <div className="template-hub-status-bar">
              <p className="template-browser-status" aria-live="polite">{status}</p>
              <p className="template-browser-advisory">License categories are advisory. VRAM labels are not minimum requirements.</p>
            </div>
            {filters.task !== "all" && subtaskCounts.items.length > 0 ? (
              <div className="template-hub-subtasks" role="group" aria-label="Subcategories">
                <button
                  type="button"
                  className={`template-hub-subtask-btn ${(filters.subtask || "all") === "all" ? "active" : ""}`}
                  aria-pressed={(filters.subtask || "all") === "all"}
                  onClick={() => update("subtask", "all")}
                >
                  <span>All</span>
                  <span className="template-hub-task-count">{subtaskCounts.total}</span>
                </button>
                {subtaskCounts.items.map((item) => (
                  <button
                    key={item.subtask}
                    type="button"
                    className={`template-hub-subtask-btn ${filters.subtask === item.subtask ? "active" : ""}`}
                    aria-pressed={filters.subtask === item.subtask}
                    onClick={() => update("subtask", item.subtask)}
                  >
                    <span>{item.label}</span>
                    <span className="template-hub-task-count">{item.count}</span>
                  </button>
                ))}
              </div>
            ) : null}
            <div ref={resultsRef} className="template-browser-results template-hub-grid" onKeyDown={handleResultsKeyDown}>
              {visible.map((group) => (
                <ModelCartridgeCard
                  key={group.backend}
                  group={group}
                  fit={gpuProfileInfo?.backend_fit?.[group.backend]}
                  onOpen={onOpen}
                />
              ))}
              {visible.length < groups.length ? (
                <button type="button" className="template-more template-more--grid" onClick={() => setVisibleCount((count) => count + pageSize)}>
                  Show more models ({groups.length - visible.length} remaining)
                </button>
              ) : null}
            </div>
          </div>
        </div>
      </section>
    );
  }

  return (
    <section
      className="template-browser template-browser--library drawer-card drawer-list-card"
      aria-label="Templates"
    >
      <div className="drawer-section-header"><h2>Templates</h2></div>
      <div className="template-browser-controls">
        <label className="template-browser-search">
          <span>Search templates</span>
          <input ref={searchRef} type="search" value={filters.query} onChange={(event) => update("query", event.target.value)}
            onKeyDown={(event) => {
              if (event.key !== "ArrowDown" || event.nativeEvent.isComposing) return;
              const first = resultsRef.current?.querySelector<HTMLButtonElement>(".template-choice");
              if (!first) return;
              event.preventDefault();
              first.focus();
            }} placeholder="Models, descriptions, upstreams…" />
        </label>
        <label>
          <span>Task</span>
          <select value={filters.task} onChange={(event) => update("task", event.target.value)}>
            <option value="all">All tasks</option>
            {tasks.map((task) => <option key={task} value={task}>{task === UNKNOWN_TASK ? "Task unavailable" : task}</option>)}
          </select>
        </label>
        <label>
          <span>License status</span>
          <select value={filters.license} onChange={(event) => update("license", event.target.value as TemplateFilters["license"])}>
            <option value="all">All license statuses</option>
            <option value="standard">Standard</option>
            <option value="conditional">Conditional</option>
            <option value="non_commercial">Non-commercial license</option>
            <option value="unknown">Unknown</option>
          </select>
        </label>
        <label>
          <span>Mode</span>
          <select value={filters.mode} onChange={(event) => update("mode", event.target.value as TemplateFilters["mode"])}>
            <option value="all">All modes</option>
            <option value="inference">Generate</option>
            <option value="training">Train</option>
          </select>
        </label>
        <div className="template-browser-flags">
          {effectiveGpuProfile ? (
            <label title="Filter models whose low-VRAM / inference requirements fit your active GPU profile">
              <input type="checkbox" checked={Boolean(filters.fitsGpu)} onChange={(event) => update("fitsGpu", event.target.checked)} />
              {gpuFitLabel}
            </label>
          ) : null}
          {gpuProfileInfo?.backend_fit ? (
            <label title="Show only models with recorded GPU smoke verification receipts">
              <input type="checkbox" checked={Boolean(filters.verifiedOnGpu)} onChange={(event) => update("verifiedOnGpu", event.target.checked)} />
              Verified on GPU
            </label>
          ) : null}
          <label><input type="checkbox" checked={filters.excludeNonCommercial} onChange={(event) => update("excludeNonCommercial", event.target.checked)} />Exclude non-commercial</label>
          <label><input type="checkbox" checked={filters.excludeGated} onChange={(event) => update("excludeGated", event.target.checked)} />Exclude gated</label>
          <label title="Show base vs LoRA / checkpoint A/B comparison workflows"><input type="checkbox" checked={Boolean(filters.includeCompare)} onChange={(event) => update("includeCompare", event.target.checked)} />Include A/B Compare</label>
        </div>
      </div>
      <p className="template-browser-advisory">License categories are advisory. VRAM labels are not minimum requirements.</p>
      <p className="template-browser-status" aria-live="polite">{status}</p>
      <div ref={resultsRef} className="template-browser-results" onKeyDown={handleResultsKeyDown}>
        {visible.map((group) => (
          <section className="template-model" role="group" aria-label={`${group.name} templates`} key={group.backend}>
            <h3>{group.name}</h3>
            <p className="template-model-description" title={group.summary?.task.label}>{group.summary?.task.label || "Task description unavailable."}</p>
            <div className="template-badges">
              {group.summary?.task.group ? <span className="template-badge">{group.summary.task.group}</span> : null}
              {group.summary?.task.subtask ? <span className="template-badge">{group.summary.task.subtask}</span> : null}
              <span className="template-badge" title={group.summary?.license_note}>{licenseLabel(group.summary?.license_status)}</span>
              {group.summary?.non_commercial ? <span className="template-badge">Non-commercial</span> : null}
              {group.summary?.gated ? <span className="template-badge">Gated</span> : null}
              <span className="template-badge" title="Measurements cover listed smoke cases only and are not minimum or full-training requirements.">VRAM: {group.summary?.vram_label || "Unknown"}</span>
              {gpuProfileInfo?.backend_fit?.[group.backend] && !gpuProfileInfo.backend_fit[group.backend].cpu_only ? (
                <span className={`template-badge ${gpuProfileInfo.backend_fit[group.backend].verified_on_gpu ? "template-badge--verified" : "template-badge--estimated"}`}>
                  {gpuProfileInfo.backend_fit[group.backend].verified_on_gpu ? "Verified on GPU" : "Unverified / Estimated"}
                </span>
              ) : null}
            </div>
            <WorkflowRows group={group} onOpen={onOpen} />
            <TechnicalDetails group={group} compact />
          </section>
        ))}
        {visible.length < groups.length ? (
          <button type="button" className="template-more" onClick={() => setVisibleCount((count) => count + pageSize)}>
            Show more models ({groups.length - visible.length} remaining)
          </button>
        ) : null}
      </div>
    </section>
  );
}
