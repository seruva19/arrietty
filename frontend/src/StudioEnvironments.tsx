import { useCallback, useEffect, useRef, useState } from "react";
import type { BackendSummary } from "./studio-types";
import { fetchJson } from "./studio-utils";

type WeightCheck = {
  config: string;
  path?: string;
  variant: string | null;
  missing: string[] | null;
  error: string | null;
};

type EnvironmentStatus = {
  install_status: "installed" | "invalid" | "missing";
  install_error: string | null;
  environment_bytes: number;
  disk_free_bytes: number;
  disk_total_bytes: number;
  hf_token_present: boolean;
  weight_checks: WeightCheck[];
};

type EnvironmentSummary = {
  disk_free_bytes: number;
  disk_total_bytes: number;
  hf_token_present: boolean;
  env_root: string;
  hf_cache_root: string;
  total_env_bytes: number;
  total_cache_bytes: number;
  environments: Array<{ name: string; bytes: number; path: string }>;
  weight_caches: Array<{ name: string; repo_id: string; bytes: number; path: string }>;
};

type HfTokenVerification = {
  present: boolean;
  valid: boolean;
  username: string | null;
  error: string | null;
  backend: string | null;
  repo_id: string | null;
  gated_access: "granted" | "denied" | "error" | null;
};

type WeightDownloadJob = {
  job_id: string;
  status: "running" | "completed" | "failed";
  backend: string;
  variant: string | null;
  config_path: string;
  progress_pct: number;
  message: string;
  error: string | null;
};

type CleanCacheResponse = {
  deleted: boolean;
  target_type: "env" | "hf_cache";
  target_name: string;
  freed_bytes: number;
};

type PendingCleanTarget = {
  targetType: "env" | "hf_cache";
  targetName: string;
  label: string;
  path: string;
  bytes: number;
};

type EnvironmentsTab = "backend" | "storage";

function gib(bytes: number) {
  return `${(bytes / 2 ** 30).toFixed(2)} GiB`;
}

export function StudioEnvironments({ backends }: { backends: Record<string, BackendSummary> }) {
  const [activeTab, setActiveTab] = useState<EnvironmentsTab>("backend");
  const [backend, setBackend] = useState("");
  const [status, setStatus] = useState<EnvironmentStatus | null>(null);
  const [error, setError] = useState("");
  const [preparing, setPreparing] = useState(false);
  const [revision, setRevision] = useState(0);

  const [hfCheck, setHfCheck] = useState<HfTokenVerification | null>(null);
  const [verifyingHf, setVerifyingHf] = useState(false);

  const [downloadJob, setDownloadJob] = useState<WeightDownloadJob | null>(null);
  const pollTimerRef = useRef<number | null>(null);
  const pollControllerRef = useRef<AbortController | null>(null);
  const pollGenRef = useRef(0);
  const hfGenRef = useRef(0);
  const unmountedRef = useRef(false);

  const [summary, setSummary] = useState<EnvironmentSummary | null>(null);
  const [summaryLoading, setSummaryLoading] = useState(false);
  const [summaryError, setSummaryError] = useState("");
  const [cleaningTarget, setCleaningTarget] = useState<string | null>(null);
  const [pendingClean, setPendingClean] = useState<PendingCleanTarget | null>(null);
  const [cleanNotice, setCleanNotice] = useState<string | null>(null);

  const endpoint = `/api/environments/${encodeURIComponent(backend)}`;

  const cancelDownloadPoll = useCallback(() => {
    pollGenRef.current += 1;
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
    if (pollControllerRef.current) {
      pollControllerRef.current.abort();
      pollControllerRef.current = null;
    }
  }, []);

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
      cancelDownloadPoll();
    };
  }, [cancelDownloadPoll]);

  useEffect(() => {
    if (!backend) return;
    const controller = new AbortController();
    void fetchJson<EnvironmentStatus>(endpoint, { signal: controller.signal }).then(
      (result) => { if (!controller.signal.aborted) setStatus(result); },
      (reason) => { if (!controller.signal.aborted) setError(String(reason)); },
    );
    return () => controller.abort();
  }, [backend, endpoint, revision]);

  const loadSummary = useCallback(async () => {
    setSummaryLoading(true);
    setSummaryError("");
    try {
      const result = await fetchJson<EnvironmentSummary>("/api/environments/summary");
      if (!unmountedRef.current) setSummary(result);
    } catch (reason) {
      if (!unmountedRef.current) setSummaryError(String(reason));
    } finally {
      if (!unmountedRef.current) setSummaryLoading(false);
    }
  }, []);

  function selectTab(next: EnvironmentsTab) {
    setActiveTab(next);
    if (next === "storage" && !summary && !summaryLoading) {
      void loadSummary();
    }
  }

  async function prepare() {
    setError("");
    setPreparing(true);
    try {
      await fetchJson(`${endpoint}/prepare`, { method: "POST" });
      setStatus(null);
      setRevision((value) => value + 1);
    } catch (reason) {
      setError(String(reason));
    } finally {
      setPreparing(false);
    }
  }

  async function verifyHfToken(targetBackend?: string) {
    const gen = ++hfGenRef.current;
    setVerifyingHf(true);
    setHfCheck(null);
    const query = targetBackend ? `?backend=${encodeURIComponent(targetBackend)}` : "";
    try {
      const result = await fetchJson<HfTokenVerification>(`/api/environments/hf-token/verify${query}`);
      if (!unmountedRef.current && hfGenRef.current === gen) setHfCheck(result);
    } catch (reason) {
      if (!unmountedRef.current && hfGenRef.current === gen) {
        setHfCheck({
          present: false,
          valid: false,
          username: null,
          error: String(reason),
          backend: targetBackend ?? null,
          repo_id: null,
          gated_access: null,
        });
      }
    } finally {
      if (!unmountedRef.current && hfGenRef.current === gen) setVerifyingHf(false);
    }
  }

  const pollDownload = useCallback((jobId: string, generation: number) => {
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
    pollTimerRef.current = window.setTimeout(async () => {
      pollTimerRef.current = null;
      if (unmountedRef.current || pollGenRef.current !== generation) return;
      const controller = new AbortController();
      pollControllerRef.current = controller;
      try {
        const next = await fetchJson<WeightDownloadJob>(
          `/api/environments/weights/download/${encodeURIComponent(jobId)}`,
          { signal: controller.signal },
        );
        if (unmountedRef.current || pollGenRef.current !== generation || controller.signal.aborted) return;
        setDownloadJob(next);
        if (next.status === "running") {
          pollDownload(jobId, generation);
        } else if (next.status === "completed") {
          setRevision((value) => value + 1);
        }
      } catch (reason) {
        if (unmountedRef.current || pollGenRef.current !== generation || controller.signal.aborted) return;
        const message = String(reason);
        setError(message);
        setDownloadJob((prev) => (prev && prev.job_id === jobId
          ? { ...prev, status: "failed", message: "Download status check failed.", error: message }
          : prev));
      } finally {
        if (pollControllerRef.current === controller) {
          pollControllerRef.current = null;
        }
      }
    }, 500);
  }, []);

  async function startWeightDownload(targetBackend: string, configPath?: string) {
    cancelDownloadPoll();
    const generation = pollGenRef.current;
    setError("");
    try {
      const body = configPath ? { backend: targetBackend, config_path: configPath } : { backend: targetBackend };
      const job = await fetchJson<WeightDownloadJob>("/api/environments/weights/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (unmountedRef.current || pollGenRef.current !== generation) return;
      setDownloadJob(job);
      if (job.status === "running") {
        pollDownload(job.job_id, generation);
      } else if (job.status === "completed") {
        setRevision((value) => value + 1);
      }
    } catch (reason) {
      if (!unmountedRef.current && pollGenRef.current === generation) setError(String(reason));
    }
  }

  async function cleanCacheTarget(targetType: "env" | "hf_cache", targetName: string) {
    const key = `${targetType}:${targetName}`;
    setPendingClean(null);
    setCleaningTarget(key);
    setSummaryError("");
    setCleanNotice(null);
    try {
      const result = await fetchJson<CleanCacheResponse>("/api/environments/cache/clean", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target_type: targetType, target_name: targetName }),
      });
      if (unmountedRef.current) return;
      setCleanNotice(`Freed ${gib(result.freed_bytes)} from ${result.target_name}.`);
      await loadSummary();
    } catch (reason) {
      if (!unmountedRef.current) setSummaryError(String(reason));
    } finally {
      if (!unmountedRef.current) setCleaningTarget(null);
    }
  }

  const missingCheck = status?.weight_checks.find((check) => check.missing && check.missing.length > 0) ?? null;

  return (
    <details className="studio-environments">
      <summary>Environments &amp; Assets</summary>
      <section aria-label="Environments & Assets">
        <div className="studio-env-tabs" role="tablist" aria-label="Environment tools">
          <button
            type="button"
            role="tab"
            className={`studio-env-tab ${activeTab === "backend" ? "active" : ""}`}
            aria-selected={activeTab === "backend"}
            onClick={() => selectTab("backend")}
          >
            Per-Backend
          </button>
          <button
            type="button"
            role="tab"
            className={`studio-env-tab ${activeTab === "storage" ? "active" : ""}`}
            aria-selected={activeTab === "storage"}
            onClick={() => selectTab("storage")}
          >
            Storage &amp; Cache
          </button>
        </div>

        {activeTab === "backend" ? (
          <div className="studio-env-pane">
            <label>
              Backend
              <select value={backend} disabled={preparing} onChange={(event) => {
                cancelDownloadPoll();
                hfGenRef.current += 1;
                setVerifyingHf(false);
                setStatus(null);
                setError("");
                setHfCheck(null);
                setDownloadJob(null);
                setBackend(event.target.value);
              }}>
                <option value="">Choose backend</option>
                {Object.entries(backends).map(([id, summaryItem]) => (
                  <option key={id} value={id}>{summaryItem.display_name}</option>
                ))}
              </select>
            </label>
            {error ? <p role="alert">{error}</p> : null}
            {backend && !status && !error ? <p role="status">Checking environment and assets…</p> : null}
            {status ? (
              <>
                <dl>
                  <dt>uv environment</dt><dd>{status.install_status}{status.install_error ? ` · ${status.install_error}` : ""}</dd>
                  <dt>Environment size</dt><dd>{gib(status.environment_bytes)}</dd>
                  <dt>Disk space</dt><dd>{gib(status.disk_free_bytes)} free of {gib(status.disk_total_bytes)}</dd>
                  <dt>Hugging Face token</dt><dd>{status.hf_token_present ? "Present" : "Missing"}{backends[backend]?.gated ? " · gated model" : ""}</dd>
                  <dt>Local weights</dt><dd>
                    {status.weight_checks.length ? (
                      <ul>{status.weight_checks.map((check, index) => (
                        <li key={index}>
                          {check.variant ? `${check.variant} · ` : ""}{check.config} · {check.error ? `Check failed: ${check.error}`
                            : check.missing?.length ? `Missing ${check.missing.join(", ")}` : "Ready for this config"}
                        </li>
                      ))}</ul>
                    ) : "No local weight configuration found"}
                  </dd>
                </dl>
                <div className="studio-env-actions">
                  <button type="button" className="drawer-btn" disabled={preparing || status.install_status === "installed"}
                    onClick={() => void prepare()}>{preparing ? "Preparing…" : "Prepare"}</button>
                  <button
                    type="button"
                    className="drawer-btn"
                    disabled={verifyingHf}
                    onClick={() => void verifyHfToken(backend)}
                  >
                    {verifyingHf ? "Verifying HF…" : "Verify HF token"}
                  </button>
                  {missingCheck ? (
                    <button
                      type="button"
                      className="drawer-btn"
                      disabled={downloadJob?.status === "running"}
                      onClick={() => void startWeightDownload(backend, missingCheck.path)}
                    >
                      {downloadJob?.status === "running"
                        ? `Downloading (${downloadJob.progress_pct}%)…`
                        : "Download weights"}
                    </button>
                  ) : null}
                </div>
                {hfCheck ? (
                  <p className="studio-env-status-note" role="status">
                    {hfCheck.valid
                      ? `HF token valid (${hfCheck.username ?? "authenticated"})${hfCheck.repo_id ? ` · ${hfCheck.repo_id}: ${hfCheck.gated_access ?? "checked"}` : ""}`
                      : hfCheck.error ?? "HF token invalid or missing."}
                  </p>
                ) : null}
                {downloadJob ? (
                  <p className="studio-env-status-note" role={downloadJob.status === "failed" ? "alert" : "status"}>
                    {downloadJob.message} ({downloadJob.progress_pct}%)
                    {downloadJob.error ? ` · ${downloadJob.error}` : ""}
                  </p>
                ) : null}
              </>
            ) : null}
          </div>
        ) : (
          <div className="studio-env-pane studio-env-storage">
            <div className="studio-env-actions">
              <button
                type="button"
                className="drawer-btn"
                disabled={summaryLoading}
                onClick={() => void loadSummary()}
              >
                {summaryLoading ? "Scanning…" : "Refresh storage"}
              </button>
              <button
                type="button"
                className="drawer-btn"
                disabled={verifyingHf}
                onClick={() => void verifyHfToken()}
              >
                {verifyingHf ? "Verifying HF…" : "Verify HF token"}
              </button>
            </div>
            {cleanNotice ? <p className="studio-env-status-note" role="status">{cleanNotice}</p> : null}
            {pendingClean ? (
              <div className="studio-env-confirm" role="alertdialog" aria-label="Confirm cache removal">
                <p>
                  <strong>
                    {pendingClean.targetType === "hf_cache"
                      ? `Delete Hugging Face cache ${pendingClean.label}?`
                      : `Remove uv environment ${pendingClean.label}?`}
                  </strong>
                </p>
                <p className="studio-env-confirm-meta">
                  Path: <code>{pendingClean.path}</code> · Size: <strong>{gib(pendingClean.bytes)}</strong> ({pendingClean.bytes.toLocaleString()} bytes)
                </p>
                {pendingClean.targetType === "hf_cache" ? (
                  <p className="studio-env-confirm-warning">
                    Warning: <code>models--*</code> resides in the shared Hugging Face cache and may also be used by other backends or external tools. Weights will need to be re-downloaded if removed.
                  </p>
                ) : null}
                <div className="studio-env-actions">
                  <button
                    type="button"
                    className="drawer-btn studio-env-clean-btn"
                    onClick={() => void cleanCacheTarget(pendingClean.targetType, pendingClean.targetName)}
                  >
                    Confirm delete
                  </button>
                  <button
                    type="button"
                    className="drawer-btn"
                    onClick={() => setPendingClean(null)}
                  >
                    Cancel
                  </button>
                </div>
              </div>
            ) : null}
            {hfCheck ? (
              <p className="studio-env-status-note" role="status">
                {hfCheck.valid
                  ? `HF token valid (${hfCheck.username ?? "authenticated"})`
                  : hfCheck.error ?? "HF token invalid or missing."}
              </p>
            ) : null}
            {summaryError ? <p role="alert">{summaryError}</p> : null}
            {summaryLoading && !summary ? <p role="status">Scanning installed environments and weight caches…</p> : null}
            {summary ? (
              <>
                <dl className="studio-env-summary-grid">
                  <dt>Disk free</dt><dd>{gib(summary.disk_free_bytes)} of {gib(summary.disk_total_bytes)}</dd>
                  <dt>uv environments</dt><dd>{summary.environments.length} · {gib(summary.total_env_bytes)}</dd>
                  <dt>HF weight cache</dt><dd>{summary.weight_caches.length} · {gib(summary.total_cache_bytes)}</dd>
                  <dt>HF token</dt><dd>{summary.hf_token_present ? "Configured" : "Not configured"}</dd>
                </dl>

                <div className="studio-env-cache-group">
                  <h4>Installed uv environments</h4>
                  {summary.environments.length ? (
                    <ul className="studio-env-cache-list">
                      {summary.environments.map((env) => {
                        const busy = cleaningTarget === `env:${env.name}`;
                        return (
                          <li key={env.name}>
                            <span className="studio-env-cache-name" title={env.path}>{env.name}</span>
                            <span className="studio-env-cache-size">{gib(env.bytes)}</span>
                            <button
                              type="button"
                              className="drawer-btn studio-env-clean-btn"
                              disabled={Boolean(cleaningTarget)}
                              onClick={() => setPendingClean({
                                targetType: "env",
                                targetName: env.name,
                                label: env.name,
                                path: env.path,
                                bytes: env.bytes,
                              })}
                            >
                              {busy ? "Removing…" : "Remove"}
                            </button>
                          </li>
                        );
                      })}
                    </ul>
                  ) : <p className="studio-env-empty">No isolated uv environments installed yet.</p>}
                </div>

                <div className="studio-env-cache-group">
                  <h4>Hugging Face weight caches</h4>
                  {summary.weight_caches.length ? (
                    <ul className="studio-env-cache-list">
                      {summary.weight_caches.map((cache) => {
                        const busy = cleaningTarget === `hf_cache:${cache.name}`;
                        return (
                          <li key={cache.name}>
                            <span className="studio-env-cache-name" title={cache.path}>{cache.repo_id}</span>
                            <span className="studio-env-cache-size">{gib(cache.bytes)}</span>
                            <button
                              type="button"
                              className="drawer-btn studio-env-clean-btn"
                              disabled={Boolean(cleaningTarget)}
                              onClick={() => setPendingClean({
                                targetType: "hf_cache",
                                targetName: cache.name,
                                label: cache.repo_id,
                                path: cache.path,
                                bytes: cache.bytes,
                              })}
                            >
                              {busy ? "Cleaning…" : "Clean"}
                            </button>
                          </li>
                        );
                      })}
                    </ul>
                  ) : <p className="studio-env-empty">No Hugging Face model caches found.</p>}
                </div>
              </>
            ) : null}
          </div>
        )}
      </section>
    </details>
  );
}
