import { useEffect, useRef, useState } from "react";
import type { CatalogNodeType, GraphSpec } from "./studio-types";

export type PreflightStatus =
  | "ready"
  | "needs_prepare"
  | "needs_hf_token"
  | "needs_manual_weights"
  | "graph_error";

export type PreflightCheckItem = {
  id: string;
  label: string;
  state: "ready" | "warning" | "error";
  detail: string;
};

export type PreflightActionItem = {
  kind: string;
  backend_id?: string;
  summary: string;
  commit_sha?: string;
  repo_url?: string;
};

export type StudioPreflightReport = {
  backend_id: string;
  display_name: string;
  status: PreflightStatus;
  plan_digest: string;
  vram_gb: number | null;
  checks: PreflightCheckItem[];
  actions: PreflightActionItem[];
  upstream?: {
    repo_url: string;
    commit_sha: string;
    spdx_license: string;
    isolation_policy: string;
    vendor_present: boolean;
  } | null;
  weights?: {
    supply_mode: string;
    gated: boolean;
    manual_weights: boolean;
    hf_token_present: boolean;
  };
};

type PreflightPopoverProps = {
  graph: GraphSpec;
  nodeTypeMap?: ReadonlyMap<string, CatalogNodeType>;
  vramGb?: number | null;
  onPrepared?: () => void;
};

const STATUS_META: Record<PreflightStatus, { label: string; tone: "ready" | "warning" | "error" }> = {
  ready: { label: "Ready", tone: "ready" },
  needs_prepare: { label: "Needs prepare", tone: "warning" },
  needs_hf_token: { label: "Needs HF token", tone: "warning" },
  needs_manual_weights: { label: "Manual weights", tone: "error" },
  graph_error: { label: "Graph error", tone: "error" },
};

function inferGraphBackend(graph: GraphSpec, nodeTypeMap?: ReadonlyMap<string, CatalogNodeType>): string | null {
  for (const node of graph.nodes) {
    const mapped = nodeTypeMap?.get(node.type)?.backend;
    if (mapped) return mapped;
    const paramBackend = node.params?.backend ?? node.params?.model_backend;
    if (typeof paramBackend === "string" && paramBackend.trim()) return paramBackend.trim();
  }
  return null;
}

export function PreflightPopover({ graph, nodeTypeMap, vramGb = null, onPrepared }: PreflightPopoverProps) {
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [report, setReport] = useState<StudioPreflightReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [confirmed, setConfirmed] = useState(false);
  const [hfToken, setHfToken] = useState("");
  const [preparing, setPreparing] = useState(false);
  const [prepareResult, setPrepareResult] = useState<string | null>(null);
  const rootRef = useRef<HTMLDivElement | null>(null);
  const requestIdRef = useRef(0);

  const backendId = inferGraphBackend(graph, nodeTypeMap);
  const graphSignature = JSON.stringify(graph);

  const runPreflight = async () => {
    if (!backendId && graph.nodes.length === 0) {
      setLoading(false);
      setError(null);
      setReport(null);
      return;
    }
    const reqId = ++requestIdRef.current;
    setLoading(true);
    setError(null);
    setPrepareResult(null);
    setConfirmed(false);
    try {
      const response = await fetch("/api/studio/preflight", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          backend_id: backendId ?? undefined,
          graph,
          vram_gb: vramGb,
        }),
      });
      const data = await response.json();
      if (reqId !== requestIdRef.current) return;
      if (!response.ok) {
        setError(data?.error?.message || data?.message || `Preflight failed (${response.status})`);
        setReport(null);
      } else {
        setReport(data as StudioPreflightReport);
        setConfirmed(false);
      }
    } catch (err) {
      if (reqId !== requestIdRef.current) return;
      setError(err instanceof Error ? err.message : "Could not reach preflight endpoint.");
    } finally {
      if (reqId === requestIdRef.current) {
        setLoading(false);
      }
    }
  };

  useEffect(() => {
    requestIdRef.current += 1;
    setReport(null);
    setConfirmed(false);
    setPrepareResult(null);
    setError(null);
    setHfToken("");
  }, [backendId, graphSignature, vramGb]);

  useEffect(() => {
    if (!open) {
      setHfToken("");
      setConfirmed(false);
      return;
    }
    void runPreflight();
  }, [open, backendId, graphSignature, vramGb]);

  useEffect(() => {
    if (!open) return;
    const handlePointerDown = (event: PointerEvent) => {
      if (rootRef.current && !rootRef.current.contains(event.target as Node)) {
        setOpen(false);
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    window.addEventListener("pointerdown", handlePointerDown);
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("pointerdown", handlePointerDown);
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [open]);

  const runPrepare = async (dryRun: boolean) => {
    if (!report || loading) return;
    setPreparing(true);
    setError(null);
    setPrepareResult(null);
    const allowHfToken = report.status === "needs_hf_token" || Boolean(report.weights?.gated);
    try {
      const response = await fetch("/api/studio/prepare-and-run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          backend_id: report.backend_id,
          graph,
          vram_gb: vramGb,
          plan_digest: report.plan_digest,
          confirmed,
          dry_run: dryRun,
          hf_token: allowHfToken && hfToken.trim() ? hfToken.trim() : undefined,
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        setError(data?.error?.message || data?.message || `Prepare failed (${response.status})`);
      } else {
        const stepsCount = Array.isArray(data.steps) ? data.steps.length : 0;
        setPrepareResult(
          dryRun
            ? `Dry-run verified (${stepsCount} planned step${stepsCount === 1 ? "" : "s"}, zero mutations).`
            : `Prepared cleanly (${stepsCount} step${stepsCount === 1 ? "" : "s"} completed).`,
        );
        setHfToken("");
        if (!dryRun) {
          onPrepared?.();
          await runPreflight();
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Preparation request failed.");
    } finally {
      setPreparing(false);
    }
  };

  const statusMeta = report ? STATUS_META[report.status] : null;
  const chipTone = statusMeta?.tone ?? "idle";

  return (
    <div className="preflight-anchor" ref={rootRef}>
      <button
        type="button"
        className={`topbar-btn topbar-btn--preflight preflight-chip--${chipTone}`}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-label="Run preflight check"
        title="Inspect environment, pinned upstream, weights, license, and VRAM before running"
        onClick={() => setOpen((prev) => !prev)}
      >
        <span className={`preflight-chip-dot preflight-chip-dot--${chipTone}`} aria-hidden="true" />
        <span className="topbar-btn-label">{statusMeta ? statusMeta.label : "Preflight"}</span>
      </button>

      {open ? (
        <div className="preflight-popover" role="dialog" aria-label="Studio Run Preflight">
          <div className="preflight-popover-head">
            <div>
              <div className="preflight-popover-title">
                Run Preflight{report ? ` · ${report.display_name}` : ""}
              </div>
              {report ? (
                <div className="preflight-popover-digest" title={`Plan digest ${report.plan_digest}`}>
                  Plan #{report.plan_digest.slice(0, 10)}
                </div>
              ) : null}
            </div>
            <div className="preflight-popover-head-actions">
              <button
                type="button"
                className="preflight-mini-btn"
                disabled={loading}
                onClick={() => void runPreflight()}
              >
                {loading ? "Checking…" : "Refresh"}
              </button>
              <button
                type="button"
                className="preflight-mini-btn"
                aria-label="Close preflight"
                onClick={() => setOpen(false)}
              >
                Close
              </button>
            </div>
          </div>

          {error ? (
            <div className="preflight-alert preflight-alert--error" role="alert">
              {error}
            </div>
          ) : null}
          {prepareResult ? (
            <div className="preflight-alert preflight-alert--ok" role="status">
              {prepareResult}
            </div>
          ) : null}

          {loading && !report ? (
            <div className="preflight-empty">Evaluating environment, upstream pin, weights, and VRAM…</div>
          ) : report ? (
            <>
              <ul className="preflight-check-list">
                {report.checks.map((item) => (
                  <li key={item.id} className={`preflight-check-row preflight-check-row--${item.state}`}>
                    <span className="preflight-check-label">{item.label}</span>
                    <span className="preflight-check-detail">{item.detail}</span>
                  </li>
                ))}
              </ul>

              {report.actions.length > 0 ? (
                <div className="preflight-actions-box">
                  <div className="preflight-section-label">Planned actions ({report.actions.length})</div>
                  <ul className="preflight-action-list">
                    {report.actions.map((action, idx) => (
                      <li key={`${action.kind}-${idx}`}>{action.summary}</li>
                    ))}
                  </ul>

                  {report.status === "needs_hf_token" || report.weights?.gated ? (
                    <label className="preflight-token-field">
                      <span>Ephemeral HF Token (memory-only, never stored)</span>
                      <input
                        type="password"
                        autoComplete="off"
                        placeholder="hf_..."
                        value={hfToken}
                        onChange={(event) => setHfToken(event.target.value)}
                      />
                    </label>
                  ) : null}

                  <label className="preflight-confirm-row">
                    <input
                      type="checkbox"
                      checked={confirmed}
                      onChange={(event) => setConfirmed(event.target.checked)}
                    />
                    <span>I confirm executing this pinned preparation plan</span>
                  </label>

                  <div className="preflight-footer-btns">
                    <button
                      type="button"
                      className="preflight-btn"
                      disabled={!confirmed || preparing || loading}
                      onClick={() => void runPrepare(true)}
                    >
                      Dry-Run Plan
                    </button>
                    <button
                      type="button"
                      className="preflight-btn preflight-btn--primary"
                      disabled={!confirmed || preparing || loading || report.status === "graph_error" || report.status === "needs_manual_weights"}
                      onClick={() => void runPrepare(false)}
                    >
                      {preparing ? "Preparing…" : "Prepare & Ready"}
                    </button>
                  </div>
                </div>
              ) : null}
            </>
          ) : (
            <div className="preflight-empty">Add a model or trainer node to evaluate run preflight.</div>
          )}
        </div>
      ) : null}
    </div>
  );
}
