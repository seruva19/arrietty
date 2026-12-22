/**
 * Honest Arrange right-side AI Generation, Stem/MIDI Extraction, Active Job Polling,
 * and Master Bounce / DAW Export panel.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import type { DawClip, DawProjectDocument, DawTrack } from "./dawProjectState";

export type AcestepAiAction = "repaint" | "cover" | "extend" | "lego_add" | "lego_extract";
export type AcestepVariantChoice = "turbo" | "base";
export type SourceModeChoice = "clip" | "master";

export interface BounceSummary {
  output_path: string;
  format: string;
  sample_rate_hz: number;
  duration_sec: number;
  integrated_lufs: number | null;
  true_peak_dbtp: number | null;
  clipped: boolean;
  tail_truncated: boolean;
  preview_url?: string;
}

interface DawJobLogEntry {
  level?: string;
  message?: string;
}

export interface DawJobSnapshot {
  job_id: string;
  run_id: string;
  slug: string;
  action: string;
  backend: string;
  variant: string;
  status: "queued" | "running" | "applying" | "succeeded" | "failed" | "cancelled";
  expected_stems?: string[];
  error?: string | null;
  logs?: DawJobLogEntry[];
  document?: DawProjectDocument;
}

interface ArrangeAiPanelProps {
  doc: DawProjectDocument;
  dirty: boolean;
  hidden?: boolean;
  selectedTrack: DawTrack | null;
  selectedClip: DawClip | null;
  regionStartSec: number | null;
  regionEndSec: number | null;
  onSetRegion: (startSec: number, endSec: number) => void;
  persistProject: (doc: DawProjectDocument) => Promise<DawProjectDocument | null>;
  onMergeServerDoc: (doc: DawProjectDocument) => void;
  onStatusMessage: (msg: string) => void;
  onClose: () => void;
}

const BASE_ONLY_ACTIONS = new Set<AcestepAiAction>(["extend", "lego_add", "lego_extract"]);
const ACTIVE_JOB_STATUSES = new Set<DawJobSnapshot["status"]>(["queued", "running", "applying"]);

function formatErrorResponse(status: number, data: Record<string, unknown>): string {
  const msg = typeof data.message === "string" ? data.message : typeof data.detail === "string" ? data.detail : "";
  const hint = typeof data.hint === "string" && data.hint ? ` (${data.hint})` : "";
  return msg ? `${msg}${hint}` : `Request failed (${status}).`;
}

export function ArrangeAiPanel({
  doc,
  dirty,
  hidden = false,
  selectedTrack,
  selectedClip,
  regionStartSec,
  regionEndSec,
  onSetRegion,
  persistProject,
  onMergeServerDoc,
  onStatusMessage,
  onClose,
}: ArrangeAiPanelProps) {
  const [aiAction, setAiAction] = useState<AcestepAiAction>("repaint");
  const [acestepVariant, setAcestepVariant] = useState<AcestepVariantChoice>("turbo");
  const [sourceMode, setSourceMode] = useState<SourceModeChoice>("clip");
  const [regionStartInput, setRegionStartInput] = useState("0");
  const [regionEndInput, setRegionEndInput] = useState("4");
  const [aiPrompt, setAiPrompt] = useState("");
  const [aiInstruction, setAiInstruction] = useState("");
  const [aiLora, setAiLora] = useState("");

  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<DawJobSnapshot | null>(null);
  const [pendingServerDoc, setPendingServerDoc] = useState<DawProjectDocument | null>(null);
  const [jobError, setJobError] = useState<string | null>(null);

  const [bounceFormat, setBounceFormat] = useState<"wav" | "flac">("wav");
  const [lastBounce, setLastBounce] = useState<BounceSummary | null>(null);
  const [exportNotes, setExportNotes] = useState<string[]>([]);

  const dirtyRef = useRef(dirty);
  dirtyRef.current = dirty;

  const activeJobRef = useRef<DawJobSnapshot | null>(activeJob);
  activeJobRef.current = activeJob;

  const slugRef = useRef(doc.slug);
  const projectGenRef = useRef(0);
  const pollTokenRef = useRef(0);
  const pollTimerRef = useRef<number | null>(null);

  const clearPollTimer = useCallback(() => {
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  // Reset active job polling & stale conflict banner on project switch
  useEffect(() => {
    if (slugRef.current !== doc.slug) {
      slugRef.current = doc.slug;
      projectGenRef.current += 1;
      pollTokenRef.current += 1;
      clearPollTimer();
      setActiveJob(null);
      setPendingServerDoc(null);
      setJobError(null);
      setLastBounce(null);
      setExportNotes([]);
    }
  }, [doc.slug, clearPollTimer]);

  useEffect(() => {
    if (regionStartSec !== null && Number.isFinite(regionStartSec)) {
      setRegionStartInput(regionStartSec.toFixed(2));
    }
    if (regionEndSec !== null && Number.isFinite(regionEndSec)) {
      setRegionEndInput(regionEndSec.toFixed(2));
    }
  }, [regionStartSec, regionEndSec]);

  useEffect(() => () => {
    pollTokenRef.current += 1;
    clearPollTimer();
  }, [clearPollTimer]);

  const schedulePoll = useCallback(
    (slug: string, jobId: string, token: number, attempt = 0) => {
      clearPollTimer();
      const delayMs = attempt === 0 ? 650 : Math.min(4000, 650 * (attempt + 1));
      pollTimerRef.current = window.setTimeout(async () => {
        if (pollTokenRef.current !== token || slugRef.current !== slug) return;
        try {
          const resp = await fetch(
            `/api/daw/projects/${encodeURIComponent(slug)}/jobs/${encodeURIComponent(jobId)}`,
          );
          if (pollTokenRef.current !== token || slugRef.current !== slug) return;
          if (!resp.ok) {
            const transient = resp.status >= 500 || resp.status === 429 || resp.status === 408;
            if (transient && attempt < 8) {
              setJobError(`Temporary server error (${resp.status}); retrying status check...`);
              schedulePoll(slug, jobId, token, attempt + 1);
              return;
            }
            setActiveJob(null);
            setJobError(`Job status check failed (${resp.status}).`);
            return;
          }
          const snap = (await resp.json()) as DawJobSnapshot;
          if (pollTokenRef.current !== token || slugRef.current !== slug) return;
          setActiveJob(snap);

          if (ACTIVE_JOB_STATUSES.has(snap.status)) {
            if (attempt > 0) setJobError(null);
            schedulePoll(slug, jobId, token, 0);
            return;
          }

          if (snap.status === "succeeded") {
            setJobError(null);
            if (snap.document) {
              if (dirtyRef.current) {
                setPendingServerDoc(snap.document);
                onStatusMessage(`Job ${snap.action} finished; confirm applying result over local edits.`);
              } else {
                onMergeServerDoc(snap.document);
                onStatusMessage(`Applied ${snap.action} (${snap.backend}) result to Arrange.`);
              }
            } else {
              onStatusMessage(`Job ${snap.action} succeeded.`);
            }
          } else if (snap.status === "failed") {
            const detail = snap.error || "Job failed on server.";
            setJobError(detail);
            onStatusMessage(`Job ${snap.action} failed: ${detail}`);
          } else if (snap.status === "cancelled") {
            onStatusMessage(`Job ${snap.action} cancelled.`);
          }
        } catch (err) {
          if (pollTokenRef.current !== token || slugRef.current !== slug) return;
          const msg = err instanceof Error ? err.message : String(err);
          if (attempt < 8) {
            setJobError(`Transient network error (${msg}); retrying...`);
            schedulePoll(slug, jobId, token, attempt + 1);
            return;
          }
          setActiveJob(null);
          setJobError(msg);
        }
      }, delayMs);
    },
    [clearPollTimer, onMergeServerDoc, onStatusMessage],
  );

  const startTrackingJob = useCallback(
    (job: DawJobSnapshot, expectedGen: number, expectedSlug: string): boolean => {
      if (expectedGen !== projectGenRef.current || slugRef.current !== expectedSlug || job.slug !== expectedSlug) {
        return false;
      }
      pollTokenRef.current += 1;
      const token = pollTokenRef.current;
      setJobError(null);
      setPendingServerDoc(null);
      setActiveJob(job);
      if (ACTIVE_JOB_STATUSES.has(job.status)) {
        schedulePoll(job.slug, job.job_id, token, 0);
      }
      return true;
    },
    [schedulePoll],
  );

  const handleActionChange = (nextAction: AcestepAiAction) => {
    setAiAction(nextAction);
    if (BASE_ONLY_ACTIONS.has(nextAction) && acestepVariant === "turbo") {
      setAcestepVariant("base");
    }
  };

  const handleVariantChange = (nextVariant: AcestepVariantChoice) => {
    setAcestepVariant(nextVariant);
    if (nextVariant === "turbo" && BASE_ONLY_ACTIONS.has(aiAction)) {
      setAiAction("repaint");
    }
  };

  const resolveSourcePayload = () => {
    if (sourceMode === "clip" && selectedTrack && selectedClip) {
      return {
        source_mode: "clip" as const,
        track_id: selectedTrack.id,
        clip_id: selectedClip.id,
      };
    }
    return {
      source_mode: sourceMode,
      track_id: selectedTrack?.id ?? null,
      clip_id: selectedClip?.id ?? null,
    };
  };

  const handleRunAiAction = async () => {
    if (sourceMode === "clip" && (!selectedTrack || !selectedClip || selectedTrack.kind !== "audio")) {
      onStatusMessage("Select an audio track and clip, or switch Source to Master Mix.");
      return;
    }
    const startSec = Number(regionStartInput) || 0;
    const endSec = Number(regionEndInput) || startSec + 4;
    if (aiAction !== "cover") {
      onSetRegion(startSec, endSec);
    }
    const reqGen = projectGenRef.current;
    const reqSlug = doc.slug;
    setBusyAction("ai-action");
    setJobError(null);
    try {
      const saved = await persistProject(doc);
      if (!saved || reqGen !== projectGenRef.current || slugRef.current !== reqSlug) return;
      const src = resolveSourcePayload();
      const resp = await fetch(`/api/daw/projects/${encodeURIComponent(saved.slug)}/ai-action`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...src,
          action: aiAction,
          start_sec: startSec,
          end_sec: aiAction === "cover" ? Math.max(startSec, endSec) : endSec,
          backend_id: "acestep",
          model_variant: acestepVariant,
          prompt: aiPrompt,
          instruction: aiInstruction,
          lora: aiLora.trim() || null,
        }),
      });
      if (reqGen !== projectGenRef.current || slugRef.current !== saved.slug) return;
      const data = (await resp.json()) as Record<string, unknown>;
      if (resp.status === 202 && typeof data.job_id === "string") {
        if (startTrackingJob(data as unknown as DawJobSnapshot, reqGen, saved.slug)) {
          onStatusMessage(`Started ACE-Step 1.5 (${acestepVariant}) ${aiAction} job.`);
        }
      } else {
        const msg = formatErrorResponse(resp.status, data);
        setJobError(msg);
        onStatusMessage(`AI action rejected: ${msg}`);
      }
    } catch (err) {
      if (reqGen !== projectGenRef.current || slugRef.current !== reqSlug) return;
      const msg = err instanceof Error ? err.message : String(err);
      setJobError(msg);
      onStatusMessage(`AI action failed: ${msg}`);
    } finally {
      setBusyAction(null);
    }
  };

  const handleExplodeStems = async (backend: "bs_roformer" | "deformer") => {
    const reqGen = projectGenRef.current;
    const reqSlug = doc.slug;
    setBusyAction("explode-stems");
    setJobError(null);
    try {
      const saved = await persistProject(doc);
      if (!saved || reqGen !== projectGenRef.current || slugRef.current !== reqSlug) return;
      const src = resolveSourcePayload();
      const resp = await fetch(`/api/daw/projects/${encodeURIComponent(saved.slug)}/explode-stems`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...src,
          backend,
          variant: backend === "bs_roformer" ? "bs_roformer_sw" : "deformer_12stem",
        }),
      });
      if (reqGen !== projectGenRef.current || slugRef.current !== saved.slug) return;
      const data = (await resp.json()) as Record<string, unknown>;
      if (resp.status === 202 && typeof data.job_id === "string") {
        if (startTrackingJob(data as unknown as DawJobSnapshot, reqGen, saved.slug)) {
          onStatusMessage(`Started ${backend === "bs_roformer" ? "BS-RoFormer SW (6-stem)" : "DeFormer (12-stem)"} job.`);
        }
      } else {
        const msg = formatErrorResponse(resp.status, data);
        setJobError(msg);
        onStatusMessage(`Explode stems error: ${msg}`);
      }
    } catch (err) {
      if (reqGen !== projectGenRef.current || slugRef.current !== reqSlug) return;
      const msg = err instanceof Error ? err.message : String(err);
      setJobError(msg);
      onStatusMessage(`Explode stems failed: ${msg}`);
    } finally {
      setBusyAction(null);
    }
  };

  const handleExtractMidi = async (backend: "basic_pitch" | "yourmt3_plus") => {
    const reqGen = projectGenRef.current;
    const reqSlug = doc.slug;
    setBusyAction("extract-midi");
    setJobError(null);
    try {
      const saved = await persistProject(doc);
      if (!saved || reqGen !== projectGenRef.current || slugRef.current !== reqSlug) return;
      const src = resolveSourcePayload();
      const resp = await fetch(`/api/daw/projects/${encodeURIComponent(saved.slug)}/extract-midi`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...src, backend }),
      });
      if (reqGen !== projectGenRef.current || slugRef.current !== saved.slug) return;
      const data = (await resp.json()) as Record<string, unknown>;
      if (resp.status === 202 && typeof data.job_id === "string") {
        if (startTrackingJob(data as unknown as DawJobSnapshot, reqGen, saved.slug)) {
          onStatusMessage(`Started MIDI extraction (${backend}).`);
        }
      } else {
        const msg = formatErrorResponse(resp.status, data);
        setJobError(msg);
        onStatusMessage(`Extract MIDI error: ${msg}`);
      }
    } catch (err) {
      if (reqGen !== projectGenRef.current || slugRef.current !== reqSlug) return;
      const msg = err instanceof Error ? err.message : String(err);
      setJobError(msg);
      onStatusMessage(`Extract MIDI failed: ${msg}`);
    } finally {
      setBusyAction(null);
    }
  };

  const handleCancelJob = async () => {
    if (!activeJob) return;
    const cancelSlug = activeJob.slug;
    const cancelJobId = activeJob.job_id;
    const cancelGen = projectGenRef.current;
    const cancelToken = pollTokenRef.current;
    try {
      const resp = await fetch(
        `/api/daw/projects/${encodeURIComponent(cancelSlug)}/jobs/${encodeURIComponent(cancelJobId)}/cancel`,
        { method: "POST" },
      );
      if (
        cancelGen !== projectGenRef.current ||
        cancelToken !== pollTokenRef.current ||
        slugRef.current !== cancelSlug ||
        activeJobRef.current?.job_id !== cancelJobId
      ) {
        return;
      }
      if (resp.ok) {
        const updated = (await resp.json()) as DawJobSnapshot;
        if (
          cancelGen !== projectGenRef.current ||
          cancelToken !== pollTokenRef.current ||
          slugRef.current !== cancelSlug ||
          activeJobRef.current?.job_id !== cancelJobId
        ) {
          return;
        }
        clearPollTimer();
        setActiveJob(updated);
        onStatusMessage(`Cancelled job ${updated.job_id}.`);
      }
    } catch (err) {
      if (cancelGen !== projectGenRef.current || slugRef.current !== cancelSlug) return;
      onStatusMessage(`Cancel failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleBounce = async () => {
    setBusyAction("bounce");
    try {
      const saved = await persistProject(doc);
      if (!saved) return;
      const resp = await fetch(`/api/daw/projects/${encodeURIComponent(saved.slug)}/bounce`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ format: bounceFormat, render_midi: true }),
      });
      const data = (await resp.json()) as BounceSummary;
      if (resp.ok) {
        setLastBounce(data);
        onStatusMessage(
          `Bounced ${data.format.toUpperCase()} (${data.duration_sec.toFixed(2)}s, LUFS: ${
            data.integrated_lufs ?? "silent"
          }, TP: ${data.true_peak_dbtp ?? "silent"} dBTP).`,
        );
      } else {
        onStatusMessage(`Bounce failed (${resp.status}).`);
      }
    } catch (err) {
      onStatusMessage(`Bounce error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBusyAction(null);
    }
  };

  const handleExportDaw = async (format: "dawproject" | "rpp") => {
    setBusyAction(`export-${format}`);
    try {
      const saved = await persistProject(doc);
      if (!saved) return;
      const resp = await fetch(`/api/daw/projects/${encodeURIComponent(saved.slug)}/export`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ format }),
      });
      const data = (await resp.json()) as { ok?: boolean; output_path?: string; conversion_notes?: string[] };
      if (resp.ok) {
        setExportNotes(data.conversion_notes ?? []);
        onStatusMessage(`Exported ${format.toUpperCase()} to ${data.output_path ?? "exports/"}.`);
      } else {
        onStatusMessage(`Export ${format} failed (${resp.status}).`);
      }
    } catch (err) {
      onStatusMessage(`Export error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBusyAction(null);
    }
  };

  const jobRunning = Boolean(activeJob && ACTIVE_JOB_STATUSES.has(activeJob.status));
  const latestLog = activeJob?.logs?.length ? activeJob.logs[activeJob.logs.length - 1]?.message : null;
  const controlsDisabled = busyAction !== null || jobRunning;

  return (
    <aside
      className="arrange-ai-panel"
      aria-label="AI Generation and Export Panel"
      hidden={hidden}
      aria-hidden={hidden || undefined}
    >
      <div className="arrange-ai-panel-header">
        <h3>AI Arrange &amp; Export</h3>
        <button type="button" className="arrange-btn arrange-btn--xs" aria-label="Close AI Panel" onClick={onClose}>
          ✕
        </button>
      </div>

      {activeJob ? (
        <div className="arrange-card arrange-job-card" role="status" aria-live="polite">
          <div className="arrange-field-row">
            <strong>
              {activeJob.backend} · {activeJob.action}
            </strong>
            <span className={`arrange-badge arrange-job-badge--${activeJob.status}`}>{activeJob.status}</span>
          </div>
          {latestLog ? <div className="arrange-field-label arrange-job-log">{latestLog}</div> : null}
          {jobRunning ? (
            <button type="button" className="arrange-btn arrange-btn--danger" onClick={() => void handleCancelJob()}>
              Cancel Job
            </button>
          ) : null}
        </div>
      ) : null}

      {jobError ? (
        <div className="arrange-card arrange-error-banner" role="alert">
          <strong>Action Error</strong>
          <span className="arrange-field-label">{jobError}</span>
        </div>
      ) : null}

      {pendingServerDoc ? (
        <div className="arrange-card arrange-conflict-banner" role="alert">
          <strong>Unsaved Local Edits</strong>
          <span className="arrange-field-label">
            Server job finished (rev {pendingServerDoc.revision}), but you have unsaved edits.
          </span>
          <div className="arrange-field-row">
            <button
              type="button"
              className="arrange-btn arrange-btn--primary"
              onClick={() => {
                onMergeServerDoc(pendingServerDoc);
                setPendingServerDoc(null);
              }}
            >
              Apply server result
            </button>
            <button type="button" className="arrange-btn" onClick={() => setPendingServerDoc(null)}>
              Keep local edits
            </button>
          </div>
        </div>
      ) : null}

      <div className="arrange-card">
        <div className="arrange-field-row">
          <h4>Region AI Action</h4>
          <span className="arrange-badge">ACE-Step 1.5</span>
        </div>
        <div className="arrange-field-row">
          <select
            className="arrange-select"
            aria-label="Source mode"
            value={sourceMode}
            onChange={(e) => setSourceMode(e.target.value as SourceModeChoice)}
          >
            <option value="clip">Selected Clip</option>
            <option value="master">Master Mix</option>
          </select>
          <select
            className="arrange-select"
            aria-label="ACE-Step variant"
            value={acestepVariant}
            onChange={(e) => handleVariantChange(e.target.value as AcestepVariantChoice)}
          >
            <option value="turbo">Turbo (Fast)</option>
            <option value="base">Base (All 5)</option>
          </select>
        </div>
        <select
          className="arrange-select"
          aria-label="AI action type"
          value={aiAction}
          onChange={(e) => handleActionChange(e.target.value as AcestepAiAction)}
        >
          <option value="repaint">Repaint</option>
          <option value="cover">Cover (Full)</option>
          <option value="extend">Extend (Base)</option>
          <option value="lego_add">Lego Add (Base)</option>
          <option value="lego_extract">Lego Extract (Base)</option>
        </select>
        {BASE_ONLY_ACTIONS.has(aiAction) ? (
          <span className="arrange-field-label">Uses ACE-Step 1.5 Base checkpoint for structural edits.</span>
        ) : null}
        {aiAction !== "cover" ? (
          <div className="arrange-field-row">
            <input
              type="number"
              className="arrange-input arrange-input--num"
              aria-label="Region start seconds"
              value={regionStartInput}
              onChange={(e) => setRegionStartInput(e.target.value)}
            />
            <span className="arrange-field-label">to</span>
            <input
              type="number"
              className="arrange-input arrange-input--num"
              aria-label="Region end seconds"
              value={regionEndInput}
              onChange={(e) => setRegionEndInput(e.target.value)}
            />
            <span className="arrange-field-label">sec</span>
          </div>
        ) : null}
        <input
          type="text"
          className="arrange-input"
          placeholder="Style / caption prompt…"
          aria-label="AI region prompt"
          value={aiPrompt}
          onChange={(e) => setAiPrompt(e.target.value)}
        />
        <input
          type="text"
          className="arrange-input"
          placeholder="Optional edit instruction…"
          aria-label="Optional edit instruction"
          value={aiInstruction}
          onChange={(e) => setAiInstruction(e.target.value)}
        />
        <input
          type="text"
          className="arrange-input"
          placeholder="Optional project LoRA path…"
          aria-label="Optional LoRA adapter"
          value={aiLora}
          onChange={(e) => setAiLora(e.target.value)}
        />
        <button
          type="button"
          className="arrange-btn arrange-btn--primary"
          disabled={controlsDisabled}
          onClick={() => void handleRunAiAction()}
        >
          {busyAction === "ai-action" || jobRunning ? "Running…" : "Run AI Region Action"}
        </button>
      </div>

      <div className="arrange-card">
        <h4>Stem &amp; MIDI Extraction</h4>
        <button
          type="button"
          className="arrange-btn"
          disabled={controlsDisabled}
          onClick={() => void handleExplodeStems("bs_roformer")}
        >
          Explode Stems (BS-RoFormer SW 6-stem)
        </button>
        <button
          type="button"
          className="arrange-btn"
          disabled={controlsDisabled}
          onClick={() => void handleExplodeStems("deformer")}
        >
          Explode Stems (DeFormer 12-stem)
        </button>
        <div className="arrange-field-row">
          <button
            type="button"
            className="arrange-btn"
            style={{ flex: 1 }}
            disabled={controlsDisabled}
            onClick={() => void handleExtractMidi("basic_pitch")}
          >
            MIDI: Basic Pitch
          </button>
          <button
            type="button"
            className="arrange-btn"
            style={{ flex: 1 }}
            disabled={controlsDisabled}
            onClick={() => void handleExtractMidi("yourmt3_plus")}
          >
            MIDI: YourMT3+
          </button>
        </div>
      </div>

      <div className="arrange-card">
        <h4>Master Bounce &amp; DAW Export</h4>
        <div className="arrange-field-row">
          <select
            className="arrange-select"
            aria-label="Bounce format"
            value={bounceFormat}
            onChange={(e) => setBounceFormat(e.target.value as "wav" | "flac")}
          >
            <option value="wav">WAV (24-bit)</option>
            <option value="flac">FLAC (24-bit)</option>
          </select>
          <button
            type="button"
            className="arrange-btn arrange-btn--primary"
            disabled={busyAction !== null}
            onClick={() => void handleBounce()}
          >
            {busyAction === "bounce" ? "Bouncing…" : "Bounce Master"}
          </button>
        </div>
        {lastBounce ? (
          <div className="arrange-field-label">
            LUFS: {lastBounce.integrated_lufs ?? "silent"} · TP: {lastBounce.true_peak_dbtp ?? "silent"} dBTP
            {lastBounce.clipped ? " · CLIPPED" : ""}
            {lastBounce.tail_truncated ? " · tail capped 8s" : ""}
            {lastBounce.preview_url ? (
              <audio controls preload="none" src={lastBounce.preview_url} style={{ width: "100%", marginTop: 4 }} />
            ) : null}
          </div>
        ) : null}
        <div className="arrange-field-row">
          <button
            type="button"
            className="arrange-btn"
            style={{ flex: 1 }}
            disabled={busyAction !== null}
            onClick={() => void handleExportDaw("dawproject")}
          >
            .dawproject
          </button>
          <button
            type="button"
            className="arrange-btn"
            style={{ flex: 1 }}
            disabled={busyAction !== null}
            onClick={() => void handleExportDaw("rpp")}
          >
            REAPER .rpp
          </button>
        </div>
        {exportNotes.length > 0 ? <div className="arrange-field-label">Notes: {exportNotes.join(" ")}</div> : null}
      </div>
    </aside>
  );
}
