/**
 * Interactive AI-DAW Studio (`Arrange`) workspace with bottom Detail Dock.
 */
import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import { ArrangeAiPanel } from "./ArrangeAiPanel";
import { ArrangeMidiDock } from "./ArrangeMidiDock";
import { DawAudioEngine } from "./dawAudioEngine";
import { isEditableEventTarget } from "./dawParityMath";
import {
  computeProjectDurationSec,
  createDefaultDawProject,
  createInitialDawEditorState,
  dawProjectReducer,
  snapSeconds,
  type DawClip,
  type DawMidiNote,
  type DawProjectDocument,
  type DawTake,
} from "./dawProjectState";
import {
  DawMicRecorder,
  DawWebMidiRecorder,
  uploadRecordedTake,
  type MidiQuantizeMode,
} from "./dawRecorder";
import "./ArrangeWorkspace.css";

export interface ArrangeImportBundle {
  title: string;
  items: Array<{
    name: string;
    sourcePath: string;
    kind: "audio" | "midi";
  }>;
}

interface ArrangeProjectSummary {
  slug: string;
  title: string;
  revision: number;
  updated_at: string;
  bpm: number;
  track_count: number;
}

interface ArrangeWorkspaceProps {
  pendingImport?: ArrangeImportBundle | null;
  onImportConsumed?: () => void;
}

type DockTab = "mixer" | "takes" | "fx" | "midi" | "rec";

function slugifyTitle(title: string): string {
  const cleaned = title
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "_")
    .replace(/^[^a-z0-9]+/, "")
    .slice(0, 60);
  return cleaned || "arrange_session";
}

function formatTimeSec(sec: number): string {
  const safe = Math.max(0, sec);
  const mins = Math.floor(safe / 60);
  const rem = safe - mins * 60;
  return `${String(mins).padStart(2, "0")}:${rem.toFixed(2).padStart(5, "0")}`;
}

export function ArrangeWorkspace({ pendingImport, onImportConsumed }: ArrangeWorkspaceProps) {
  const [state, dispatch] = useReducer(dawProjectReducer, undefined, () => createInitialDawEditorState());
  const [projects, setProjects] = useState<ArrangeProjectSummary[]>([]);
  const [dockTab, setDockTab] = useState<DockTab>("mixer");
  const [dockCollapsed, setDockCollapsed] = useState(false);
  const [aiPanelOpen, setAiPanelOpen] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth > 900 : true,
  );
  const [playing, setPlaying] = useState(false);
  const [masterDbfs, setMasterDbfs] = useState(-96);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [midiModalOpen, setMidiModalOpen] = useState(false);

  // Automation overlay state
  const [autoParam, setAutoParam] = useState<string>("volume");

  // Recording state
  const [countInBars, setCountInBars] = useState<0 | 1 | 2>(1);
  const [monitorMic, setMonitorMic] = useState(false);
  const [userLatencyMs, setUserLatencyMs] = useState(0);
  const [midiQuantize, setMidiQuantize] = useState<MidiQuantizeMode>("1/16");
  const [recordingMic, setRecordingMic] = useState(false);
  const [recordingMidi, setRecordingMidi] = useState(false);
  const [countInLeft, setCountInLeft] = useState(0);

  const workspaceRef = useRef<HTMLElement | null>(null);
  const engineRef = useRef<DawAudioEngine | null>(null);
  const micRecRef = useRef<DawMicRecorder | null>(null);
  const midiRecRef = useRef<DawWebMidiRecorder | null>(null);
  const rafRef = useRef<number | null>(null);

  if (!engineRef.current) {
    engineRef.current = new DawAudioEngine();
  }

  useEffect(() => {
    const engine = engineRef.current;
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      engine?.dispose();
    };
  }, []);

  // Collapse right AI panel automatically when viewport shrinks below 900px
  useEffect(() => {
    const onResize = () => {
      if (window.innerWidth <= 900) {
        setAiPanelOpen(false);
      }
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  const refreshProjectList = useCallback(async () => {
    try {
      const resp = await fetch("/api/daw/projects");
      if (!resp.ok) return;
      const data = (await resp.json()) as { projects?: ArrangeProjectSummary[] };
      setProjects(Array.isArray(data.projects) ? data.projects : []);
    } catch {
      // Offline / unit-test context without live server
    }
  }, []);

  useEffect(() => {
    void refreshProjectList();
  }, [refreshProjectList]);

  const persistProject = useCallback(
    async (docToSave: DawProjectDocument): Promise<DawProjectDocument | null> => {
      try {
        if (docToSave.revision === 0) {
          const resp = await fetch("/api/daw/projects", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ ...docToSave, overwrite: true }),
          });
          if (!resp.ok) {
            const txt = await resp.text();
            setStatusMessage(`Save failed (${resp.status}): ${txt}`);
            return null;
          }
          const saved = (await resp.json()) as DawProjectDocument;
          dispatch({ type: "mark_saved", doc: saved });
          void refreshProjectList();
          return saved;
        }
        const resp = await fetch(`/api/daw/projects/${encodeURIComponent(docToSave.slug)}`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ expected_revision: docToSave.revision, document: docToSave }),
        });
        if (resp.status === 409) {
          setStatusMessage("Revision conflict on server; reload project before saving.");
          return null;
        }
        if (!resp.ok) {
          const txt = await resp.text();
          setStatusMessage(`Save failed (${resp.status}): ${txt}`);
          return null;
        }
        const saved = (await resp.json()) as DawProjectDocument;
        dispatch({ type: "mark_saved", doc: saved });
        void refreshProjectList();
        return saved;
      } catch (err) {
        setStatusMessage(`Save error: ${err instanceof Error ? err.message : String(err)}`);
        return null;
      }
    },
    [refreshProjectList],
  );

  // Handle "Open in Arrange" imports from WorkflowReviewPanel
  useEffect(() => {
    if (!pendingImport || pendingImport.items.length === 0) return;
    let cancelled = false;
    void (async () => {
      const slug = slugifyTitle(pendingImport.title);
      let baseDoc = createDefaultDawProject(slug, pendingImport.title);
      baseDoc = { ...baseDoc, tracks: [] };
      const created = await persistProject(baseDoc);
      if (cancelled) return;
      const working = created ?? baseDoc;

      const importedTracks = [];
      const failedItems: string[] = [];
      for (let i = 0; i < pendingImport.items.length; i++) {
        if (cancelled) return;
        const item = pendingImport.items[i];
        let relPath: string | null = null;
        try {
          const resp = await fetch(`/api/daw/projects/${encodeURIComponent(working.slug)}/import-media`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ source_path: item.sourcePath }),
          });
          if (cancelled) return;
          if (!resp.ok) {
            let reason = `HTTP ${resp.status}`;
            try {
              const errBody = (await resp.json()) as { detail?: string; message?: string };
              reason = errBody.detail || errBody.message || reason;
            } catch {
              // ignore non-JSON error body
            }
            failedItems.push(`${item.name}: ${reason}`);
            continue;
          }
          const payload = (await resp.json()) as { audio_path?: string };
          if (!payload.audio_path) {
            failedItems.push(`${item.name}: server returned no imported path`);
            continue;
          }
          relPath = payload.audio_path;
        } catch (err) {
          failedItems.push(`${item.name}: ${err instanceof Error ? err.message : String(err)}`);
          continue;
        }
        const takeId = `take_imp_${i + 1}`;
        const clipId = `clip_imp_${i + 1}`;
        const trkId = `trk_imp_${i + 1}`;
        importedTracks.push({
          id: trkId,
          name: item.name.slice(0, 64),
          kind: item.kind,
          color: i % 2 === 0 ? "#38bdf8" : "#4ade80",
          gain_db: 0,
          pan: 0,
          mute: false,
          solo: false,
          invert_phase: false,
          armed: false,
          send_bus: null,
          channel_strip: { eq_low_db: 0, eq_mid_db: 0, eq_high_db: 0, comp_threshold_db: -18, comp_ratio: 1 },
          sends: { reverb_db: -60, delay_db: -60 },
          clips: [
            {
              id: clipId,
              name: item.name.slice(0, 64),
              kind: item.kind,
              start_sec: 0,
              offset_sec: 0,
              duration_sec: 8,
              fade_in_sec: 0,
              fade_out_sec: 0,
              gain_db: 0,
              active_take_id: takeId,
              takes: [
                {
                  id: takeId,
                  label: "Imported",
                  kind: item.kind,
                  audio_path: item.kind === "audio" ? relPath : null,
                  midi_path: item.kind === "midi" ? relPath : null,
                  notes: [],
                  created_at: new Date().toISOString(),
                  metadata: { source: item.sourcePath },
                },
              ],
            },
          ],
          automation_lanes: [],
        });
      }
      if (cancelled) return;
      if (importedTracks.length === 0) {
        setStatusMessage(`Arrange import failed: ${failedItems.join("; ")}`);
        onImportConsumed?.();
        return;
      }
      const merged: DawProjectDocument = { ...working, tracks: importedTracks };
      dispatch({ type: "load_doc", doc: merged });
      await persistProject(merged);
      if (cancelled) return;
      const failureSuffix = failedItems.length ? ` (failed: ${failedItems.join("; ")})` : "";
      setStatusMessage(`Imported ${importedTracks.length} item(s) into Arrange project "${merged.title}".${failureSuffix}`);
      onImportConsumed?.();
    })();
    return () => {
      cancelled = true;
    };
  }, [pendingImport, onImportConsumed, persistProject]);

  const selectedTrack = useMemo(
    () => state.doc.tracks.find((t) => t.id === state.selectedTrackId) ?? null,
    [state.doc.tracks, state.selectedTrackId],
  );
  const selectedClip = useMemo(
    () => selectedTrack?.clips.find((c) => c.id === state.selectedClipId) ?? null,
    [selectedTrack, state.selectedClipId],
  );
  const totalDurationSec = useMemo(() => computeProjectDurationSec(state.doc), [state.doc]);
  const timelineWidthPx = Math.max(640, Math.ceil(totalDurationSec * state.zoomPxPerSec));

  const togglePlay = useCallback(async () => {
    const engine = engineRef.current;
    if (!engine) return;
    if (engine.isPlaying()) {
      engine.stop();
      setPlaying(false);
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      return;
    }
    try {
      await engine.play(state.doc, state.playheadSec);
      setPlaying(true);
      const tick = () => {
        if (!engine.isPlaying()) return;
        const snap = engine.getMeterSnapshot();
        dispatch({ type: "set_playhead", sec: snap.playheadSec });
        setMasterDbfs(snap.masterPeakDbfs);
        rafRef.current = requestAnimationFrame(tick);
      };
      rafRef.current = requestAnimationFrame(tick);
    } catch (err) {
      setStatusMessage(`Playback error: ${err instanceof Error ? err.message : String(err)}`);
    }
  }, [state.doc, state.playheadSec]);

  // Mark background workspace inert while the full-screen Piano Roll modal is open
  useEffect(() => {
    const el = workspaceRef.current;
    if (!el) return;
    (el as HTMLElement & { inert: boolean }).inert = midiModalOpen;
  }, [midiModalOpen]);

  // Global keyboard shortcuts (guarded against inputs, ScoreEditor, and full-screen modal)
  useEffect(() => {
    const onKeyDown = (ev: KeyboardEvent) => {
      if (midiModalOpen) return;
      if (isEditableEventTarget(ev.target)) return;
      if (ev.target instanceof Element && ev.target.closest("[data-score-editor]")) return;
      if (ev.code === "Space") {
        ev.preventDefault();
        void togglePlay();
      } else if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z" && !ev.shiftKey) {
        ev.preventDefault();
        dispatch({ type: "undo" });
      } else if ((ev.ctrlKey || ev.metaKey) && (ev.key.toLowerCase() === "y" || (ev.key.toLowerCase() === "z" && ev.shiftKey))) {
        ev.preventDefault();
        dispatch({ type: "redo" });
      } else if (!ev.ctrlKey && !ev.metaKey && !ev.altKey && ev.key.toLowerCase() === "s") {
        if (state.selectedTrackId && state.selectedClipId) {
          ev.preventDefault();
          dispatch({
            type: "split_clip_at_playhead",
            trackId: state.selectedTrackId,
            clipId: state.selectedClipId,
            splitSec: state.playheadSec,
          });
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [midiModalOpen, state.playheadSec, state.selectedClipId, state.selectedTrackId, togglePlay]);

  const handleLoadProject = async (slug: string) => {
    if (!slug) return;
    try {
      const resp = await fetch(`/api/daw/projects/${encodeURIComponent(slug)}`);
      if (!resp.ok) {
        setStatusMessage(`Could not load project "${slug}" (${resp.status}).`);
        return;
      }
      const doc = (await resp.json()) as DawProjectDocument;
      dispatch({ type: "load_doc", doc });
      setStatusMessage(`Loaded "${doc.title}" (rev ${doc.revision}).`);
    } catch (err) {
      setStatusMessage(`Load error: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleNewProject = () => {
    const stamp = Date.now().toString(36).slice(-4);
    const fresh = createDefaultDawProject(`session_${stamp}`, `Session ${stamp.toUpperCase()}`);
    dispatch({ type: "load_doc", doc: fresh });
    setStatusMessage(`Created draft "${fresh.title}".`);
  };

  const handleToggleMicRecord = async () => {
    if (recordingMic) {
      const rec = micRecRef.current;
      if (!rec) return;
      setRecordingMic(false);
      const { wavBuffer, latencyMs, durationSec } = rec.stopAndEncode(userLatencyMs);
      const saved = await persistProject(state.doc);
      const targetDoc = saved ?? state.doc;
      try {
        const take = await uploadRecordedTake(targetDoc.slug, wavBuffer, latencyMs, "Mic Take");
        const armedTrack =
          targetDoc.tracks.find((t) => t.kind === "audio" && t.armed) ??
          targetDoc.tracks.find((t) => t.kind === "audio");
        if (armedTrack) {
          const clip: DawClip = {
            id: `clip_rec_${Date.now().toString(36).slice(-5)}`,
            name: take.label,
            kind: "audio",
            start_sec: state.playheadSec,
            offset_sec: 0,
            duration_sec: Math.max(0.25, durationSec),
            fade_in_sec: 0.005,
            fade_out_sec: 0.005,
            gain_db: 0,
            active_take_id: take.id,
            takes: [take],
          };
          dispatch({ type: "add_clip", trackId: armedTrack.id, clip });
          setStatusMessage(`Recorded take "${take.label}" (${durationSec.toFixed(2)}s, latency ${latencyMs.toFixed(1)}ms).`);
        }
      } catch (err) {
        setStatusMessage(`Mic upload failed: ${err instanceof Error ? err.message : String(err)}`);
      }
      return;
    }
    const rec = new DawMicRecorder();
    micRecRef.current = rec;
    try {
      await rec.start({
        countInBars,
        bpm: state.doc.bpm,
        timeSigNum: state.doc.time_sig_num,
        monitor: monitorMic,
        userOffsetMs: userLatencyMs,
        onCountInTick: setCountInLeft,
      });
      setRecordingMic(true);
      setStatusMessage("Recording microphone input…");
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : String(err));
    }
  };

  const handleToggleMidiRecord = async () => {
    if (recordingMidi) {
      const rec = midiRecRef.current;
      setRecordingMidi(false);
      if (!rec) return;
      const notes = rec.stop(state.doc.bpm, midiQuantize);
      const midiTrack =
        state.doc.tracks.find((t) => t.kind === "midi" && t.armed) ??
        state.doc.tracks.find((t) => t.kind === "midi");
      if (midiTrack) {
        const take: DawTake = {
          id: `take_midi_${Date.now().toString(36).slice(-5)}`,
          label: `MIDI Rec (${notes.length} notes)`,
          kind: "midi",
          audio_path: null,
          midi_path: null,
          notes,
          created_at: new Date().toISOString(),
          metadata: { quantize: midiQuantize },
        };
        const dur = notes.reduce((acc, n) => Math.max(acc, n.start_sec + n.duration_sec), 2.0);
        const clip: DawClip = {
          id: `clip_midi_${Date.now().toString(36).slice(-5)}`,
          name: take.label,
          kind: "midi",
          start_sec: state.playheadSec,
          offset_sec: 0,
          duration_sec: Math.max(1.0, dur),
          fade_in_sec: 0,
          fade_out_sec: 0,
          gain_db: 0,
          active_take_id: take.id,
          takes: [take],
        };
        dispatch({ type: "add_clip", trackId: midiTrack.id, clip });
        setStatusMessage(`Captured ${notes.length} MIDI note(s) (quantize: ${midiQuantize}).`);
      }
      return;
    }
    const rec = new DawWebMidiRecorder();
    midiRecRef.current = rec;
    try {
      const names = await rec.start();
      setRecordingMidi(true);
      setStatusMessage(`Listening on WebMIDI (${names.length} input(s))…`);
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : String(err));
    }
  };

  const handleCommitMidiNotes = useCallback((trackId: string, clipId: string, notes: DawMidiNote[]) => {
    dispatch({ type: "set_clip_midi_notes", trackId, clipId, notes });
  }, []);

  const handleSetRegion = useCallback((startSec: number, endSec: number) => {
    dispatch({ type: "set_region", startSec, endSec });
  }, []);

  const handleMergeServerDoc = useCallback((nextDoc: DawProjectDocument) => {
    dispatch({ type: "merge_server_doc", doc: nextDoc });
  }, []);

  const handleAddSampleMidiNote = () => {
    if (!selectedTrack || selectedTrack.kind !== "midi") return;
    let clip = selectedClip;
    if (!clip) {
      const newClip: DawClip = {
        id: `clip_midi_${Date.now().toString(36).slice(-4)}`,
        name: "MIDI Pattern",
        kind: "midi",
        start_sec: state.playheadSec,
        offset_sec: 0,
        duration_sec: 4.0,
        fade_in_sec: 0,
        fade_out_sec: 0,
        gain_db: 0,
        active_take_id: "take_midi_1",
        takes: [
          {
            id: "take_midi_1",
            label: "Take 1",
            kind: "midi",
            audio_path: null,
            midi_path: null,
            notes: [{ pitch: 60, start_sec: 0, duration_sec: 0.5, velocity: 100 }],
            created_at: new Date().toISOString(),
            metadata: {},
          },
        ],
      };
      dispatch({ type: "add_clip", trackId: selectedTrack.id, clip: newClip });
      return;
    }
    const active = clip.takes.find((t) => t.id === clip!.active_take_id);
    const existing: DawMidiNote[] = active?.notes ?? [];
    const nextStart = existing.length > 0 ? existing[existing.length - 1].start_sec + 0.5 : 0;
    const pitches = [60, 64, 67, 72];
    const nextPitch = pitches[existing.length % pitches.length];
    dispatch({
      type: "set_clip_midi_notes",
      trackId: selectedTrack.id,
      clipId: clip.id,
      notes: [...existing, { pitch: nextPitch, start_sec: nextStart, duration_sec: 0.45, velocity: 100 }],
    });
  };

  const beatSec = 60.0 / Math.max(20, state.doc.bpm);
  const ticks = useMemo(() => {
    const list: Array<{ sec: number; label: string }> = [];
    const barSec = beatSec * Math.max(1, state.doc.time_sig_num);
    for (let s = 0, bar = 1; s <= totalDurationSec; s += barSec, bar += 1) {
      list.push({ sec: s, label: `${bar}.1` });
    }
    return list;
  }, [beatSec, state.doc.time_sig_num, totalDurationSec]);

  return (
    <section
      ref={workspaceRef}
      className="arrange-workspace"
      aria-label="AI-DAW Arrange Workspace"
      aria-hidden={midiModalOpen || undefined}
    >
      {/* Top Transport Bar */}
      <div className="arrange-transport" role="toolbar" aria-label="DAW Transport and Project Controls">
        <div className="arrange-transport-group">
          <select
            className="arrange-select"
            aria-label="Open saved DAW project"
            value=""
            onChange={(e) => void handleLoadProject(e.target.value)}
          >
            <option value="">Projects ({projects.length})</option>
            {projects.map((p) => (
              <option key={p.slug} value={p.slug}>
                {p.title} (r{p.revision})
              </option>
            ))}
          </select>
          <input
            type="text"
            className="arrange-input arrange-input--title"
            aria-label="DAW project title"
            value={state.doc.title}
            onChange={(e) => dispatch({ type: "update_project_meta", patch: { title: e.target.value } })}
          />
          <button type="button" className="arrange-btn" onClick={handleNewProject}>
            New
          </button>
          <button
            type="button"
            className="arrange-btn arrange-btn--primary"
            onClick={() => void persistProject(state.doc)}
          >
            Save{state.dirty ? "*" : ""}
          </button>
          <span className="arrange-badge" title="Optimistic concurrency revision">
            rev {state.doc.revision}
          </span>
        </div>

        <span className="arrange-transport-sep" aria-hidden="true" />

        <div className="arrange-transport-group">
          <button
            type="button"
            className={`arrange-btn ${playing ? "arrange-btn--active" : "arrange-btn--primary"}`}
            onClick={() => void togglePlay()}
          >
            {playing ? "Stop" : "Play"}
          </button>
          <button
            type="button"
            className="arrange-btn"
            onClick={() => dispatch({ type: "set_playhead", sec: 0 })}
          >
            0:00
          </button>
          <button
            type="button"
            className={`arrange-btn ${recordingMic ? "arrange-btn--danger arrange-btn--active" : ""}`}
            onClick={() => void handleToggleMicRecord()}
          >
            {recordingMic ? "Stop Rec" : countInLeft > 0 ? `Count ${countInLeft}` : "Rec Mic"}
          </button>
          <span className="arrange-readout" aria-label="Playhead position">
            {formatTimeSec(state.playheadSec)}
          </span>
          <span className="arrange-badge" aria-label="Master peak meter">
            {masterDbfs > -90 ? `${masterDbfs.toFixed(1)} dB` : "-∞ dB"}
          </span>
        </div>

        <span className="arrange-transport-sep" aria-hidden="true" />

        <div className="arrange-transport-group">
          <label className="arrange-field-label" htmlFor="arrange-bpm-input">
            BPM
          </label>
          <input
            id="arrange-bpm-input"
            type="number"
            min={20}
            max={300}
            step={1}
            className="arrange-input arrange-input--num"
            value={state.doc.bpm}
            onChange={(e) => dispatch({ type: "update_project_meta", patch: { bpm: Number(e.target.value) || 120 } })}
          />
          <select
            className="arrange-select"
            aria-label="Snap grid"
            value={state.snapGrid}
            onChange={(e) =>
              dispatch({ type: "set_snap_grid", snapGrid: e.target.value as typeof state.snapGrid })
            }
          >
            <option value="off">Snap: Off</option>
            <option value="bar">Snap: Bar</option>
            <option value="beat">Snap: Beat</option>
            <option value="1/8">Snap: 1/8</option>
            <option value="1/16">Snap: 1/16</option>
          </select>
          <button
            type="button"
            className="arrange-btn"
            disabled={state.past.length === 0}
            onClick={() => dispatch({ type: "undo" })}
          >
            Undo
          </button>
          <button
            type="button"
            className="arrange-btn"
            disabled={state.future.length === 0}
            onClick={() => dispatch({ type: "redo" })}
          >
            Redo
          </button>
          <button
            type="button"
            className="arrange-btn"
            disabled={!selectedTrack || !selectedClip}
            onClick={() => {
              if (selectedTrack && selectedClip) {
                dispatch({
                  type: "split_clip_at_playhead",
                  trackId: selectedTrack.id,
                  clipId: selectedClip.id,
                  splitSec: state.playheadSec,
                });
              }
            }}
          >
            Split (S)
          </button>
          <button
            type="button"
            className="arrange-btn"
            onClick={() => dispatch({ type: "add_track", kind: "audio" })}
          >
            + Audio
          </button>
          <button
            type="button"
            className="arrange-btn"
            onClick={() => dispatch({ type: "add_track", kind: "midi" })}
          >
            + MIDI
          </button>
          <button
            type="button"
            className="arrange-btn"
            onClick={() =>
              dispatch({
                type: "add_marker",
                marker: {
                  id: `m_${Date.now().toString(36).slice(-5)}`,
                  name: `Section ${state.doc.markers.length + 1}`,
                  time_sec: snapSeconds(state.playheadSec, state.doc.bpm, state.doc.time_sig_num, state.snapGrid),
                  color: "#fbbf24",
                  prompt: null,
                  lora: null,
                },
              })
            }
          >
            + Marker
          </button>
          <button
            type="button"
            className={`arrange-btn ${aiPanelOpen ? "arrange-btn--active" : ""}`}
            aria-expanded={aiPanelOpen}
            onClick={() => setAiPanelOpen((v) => !v)}
          >
            AI Panel
          </button>
        </div>
      </div>

      {statusMessage ? (
        <div className="arrange-notice" role="status" aria-live="polite">
          <span>{statusMessage}</span>
          <button type="button" className="arrange-btn arrange-btn--xs" onClick={() => setStatusMessage(null)}>
            Dismiss
          </button>
        </div>
      ) : null}

      {/* Main Split Body */}
      <div className="arrange-body">
        <div className="arrange-main">
          {/* Arrange Timeline */}
          <div className="arrange-timeline" aria-label="Multitrack Arrange Timeline">
            <div className="arrange-timeline-inner">
              {/* Ruler & Section Markers */}
              <div className="arrange-ruler-row">
                <div className="arrange-corner">
                  <span>Tracks ({state.doc.tracks.length})</span>
                  <select
                    className="arrange-select"
                    aria-label="Automation overlay parameter"
                    value={autoParam}
                    onChange={(e) => setAutoParam(e.target.value)}
                    style={{ fontSize: 10, padding: "1px 4px" }}
                  >
                    <option value="volume">Vol</option>
                    <option value="pan">Pan</option>
                    <option value="send_reverb">Rev</option>
                    <option value="send_delay">Dly</option>
                    <option value="rfm_steering:energy">RFM</option>
                  </select>
                </div>
                <div
                  className="arrange-ruler-track"
                  style={{ width: timelineWidthPx }}
                  onClick={(e) => {
                    const rect = e.currentTarget.getBoundingClientRect();
                    const x = Math.max(0, e.clientX - rect.left);
                    const sec = snapSeconds(
                      x / state.zoomPxPerSec,
                      state.doc.bpm,
                      state.doc.time_sig_num,
                      state.snapGrid,
                    );
                    dispatch({ type: "set_playhead", sec });
                  }}
                >
                  {ticks.map((tk) => (
                    <div
                      key={tk.label}
                      className="arrange-ruler-tick"
                      style={{ left: Math.round(tk.sec * state.zoomPxPerSec) }}
                    >
                      {tk.label}
                    </div>
                  ))}
                  {state.doc.markers.map((m) => (
                    <div
                      key={m.id}
                      className="arrange-marker-flag"
                      style={{ left: Math.round(m.time_sec * state.zoomPxPerSec), background: m.color }}
                      title={`${m.name} @ ${m.time_sec.toFixed(2)}s${m.prompt ? ` · prompt: ${m.prompt}` : ""}`}
                    >
                      {m.name}
                    </div>
                  ))}
                  <div
                    className="arrange-playhead"
                    style={{ left: Math.round(state.playheadSec * state.zoomPxPerSec) }}
                  />
                </div>
              </div>

              {/* Tracks */}
              {state.doc.tracks.map((track) => {
                const isSelected = track.id === state.selectedTrackId;
                const autoLane = track.automation_lanes.find((l) => l.param_id === autoParam);
                const polylinePoints =
                  autoLane && autoLane.points.length > 0
                    ? autoLane.points
                        .map(([tSec, val]) => {
                          const x = Math.round(tSec * state.zoomPxPerSec);
                          const norm =
                            autoParam === "pan"
                              ? (val + 1) / 2
                              : autoParam.startsWith("rfm_steering:")
                                ? (val + 2) / 4
                                : (val + 60) / 72;
                          const y = Math.round((1 - Math.max(0, Math.min(1, norm))) * 64 + 6);
                          return `${x},${y}`;
                        })
                        .join(" ")
                    : "";

                return (
                  <div
                    key={track.id}
                    className={`arrange-track-row ${isSelected ? "selected" : ""}`}
                    onClick={() => dispatch({ type: "select_track", trackId: track.id })}
                  >
                    <div className="arrange-track-header">
                      <div className="arrange-track-header-top">
                        <span className="arrange-track-swatch" style={{ background: track.color }} />
                        <span className="arrange-track-name" title={track.name}>
                          {track.name}
                        </span>
                        <span className="arrange-badge">{track.kind}</span>
                      </div>
                      <div className="arrange-track-controls">
                        <button
                          type="button"
                          className={`arrange-btn arrange-btn--xs ${track.mute ? "arrange-btn--active" : ""}`}
                          aria-pressed={track.mute}
                          title="Mute"
                          onClick={(e) => {
                            e.stopPropagation();
                            dispatch({ type: "update_track", trackId: track.id, patch: { mute: !track.mute } });
                          }}
                        >
                          M
                        </button>
                        <button
                          type="button"
                          className={`arrange-btn arrange-btn--xs ${track.solo ? "arrange-btn--active" : ""}`}
                          aria-pressed={track.solo}
                          title="Solo"
                          onClick={(e) => {
                            e.stopPropagation();
                            dispatch({ type: "update_track", trackId: track.id, patch: { solo: !track.solo } });
                          }}
                        >
                          S
                        </button>
                        <button
                          type="button"
                          className={`arrange-btn arrange-btn--xs ${track.invert_phase ? "arrange-btn--active" : ""}`}
                          aria-pressed={track.invert_phase}
                          title="Invert Phase"
                          onClick={(e) => {
                            e.stopPropagation();
                            dispatch({
                              type: "update_track",
                              trackId: track.id,
                              patch: { invert_phase: !track.invert_phase },
                            });
                          }}
                        >
                          Ø
                        </button>
                        <button
                          type="button"
                          className={`arrange-btn arrange-btn--xs ${track.armed ? "arrange-btn--danger arrange-btn--active" : ""}`}
                          aria-pressed={track.armed}
                          title="Arm Track for Recording"
                          onClick={(e) => {
                            e.stopPropagation();
                            dispatch({ type: "update_track", trackId: track.id, patch: { armed: !track.armed } });
                          }}
                        >
                          R
                        </button>
                        <span className="arrange-field-label">{track.gain_db.toFixed(1)}dB</span>
                      </div>
                    </div>

                    <div
                      className="arrange-track-lane"
                      style={{
                        width: timelineWidthPx,
                        backgroundSize: `${Math.max(16, Math.round(beatSec * state.zoomPxPerSec))}px 100%`,
                      }}
                      onDoubleClick={(e) => {
                        const rect = e.currentTarget.getBoundingClientRect();
                        const x = Math.max(0, e.clientX - rect.left);
                        const tSec = x / state.zoomPxPerSec;
                        const yRatio = 1 - Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
                        const value =
                          autoParam === "pan"
                            ? yRatio * 2 - 1
                            : autoParam.startsWith("rfm_steering:")
                              ? yRatio * 4 - 2
                              : yRatio * 72 - 60;
                        dispatch({
                          type: "upsert_automation_point",
                          trackId: track.id,
                          paramId: autoParam,
                          timeSec: Number(tSec.toFixed(3)),
                          value: Number(value.toFixed(2)),
                        });
                      }}
                    >
                      {state.regionStartSec !== null &&
                      state.regionEndSec !== null &&
                      state.regionEndSec > state.regionStartSec ? (
                        <div
                          className="arrange-region-band"
                          style={{
                            left: Math.round(state.regionStartSec * state.zoomPxPerSec),
                            width: Math.round((state.regionEndSec - state.regionStartSec) * state.zoomPxPerSec),
                          }}
                        />
                      ) : null}

                      {track.clips.map((clip) => {
                        const clipSelected = isSelected && clip.id === state.selectedClipId;
                        const leftPx = Math.round(clip.start_sec * state.zoomPxPerSec);
                        const widthPx = Math.max(26, Math.round(clip.duration_sec * state.zoomPxPerSec));
                        return (
                          <div
                            key={clip.id}
                            className={`arrange-clip ${clipSelected ? "selected" : ""}`}
                            style={{ left: leftPx, width: widthPx, borderLeft: `4px solid ${track.color}` }}
                            onClick={(e) => {
                              e.stopPropagation();
                              dispatch({ type: "select_clip", trackId: track.id, clipId: clip.id });
                              dispatch({
                                type: "set_region",
                                startSec: clip.start_sec,
                                endSec: clip.start_sec + clip.duration_sec,
                              });
                            }}
                          >
                            <span className="arrange-clip-title">{clip.name}</span>
                            <span className="arrange-clip-meta">
                              {clip.duration_sec.toFixed(2)}s · {clip.takes.length} take(s)
                            </span>
                          </div>
                        );
                      })}

                      {polylinePoints ? (
                        <svg className="arrange-auto-svg" width={timelineWidthPx} height={76}>
                          <polyline
                            fill="none"
                            stroke={track.color}
                            strokeWidth={2}
                            points={polylinePoints}
                          />
                        </svg>
                      ) : null}

                      <div
                        className="arrange-playhead"
                        style={{ left: Math.round(state.playheadSec * state.zoomPxPerSec) }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Bottom Detail Dock */}
          <div className="arrange-dock" aria-label="Detail Dock">
            <div className="arrange-dock-bar">
              <div className="arrange-dock-tabs" role="tablist" aria-label="Detail Dock Tabs">
                {(
                  [
                    ["mixer", "Mixer"],
                    ["takes", "Take Lanes"],
                    ["fx", "Clip FX & Sends"],
                    ["midi", "MIDI Score"],
                    ["rec", "Rec & Sync"],
                  ] as const
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    role="tab"
                    aria-selected={dockTab === id && !dockCollapsed}
                    className={`arrange-btn arrange-btn--xs ${
                      dockTab === id && !dockCollapsed ? "arrange-btn--active" : ""
                    }`}
                    onClick={() => {
                      setDockTab(id);
                      setDockCollapsed(false);
                    }}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                className="arrange-btn arrange-btn--xs"
                onClick={() => setDockCollapsed((c) => !c)}
              >
                {dockCollapsed ? "Expand Dock" : "Collapse"}
              </button>
            </div>

            {!dockCollapsed ? (
              <div className="arrange-dock-content">
                {dockTab === "mixer" ? (
                  <div className="arrange-mixer-row">
                    {state.doc.tracks.map((track) => (
                      <div
                        key={track.id}
                        className={`arrange-mixer-strip ${track.id === state.selectedTrackId ? "selected" : ""}`}
                        onClick={() => dispatch({ type: "select_track", trackId: track.id })}
                      >
                        <div className="arrange-track-header-top">
                          <span className="arrange-track-swatch" style={{ background: track.color }} />
                          <span className="arrange-track-name">{track.name}</span>
                        </div>
                        <label className="arrange-field-label">
                          Gain: {track.gain_db.toFixed(1)} dB
                          <input
                            type="range"
                            min={-60}
                            max={12}
                            step={0.5}
                            value={track.gain_db}
                            onChange={(e) =>
                              dispatch({
                                type: "update_track",
                                trackId: track.id,
                                patch: { gain_db: Number(e.target.value) },
                              })
                            }
                            style={{ width: "100%" }}
                          />
                        </label>
                        <label className="arrange-field-label">
                          Pan: {track.pan.toFixed(2)}
                          <input
                            type="range"
                            min={-1}
                            max={1}
                            step={0.05}
                            value={track.pan}
                            onChange={(e) =>
                              dispatch({
                                type: "update_track",
                                trackId: track.id,
                                patch: { pan: Number(e.target.value) },
                              })
                            }
                            style={{ width: "100%" }}
                          />
                        </label>
                        <div className="arrange-field-row">
                          <span className="arrange-field-label">Rev {track.sends.reverb_db.toFixed(0)}</span>
                          <span className="arrange-field-label">Dly {track.sends.delay_db.toFixed(0)}</span>
                        </div>
                      </div>
                    ))}
                    <div className="arrange-mixer-strip">
                      <strong>Master</strong>
                      <label className="arrange-field-label">
                        Gain: {state.doc.master_gain_db.toFixed(1)} dB
                        <input
                          type="range"
                          min={-60}
                          max={12}
                          step={0.5}
                          value={state.doc.master_gain_db}
                          onChange={(e) =>
                            dispatch({
                              type: "update_project_meta",
                              patch: { master_gain_db: Number(e.target.value) },
                            })
                          }
                          style={{ width: "100%" }}
                        />
                      </label>
                      <span className="arrange-field-label">Reverb: {state.doc.reverb_decay_sec.toFixed(1)}s</span>
                      <span className="arrange-field-label">Delay FB: {(state.doc.delay_feedback * 100).toFixed(0)}%</span>
                    </div>
                  </div>
                ) : null}

                {dockTab === "takes" ? (
                  <div className="arrange-card">
                    <h4>
                      Take Lanes {selectedClip ? `— ${selectedClip.name}` : "(Select a clip on the timeline)"}
                    </h4>
                    {selectedClip && selectedTrack ? (
                      selectedClip.takes.length > 0 ? (
                        selectedClip.takes.map((tk) => (
                          <div
                            key={tk.id}
                            className={`arrange-take-item ${tk.id === selectedClip.active_take_id ? "active" : ""}`}
                          >
                            <div>
                              <strong>{tk.label}</strong>{" "}
                              <span className="arrange-field-label">{tk.audio_path ?? tk.midi_path ?? "inline MIDI"}</span>
                            </div>
                            <button
                              type="button"
                              className="arrange-btn arrange-btn--xs"
                              disabled={tk.id === selectedClip.active_take_id}
                              onClick={() =>
                                dispatch({
                                  type: "update_clip",
                                  trackId: selectedTrack.id,
                                  clipId: selectedClip.id,
                                  patch: { active_take_id: tk.id },
                                })
                              }
                            >
                              {tk.id === selectedClip.active_take_id ? "Active" : "Activate"}
                            </button>
                          </div>
                        ))
                      ) : (
                        <span className="arrange-field-label">No takes recorded yet on this clip.</span>
                      )
                    ) : (
                      <span className="arrange-field-label">Click any clip to switch between A/B takes.</span>
                    )}
                  </div>
                ) : null}

                {dockTab === "fx" ? (
                  <div className="arrange-grid-2">
                    <div className="arrange-card">
                      <h4>Track 3-Band EQ & Compressor {selectedTrack ? `(${selectedTrack.name})` : ""}</h4>
                      {selectedTrack ? (
                        <>
                          <label className="arrange-field-label">
                            Low EQ ({selectedTrack.channel_strip.eq_low_db.toFixed(1)} dB)
                            <input
                              type="range"
                              min={-18}
                              max={18}
                              step={0.5}
                              value={selectedTrack.channel_strip.eq_low_db}
                              onChange={(e) =>
                                dispatch({
                                  type: "update_track_strip",
                                  trackId: selectedTrack.id,
                                  patch: { eq_low_db: Number(e.target.value) },
                                })
                              }
                              style={{ width: "100%" }}
                            />
                          </label>
                          <label className="arrange-field-label">
                            Mid EQ ({selectedTrack.channel_strip.eq_mid_db.toFixed(1)} dB)
                            <input
                              type="range"
                              min={-18}
                              max={18}
                              step={0.5}
                              value={selectedTrack.channel_strip.eq_mid_db}
                              onChange={(e) =>
                                dispatch({
                                  type: "update_track_strip",
                                  trackId: selectedTrack.id,
                                  patch: { eq_mid_db: Number(e.target.value) },
                                })
                              }
                              style={{ width: "100%" }}
                            />
                          </label>
                          <label className="arrange-field-label">
                            High EQ ({selectedTrack.channel_strip.eq_high_db.toFixed(1)} dB)
                            <input
                              type="range"
                              min={-18}
                              max={18}
                              step={0.5}
                              value={selectedTrack.channel_strip.eq_high_db}
                              onChange={(e) =>
                                dispatch({
                                  type: "update_track_strip",
                                  trackId: selectedTrack.id,
                                  patch: { eq_high_db: Number(e.target.value) },
                                })
                              }
                              style={{ width: "100%" }}
                            />
                          </label>
                          <label className="arrange-field-label">
                            Comp Ratio ({selectedTrack.channel_strip.comp_ratio.toFixed(1)}:1)
                            <input
                              type="range"
                              min={1}
                              max={12}
                              step={0.5}
                              value={selectedTrack.channel_strip.comp_ratio}
                              onChange={(e) =>
                                dispatch({
                                  type: "update_track_strip",
                                  trackId: selectedTrack.id,
                                  patch: { comp_ratio: Number(e.target.value) },
                                })
                              }
                              style={{ width: "100%" }}
                            />
                          </label>
                        </>
                      ) : (
                        <span className="arrange-field-label">Select a track to adjust channel strip FX.</span>
                      )}
                    </div>
                    <div className="arrange-card">
                      <h4>Sends & Clip Fades</h4>
                      {selectedTrack ? (
                        <>
                          <label className="arrange-field-label">
                            Reverb Send ({selectedTrack.sends.reverb_db.toFixed(1)} dB)
                            <input
                              type="range"
                              min={-60}
                              max={12}
                              step={1}
                              value={selectedTrack.sends.reverb_db}
                              onChange={(e) =>
                                dispatch({
                                  type: "update_track_sends",
                                  trackId: selectedTrack.id,
                                  patch: { reverb_db: Number(e.target.value) },
                                })
                              }
                              style={{ width: "100%" }}
                            />
                          </label>
                          <label className="arrange-field-label">
                            Delay Send ({selectedTrack.sends.delay_db.toFixed(1)} dB)
                            <input
                              type="range"
                              min={-60}
                              max={12}
                              step={1}
                              value={selectedTrack.sends.delay_db}
                              onChange={(e) =>
                                dispatch({
                                  type: "update_track_sends",
                                  trackId: selectedTrack.id,
                                  patch: { delay_db: Number(e.target.value) },
                                })
                              }
                              style={{ width: "100%" }}
                            />
                          </label>
                        </>
                      ) : null}
                      {selectedClip && selectedTrack ? (
                        <div className="arrange-field-row">
                          <label className="arrange-field-label">
                            Fade In (s)
                            <input
                              type="number"
                              min={0}
                              max={10}
                              step={0.05}
                              className="arrange-input arrange-input--num"
                              value={selectedClip.fade_in_sec}
                              onChange={(e) =>
                                dispatch({
                                  type: "update_clip",
                                  trackId: selectedTrack.id,
                                  clipId: selectedClip.id,
                                  patch: { fade_in_sec: Number(e.target.value) || 0 },
                                })
                              }
                            />
                          </label>
                          <label className="arrange-field-label">
                            Fade Out (s)
                            <input
                              type="number"
                              min={0}
                              max={10}
                              step={0.05}
                              className="arrange-input arrange-input--num"
                              value={selectedClip.fade_out_sec}
                              onChange={(e) =>
                                dispatch({
                                  type: "update_clip",
                                  trackId: selectedTrack.id,
                                  clipId: selectedClip.id,
                                  patch: { fade_out_sec: Number(e.target.value) || 0 },
                                })
                              }
                            />
                          </label>
                        </div>
                      ) : null}
                    </div>
                  </div>
                ) : null}

                {dockTab === "midi" ? (
                  <ArrangeMidiDock
                    selectedTrack={selectedTrack}
                    selectedClip={selectedClip}
                    bpm={state.doc.bpm}
                    timeSigNum={state.doc.time_sig_num}
                    timeSigDen={state.doc.time_sig_den}
                    onCommitNotes={handleCommitMidiNotes}
                    onAddSampleNote={handleAddSampleMidiNote}
                    onModalOpenChange={setMidiModalOpen}
                  />
                ) : null}

                {dockTab === "rec" ? (
                  <div className="arrange-grid-2">
                    <div className="arrange-card">
                      <h4>Live Mic Recording</h4>
                      <div className="arrange-field-row">
                        <label className="arrange-field-label" htmlFor="arrange-countin">
                          Count-in
                        </label>
                        <select
                          id="arrange-countin"
                          className="arrange-select"
                          value={countInBars}
                          onChange={(e) => setCountInBars(Number(e.target.value) as 0 | 1 | 2)}
                        >
                          <option value={0}>0 bars</option>
                          <option value={1}>1 bar</option>
                          <option value={2}>2 bars</option>
                        </select>
                      </div>
                      <div className="arrange-field-row">
                        <label className="arrange-field-label" htmlFor="arrange-latency-ms">
                          Offset (ms)
                        </label>
                        <input
                          id="arrange-latency-ms"
                          type="number"
                          className="arrange-input arrange-input--num"
                          value={userLatencyMs}
                          onChange={(e) => setUserLatencyMs(Number(e.target.value) || 0)}
                        />
                      </div>
                      <label className="arrange-field-label">
                        <input
                          type="checkbox"
                          checked={monitorMic}
                          onChange={(e) => setMonitorMic(e.target.checked)}
                        />{" "}
                        Input monitoring
                      </label>
                    </div>
                    <div className="arrange-card">
                      <h4>WebMIDI Capture</h4>
                      <div className="arrange-field-row">
                        <label className="arrange-field-label" htmlFor="arrange-midi-q">
                          Quantize
                        </label>
                        <select
                          id="arrange-midi-q"
                          className="arrange-select"
                          value={midiQuantize}
                          onChange={(e) => setMidiQuantize(e.target.value as MidiQuantizeMode)}
                        >
                          <option value="off">Off</option>
                          <option value="1/8">1/8</option>
                          <option value="1/16">1/16</option>
                        </select>
                      </div>
                      <button
                        type="button"
                        className={`arrange-btn ${recordingMidi ? "arrange-btn--danger arrange-btn--active" : ""}`}
                        onClick={() => void handleToggleMidiRecord()}
                      >
                        {recordingMidi ? "Stop MIDI Rec" : "Start MIDI Rec"}
                      </button>
                    </div>
                  </div>
                ) : null}
              </div>
            ) : null}
          </div>
        </div>

        {/* Right AI Panel (kept mounted while hidden so active job polling survives panel toggle) */}
        <ArrangeAiPanel
          doc={state.doc}
          dirty={state.dirty}
          hidden={!aiPanelOpen}
          selectedTrack={selectedTrack}
          selectedClip={selectedClip}
          regionStartSec={state.regionStartSec}
          regionEndSec={state.regionEndSec}
          onSetRegion={handleSetRegion}
          persistProject={persistProject}
          onMergeServerDoc={handleMergeServerDoc}
          onStatusMessage={setStatusMessage}
          onClose={() => setAiPanelOpen(false)}
        />
      </div>
    </section>
  );
}
