/**
 * Pure TypeScript state, schema types (`arrietty.daw.v1`), and Undo/Redo reducer (depth 50)
 * for Arrietty Interactive AI-DAW Studio (`Arrange`).
 */

export const DAW_SCHEMA_VERSION = "arrietty.daw.v1" as const;
export const DAW_UNDO_LIMIT = 50;

export interface DawMidiNote {
  pitch: number;
  start_sec: number;
  duration_sec: number;
  velocity: number;
}

export interface DawTake {
  id: string;
  label: string;
  kind: "audio" | "midi";
  audio_path: string | null;
  midi_path: string | null;
  notes: DawMidiNote[];
  created_at: string;
  metadata: Record<string, unknown>;
}

export interface DawClip {
  id: string;
  name: string;
  kind: "audio" | "midi";
  start_sec: number;
  offset_sec: number;
  duration_sec: number;
  fade_in_sec: number;
  fade_out_sec: number;
  gain_db: number;
  active_take_id: string;
  takes: DawTake[];
}

export interface DawChannelStrip {
  eq_low_db: number;
  eq_mid_db: number;
  eq_high_db: number;
  comp_threshold_db: number;
  comp_ratio: number;
}

export interface DawTrackSends {
  reverb_db: number;
  delay_db: number;
}

export interface DawAutomationLane {
  id: string;
  param_id: string;
  points: Array<[number, number]>;
}

export interface DawTrack {
  id: string;
  name: string;
  kind: "audio" | "midi" | "send_return";
  color: string;
  gain_db: number;
  pan: number;
  mute: boolean;
  solo: boolean;
  invert_phase: boolean;
  armed: boolean;
  send_bus: "reverb" | "delay" | null;
  channel_strip: DawChannelStrip;
  sends: DawTrackSends;
  clips: DawClip[];
  automation_lanes: DawAutomationLane[];
}

export interface DawMarkerSpec {
  id: string;
  name: string;
  time_sec: number;
  color: string;
  prompt: string | null;
  lora: string | null;
}

export interface DawProjectDocument {
  slug: string;
  title: string;
  schema_version: typeof DAW_SCHEMA_VERSION;
  revision: number;
  updated_at: string;
  bpm: number;
  time_sig_num: number;
  time_sig_den: number;
  sample_rate_hz: number;
  master_gain_db: number;
  markers: DawMarkerSpec[];
  tracks: DawTrack[];
  reverb_decay_sec: number;
  delay_subdivision: number;
  delay_feedback: number;
}

export interface DawEditorState {
  doc: DawProjectDocument;
  past: DawProjectDocument[];
  future: DawProjectDocument[];
  selectedTrackId: string | null;
  selectedClipId: string | null;
  playheadSec: number;
  regionStartSec: number | null;
  regionEndSec: number | null;
  snapGrid: "off" | "bar" | "beat" | "1/8" | "1/16";
  zoomPxPerSec: number;
  dirty: boolean;
}

const TRACK_PALETTE = [
  "#38bdf8",
  "#4ade80",
  "#f472b6",
  "#fbbf24",
  "#a78bfa",
  "#fb923c",
  "#2dd4bf",
  "#f87171",
];

export function createDefaultChannelStrip(): DawChannelStrip {
  return {
    eq_low_db: 0.0,
    eq_mid_db: 0.0,
    eq_high_db: 0.0,
    comp_threshold_db: -18.0,
    comp_ratio: 1.0,
  };
}

export function createDefaultTrackSends(): DawTrackSends {
  return {
    reverb_db: -60.0,
    delay_db: -60.0,
  };
}

export function createDefaultDawProject(slug = "untitled_session", title = "Untitled Session"): DawProjectDocument {
  return {
    slug,
    title,
    schema_version: DAW_SCHEMA_VERSION,
    revision: 0,
    updated_at: "",
    bpm: 120.0,
    time_sig_num: 4,
    time_sig_den: 4,
    sample_rate_hz: 48000,
    master_gain_db: 0.0,
    markers: [
      { id: "m_intro", name: "Intro", time_sec: 0.0, color: "#38bdf8", prompt: null, lora: null },
    ],
    tracks: [
      {
        id: "trk_lead",
        name: "Lead Audio",
        kind: "audio",
        color: "#38bdf8",
        gain_db: 0.0,
        pan: 0.0,
        mute: false,
        solo: false,
        invert_phase: false,
        armed: false,
        send_bus: null,
        channel_strip: createDefaultChannelStrip(),
        sends: createDefaultTrackSends(),
        clips: [],
        automation_lanes: [],
      },
      {
        id: "trk_midi",
        name: "Synth MIDI",
        kind: "midi",
        color: "#a78bfa",
        gain_db: 0.0,
        pan: 0.0,
        mute: false,
        solo: false,
        invert_phase: false,
        armed: false,
        send_bus: null,
        channel_strip: createDefaultChannelStrip(),
        sends: createDefaultTrackSends(),
        clips: [],
        automation_lanes: [],
      },
    ],
    reverb_decay_sec: 1.6,
    delay_subdivision: 0.5,
    delay_feedback: 0.35,
  };
}

export function createInitialDawEditorState(doc?: DawProjectDocument): DawEditorState {
  const initial = doc ?? createDefaultDawProject();
  const firstTrack = initial.tracks[0] ?? null;
  const firstClip = firstTrack?.clips[0] ?? null;
  return {
    doc: initial,
    past: [],
    future: [],
    selectedTrackId: firstTrack?.id ?? null,
    selectedClipId: firstClip?.id ?? null,
    playheadSec: 0,
    regionStartSec: null,
    regionEndSec: null,
    snapGrid: "beat",
    zoomPxPerSec: 48,
    dirty: false,
  };
}

function pushHistory(state: DawEditorState, nextDoc: DawProjectDocument): DawEditorState {
  const past = [...state.past, state.doc];
  if (past.length > DAW_UNDO_LIMIT) {
    past.splice(0, past.length - DAW_UNDO_LIMIT);
  }
  return {
    ...state,
    doc: nextDoc,
    past,
    future: [],
    dirty: true,
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function makeSafeId(prefix: string, existing: Set<string>): string {
  let idx = existing.size + 1;
  while (existing.has(`${prefix}_${idx}`)) {
    idx += 1;
  }
  return `${prefix}_${idx}`;
}

export type DawAction =
  | { type: "load_doc"; doc: DawProjectDocument }
  | { type: "merge_server_doc"; doc: DawProjectDocument }
  | { type: "mark_saved"; doc: DawProjectDocument }
  | { type: "undo" }
  | { type: "redo" }
  | { type: "select_track"; trackId: string | null }
  | { type: "select_clip"; trackId: string; clipId: string | null }
  | { type: "set_playhead"; sec: number }
  | { type: "set_region"; startSec: number | null; endSec: number | null }
  | { type: "set_snap_grid"; snapGrid: DawEditorState["snapGrid"] }
  | { type: "set_zoom"; zoomPxPerSec: number }
  | { type: "update_project_meta"; patch: Partial<Pick<DawProjectDocument, "title" | "bpm" | "time_sig_num" | "time_sig_den" | "master_gain_db" | "reverb_decay_sec" | "delay_subdivision" | "delay_feedback">> }
  | { type: "add_track"; kind: "audio" | "midi" | "send_return"; name?: string; send_bus?: "reverb" | "delay" | null }
  | { type: "update_track"; trackId: string; patch: Partial<Pick<DawTrack, "name" | "color" | "gain_db" | "pan" | "mute" | "solo" | "invert_phase" | "armed">> }
  | { type: "update_track_strip"; trackId: string; patch: Partial<DawChannelStrip> }
  | { type: "update_track_sends"; trackId: string; patch: Partial<DawTrackSends> }
  | { type: "add_clip"; trackId: string; clip: DawClip }
  | { type: "update_clip"; trackId: string; clipId: string; patch: Partial<Pick<DawClip, "name" | "start_sec" | "offset_sec" | "duration_sec" | "fade_in_sec" | "fade_out_sec" | "gain_db" | "active_take_id">> }
  | { type: "append_take"; trackId: string; clipId: string; take: DawTake; activate?: boolean }
  | { type: "split_clip_at_playhead"; trackId: string; clipId: string; splitSec: number }
  | { type: "upsert_automation_point"; trackId: string; paramId: string; timeSec: number; value: number }
  | { type: "remove_automation_point"; trackId: string; paramId: string; index: number }
  | { type: "add_marker"; marker: DawMarkerSpec }
  | { type: "update_marker"; markerId: string; patch: Partial<Pick<DawMarkerSpec, "name" | "time_sec" | "color" | "prompt" | "lora">> }
  | { type: "set_clip_midi_notes"; trackId: string; clipId: string; notes: DawMidiNote[] };

export function dawProjectReducer(state: DawEditorState, action: DawAction): DawEditorState {
  switch (action.type) {
    case "load_doc": {
      const firstTrack = action.doc.tracks[0] ?? null;
      const firstClip = firstTrack?.clips[0] ?? null;
      return {
        ...state,
        doc: action.doc,
        past: [],
        future: [],
        selectedTrackId: firstTrack?.id ?? null,
        selectedClipId: firstClip?.id ?? null,
        dirty: false,
      };
    }

    case "merge_server_doc": {
      const past = [...state.past, state.doc];
      if (past.length > DAW_UNDO_LIMIT) {
        past.splice(0, past.length - DAW_UNDO_LIMIT);
      }
      const keptTrack =
        action.doc.tracks.find((t) => t.id === state.selectedTrackId) ?? action.doc.tracks[0] ?? null;
      const keptClip =
        keptTrack?.clips.find((c) => c.id === state.selectedClipId) ?? keptTrack?.clips[0] ?? null;
      return {
        ...state,
        doc: action.doc,
        past,
        future: [],
        selectedTrackId: keptTrack?.id ?? null,
        selectedClipId: keptClip?.id ?? null,
        dirty: false,
      };
    }

    case "mark_saved":
      return { ...state, doc: action.doc, dirty: false };

    case "undo": {
      if (state.past.length === 0) return state;
      const previous = state.past[state.past.length - 1];
      const nextPast = state.past.slice(0, -1);
      const nextFuture = [state.doc, ...state.future].slice(0, DAW_UNDO_LIMIT);
      return { ...state, doc: previous, past: nextPast, future: nextFuture, dirty: true };
    }

    case "redo": {
      if (state.future.length === 0) return state;
      const next = state.future[0];
      const nextFuture = state.future.slice(1);
      const nextPast = [...state.past, state.doc].slice(-DAW_UNDO_LIMIT);
      return { ...state, doc: next, past: nextPast, future: nextFuture, dirty: true };
    }

    case "select_track":
      return { ...state, selectedTrackId: action.trackId };

    case "select_clip":
      return { ...state, selectedTrackId: action.trackId, selectedClipId: action.clipId };

    case "set_playhead":
      return { ...state, playheadSec: Math.max(0, action.sec) };

    case "set_region":
      return { ...state, regionStartSec: action.startSec, regionEndSec: action.endSec };

    case "set_snap_grid":
      return { ...state, snapGrid: action.snapGrid };

    case "set_zoom":
      return { ...state, zoomPxPerSec: clamp(action.zoomPxPerSec, 12, 240) };

    case "update_project_meta": {
      const nextDoc: DawProjectDocument = {
        ...state.doc,
        ...action.patch,
        bpm: action.patch.bpm !== undefined ? clamp(action.patch.bpm, 20, 300) : state.doc.bpm,
        master_gain_db:
          action.patch.master_gain_db !== undefined
            ? clamp(action.patch.master_gain_db, -60, 12)
            : state.doc.master_gain_db,
        reverb_decay_sec:
          action.patch.reverb_decay_sec !== undefined
            ? clamp(action.patch.reverb_decay_sec, 0.1, 8.0)
            : state.doc.reverb_decay_sec,
        delay_subdivision:
          action.patch.delay_subdivision !== undefined
            ? clamp(action.patch.delay_subdivision, 0.125, 2.0)
            : state.doc.delay_subdivision,
        delay_feedback:
          action.patch.delay_feedback !== undefined
            ? clamp(action.patch.delay_feedback, 0.0, 0.85)
            : state.doc.delay_feedback,
      };
      return pushHistory(state, nextDoc);
    }

    case "add_track": {
      const existingIds = new Set(state.doc.tracks.map((t) => t.id));
      const id = makeSafeId(action.kind === "send_return" ? "ret" : "trk", existingIds);
      const color = TRACK_PALETTE[state.doc.tracks.length % TRACK_PALETTE.length];
      const track: DawTrack = {
        id,
        name: action.name?.trim() || (action.kind === "midi" ? `MIDI ${existingIds.size + 1}` : action.kind === "send_return" ? `${action.send_bus ?? "reverb"} Return` : `Audio ${existingIds.size + 1}`),
        kind: action.kind,
        color,
        gain_db: 0.0,
        pan: 0.0,
        mute: false,
        solo: false,
        invert_phase: false,
        armed: false,
        send_bus: action.kind === "send_return" ? (action.send_bus ?? "reverb") : null,
        channel_strip: createDefaultChannelStrip(),
        sends: createDefaultTrackSends(),
        clips: [],
        automation_lanes: [],
      };
      const next = pushHistory(state, { ...state.doc, tracks: [...state.doc.tracks, track] });
      return { ...next, selectedTrackId: id };
    }

    case "update_track": {
      const tracks = state.doc.tracks.map((t) => {
        if (t.id !== action.trackId) return t;
        return {
          ...t,
          ...action.patch,
          gain_db: action.patch.gain_db !== undefined ? clamp(action.patch.gain_db, -60, 12) : t.gain_db,
          pan: action.patch.pan !== undefined ? clamp(action.patch.pan, -1, 1) : t.pan,
        };
      });
      return pushHistory(state, { ...state.doc, tracks });
    }

    case "update_track_strip": {
      const tracks = state.doc.tracks.map((t) => {
        if (t.id !== action.trackId) return t;
        const s = t.channel_strip;
        return {
          ...t,
          channel_strip: {
            eq_low_db: action.patch.eq_low_db !== undefined ? clamp(action.patch.eq_low_db, -18, 18) : s.eq_low_db,
            eq_mid_db: action.patch.eq_mid_db !== undefined ? clamp(action.patch.eq_mid_db, -18, 18) : s.eq_mid_db,
            eq_high_db: action.patch.eq_high_db !== undefined ? clamp(action.patch.eq_high_db, -18, 18) : s.eq_high_db,
            comp_threshold_db:
              action.patch.comp_threshold_db !== undefined
                ? clamp(action.patch.comp_threshold_db, -60, 0)
                : s.comp_threshold_db,
            comp_ratio:
              action.patch.comp_ratio !== undefined ? clamp(action.patch.comp_ratio, 1, 20) : s.comp_ratio,
          },
        };
      });
      return pushHistory(state, { ...state.doc, tracks });
    }

    case "update_track_sends": {
      const tracks = state.doc.tracks.map((t) => {
        if (t.id !== action.trackId) return t;
        return {
          ...t,
          sends: {
            reverb_db:
              action.patch.reverb_db !== undefined ? clamp(action.patch.reverb_db, -60, 12) : t.sends.reverb_db,
            delay_db:
              action.patch.delay_db !== undefined ? clamp(action.patch.delay_db, -60, 12) : t.sends.delay_db,
          },
        };
      });
      return pushHistory(state, { ...state.doc, tracks });
    }

    case "add_clip": {
      const tracks = state.doc.tracks.map((t) =>
        t.id === action.trackId ? { ...t, clips: [...t.clips, action.clip] } : t,
      );
      const next = pushHistory(state, { ...state.doc, tracks });
      return { ...next, selectedTrackId: action.trackId, selectedClipId: action.clip.id };
    }

    case "update_clip": {
      const tracks = state.doc.tracks.map((t) => {
        if (t.id !== action.trackId) return t;
        return {
          ...t,
          clips: t.clips.map((c) => {
            if (c.id !== action.clipId) return c;
            return {
              ...c,
              ...action.patch,
              start_sec: action.patch.start_sec !== undefined ? Math.max(0, action.patch.start_sec) : c.start_sec,
              offset_sec: action.patch.offset_sec !== undefined ? Math.max(0, action.patch.offset_sec) : c.offset_sec,
              duration_sec:
                action.patch.duration_sec !== undefined ? Math.max(0.05, action.patch.duration_sec) : c.duration_sec,
              fade_in_sec:
                action.patch.fade_in_sec !== undefined ? Math.max(0, action.patch.fade_in_sec) : c.fade_in_sec,
              fade_out_sec:
                action.patch.fade_out_sec !== undefined ? Math.max(0, action.patch.fade_out_sec) : c.fade_out_sec,
              gain_db: action.patch.gain_db !== undefined ? clamp(action.patch.gain_db, -60, 24) : c.gain_db,
            };
          }),
        };
      });
      return pushHistory(state, { ...state.doc, tracks });
    }

    case "append_take": {
      const tracks = state.doc.tracks.map((t) => {
        if (t.id !== action.trackId) return t;
        return {
          ...t,
          clips: t.clips.map((c) => {
            if (c.id !== action.clipId) return c;
            const takes = [...c.takes, action.take];
            return {
              ...c,
              takes,
              active_take_id: action.activate === false ? c.active_take_id : action.take.id,
            };
          }),
        };
      });
      return pushHistory(state, { ...state.doc, tracks });
    }

    case "split_clip_at_playhead": {
      const trk = state.doc.tracks.find((t) => t.id === action.trackId);
      const clip = trk?.clips.find((c) => c.id === action.clipId);
      if (!trk || !clip) return state;
      const localCut = action.splitSec - clip.start_sec;
      if (localCut <= 0.05 || localCut >= clip.duration_sec - 0.05) {
        return state;
      }
      const existingClipIds = new Set(trk.clips.map((c) => c.id));
      const rightId = makeSafeId("clip", existingClipIds);
      const leftClip: DawClip = {
        ...clip,
        duration_sec: localCut,
        fade_out_sec: Math.min(clip.fade_out_sec, localCut * 0.5),
      };
      const rightClip: DawClip = {
        ...clip,
        id: rightId,
        name: `${clip.name} (2)`.slice(0, 128),
        start_sec: clip.start_sec + localCut,
        offset_sec: clip.offset_sec + localCut,
        duration_sec: clip.duration_sec - localCut,
        fade_in_sec: Math.min(clip.fade_in_sec, (clip.duration_sec - localCut) * 0.5),
      };
      const tracks = state.doc.tracks.map((t) => {
        if (t.id !== action.trackId) return t;
        const nextClips = t.clips.flatMap((c) => (c.id === clip.id ? [leftClip, rightClip] : [c]));
        return { ...t, clips: nextClips };
      });
      const next = pushHistory(state, { ...state.doc, tracks });
      return { ...next, selectedClipId: rightId };
    }

    case "upsert_automation_point": {
      const tracks = state.doc.tracks.map((t) => {
        if (t.id !== action.trackId) return t;
        const existing = t.automation_lanes.find((l) => l.param_id === action.paramId);
        const tClamped = Math.max(0, action.timeSec);
        if (!existing) {
          const laneId = makeSafeId("lane", new Set(t.automation_lanes.map((l) => l.id)));
          const newLane: DawAutomationLane = {
            id: laneId,
            param_id: action.paramId,
            points: [[tClamped, action.value]],
          };
          return { ...t, automation_lanes: [...t.automation_lanes, newLane] };
        }
        const pts: Array<[number, number]> = [
          ...existing.points,
          [tClamped, action.value] as [number, number],
        ].sort((a, b) => a[0] - b[0]);
        return {
          ...t,
          automation_lanes: t.automation_lanes.map((l) =>
            l.param_id === action.paramId ? { ...l, points: pts } : l,
          ),
        };
      });
      return pushHistory(state, { ...state.doc, tracks });
    }

    case "remove_automation_point": {
      const tracks = state.doc.tracks.map((t) => {
        if (t.id !== action.trackId) return t;
        return {
          ...t,
          automation_lanes: t.automation_lanes.map((l) =>
            l.param_id === action.paramId
              ? { ...l, points: l.points.filter((_, idx) => idx !== action.index) }
              : l,
          ),
        };
      });
      return pushHistory(state, { ...state.doc, tracks });
    }

    case "add_marker": {
      const markers = [...state.doc.markers, action.marker].sort(
        (a, b) => a.time_sec - b.time_sec || a.id.localeCompare(b.id),
      );
      return pushHistory(state, { ...state.doc, markers });
    }

    case "update_marker": {
      const markers = state.doc.markers
        .map((m) => (m.id === action.markerId ? { ...m, ...action.patch } : m))
        .sort((a, b) => a.time_sec - b.time_sec || a.id.localeCompare(b.id));
      return pushHistory(state, { ...state.doc, markers });
    }

    case "set_clip_midi_notes": {
      const tracks = state.doc.tracks.map((t) => {
        if (t.id !== action.trackId) return t;
        return {
          ...t,
          clips: t.clips.map((c) => {
            if (c.id !== action.clipId) return c;
            if (c.takes.length === 0) {
              const take: DawTake = {
                id: "take_midi_1",
                label: "MIDI Take 1",
                kind: "midi",
                audio_path: null,
                midi_path: null,
                notes: action.notes,
                created_at: new Date().toISOString(),
                metadata: {},
              };
              return { ...c, active_take_id: take.id, takes: [take] };
            }
            return {
              ...c,
              takes: c.takes.map((tk) =>
                tk.id === c.active_take_id ? { ...tk, notes: action.notes } : tk,
              ),
            };
          }),
        };
      });
      return pushHistory(state, { ...state.doc, tracks });
    }

    default:
      return state;
  }
}

export function snapSeconds(sec: number, bpm: number, timeSigNum: number, grid: DawEditorState["snapGrid"]): number {
  const safe = Math.max(0, sec);
  if (grid === "off") return safe;
  const beatSec = 60.0 / Math.max(20, bpm);
  const step =
    grid === "bar"
      ? beatSec * Math.max(1, timeSigNum)
      : grid === "beat"
        ? beatSec
        : grid === "1/8"
          ? beatSec * 0.5
          : beatSec * 0.25;
  return Math.round(safe / step) * step;
}

export function computeProjectDurationSec(doc: DawProjectDocument): number {
  let maxEnd = 16.0;
  for (const trk of doc.tracks) {
    for (const clip of trk.clips) {
      const end = clip.start_sec + clip.duration_sec;
      if (end > maxEnd) maxEnd = end;
    }
  }
  for (const marker of doc.markers) {
    if (marker.time_sec + 4 > maxEnd) maxEnd = marker.time_sec + 4;
  }
  return maxEnd;
}
