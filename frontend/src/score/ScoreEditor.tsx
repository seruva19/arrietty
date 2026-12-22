import { useEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent as ReactKeyboardEvent, type PointerEvent as ReactPointerEvent } from "react";
import type { ScoreFieldOptions } from "../studio-types";
import {
  GM_FAMILIES,
  MAJOR_KEYS,
  MINOR_KEYS,
  barTicks,
  beatTicks,
  compareNotes,
  isBlackKey,
  noteEnd,
  overlappingNotes,
  pitchName,
  totalTicks,
  type ScoreNote,
} from "./score-model";
import { selectedNotes, snapOptions, type EditorAction, type EditorState, type TransposeScope } from "./score-editor-state";
import { ScoreSynth } from "./score-synth";
import type { ScoreExportFormat, ScoreValidation } from "./score-requests";

export type ScoreDensity = "compact" | "full";

export type ScoreEditorProps = {
  label: string;
  state: EditorState;
  dispatch: (action: EditorAction) => void;
  density: ScoreDensity;
  synth: ScoreSynth | null;
  options?: ScoreFieldOptions;
  targetLabel?: string;
  validation?: ScoreValidation | null;
  busy?: string | null;
  message?: string | null;
  onExpand?: () => void;
  onClose?: () => void;
  onImport?: (file: File) => void;
  onExport?: (format: ScoreExportFormat) => void;
  onValidate?: () => void;
};

const LAYOUT = {
  compact: { beat: 20, row: 8, keys: 30, ruler: 16, chords: 0, velocity: 0 },
  full: { beat: 44, row: 13, keys: 48, ruler: 20, chords: 22, velocity: 56 },
} as const;

type Drag =
  | { kind: "draw"; pitch: number; start: number; end: number }
  | { kind: "move"; originX: number; originY: number; ids: number[]; ticks: number; semitones: number }
  | { kind: "resize"; originX: number; ids: number[]; ticks: number }
  | { kind: "marquee"; x0: number; y0: number; x1: number; y1: number; additive: boolean }
  | { kind: "velocity"; originY: number; ids: number[]; base: number; velocity: number };

const CHECK_MARK: Record<string, string> = { passed: "✓", failed: "✕", warning: "!", skipped: "–" };

function position(ticks: number, bar: number, beat: number): string {
  const bars = Math.floor(ticks / bar);
  const beats = (ticks - bars * bar) / beat;
  return `bar ${bars + 1} beat ${Math.round((beats + 1) * 100) / 100}`;
}

export function ScoreEditor(props: ScoreEditorProps) {
  const { state, dispatch, density, synth, options } = props;
  const { score } = state;
  const track = score.tracks[state.track] ?? score.tracks[0];
  const layout = LAYOUT[density];
  const [zoom, setZoom] = useState(1);
  const [snap, setSnap] = useState(() => score.ppq / 4);
  const [tool, setTool] = useState<"draw" | "select">("draw");
  const [drag, setDragState] = useState<Drag | null>(null);
  const dragRef = useRef<Drag | null>(null);
  const [playing, setPlaying] = useState(false);
  const [playTick, setPlayTick] = useState(0);
  const [loop, setLoop] = useState(false);
  const [metronome, setMetronome] = useState(false);
  const [muted, setMuted] = useState<Set<number>>(() => new Set());
  const [chordEdit, setChordEdit] = useState<{ bar: number; beat: number; value: string } | null>(null);
  const [syllables, setSyllables] = useState("");
  const [keyMovesNotes, setKeyMovesNotes] = useState(false);
  const [scope, setScope] = useState<TransposeScope>("selection");
  const [velocityDefault, setVelocityDefault] = useState(96);
  const scrollerRef = useRef<HTMLDivElement>(null);
  const gridRef = useRef<HTMLDivElement>(null);
  const laneRef = useRef<HTMLDivElement>(null);
  const chordWasOpen = useRef(false);
  useEffect(() => {
    if (chordWasOpen.current && !chordEdit && document.activeElement === document.body) {
      scrollerRef.current?.focus({ preventScroll: true });
    }
    chordWasOpen.current = Boolean(chordEdit);
  }, [chordEdit]);
  const lyricRef = useRef<HTMLInputElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const [viewWidth, setViewWidth] = useState(0);

  // In the full editor, stretch a short score across the dialog. The dialog's width comes from the
  // viewport, so measuring it cannot feed back into itself; inside a canvas node the width follows
  // the content, and fitting there would grow the node without bound.
  useEffect(() => {
    const scroller = scrollerRef.current;
    if (density !== "full" || !scroller || typeof ResizeObserver === "undefined") return undefined;
    const observer = new ResizeObserver(() => setViewWidth(scroller.clientWidth));
    observer.observe(scroller);
    setViewWidth(scroller.clientWidth);
    return () => observer.disconnect();
  }, [density]);

  const beat = beatTicks(score);
  const bar = barTicks(score);
  const total = totalTicks(score);
  const fitBeat = viewWidth > layout.keys ? (viewWidth - layout.keys - 2) / Math.max(1, total / beat) : 0;
  const beatPx = Math.max(layout.beat, fitBeat) * zoom;
  const toX = (ticks: number) => (ticks / beat) * beatPx;
  const snapTicks = Math.max(1, snap);

  const range = useMemo(() => {
    let low = density === "full" ? 36 : 48;
    let high = density === "full" ? 96 : 84;
    for (const t of score.tracks) {
      for (const note of t.notes) {
        low = Math.min(low, note.pitch - 2);
        high = Math.max(high, note.pitch + 2);
      }
    }
    return { low: Math.max(0, low), high: Math.min(127, high) };
  }, [score.tracks, density]);
  const rows = range.high - range.low + 1;
  const gridHeight = rows * layout.row;
  const gridWidth = Math.max(toX(total), 40);
  const selection = useMemo(() => new Set(state.selection), [state.selection]);
  const selected = useMemo(() => selectedNotes(state), [state]);

  const setDrag = (next: Drag | null) => {
    dragRef.current = next;
    setDragState(next);
  };

  // Centre the view on the current track's notes the first time the roll is shown.
  useEffect(() => {
    const scroller = scrollerRef.current;
    if (!scroller) return;
    const pitches = track.notes.map((note) => note.pitch).sort((a, b) => a - b);
    const centre = pitches.length ? pitches[Math.floor(pitches.length / 2)] : 64;
    // Start on a whole row below the sticky ruler and chords, leaving the top key intact.
    const available = scroller.clientHeight - layout.ruler - layout.chords - layout.velocity;
    const rowsAbove = Math.max(0, Math.floor(available / (2 * layout.row)));
    scroller.scrollTop = Math.max(0, range.high - centre - rowsAbove) * layout.row;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!playing || !synth) return undefined;
    let frame = 0;
    const step = () => {
      const tick = synth.currentTick();
      setPlayTick(tick);
      const scroller = scrollerRef.current;
      if (scroller && density === "full") {
        const x = toX(tick) + layout.keys;
        if (x > scroller.scrollLeft + scroller.clientWidth - 40 || x < scroller.scrollLeft + layout.keys) scroller.scrollLeft = Math.max(0, x - layout.keys - 40);
      }
      frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, synth]);

  useEffect(() => () => {
    if (synth?.playing) synth.stop();
  }, [synth]);

  const audioAvailable = Boolean(synth) && ScoreSynth.available();

  const togglePlay = () => {
    if (!synth || !audioAvailable) return;
    if (playing) {
      const tick = synth.currentTick();
      synth.stop();
      setPlaying(false);
      setPlayTick(tick >= total ? 0 : tick);
      return;
    }
    const started = synth.play(score, {
      fromTick: playTick >= total ? 0 : playTick,
      loop,
      metronome,
      muted,
      onEnd: () => {
        setPlaying(false);
        setPlayTick(0);
      },
    });
    setPlaying(started);
  };

  const stopPlayback = () => {
    synth?.stop();
    setPlaying(false);
    setPlayTick(0);
  };

  const audition = (pitch: number) => {
    if (audioAvailable && !playing) synth?.audition(pitch, track.program, track.drum);
  };

  const pointer = (event: { clientX: number; clientY: number }) => {
    const rect = gridRef.current!.getBoundingClientRect();
    return { x: event.clientX - rect.left, y: event.clientY - rect.top };
  };
  const tickAt = (x: number) => Math.max(0, (x / beatPx) * beat);
  const pitchAt = (y: number) => Math.max(0, Math.min(127, range.high - Math.floor(y / layout.row)));
  const focusRoll = () => scrollerRef.current?.focus({ preventScroll: true });

  const onGridPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return;
    focusRoll();
    const { x, y } = pointer(event);
    event.currentTarget.setPointerCapture?.(event.pointerId);
    if (tool === "select" || event.shiftKey) {
      setDrag({ kind: "marquee", x0: x, y0: y, x1: x, y1: y, additive: event.shiftKey });
      return;
    }
    const start = Math.floor(tickAt(x) / snapTicks) * snapTicks;
    const pitch = pitchAt(y);
    setDrag({ kind: "draw", pitch, start, end: start + snapTicks });
    audition(pitch);
  };

  const onNotePointerDown = (event: ReactPointerEvent<HTMLDivElement>, note: ScoreNote) => {
    if (event.button !== 0) return;
    event.stopPropagation();
    focusRoll();
    const rect = event.currentTarget.getBoundingClientRect();
    const nearEnd = rect.width > 6 && event.clientX > rect.right - Math.min(8, rect.width / 3);
    let ids = state.selection;
    if (event.shiftKey || event.metaKey || event.ctrlKey) {
      dispatch({ type: "select", ids: [note.id], mode: "toggle" });
      if (selection.has(note.id)) return;
      ids = [...state.selection, note.id];
    } else if (!selection.has(note.id)) {
      dispatch({ type: "select", ids: [note.id] });
      ids = [note.id];
    }
    gridRef.current?.setPointerCapture?.(event.pointerId);
    const { x, y } = pointer(event);
    setDrag(nearEnd ? { kind: "resize", originX: x, ids, ticks: 0 } : { kind: "move", originX: x, originY: y, ids, ticks: 0, semitones: 0 });
    audition(note.pitch);
  };

  const onGridPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const current = dragRef.current;
    if (!current || current.kind === "velocity") return;
    const { x, y } = pointer(event);
    if (current.kind === "draw") {
      setDrag({ ...current, end: Math.max(current.start + snapTicks, Math.round(tickAt(x) / snapTicks) * snapTicks) });
    } else if (current.kind === "move") {
      const ticks = Math.round(((x - current.originX) / beatPx) * beat / snapTicks) * snapTicks;
      const semitones = -Math.round((y - current.originY) / layout.row);
      if (semitones !== current.semitones) {
        const lead = track.notes.find((note) => note.id === current.ids[0]);
        if (lead) audition(lead.pitch + semitones);
      }
      setDrag({ ...current, ticks, semitones });
    } else if (current.kind === "resize") {
      setDrag({ ...current, ticks: Math.round(((x - current.originX) / beatPx) * beat / snapTicks) * snapTicks });
    } else {
      setDrag({ ...current, x1: x, y1: y });
    }
  };

  const onGridPointerUp = () => {
    const current = dragRef.current;
    setDrag(null);
    if (!current) return;
    if (current.kind === "draw") {
      dispatch({ type: "add", pitch: current.pitch, start: current.start, duration: current.end - current.start, velocity: velocityDefault });
    } else if (current.kind === "move") {
      if (current.ticks || current.semitones) dispatch({ type: "move", ids: current.ids, ticks: current.ticks, semitones: current.semitones });
    } else if (current.kind === "resize") {
      if (current.ticks) dispatch({ type: "resize", ids: current.ids, ticks: current.ticks, minimum: snapTicks });
    } else if (current.kind === "marquee") {
      const [left, right] = [Math.min(current.x0, current.x1), Math.max(current.x0, current.x1)];
      const [top, bottom] = [Math.min(current.y0, current.y1), Math.max(current.y0, current.y1)];
      const ids = track.notes
        .filter((note) => {
          const noteTop = (range.high - note.pitch) * layout.row;
          return toX(noteEnd(note)) > left && toX(note.start) < right && noteTop + layout.row > top && noteTop < bottom;
        })
        .map((note) => note.id);
      dispatch({ type: "select", ids, mode: current.additive ? "add" : "replace" });
    }
  };

  const onVelocityPointerDown = (event: ReactPointerEvent<HTMLDivElement>, note: ScoreNote) => {
    event.stopPropagation();
    const ids = selection.has(note.id) ? state.selection : [note.id];
    if (!selection.has(note.id)) dispatch({ type: "select", ids: [note.id] });
    laneRef.current?.setPointerCapture?.(event.pointerId);
    setDrag({ kind: "velocity", originY: event.clientY, ids, base: note.velocity, velocity: note.velocity });
  };

  const onVelocityPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const current = dragRef.current;
    if (!current || current.kind !== "velocity") return;
    const delta = -Math.round(((event.clientY - current.originY) / layout.velocity) * 127);
    setDrag({ ...current, velocity: Math.max(1, Math.min(127, current.base + delta)) });
  };

  const onVelocityPointerUp = () => {
    const current = dragRef.current;
    setDrag(null);
    if (current?.kind === "velocity" && current.velocity !== current.base) dispatch({ type: "setVelocity", ids: current.ids, velocity: current.velocity });
  };

  const seek = (event: ReactPointerEvent<HTMLDivElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const tick = Math.min(total, Math.max(0, Math.round(((event.clientX - rect.left) / beatPx) * beat / beat) * beat));
    if (playing && synth) {
      synth.stop();
      setPlaying(synth.play(score, { fromTick: tick, loop, metronome, muted, onEnd: () => { setPlaying(false); setPlayTick(0); } }));
    }
    setPlayTick(tick);
  };

  const orderedTrackNotes = useMemo(() => [...track.notes].sort(compareNotes), [track.notes]);

  const stepSelection = (direction: 1 | -1) => {
    if (!orderedTrackNotes.length) return;
    const anchor = selected.length ? orderedTrackNotes.findIndex((note) => note.id === (direction > 0 ? selected[selected.length - 1].id : selected[0].id)) : -1;
    const index = anchor < 0 ? (direction > 0 ? 0 : orderedTrackNotes.length - 1) : Math.max(0, Math.min(orderedTrackNotes.length - 1, anchor + direction));
    const next = orderedTrackNotes[index];
    dispatch({ type: "select", ids: [next.id] });
    audition(next.pitch);
    return next;
  };

  const onKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    const target = event.target as HTMLElement;
    const typing = Boolean(target.closest("input, textarea, select, [contenteditable='true']"));
    const mod = event.ctrlKey || event.metaKey;
    const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
    if (mod && (key === "z" || key === "y")) {
      if (typing) return;
      event.preventDefault();
      dispatch({ type: key === "y" || event.shiftKey ? "redo" : "undo" });
      return;
    }
    if (typing) return;
    if (target.closest("button") && (key === " " || key === "Enter")) return;
    const ids = state.selection;
    const handled = () => {
      event.preventDefault();
      event.stopPropagation();
    };
    if (key === "Delete" || key === "Backspace") {
      if (ids.length) dispatch({ type: "delete", ids });
      handled();
    } else if (key === "ArrowLeft" || key === "ArrowRight") {
      if (!ids.length) return;
      const ticks = key === "ArrowLeft" ? -snapTicks : snapTicks;
      dispatch(event.altKey ? { type: "resize", ids, ticks, minimum: snapTicks } : { type: "move", ids, ticks, semitones: 0 });
      handled();
    } else if (key === "ArrowUp" || key === "ArrowDown") {
      if (!ids.length) return;
      const step = event.shiftKey ? 12 : 1;
      const semitones = key === "ArrowUp" ? step : -step;
      dispatch({ type: "move", ids, ticks: 0, semitones });
      if (selected[0]) audition(selected[0].pitch + semitones);
      handled();
    } else if (key === " ") {
      togglePlay();
      handled();
    } else if (key === "Escape") {
      if (!props.onClose && ids.length) {
        dispatch({ type: "select", ids: [] });
        handled();
      }
    } else if (mod && key === "a") {
      dispatch({ type: "selectAll" });
      handled();
    } else if (mod && key === "d") {
      if (ids.length) dispatch({ type: "duplicate", ids, grid: snapTicks });
      handled();
    } else if (!mod && key === "q") {
      dispatch({ type: "quantize", ids, grid: snapTicks });
      handled();
    } else if (!mod && key === "n") {
      const start = Math.floor(Math.min(playTick, total - snapTicks) / snapTicks) * snapTicks;
      dispatch({ type: "add", pitch: selected[selected.length - 1]?.pitch ?? 60, start: Math.max(0, start), duration: snapTicks, velocity: velocityDefault });
      setPlayTick(Math.max(0, start) + snapTicks);
      handled();
    } else if (key === "]" || key === "[") {
      stepSelection(key === "]" ? 1 : -1);
      handled();
    }
  };

  const preview = (note: ScoreNote): ScoreNote => {
    if (!drag || !selection.has(note.id)) return note;
    if (drag.kind === "move" && drag.ids.includes(note.id)) return { ...note, start: Math.max(0, note.start + drag.ticks), pitch: Math.max(0, Math.min(127, note.pitch + drag.semitones)) };
    if (drag.kind === "resize" && drag.ids.includes(note.id)) return { ...note, duration: Math.max(snapTicks, note.duration + drag.ticks) };
    if (drag.kind === "velocity" && drag.ids.includes(note.id)) return { ...note, velocity: drag.velocity };
    return note;
  };

  const hints = useMemo(() => {
    const list: string[] = [];
    if (options?.monophonic) {
      const overlaps = overlappingNotes(track).length;
      if (overlaps) list.push(`${overlaps} overlapping note${overlaps === 1 ? "" : "s"} in ${track.name}: ${props.targetLabel || "this backend"} takes one note at a time`);
    }
    if (options?.lyrics && !track.drum && track.notes.length) {
      const missing = track.notes.filter((note) => !note.lyric).length;
      if (missing) list.push(`${missing} note${missing === 1 ? "" : "s"} in ${track.name} without a lyric syllable`);
    }
    return list;
  }, [options, track, props.targetLabel]);

  const summary = (state.notice && props.message
    ? `${state.notice} · ${props.message}`
    : state.notice || props.message)
    || (selected.length === 1
      ? `${pitchName(selected[0].pitch, score.key)}, ${position(selected[0].start, bar, beat)}${selected[0].lyric ? `, “${selected[0].lyric}”` : ""}`
      : selected.length
        ? `${selected.length} notes selected`
        : "");

  const gridStyle = {
    "--score-beat": `${beatPx}px`,
    "--score-bar": `${toX(bar)}px`,
    "--score-row": `${layout.row}px`,
    "--score-octave": `${layout.row * 12}px`,
    "--score-octave-offset": `${((range.high + 1) % 12) * layout.row}px`,
    width: `${gridWidth}px`,
    height: `${gridHeight}px`,
  } as CSSProperties;

  const playBar = Math.min(score.bars - 1, Math.floor(playTick / bar));
  const single = selected.length === 1 ? selected[0] : null;

  const button = (labelText: string, onClick: () => void, content: string, extra: { disabled?: boolean; pressed?: boolean; title?: string; key?: string | number } = {}) => (
    <button
      key={extra.key}
      type="button"
      className={`score-button${extra.pressed ? " is-active" : ""}`}
      aria-label={labelText}
      title={extra.title || labelText}
      aria-pressed={extra.pressed}
      disabled={extra.disabled}
      onClick={onClick}
    >{content}</button>
  );

  return (
    <div className={`score-editor score-editor--${density} nodrag nowheel`} onKeyDown={onKeyDown}>
      <div className="score-toolbar" role="toolbar" aria-label={`${props.label} tools`}>
        {button(playing ? "Pause preview" : "Play preview", togglePlay, playing ? "❚❚" : "▶", { disabled: !audioAvailable, pressed: playing, title: audioAvailable ? undefined : "Audio preview needs Web Audio" })}
        {density === "full" ? button("Stop and rewind", stopPlayback, "■", { disabled: !audioAvailable }) : null}
        {density === "full" ? button("Loop preview", () => setLoop((value) => !value), "⟲", { pressed: loop }) : null}
        {density === "full" ? button("Metronome", () => setMetronome((value) => !value), "♩", { pressed: metronome }) : null}
        {button("Undo", () => dispatch({ type: "undo" }), "↶", { disabled: !state.past.length, title: "Undo (Ctrl+Z)" })}
        {button("Redo", () => dispatch({ type: "redo" }), "↷", { disabled: !state.future.length, title: "Redo (Ctrl+Shift+Z)" })}
        <select className="score-select" aria-label="Snap" value={snap} onChange={(event) => setSnap(Number(event.target.value))}>
          {snapOptions(score).map((option) => <option key={option.label} value={option.ticks}>{option.label}</option>)}
        </select>
        <select className="score-select" aria-label="Track" value={state.track} onChange={(event) => dispatch({ type: "selectTrack", index: Number(event.target.value) })}>
          {score.tracks.map((item, index) => <option key={index} value={index}>{item.name}{item.drum ? " (drums)" : ""}</option>)}
        </select>
        {density === "full" ? (
          <>
            {button("Select tool", () => setTool(tool === "select" ? "draw" : "select"), "⬚", { pressed: tool === "select", title: "Select tool: drag to select (Shift-drag works with the draw tool too)" })}
            {button("Zoom out", () => setZoom((value) => Math.max(0.3, value / 1.25)), "−")}
            {button("Zoom in", () => setZoom((value) => Math.min(4, value * 1.25)), "+")}
            <input ref={fileRef} type="file" hidden accept=".mid,.midi,.abc,.musicxml,.xml,.mxl" onChange={(event) => {
              const file = event.target.files?.[0];
              if (file) props.onImport?.(file);
              event.target.value = "";
            }} />
            {props.onImport ? button("Import MIDI, MusicXML or ABC", () => fileRef.current?.click(), "Import…") : null}
            {props.onExport ? (
              <select className="score-select" aria-label="Export" value="" onChange={(event) => {
                if (event.target.value) props.onExport?.(event.target.value as ScoreExportFormat);
              }}>
                <option value="">Export…</option>
                <option value="midi">MIDI (.mid)</option>
                <option value="musicxml">MusicXML</option>
                <option value="abc">ABC</option>
                <option value="yue2_abc">YuE2 ABC</option>
              </select>
            ) : null}
            {props.onValidate ? button(`Check with ${props.targetLabel || "the backend"}`, props.onValidate, `Check${props.targetLabel ? ` for ${props.targetLabel}` : ""}`, { disabled: Boolean(props.busy) }) : null}
          </>
        ) : null}
        {props.onExpand ? button("Open the full score editor", props.onExpand, "⤢") : null}
        {props.onClose ? button("Close the score editor", props.onClose, "✕", { title: "Close (Esc)" }) : null}
      </div>

      {density === "full" ? (
        <div className="score-toolbar score-toolbar--settings">
          <label className="score-control">Title
            <input key={`title-${score.title}`} className="score-input score-input--wide" defaultValue={score.title} onBlur={(event) => dispatch({ type: "setTitle", title: event.target.value })}
              onKeyDown={(event) => event.key === "Enter" && (event.target as HTMLInputElement).blur()} />
          </label>
          <label className="score-control">Tempo
            <input key={`tempo-${score.tempo}`} className="score-input score-input--number" type="number" min={20} max={400} step={1} defaultValue={score.tempo}
              onBlur={(event) => event.target.value && dispatch({ type: "setTempo", tempo: Number(event.target.value) })}
              onKeyDown={(event) => event.key === "Enter" && (event.target as HTMLInputElement).blur()} />
          </label>
          <span className="score-control">Meter
            <select className="score-select" aria-label="Beats per bar" value={score.meter[0]} onChange={(event) => dispatch({ type: "setMeter", meter: [Number(event.target.value), score.meter[1]] })}>
              {Array.from({ length: 16 }, (_v, i) => i + 1).map((n) => <option key={n} value={n}>{n}</option>)}
            </select>
            <span aria-hidden>/</span>
            <select className="score-select" aria-label="Beat unit" value={score.meter[1]} onChange={(event) => dispatch({ type: "setMeter", meter: [score.meter[0], Number(event.target.value)] })}>
              {[2, 4, 8, 16].map((n) => <option key={n} value={n}>{n}</option>)}
            </select>
          </span>
          <span className="score-control">Key
            <select className="score-select" aria-label="Key" value={score.key} onChange={(event) => dispatch({ type: "setKey", key: event.target.value, transpose: keyMovesNotes })}>
              <optgroup label="Major">{MAJOR_KEYS.map((key) => <option key={key} value={key}>{key}</option>)}</optgroup>
              <optgroup label="Minor">{MINOR_KEYS.map((key) => <option key={key} value={key}>{key}</option>)}</optgroup>
            </select>
            <label className="score-check-inline"><input type="checkbox" checked={keyMovesNotes} onChange={(event) => setKeyMovesNotes(event.target.checked)} />move notes</label>
          </span>
          <span className="score-control" aria-label="Bars">Bars {score.bars}
            {button(`Insert a bar before bar ${playBar + 1}`, () => dispatch({ type: "insertBar", at: playBar }), "+ before")}
            {button(`Delete bar ${playBar + 1}`, () => dispatch({ type: "deleteBar", at: playBar }), "− bar", { disabled: score.bars <= 1 })}
            {button("Add a bar at the end", () => dispatch({ type: "insertBar", at: score.bars }), "+ end")}
          </span>
          <span className="score-control">Transpose
            <select className="score-select" aria-label="Transpose what" value={scope} onChange={(event) => setScope(event.target.value as TransposeScope)}>
              <option value="selection">selection</option>
              <option value="track">track</option>
              <option value="all">all tracks</option>
            </select>
            {[-12, -1, 1, 12].map((step) => button(`Transpose ${step > 0 ? "up" : "down"} ${Math.abs(step)} semitone${Math.abs(step) === 1 ? "" : "s"}`, () => dispatch({ type: "transpose", semitones: step, scope }), step > 0 ? `+${step}` : String(step), { disabled: scope === "selection" && !selected.length, key: step }))}
          </span>
        </div>
      ) : null}

      {density === "full" ? (
        <div className="score-toolbar score-toolbar--track">
          <label className="score-control">Track name
            <input key={`name-${state.track}-${track.name}`} className="score-input" defaultValue={track.name} onBlur={(event) => dispatch({ type: "updateTrack", index: state.track, patch: { name: event.target.value || track.name } })}
              onKeyDown={(event) => event.key === "Enter" && (event.target as HTMLInputElement).blur()} />
          </label>
          <label className="score-control" title={GM_FAMILIES[Math.floor(track.program / 8)]}>Program
            <input key={`program-${state.track}-${track.program}`} className="score-input score-input--number" type="number" min={0} max={127} defaultValue={track.program} disabled={track.drum}
              onBlur={(event) => dispatch({ type: "updateTrack", index: state.track, patch: { program: Number(event.target.value) } })}
              onKeyDown={(event) => event.key === "Enter" && (event.target as HTMLInputElement).blur()} />
            <span className="score-muted">{track.drum ? "drum kit" : GM_FAMILIES[Math.floor(track.program / 8)]}</span>
          </label>
          <label className="score-check-inline"><input type="checkbox" checked={track.drum} onChange={(event) => dispatch({ type: "updateTrack", index: state.track, patch: { drum: event.target.checked } })} />drums</label>
          <label className="score-check-inline"><input type="checkbox" checked={muted.has(state.track)} onChange={(event) => setMuted((current) => {
            const next = new Set(current);
            if (event.target.checked) next.add(state.track); else next.delete(state.track);
            return next;
          })} />mute in preview</label>
          {button("Add a track", () => dispatch({ type: "addTrack" }), "+ track")}
          {button("Add a drum track", () => dispatch({ type: "addTrack", drum: true }), "+ drums")}
          {button(`Remove ${track.name}`, () => dispatch({ type: "removeTrack", index: state.track }), "Remove track", { disabled: score.tracks.length <= 1 })}
          <label className="score-control">New note velocity
            <input className="score-input score-input--number" type="number" min={1} max={127} value={velocityDefault} onChange={(event) => setVelocityDefault(Math.max(1, Math.min(127, Number(event.target.value) || 96)))} />
          </label>
        </div>
      ) : null}

      <div
        ref={scrollerRef}
        className="score-roll"
        tabIndex={0}
        role="application"
        aria-roledescription="piano roll"
        aria-label={`${props.label}: ${track.name}, ${track.notes.length} notes. Click to draw, drag to move, drag a note's right edge to resize, arrows move the selection, Delete removes it, brackets step through notes, Space plays.`}
      >
        <div className="score-roll-inner" style={{ gridTemplateColumns: `${layout.keys}px ${gridWidth}px`, gridTemplateRows: `${layout.ruler}px ${layout.chords}px ${gridHeight}px ${layout.velocity}px` }}>
          <div className="score-corner" />
          <div className="score-ruler" onPointerDown={seek} aria-hidden>
            {Array.from({ length: score.bars }, (_v, index) => (
              <span key={index} className="score-ruler-bar" style={{ left: toX(index * bar), width: toX(bar) }}>{index + 1}</span>
            ))}
            <span className="score-ruler-head" style={{ left: toX(playTick) }} />
          </div>
          <div className="score-corner score-corner--chords" style={{ top: layout.ruler }}>{layout.chords ? <span>Chords</span> : null}</div>
          <div className="score-chords" style={{ top: layout.ruler }}>
            {layout.chords ? Array.from({ length: score.bars * score.meter[0] }, (_v, index) => {
              const cellBar = Math.floor(index / score.meter[0]);
              const cellBeat = index % score.meter[0];
              const chord = score.chords.find((item) => item.bar === cellBar && item.beat === cellBeat);
              const editing = chordEdit && chordEdit.bar === cellBar && chordEdit.beat === cellBeat;
              const style = { left: toX(index * beat), width: beatPx };
              if (editing) {
                return (
                  <input key={index} className="score-chord-input" style={style} autoFocus aria-label={`Chord at bar ${cellBar + 1} beat ${cellBeat + 1}`} value={chordEdit.value}
                    onChange={(event) => setChordEdit({ ...chordEdit, value: event.target.value })}
                    onBlur={() => { dispatch({ type: "setChord", bar: cellBar, beat: cellBeat, symbol: chordEdit.value }); setChordEdit(null); }}
                    onKeyDown={(event) => {
                      if (event.key === "Enter") (event.target as HTMLInputElement).blur();
                      if (event.key === "Escape") {
                        event.preventDefault();
                        event.stopPropagation();
                        setChordEdit(null);
                      }
                    }} />
                );
              }
              return (
                <button key={index} type="button" className={`score-chord${chord ? " has-chord" : ""}${cellBeat === 0 ? " is-downbeat" : ""}`} style={style}
                  aria-label={chord ? `Chord ${chord.symbol} at bar ${cellBar + 1} beat ${cellBeat + 1}; edit` : `Add a chord at bar ${cellBar + 1} beat ${cellBeat + 1}`}
                  onClick={() => setChordEdit({ bar: cellBar, beat: cellBeat, value: chord?.symbol || "" })}
                >{chord?.symbol || ""}</button>
              );
            }) : null}
          </div>
          <div className="score-keys" aria-hidden>
            {Array.from({ length: rows }, (_v, index) => {
              const pitch = range.high - index;
              return (
                <div key={pitch} className={`score-key${isBlackKey(pitch) ? " is-black" : ""}`} style={{ height: layout.row }} onPointerDown={() => audition(pitch)}>
                  {pitch % 12 === 0 && layout.row >= 8 ? <span>{pitchName(pitch)}</span> : null}
                </div>
              );
            })}
          </div>
          <div
            ref={gridRef}
            className={`score-grid${tool === "select" ? " is-selecting" : ""}`}
            style={gridStyle}
            onPointerDown={onGridPointerDown}
            onPointerMove={onGridPointerMove}
            onPointerUp={onGridPointerUp}
            onPointerCancel={() => setDrag(null)}
            data-testid="score-grid"
          >
            {score.tracks.map((other, index) => index === state.track || muted.has(index) ? null : other.notes.map((note) => (
              <div key={`ghost-${index}-${note.id}`} className="score-note score-note--ghost" style={{ left: toX(note.start), top: (range.high - note.pitch) * layout.row, width: Math.max(2, toX(note.duration)), height: layout.row }} />
            )))}
            {track.notes.map((original) => {
              const note = preview(original);
              const width = Math.max(3, toX(note.duration));
              const isSelected = selection.has(note.id);
              return (
                <div
                  key={note.id}
                  className={`score-note${isSelected ? " is-selected" : ""}${track.drum ? " is-drum" : ""}`}
                  style={{ left: toX(note.start), top: (range.high - note.pitch) * layout.row, width, height: layout.row, "--score-velocity": note.velocity / 127 } as CSSProperties}
                  role="button"
                  tabIndex={-1}
                  aria-pressed={isSelected}
                  aria-label={`${pitchName(note.pitch, score.key)}, ${position(note.start, bar, beat)}, ${Math.round((note.duration / beat) * 100) / 100} beats${note.lyric ? `, lyric ${note.lyric}` : ""}`}
                  data-note-id={note.id}
                  onPointerDown={(event) => onNotePointerDown(event, original)}
                  onContextMenu={(event) => {
                    event.preventDefault();
                    dispatch({ type: "delete", ids: [original.id] });
                  }}
                  onDoubleClick={() => {
                    setTimeout(() => lyricRef.current?.focus(), 0);
                  }}
                >
                  {note.lyric && width > 12 ? <span className="score-note-lyric">{note.lyric}</span> : null}
                </div>
              );
            })}
            {drag?.kind === "draw" ? (
              <div className="score-note is-drawing" style={{ left: toX(drag.start), top: (range.high - drag.pitch) * layout.row, width: toX(drag.end - drag.start), height: layout.row }} />
            ) : null}
            {drag?.kind === "marquee" ? (
              <div className="score-marquee" style={{ left: Math.min(drag.x0, drag.x1), top: Math.min(drag.y0, drag.y1), width: Math.abs(drag.x1 - drag.x0), height: Math.abs(drag.y1 - drag.y0) }} />
            ) : null}
            <div className="score-playhead" style={{ left: toX(playTick) }} aria-hidden />
          </div>
          <div className="score-corner score-corner--velocity">{layout.velocity ? <span>Vel</span> : null}</div>
          <div ref={laneRef} className="score-velocity" onPointerMove={onVelocityPointerMove} onPointerUp={onVelocityPointerUp} onPointerCancel={() => setDrag(null)}>
            {layout.velocity ? track.notes.map((original) => {
              const note = preview(original);
              return (
                <div key={note.id} className={`score-velocity-bar${selection.has(note.id) ? " is-selected" : ""}`}
                  style={{ left: toX(note.start), height: `${(note.velocity / 127) * 100}%` }}
                  title={`Velocity ${note.velocity}`}
                  onPointerDown={(event) => onVelocityPointerDown(event, original)} />
              );
            }) : null}
          </div>
        </div>
      </div>

      {density === "full" ? (
        <div className="score-selection" aria-label="Selected notes">
          {selected.length ? (
            <>
              <strong>{selected.length === 1 ? pitchName(selected[0].pitch, score.key) : `${selected.length} notes`}</strong>
              <label className="score-control">Velocity
                <input className="score-input score-input--number" type="number" min={1} max={127} value={selected[0].velocity}
                  onChange={(event) => event.target.value && dispatch({ type: "setVelocity", ids: state.selection, velocity: Number(event.target.value) })} />
              </label>
              {single ? (
                <label className="score-control score-lyric">Lyric
                  <input ref={lyricRef} className="score-input" value={single.lyric} maxLength={32} placeholder="syllable"
                    onChange={(event) => dispatch({ type: "setLyric", id: single.id, lyric: event.target.value })}
                    onKeyDown={(event) => {
                      if (event.key === "Enter") {
                        event.preventDefault();
                        stepSelection(1);
                      }
                    }} />
                </label>
              ) : null}
              <label className="score-control">Syllables
                <input className="score-input score-input--wide" value={syllables} placeholder="one syllable per note, separated by spaces" onChange={(event) => setSyllables(event.target.value)} />
              </label>
              {button("Write the syllables onto the notes from the first selected note on", () => {
                const words = syllables.trim().split(/\s+/).filter(Boolean);
                if (words.length) dispatch({ type: "fillLyrics", fromId: selected[0].id, syllables: words });
              }, "Fill lyrics", { disabled: !syllables.trim() })}
              {button("Quantize the selection to the snap", () => dispatch({ type: "quantize", ids: state.selection, grid: snapTicks }), "Quantize")}
              {button("Duplicate the selection", () => dispatch({ type: "duplicate", ids: state.selection, grid: snapTicks }), "Duplicate")}
              {button("Delete the selection", () => dispatch({ type: "delete", ids: state.selection }), "Delete")}
            </>
          ) : (
            <span className="score-muted">Click the grid to draw; Shift-drag or the select tool to pick several; right-click a note to delete it; double-click a note to type its lyric; N adds a note at the playhead.</span>
          )}
        </div>
      ) : null}

      {hints.length ? <ul className="score-hints">{hints.map((hint) => <li key={hint}>{hint}</li>)}</ul> : null}
      <div className="score-status" role="status" aria-live="polite">{props.busy || summary}</div>

      {density === "full" && props.validation ? (
        <ul className={`score-checks${props.validation.ok ? " is-ok" : " is-failed"}`} aria-label={`Checks for ${props.targetLabel || props.validation.target}`}>
          {props.validation.checks.map((check) => (
            <li key={check.id} className={`score-check score-check--${check.status}`}>
              <span className="score-check-mark" aria-hidden>{CHECK_MARK[check.status]}</span>
              <strong>{check.label}</strong>
              <span className="score-check-status">{check.status}</span>
              {check.detail ? <span className="score-check-detail">{check.detail}</span> : null}
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}
