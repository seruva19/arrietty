/**
 * Embedded Piano Roll dock & accessible full-screen ScoreEditor dialog for Arrange MIDI clips.
 */
import { useCallback, useEffect, useMemo, useReducer, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { createPortal } from "react-dom";
import type { DawClip, DawMidiNote, DawTrack } from "./dawProjectState";
import { dawNotesToScore, mergeEditedMidiNotes, midiNotesEqual } from "./dawScoreAdapter";
import { ScoreEditor } from "../score/ScoreEditor";
import { createEditorState, editorReducer, type EditorAction } from "../score/score-editor-state";
import { ScoreSynth } from "../score/score-synth";

const FOCUSABLE =
  "button:not([disabled]), input:not([disabled]):not([type='hidden']):not([hidden]), select:not([disabled]), [tabindex='0']";

interface ArrangeMidiDockProps {
  selectedTrack: DawTrack | null;
  selectedClip: DawClip | null;
  bpm: number;
  timeSigNum: number;
  timeSigDen: number;
  onCommitNotes: (trackId: string, clipId: string, notes: DawMidiNote[]) => void;
  onAddSampleNote: () => void;
  onModalOpenChange: (open: boolean) => void;
}

export function ArrangeMidiDock({
  selectedTrack,
  selectedClip,
  bpm,
  timeSigNum,
  timeSigDen,
  onCommitNotes,
  onAddSampleNote,
  onModalOpenChange,
}: ArrangeMidiDockProps) {
  const isMidiClip = Boolean(selectedTrack && selectedTrack.kind === "midi" && selectedClip && selectedClip.kind === "midi");
  const activeTake = useMemo(
    () => (isMidiClip && selectedClip ? selectedClip.takes.find((t) => t.id === selectedClip.active_take_id) ?? null : null),
    [isMidiClip, selectedClip],
  );
  const clipNotes = useMemo(() => activeTake?.notes ?? [], [activeTake]);
  const clipOffsetSec = selectedClip?.offset_sec ?? 0;

  const initialScore = useMemo(
    () =>
      dawNotesToScore(clipNotes, {
        bpm,
        timeSigNum,
        timeSigDen,
        title: selectedClip?.name ?? "Clip MIDI",
        durationSec: selectedClip?.duration_sec ?? 4,
        offsetSec: clipOffsetSec,
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );

  const [scoreState, scoreDispatch] = useReducer(editorReducer, initialScore, createEditorState);
  const [expanded, setExpanded] = useState(false);

  const synthRef = useRef<ScoreSynth | null>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const returnFocusRef = useRef<HTMLElement | null>(null);
  const expandButtonRef = useRef<HTMLButtonElement>(null);
  const userMutatedRef = useRef(false);
  const baselineQuantizedNotesRef = useRef<DawMidiNote[]>(
    mergeEditedMidiNotes(clipNotes, initialScore, { offsetSec: clipOffsetSec }),
  );
  const lastClipKeyRef = useRef<string>("");
  const lastSyncedNotesRef = useRef<DawMidiNote[]>(clipNotes);

  const handleScoreDispatch = useCallback((action: EditorAction) => {
    userMutatedRef.current = true;
    scoreDispatch(action);
  }, []);

  if (!synthRef.current && ScoreSynth.available()) {
    synthRef.current = new ScoreSynth();
  }

  useEffect(() => () => {
    synthRef.current?.dispose();
    synthRef.current = null;
    onModalOpenChange(false);
  }, [onModalOpenChange]);

  // Sync external clip/take/BPM changes into ScoreEditor without pushing undo history
  const clipKey = isMidiClip && selectedTrack && selectedClip
    ? `${selectedTrack.id}:${selectedClip.id}:${selectedClip.active_take_id}:${bpm}:${timeSigNum}/${timeSigDen}:${clipOffsetSec}`
    : "";

  useEffect(() => {
    if (!isMidiClip || !selectedClip) {
      lastClipKeyRef.current = "";
      setExpanded(false);
      return;
    }
    const keyChanged = clipKey !== lastClipKeyRef.current;
    const notesChanged = !midiNotesEqual(clipNotes, lastSyncedNotesRef.current);
    if (!keyChanged && !notesChanged) return;

    lastClipKeyRef.current = clipKey;
    lastSyncedNotesRef.current = clipNotes;
    userMutatedRef.current = false;
    const nextScore = dawNotesToScore(clipNotes, {
      bpm,
      timeSigNum,
      timeSigDen,
      title: selectedClip.name,
      durationSec: selectedClip.duration_sec,
      offsetSec: clipOffsetSec,
    });
    baselineQuantizedNotesRef.current = mergeEditedMidiNotes(clipNotes, nextScore, { offsetSec: clipOffsetSec });
    scoreDispatch({ type: "replace", score: nextScore, record: false });
  }, [isMidiClip, selectedClip, clipKey, clipNotes, bpm, timeSigNum, timeSigDen, clipOffsetSec]);

  // Sync local ScoreEditor mutations back to the DAW clip (only after explicit user edits)
  useEffect(() => {
    if (!isMidiClip || !selectedTrack || !selectedClip) return;
    if (!userMutatedRef.current) return;
    userMutatedRef.current = false;
    const converted = mergeEditedMidiNotes(clipNotes, scoreState.score, { offsetSec: clipOffsetSec });
    if (midiNotesEqual(converted, baselineQuantizedNotesRef.current)) return;
    baselineQuantizedNotesRef.current = converted;
    lastSyncedNotesRef.current = converted;
    onCommitNotes(selectedTrack.id, selectedClip.id, converted);
  }, [scoreState.score, isMidiClip, selectedTrack, selectedClip, clipNotes, clipOffsetSec, onCommitNotes]);

  const modalActive = expanded && isMidiClip && Boolean(selectedClip);

  useEffect(() => {
    onModalOpenChange(modalActive);
    if (modalActive) {
      dialogRef.current?.focus();
    }
  }, [modalActive, onModalOpenChange]);

  const openModal = () => {
    returnFocusRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    setExpanded(true);
  };

  const closeModal = () => {
    setExpanded(false);
    window.setTimeout(() => (returnFocusRef.current ?? expandButtonRef.current)?.focus(), 0);
  };

  const trapFocus = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    const key = event.key.toLowerCase();
    if ((event.ctrlKey || event.metaKey) && (key === "z" || key === "y")) {
      event.stopPropagation();
      if (!event.defaultPrevented && event.target === event.currentTarget) {
        event.preventDefault();
        handleScoreDispatch({ type: key === "y" || event.shiftKey ? "redo" : "undo" });
      }
      return;
    }
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      closeModal();
      return;
    }
    if (event.key !== "Tab" || !dialogRef.current) return;
    const items = [...dialogRef.current.querySelectorAll<HTMLElement>(FOCUSABLE)];
    if (!items.length) return;
    const first = items[0];
    const last = items[items.length - 1];
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  };

  return (
    <div className="arrange-card arrange-midi-dock" data-score-editor="true">
      <div className="arrange-field-row">
        <h4>
          MIDI Piano Roll {selectedClip && isMidiClip ? `— ${selectedClip.name} (${clipNotes.length} notes)` : ""}
        </h4>
        <div className="arrange-transport-group">
          <button
            type="button"
            className="arrange-btn arrange-btn--xs"
            disabled={!selectedTrack || selectedTrack.kind !== "midi"}
            onClick={onAddSampleNote}
          >
            + Add Note
          </button>
          <button
            ref={expandButtonRef}
            type="button"
            className="arrange-btn arrange-btn--xs"
            disabled={!isMidiClip}
            onClick={expanded ? closeModal : openModal}
          >
            {expanded ? "Close Full Editor" : "Full Piano Roll"}
          </button>
        </div>
      </div>

      {isMidiClip && selectedClip ? (
        expanded ? (
          <div className="arrange-field-label">Editing "{selectedClip.name}" in the full Piano Roll dialog.</div>
        ) : (
          <div className="arrange-score-host">
            <ScoreEditor
              label={selectedClip.name}
              state={scoreState}
              dispatch={handleScoreDispatch}
              density="compact"
              synth={synthRef.current}
              onExpand={openModal}
            />
          </div>
        )
      ) : (
        <span className="arrange-field-label">
          {selectedTrack?.kind === "midi"
            ? 'Click "+ Add Note" or extract MIDI to create a clip and open the Piano Roll.'
            : "Select a MIDI track and clip to edit notes in the Piano Roll."}
        </span>
      )}

      {expanded && isMidiClip && selectedClip
        ? createPortal(
            <div
              className="score-modal-backdrop"
              onMouseDown={(event) => {
                if (event.target === event.currentTarget) closeModal();
              }}
            >
              <div
                ref={dialogRef}
                className="score-modal nokey"
                data-score-editor="true"
                role="dialog"
                aria-modal="true"
                aria-label={`${selectedClip.name} MIDI piano roll editor`}
                tabIndex={-1}
                onKeyDown={trapFocus}
              >
                <ScoreEditor
                  label={selectedClip.name}
                  state={scoreState}
                  dispatch={handleScoreDispatch}
                  density="full"
                  synth={synthRef.current}
                  onClose={closeModal}
                />
              </div>
            </div>,
            document.body,
          )
        : null}
    </div>
  );
}
