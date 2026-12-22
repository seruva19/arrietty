'''Hand-maintained operating guidance included in generated node references.'''

REFERENCE_LINKS = (
    'For fields and ports, use the [common node reference](docs/common/nodes.md); '
    'each [backend setup](docs/backends/README.md) links its own node reference.'
)

GLOSSARY_SECTION = r'''<a id="glossary"></a>
## Glossary

- **Workflow:** An editable graph.
- **Template:** A reusable graph starting point.
- **Run:** A single execution of a workflow.
- **Validate:** Checks and compiles a workflow without starting a job; this
  does not guarantee runtime success or model quality.

The node library's execution groups classify roles, not exclusive uses:

- **Trainer:** Training sinks and explicit training, loss, LoRA, optimizer,
  checkpoint, and objective roles.
- **Sampler:** Explicit prompt, sampler, guidance, timestep, conditioning,
  style, and generation roles.
- **Runtime:** Runtime controls and shared or ambiguous input, data,
  preparation, recipe, output, tracking, and base-asset settings. These can
  also supply training data or execution setup.
'''

MEMORY_SECTION = r'''<a id="memory-controls"></a>
## Memory controls

Memory and optimization controls depend on the selected backend and operation.
The catalog below describes the available fields; it is not a guarantee that a
particular host can execute them. Precision, gradient checkpointing, frozen-weight
quantization, phase offload, block swapping, and precomputation can trade compute
or transfers for memory when supported.

Unsupported requests normally fail closed. The configuration flags
`quantization_fail_if_unsupported`, `phase_offload_fail_if_unsupported`,
`precompute_fail_if_unsupported`, `offload_encoder_fail_if_unsupported`,
`block_swap_fail_if_unsupported`, and `gradient_checkpointing_fail_if_unsupported`
default to true. Explicitly setting the applicable flag to false permits an
unsupported request to become a no-op; keep the default unless that is intended.
Check the selected backend's setup and the connected nodes' fields before a run.
'''

SCORE_SECTION = r'''<a id="score-editor"></a>
## Score editor

Some symbolic inputs offer a **Score Editor** field: a compact piano roll in the
node and inspector, and a full dialog opened with **Open editor** or the expand
button. A score containing notes takes precedence over the node's path or ABC
text; **Clear** returns control to those inputs. At workflow compilation the
score is materialized under the run output's `scores/` directory, named by its
content, and the backend reads the resulting input through its usual path.

Requirements depend on the consumer. For example, Composer's Assistant measure
bounds count bars; Anticipatory infill bounds are seconds at the score tempo;
and the selected Music Transformer checkpoint determines how its score is used.
Theme Transformer requires three note-bearing tracks named MELODY, BRIDGE, and
PIANO in that order. NNSVS requires one melody with a Japanese kana syllable on
every note. YuE2's native ABC uses two monophonic melodies on a 32nd grid for
Chain of Thought melody or full. Consult the relevant backend node reference and
setup for its current fields and input requirements.

### Editing

- **Draw:** click an empty cell and drag to set length; notes snap to **Snap**.
- **Select:** click a note, Shift-click to toggle, or Shift-drag/use the select
  tool to draw a selection box.
- **Move or resize:** drag a note to move the selection; drag its right edge to
  change length. Right-click a note or press Delete to remove it.
- **Velocity:** drag bars in the velocity lane or type a value for the selection.
- **Lyrics:** double-click a note and type its syllable; Enter advances. **Fill
  lyrics** writes space-separated syllables starting at the first selected note.
- **Chords:** click a beat in the chord lane and enter a symbol such as `Am7` or
  `G/B`.
- **Score settings:** change title, tempo, meter, or key; optionally move notes
  to the new key, insert or delete bars at the playhead, or transpose a selection,
  track, or the score. Drum tracks stay put when transposing.
- **Tracks:** switch, rename, set the General MIDI program, mark drums, mute in
  preview, add, or remove tracks.
- **Preview:** Play, Stop, Loop, and Metronome use a small browser synthesizer.
  This sketches the arrangement; it is not the backend's generated result.

| Keys | Action |
| --- | --- |
| Left / right | Move the selection by the snap; with Alt, shorten / lengthen |
| Up / down | Move a semitone; with Shift, an octave |
| Delete, Backspace | Delete the selection |
| Ctrl+Z, Ctrl+Shift+Z / Ctrl+Y | Undo, redo |
| Ctrl+A, Ctrl+D | Select all, duplicate |
| Q | Quantize the selection or track to the snap |
| N | Add a note at the playhead |
| [ and ] | Select the previous / next note |
| Space | Play or pause |
| Escape | Clear the selection, then close the full editor |

### Checking, importing, and exporting

**Check for …** uses the backend's reader where the server environment has it:
Composer's Assistant's cleaned song loader, the anticipation library's
`midi_to_events`, Sinsy's full-context label extraction for NNSVS, or YuE2's
request and two-voice ABC checks. Results can be passed, failed, warning, or
skipped. A skipped check identifies a missing dependency and is not a pass.

**Import** reads MIDI (`.mid`), MusicXML (`.musicxml`, `.xml`, compressed
`.mxl`), and ABC (`.abc`). Unsupported information is dropped with a note,
including tempo and meter changes after the first, repeats (read once), grace
notes, and chord symbols between beats. **Export** writes MIDI, MusicXML, ABC,
or YuE2's ABC.

The node stores canonical JSON with `"format": "arrietty.score"` and
`"version": 1`: tempo, meter, key, bars, tracks and notes in integer ticks at
480 per quarter note, velocity, optional lyrics, and optional chord symbols on
a bar and beat. Arrietty and `arrietty.score_model` produce the same canonical
document.
'''
