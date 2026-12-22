"""Importing the vendored Composer's Assistant pipeline and running it without REAPER.

Two pipelines are vendored: the 2.x plugin's at vendor/ComposersAssistant and the 1.1.3 plugin's at
vendor/ComposersAssistant/v1. Each checkpoint runs with the pipeline of its own release (`PIPELINES`), because their
training example builders differ. Both import each other by bare name (`import midisong as ms`) and import some
lazily, inside functions (`import unjoined_vocab_tokenizer`, `import miditoolkit`, `import portion`). So:

* the code directory is on `sys.path` and the modules are in `sys.modules` only inside `activated()`; everything the
  pipeline does runs inside it, so a lazy import always finds its module, and no generic name (`constants`,
  `midisong`) is left behind for another backend - or the other pipeline - to trip over;
* `mytrackviewstuff` and `mymidistuff` do `from reaper_python import *`; a stand-in satisfies that. The 1.1.3 write-back
  module also reads one REAPER setting at import (`get_ext_state(..., default_value='Yes')`); the stand-in reports no
  stored setting, so upstream's own default applies. Nothing else on this path calls REAPER.
"""

from __future__ import annotations

import copy
import os
import sys
import tempfile
import types
from bisect import bisect_right
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.composers_assistant import MAX_LEN, PIPELINES, TOP_P

COMMON_MODULES = ("constants", "containers", "midisong", "preprocessing_functions", "encoding_functions", "nn_str_functions",
                  "nn_training_functions", "tokenizer_functions", "unjoined_vocab_tokenizer", "spm_train_functions",
                  "myfunctions", "mymidistuff", "mytrackviewstuff", "midi_inst_to_name")
# 2.x names the write-back module `rpr_ca_functions`; 1.1.3 names it `rpr_composer_assistant_functions`.
WRITE_BACK_MODULES = ("rpr_ca_functions", "rpr_composer_assistant_functions")
MODULES = COMMON_MODULES + WRITE_BACK_MODULES
_LOADED: dict[str, SimpleNamespace] = {}


def vendor_root(config: Any) -> Path:
    """The vendored pipeline of the configured checkpoint's release.

    `trainer.vendor_repo` names vendor/ComposersAssistant (or, for 1.1.3, its `v1` subdirectory directly). A pipeline
    from the other release is refused rather than run: its examples are not what the checkpoint was trained on.
    """
    vendor = config.trainer.vendor_repo
    subdir, write_back = PIPELINES.get(config.trainer.model_variant, ("", WRITE_BACK_MODULES[0]))
    if vendor is None:
        raise ConfigError("Composer's Assistant's vendored source is missing: vendor/ComposersAssistant")
    base = Path(vendor)
    candidates = [base / subdir, base] if subdir else [base]
    for root in candidates:
        if (root / "encoding_functions.py").is_file() and (root / f"{write_back}.py").is_file():
            return root
    raise ConfigError(f"Composer's Assistant's vendored source for {config.trainer.model_variant} is missing: expected "
                      f"{base / subdir if subdir else base} with encoding_functions.py and {write_back}.py")


def _stand_in() -> types.ModuleType:
    module = types.ModuleType("reaper_python")
    module.RPR_HasExtState = lambda *args, **kwargs: False
    return module


def load_vendor(vendor: Path) -> SimpleNamespace:
    import importlib

    key = str(Path(vendor).resolve())
    if key in _LOADED:
        return _LOADED[key]
    write_back = next((name for name in WRITE_BACK_MODULES if (Path(key) / f"{name}.py").is_file()), None)
    if write_back is None:
        raise ConfigError(f"No Composer's Assistant write-back module in {key}")
    names = (*COMMON_MODULES, write_back)
    before = set(sys.modules)
    saved = {name: sys.modules.get(name) for name in (*MODULES, "reaper_python")}
    for name in (*MODULES, "reaper_python"):
        sys.modules.pop(name, None)
    sys.modules["reaper_python"] = _stand_in()
    sys.path.insert(0, key)
    try:
        loaded = {name: importlib.import_module(name) for name in names}
        introduced = {name: sys.modules[name] for name in (*names, "reaper_python")}
    finally:
        sys.path.remove(key)
        for name in set(sys.modules) - before:
            if name in (*MODULES, "reaper_python"):
                del sys.modules[name]
        for name, module in saved.items():
            if module is not None:
                sys.modules[name] = module
            else:
                sys.modules.pop(name, None)
    upstream = SimpleNamespace(path=key, modules=introduced, write_back=loaded[write_back], **loaded)
    _LOADED[key] = upstream
    return upstream


@contextmanager
def activated(upstream: Any):
    saved = {name: sys.modules.get(name) for name in (*MODULES, "reaper_python")}
    for name in MODULES:
        sys.modules.pop(name, None)
    sys.modules.update(upstream.modules)
    sys.path.insert(0, upstream.path)
    try:
        yield upstream
    finally:
        sys.path.remove(upstream.path)
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def tokenizer(upstream: Any) -> Any:
    with activated(upstream):
        return upstream.tokenizer_functions.get_tokenizer()


def load_model(root: Path, device: Any) -> Any:
    import json

    from safetensors.torch import load_file
    from transformers import T5Config, T5ForConditionalGeneration

    config = T5Config(**json.loads((root / "config.json").read_text(encoding="utf-8")))
    model = T5ForConditionalGeneration(config)
    state = load_file(str(root / "model.safetensors"))
    missing, unexpected = model.load_state_dict(state, strict=False)
    # The released configs leave `tie_word_embeddings` at T5's default (tied): the embeddings and the output head are
    # one tensor, stored once as `shared.weight`. Only those aliases may be absent, and only when the config ties them.
    tied = ("encoder.embed_tokens.weight", "decoder.embed_tokens.weight") + (("lm_head.weight",) if config.tie_word_embeddings else ())
    unexplained = [name for name in missing if name not in tied]
    if unexplained or unexpected:
        raise ConfigError(f"Composer's Assistant weights do not match the model: missing {unexplained[:4]}, unexpected {unexpected[:4]}")
    model.tie_weights()
    if config.tie_word_embeddings and model.lm_head.weight.data_ptr() != model.shared.weight.data_ptr():
        raise ConfigError("Composer's Assistant output head is not tied to the shared embedding after loading")
    return model.to(device)


def load_song(upstream: Any, midi_path: Path) -> Any:
    """Upstream's cleaning and quantisation; returns the measure-by-measure song, or raises."""
    with activated(upstream):
        song = upstream.preprocessing_functions.load_and_clean_midisongbymeasure_from_midi_path(str(midi_path))
    if song is None or not song.tracks:
        raise ConfigError(f"Composer's Assistant could not read notes from {midi_path}")
    return song


def save_dict(upstream: Any, midi_path: Path) -> dict | None:
    """The cleaned song as upstream stores it, or None for a file upstream cannot read.

    2.x catches an unreadable file itself and returns None; 1.1.3 raises, so the same outcome is produced here.
    """
    with activated(upstream):
        try:
            _, data = upstream.preprocessing_functions.preprocess_midi_to_save_dict(str(midi_path))
        except Exception:  # noqa: BLE001 - mirrors 2.x's own skip of unreadable files
            return None
    return data


def infill_prompt(upstream: Any, song: Any, masks: list[tuple[int, int]], measure_slice: tuple[int, int]) -> str:
    with activated(upstream):
        prompt, _ = upstream.encoding_functions.encode_midisongbymeasure_with_masks(
            song, note_off_treatment="duration", mask_locations=list(masks), measure_slice=measure_slice,
            include_heads_for_empty_masked_measures=True, return_labels_too=False)
    return prompt


def choose_slice(upstream: Any, tok: Any, song: Any, masks: list[tuple[int, int]], start: int, end: int) -> tuple[tuple[int, int], str]:
    """Widen the context around the rewritten measures, one measure each side, while the prompt fits MAX_LEN."""
    n_measures = song.get_n_measures()
    best = (start, end)
    prompt = infill_prompt(upstream, song, masks, best)
    if len(tok.Encode(prompt)) > MAX_LEN:
        raise ConfigError(f"The {end - start} measures to rewrite already exceed {MAX_LEN} tokens; rewrite fewer measures or tracks")
    lo, hi = start, end
    while lo > 0 or hi < n_measures:
        lo, hi = max(0, lo - 1), min(n_measures, hi + 1)
        candidate = infill_prompt(upstream, song, masks, (lo, hi))
        if len(tok.Encode(candidate)) > MAX_LEN:
            break
        best, prompt = (lo, hi), candidate
    return best, prompt


def generate_fill(model: Any, tok: Any, prompt: str, temperature: float, device: Any) -> str:
    import torch

    input_ids = torch.tensor([tok.Encode(prompt)], dtype=torch.long, device=device)
    with torch.no_grad():
        output = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), num_return_sequences=1,
                                do_sample=True, temperature=temperature, top_p=TOP_P, min_length=10,
                                max_new_tokens=2 * MAX_LEN, decoder_start_token_id=tok.pad_id(), pad_token_id=tok.pad_id(),
                                bos_token_id=tok.bos_id(), eos_token_id=tok.eos_id(), use_cache=True)
    return tok.Decode([int(x) for x in output[0][1:]])


def write_fill(upstream: Any, song: Any, masks: list[tuple[int, int]], output: str) -> dict[str, int]:
    """Each `<extra_id_N>` span replaces the notes of masks[N]; returns how many cells and notes were written.

    Both releases number the extra ids of a prompt in the order the cells appear in it - measure by measure, track by
    track within a measure - and `masks` is built in that same order.
    """
    endpoints = song.get_measure_endpoints()
    mask_set = set(masks)
    anchors = _anchor_intervals(song, mask_set, endpoints)
    with activated(upstream):
        spans = upstream.nn_str_functions.instructions_by_extra_id(output)
        cells = notes = 0
        for index, (track_i, measure_i) in enumerate(masks):
            instructions = spans.get(f"<extra_id_{index}>")
            if instructions is None:
                continue
            cell = song.tracks[track_i][measure_i]
            if not cell.note_ons:
                # write_to_S_for_variation takes velocities from the notes it replaces and fails on an empty cell;
                # a placeholder carrying the track's average velocity is read, then removed like any replaced note.
                velocities = [n.vel for bar in song.tracks[track_i] for n in bar.note_ons]
                velocity = round(sum(velocities) / len(velocities)) if velocities else 96
                used = [n.noteidx for track in song.tracks for bar in track for n in bar.note_ons + bar.note_offs]
                cell.note_ons.append(upstream.midisong.NoteOn(pitch=60, vel=velocity, click=0, noteidx=max(used, default=-1) + 1))
            existing_ids = {
                n.noteidx for bar in song.tracks[track_i] for n in bar.note_ons + bar.note_offs
            }
            upstream.write_back.write_to_S_for_variation(song, measure_i, track_i, instructions)
            notes += _constrain_generated_pairs(
                song, track_i, measure_i, existing_ids, endpoints, anchors.get(track_i, ()),
            )
            cells += 1
    if _anchor_intervals(song, mask_set, endpoints) != anchors:
        raise ConfigError("Composer's Assistant write-back changed an unmasked in-memory note")
    return {"cells_written": cells, "notes_written": notes, "cells_requested": len(masks)}


def _anchor_intervals(song: Any, masks: set[tuple[int, int]], endpoints: list[int]) -> dict[int, tuple[tuple[int, int, int], ...]]:
    """Original same-track intervals whose onsets are outside the requested cells."""
    result: dict[int, tuple[tuple[int, int, int], ...]] = {}
    for track_i, track in enumerate(song.tracks):
        offs = {
            n.noteidx: endpoints[measure_i] + n.click
            for measure_i, bar in enumerate(track)
            for n in bar.note_offs
        }
        rows = []
        for measure_i, bar in enumerate(track):
            if (track_i, measure_i) in masks:
                continue
            for note in bar.note_ons:
                end = offs.get(note.noteidx)
                if end is not None:
                    rows.append((note.pitch, endpoints[measure_i] + note.click, end))
        result[track_i] = tuple(rows)
    return result


def _constrain_generated_pairs(
    song: Any, track_i: int, measure_i: int, existing_ids: set[int], endpoints: list[int],
    anchors: tuple[tuple[int, int, int], ...],
) -> int:
    """Keep new pairs inside their requested cell without changing original anchors.

    A decoded span belongs to exactly one extra-id cell. Upstream accepts waits and
    durations beyond that cell and later normalises the whole track, which can shorten
    or erase unmasked same-pitch notes. Only newly allocated pairs are clipped or
    discarded here; pre-existing notes are never rewritten.
    """
    track = song.tracks[track_i]
    cell = track[measure_i]
    length = endpoints[measure_i + 1] - endpoints[measure_i]
    new_ons = [n for n in cell.note_ons if n.noteidx not in existing_ids]
    new_ids = {n.noteidx for n in new_ons}
    offs = {
        n.noteidx: n
        for bar in track
        for n in bar.note_offs
        if n.noteidx in new_ids
    }
    keep: set[int] = set()
    start_of_cell = endpoints[measure_i]
    for note in new_ons:
        off = offs.get(note.noteidx)
        if off is None or not 0 <= note.click < length:
            continue
        off.click = min(off.click, length)
        if off.click <= note.click:
            continue
        start, end = start_of_cell + note.click, start_of_cell + off.click
        if any(pitch == note.pitch and anchor_start < end and start < anchor_end
               for pitch, anchor_start, anchor_end in anchors):
            continue
        keep.add(note.noteidx)
    for bar in track:
        bar.note_ons = [n for n in bar.note_ons if n.noteidx not in new_ids or n.noteidx in keep]
        bar.note_offs = [n for n in bar.note_offs if n.noteidx not in new_ids or n.noteidx in keep]
    return len(keep)


def _raw_dump(upstream: Any, song: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with activated(upstream):
        # Upstream implements recursive __copy__ methods for MidiSongByMeasure,
        # ByMeasureTrack, Track, and every event type. Convert that isolated copy
        # explicitly, then restore the chronological precondition documented by
        # upstream fix_note_overlaps(). Write-back appends decoded notes after
        # later unmasked measures, so the normalized list is not otherwise
        # guaranteed to be ordered by click.
        isolated = copy.copy(song)
        normalized = upstream.midisong.MidiSong.from_MidiSongByMeasure(
            isolated, consume_calling_song=False,
        )
        for track in normalized.tracks:
            track.sort_notes()
            upstream.midisong.fix_note_overlaps(track.notes)
            # MIDI cannot represent an end at or before its note-on.  Upstream's
            # overlap pass can create exactly that when decoded same-pitch notes
            # share an onset.  miditoolkit writes the equal-tick note-off first;
            # its later FIFO reload then leaves the note-on open and consumes a
            # real anchor's note-off.  Drop only those unencodable notes from this
            # isolated serialization copy, before the vendor dump repeats the
            # idempotent overlap pass.
            track.notes = [note for note in track.notes if note.end > note.click]
        normalized.dump(filename=str(path))


def _midi_anchor_rows(path: Path, endpoints: list[int], masks: set[tuple[int, int]]) -> tuple[tuple[int, int, bool, int, int, int, int], ...]:
    import miditoolkit

    midi = miditoolkit.MidiFile(str(path))
    rows = []
    for track_i, instrument in enumerate(midi.instruments):
        for note in instrument.notes:
            measure_i = bisect_right(endpoints, note.start) - 1
            if (track_i, measure_i) not in masks:
                rows.append((track_i, int(instrument.program), bool(instrument.is_drum), int(note.pitch),
                             int(note.start), int(note.end - note.start), int(note.velocity)))
    return tuple(sorted(rows))


def canonical_anchors(upstream: Any, song: Any, masks: list[tuple[int, int]]) -> tuple[tuple[int, int, bool, int, int, int, int], ...]:
    """The exact unmasked tuples produced by upstream's canonical dump."""
    with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        _raw_dump(upstream, song, temporary)
        return _midi_anchor_rows(temporary, song.get_measure_endpoints(), set(masks))
    finally:
        temporary.unlink(missing_ok=True)


def dump(upstream: Any, song: Any, path: Path, *, masks: list[tuple[int, int]] | None = None,
         expected_anchors: tuple[tuple[int, int, bool, int, int, int, int], ...] | None = None) -> None:
    """Atomically dump, optionally refusing any change to canonical unmasked anchors."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".mid", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        _raw_dump(upstream, song, temporary)
        if masks is not None and expected_anchors is not None:
            actual = _midi_anchor_rows(temporary, song.get_measure_endpoints(), set(masks))
            if actual != expected_anchors:
                raise ConfigError(
                    "Composer's Assistant generation changed notes outside the requested track-measure cells "
                    f"({len(expected_anchors)} anchors before, {len(actual)} after); output was not published"
                )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
