"""Tests for the Composer's Assistant backend (plugin releases 2.1 and 1.1.3).

Pinned here: both vendored pipelines import and run without REAPER and leave no generic module names behind, their
in-code vocabularies are the same 1,944 tokens, each variant runs with its own release's pipeline and refuses the other,
1.1.3's builder emits no 2.x instructions, padding follows `batch_padder`, the prompt numbers extra ids in the order the
masks are listed, and a generated span lands in the cell its extra id was assigned to - including a cell that was empty.
None of it needs the model weights.
"""

from __future__ import annotations

import hashlib
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "ComposersAssistant"
VENDOR_V1 = VENDOR / "v1"
PIPELINES = pytest.mark.parametrize("vendor", [VENDOR, VENDOR_V1], ids=["2.x", "1.1.3"])


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.composers_assistant_assets import RELEASE, RELEASE_V1, VARIANT_FILES, expected_files

    assert len(RELEASE[2]) == 40 and len(RELEASE_V1[2]) == 40
    assert set(VARIANT_FILES) == {"composers-assistant-2.1-infill", "composers-assistant-2.1-infill-small", "composers-assistant-1.1.3-infill"}
    for spec in VARIANT_FILES.values():
        assert spec["archive"][1] > 100_000_000 and len(spec["archive"][2]) == 64
        assert spec["weights"][0] > 100_000_000 and len(spec["weights"][1]) == 64
    assert VARIANT_FILES["composers-assistant-1.1.3-infill"]["release"] == RELEASE_V1
    # 1.1.3 ships no generation config, so none is expected
    assert "generation_config.json" not in expected_files("composers-assistant-1.1.3-infill")


def _notice_hashes(notice: str, heading: str) -> dict[str, str]:
    section = notice.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]
    return dict(re.findall(r"\| `([^`]+)` \| `([0-9a-f]{64})` \|", section))


def test_notices_separate_upstream_and_redistributed_hashes() -> None:
    for vendor in (VENDOR, VENDOR_V1):
        notice = (vendor / "UPSTREAM_NOTICE.md").read_text(encoding="utf-8")
        upstream = _notice_hashes(notice, "Upstream file SHA-256")
        redistributed = _notice_hashes(notice, "Redistributed file SHA-256")
        files = {path.name for path in vendor.iterdir() if path.is_file() and path.name != "UPSTREAM_NOTICE.md"}

        assert upstream.keys() == redistributed.keys() == files
        for name in files:
            assert redistributed[name] == hashlib.sha256((vendor / name).read_bytes()).hexdigest()

        if vendor == VENDOR:
            assert upstream["constants.py"] == "61198c91c7e73d987857d482cf816664068f9c1ea5377e8e406abc2faed13d00"
            assert redistributed["constants.py"] == "400b972bbd1177abc354bc9b4e2a6c232330b77aaec990f157928afe3ebd68dc"
            assert upstream["constants.py"] != redistributed["constants.py"]
            assert redistributed["rpr_ca_functions.py"] == "ae517da1bdd165ebd1a3e7d90a591cea2fdcde2e3fc9087455594c29b856f9e4"
            assert upstream["rpr_ca_functions.py"] != redistributed["rpr_ca_functions.py"]
            assert redistributed["nn_training_functions.py"] == "92a04d0da519191c44c371bf2df9b204fa6fd72506ed8e806777752c56876a93"
            assert upstream["nn_training_functions.py"] != redistributed["nn_training_functions.py"]
            assert all(upstream[name] == redistributed[name] for name in files - {"constants.py", "rpr_ca_functions.py", "nn_training_functions.py"})
        else:
            assert upstream["constants.py"] == "b7e68d53ebf31573022c41128431390241b2ac01a243f0cc0583aba4224f73f2"
            assert redistributed["constants.py"] == "e5b3f289bbee99b75d1cba353934107740d579b97146e5ef0ea46ca02e50ed7e"
            assert upstream["constants.py"] != redistributed["constants.py"]
            assert all(upstream[name] == redistributed[name] for name in files - {"constants.py"})


def _config(variant: str = "composers-assistant-2.1-infill", vendor: Path | None = VENDOR, **section):
    from arrietty.config_composers_assistant import ComposersAssistantConfig

    return SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(model_variant=variant, vendor_repo=vendor),
                           dataset=SimpleNamespace(manifest_csv=None), composers_assistant=ComposersAssistantConfig(**section))


def test_config_validation() -> None:
    from arrietty.config_composers_assistant import ComposersAssistantConfig, validate_composers_assistant_config

    validate_composers_assistant_config(_config())
    validate_composers_assistant_config(_config("composers-assistant-1.1.3-infill"))
    with pytest.raises(ConfigError, match="start_measure"):
        validate_composers_assistant_config(_config(start_measure=4, end_measure=4))
    with pytest.raises(ConfigError, match="32 measures"):
        validate_composers_assistant_config(_config(start_measure=0, end_measure=40))
    with pytest.raises(ConfigError, match="Unsupported"):
        validate_composers_assistant_config(_config("composers-assistant-1.0"))
    assert ComposersAssistantConfig.from_dict({"tracks": "0, 2"}, base_dir=ROOT).tracks == [0, 2]


def test_each_variant_runs_with_its_own_release_pipeline() -> None:
    from arrietty.training.composers_assistant_runtime import vendor_root

    assert vendor_root(_config()) == VENDOR
    assert vendor_root(_config("composers-assistant-2.1-infill-small")) == VENDOR
    assert vendor_root(_config("composers-assistant-1.1.3-infill")) == VENDOR_V1
    assert vendor_root(_config("composers-assistant-1.1.3-infill", vendor=VENDOR_V1)) == VENDOR_V1
    with pytest.raises(ConfigError, match="rpr_ca_functions.py"):
        vendor_root(_config("composers-assistant-2.1-infill", vendor=VENDOR_V1))
    with pytest.raises(ConfigError, match="missing"):
        vendor_root(_config("composers-assistant-1.1.3-infill", vendor=None))


def _upstream(vendor: Path = VENDOR):
    pytest.importorskip("miditoolkit")
    pytest.importorskip("portion")
    pytest.importorskip("torch")
    from arrietty.training import composers_assistant_runtime as runtime

    return runtime, runtime.load_vendor(vendor)


def test_both_pipelines_import_without_reaper_share_a_vocabulary_and_leave_no_names_behind() -> None:
    runtime, v2 = _upstream(VENDOR)
    _, v1 = _upstream(VENDOR_V1)
    assert v1.write_back.__name__ == "rpr_composer_assistant_functions" and v2.write_back.__name__ == "rpr_ca_functions"
    assert v1.midisong is not v2.midisong
    tok1, tok2 = runtime.tokenizer(v1), runtime.tokenizer(v2)
    assert tok1.vocab_size() == tok2.vocab_size() == 1944 and tok1.pad_id() == 3 and tok1.eos_id() == 2
    assert [tok1.Decode([i]) for i in range(1944)] == [tok2.Decode([i]) for i in range(1944)]
    for name in (*runtime.MODULES, "reaper_python"):
        assert name not in sys.modules, name


def _song(tmp_path: Path) -> Path:
    import miditoolkit

    midi = miditoolkit.MidiFile(ticks_per_beat=480)
    piano = miditoolkit.Instrument(program=0, name="piano")
    bass = miditoolkit.Instrument(program=33, name="bass")
    for bar in range(8):
        for beat in range(4):
            start = (bar * 4 + beat) * 480
            piano.notes.append(miditoolkit.Note(velocity=80, pitch=60 + (bar + beat) % 7, start=start, end=start + 400))
        if bar != 5:  # bar 5 of the bass is empty
            bass.notes.append(miditoolkit.Note(velocity=90, pitch=36 + bar % 5, start=bar * 1920, end=bar * 1920 + 1800))
    midi.instruments = [piano, bass]
    path = tmp_path / "song.mid"
    midi.dump(str(path))
    return path


def test_padding_follows_batch_padder() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.composers_assistant_data import collate

    batch = collate([{"input_ids": [5, 6, 7], "labels": [8, 2]}, {"input_ids": [5], "labels": [9, 10, 2]}], pad_id=3, device=torch.device("cpu"))
    assert batch["input_ids"].tolist() == [[5, 6, 7], [5, 3, 3]]
    assert batch["labels"].tolist() == [[8, 2, -100], [9, 10, 2]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]


@PIPELINES
def test_generated_spans_land_in_their_cells_including_an_empty_one(tmp_path: Path, vendor: Path) -> None:
    runtime, upstream = _upstream(vendor)
    song = runtime.load_song(upstream, _song(tmp_path))
    bass = next(i for i, t in enumerate(song.tracks) if t.inst != 0)
    empty_bar = next(m for m in range(song.get_n_measures()) if not song.tracks[bass][m].note_ons)
    masks = [(0, 2), (bass, empty_bar)]
    output = ";<extra_id_0>;d:12;N:64;w:24;N:67;<extra_id_1>;d:48;N:40"
    written = runtime.write_fill(upstream, song, masks, output)
    assert written == {"cells_written": 2, "notes_written": 3, "cells_requested": 2}
    assert sorted(n.pitch for n in song.tracks[0][2].note_ons) == [64, 67]
    assert [n.pitch for n in song.tracks[bass][empty_bar].note_ons] == [40]
    assert song.tracks[bass][empty_bar].note_ons[0].vel == 90  # the track's own velocity, not a default
    runtime.dump(upstream, song, tmp_path / "out.mid")
    assert (tmp_path / "out.mid").stat().st_size > 50


def _boundary_song(tmp_path: Path) -> Path:
    import miditoolkit

    midi = miditoolkit.MidiFile(ticks_per_beat=24)
    midi.time_signature_changes = [miditoolkit.TimeSignature(4, 4, 0)]
    lead = miditoolkit.Instrument(program=0, name="lead")
    harmony = miditoolkit.Instrument(program=48, name="harmony")
    for measure in range(6):
        start = measure * 96
        lead.notes.append(miditoolkit.Note(velocity=82, pitch=72 + measure % 3, start=start + 24, end=start + 36))
        harmony.notes.append(miditoolkit.Note(velocity=74, pitch=48 + measure, start=start + 12, end=start + 72))
    # An immutable anchor whose onset is in measure 1 and whose tail crosses into
    # requested measure 2. A same-pitch generated note at measure 2's start must
    # be discarded rather than shortening this anchor during upstream dump.
    lead.notes.append(miditoolkit.Note(velocity=91, pitch=64, start=180, end=210))
    midi.instruments = [lead, harmony]
    path = tmp_path / "boundary-song.mid"
    midi.dump(str(path))
    return path


def _event_snapshot(song) -> tuple:
    rows = []
    for track_i, track in enumerate(song.tracks):
        for measure_i, measure in enumerate(track):
            for kind in ("note_ons", "note_offs"):
                for order, event in enumerate(getattr(measure, kind)):
                    rows.append((track_i, measure_i, kind, order, type(event).__name__, event.noteidx,
                                 event.pitch, getattr(event, "vel", None), event.click))
    return tuple(rows)


@PIPELINES
def test_raw_dump_is_repeatable_without_mutating_measure_events(tmp_path: Path, vendor: Path) -> None:
    runtime, upstream = _upstream(vendor)
    song = runtime.load_song(upstream, _boundary_song(tmp_path))
    before = _event_snapshot(song)

    first = tmp_path / "first.mid"
    second = tmp_path / "second.mid"
    runtime._raw_dump(upstream, song, first)
    assert _event_snapshot(song) == before
    runtime._raw_dump(upstream, song, second)
    assert _event_snapshot(song) == before
    assert first.read_bytes() == second.read_bytes()

    endpoints = song.get_measure_endpoints()
    assert runtime._midi_anchor_rows(first, endpoints, set()) == runtime._midi_anchor_rows(second, endpoints, set())


@PIPELINES
def test_generated_pairs_are_cell_bounded_and_dump_preserves_every_anchor(tmp_path: Path, vendor: Path) -> None:
    import miditoolkit

    runtime, upstream = _upstream(vendor)
    song = runtime.load_song(upstream, _boundary_song(tmp_path))
    assert song.get_n_measures() >= 6
    assert song.get_measure_endpoints()[:5] == [0, 96, 192, 288, 384]
    masks = [(0, 2)]
    expected = runtime.canonical_anchors(upstream, song, masks)
    # N:64 overlaps the crossing anchor; N:70 has an overlong duration; N:71
    # starts exactly at the next cell after the accumulated waits.
    output = ";<extra_id_0>;d:200;N:64;w:12;N:70;w:84;N:71"
    written = runtime.write_fill(upstream, song, masks, output)
    assert written == {"cells_written": 1, "notes_written": 1, "cells_requested": 1}

    target = tmp_path / "bounded.mid"
    runtime.dump(upstream, song, target, masks=masks, expected_anchors=expected)
    reloaded = miditoolkit.MidiFile(str(target))
    assert runtime._midi_anchor_rows(target, song.get_measure_endpoints(), set(masks)) == expected
    generated = [n for n in reloaded.instruments[0].notes if 192 <= n.start < 288]
    assert [(n.pitch, n.start, n.end) for n in generated] == [(70, 204, 288)]
    assert reloaded.instruments[0].notes == sorted(
        reloaded.instruments[0].notes, key=lambda note: (note.start, note.pitch, note.velocity, note.end)
    )
    assert any(inst.program == 48 and inst.notes for inst in reloaded.instruments)


@PIPELINES
def test_same_onset_generated_duplicates_cannot_consume_later_anchor_note_off(
    tmp_path: Path, vendor: Path,
) -> None:
    import miditoolkit

    runtime, upstream = _upstream(vendor)
    song = runtime.load_song(upstream, _boundary_song(tmp_path))
    assert song.get_n_measures() >= 6
    assert song.get_measure_endpoints()[:5] == [0, 96, 192, 288, 384]
    masks = [(0, 2)]
    expected = runtime.canonical_anchors(upstream, song, masks)

    # Both generated pitch-72 notes start at the beginning of measure 2. The
    # shorter one becomes zero-duration during overlap resolution; a later
    # unmasked pitch-72 anchor starts in measure 3.
    written = runtime.write_fill(
        upstream, song, masks, ";<extra_id_0>;d:12;N:72;d:96;N:72",
    )
    assert written == {"cells_written": 1, "notes_written": 2, "cells_requested": 1}
    source_after_write = _event_snapshot(song)
    generated_ids = {
        note.noteidx for note in song.tracks[0][2].note_ons
        if note.pitch == 72
    }
    assert len(generated_ids) == 2

    target = tmp_path / "same-onset.mid"
    runtime.dump(upstream, song, target, masks=masks, expected_anchors=expected)
    assert _event_snapshot(song) == source_after_write
    assert {
        note.noteidx for note in song.tracks[0][2].note_ons if note.pitch == 72
    } == generated_ids
    assert runtime._midi_anchor_rows(
        target, song.get_measure_endpoints(), set(masks),
    ) == expected

    reloaded = miditoolkit.MidiFile(str(target))
    pitch_72 = [note for note in reloaded.instruments[0].notes if note.pitch == 72]
    assert [(note.start, note.end) for note in pitch_72] == [
        (24, 36), (192, 288), (312, 324),
    ]
    assert all(note.end > note.start for note in reloaded.instruments[0].notes)


@PIPELINES
def test_anchor_mismatch_refuses_publication(tmp_path: Path, vendor: Path) -> None:
    runtime, upstream = _upstream(vendor)
    song = runtime.load_song(upstream, _boundary_song(tmp_path))
    masks = [(0, 2)]
    target = tmp_path / "must-not-exist.mid"
    with pytest.raises(ConfigError, match="outside the requested"):
        runtime.dump(upstream, song, target, masks=masks, expected_anchors=())
    assert not target.exists()
    assert not list(tmp_path.glob(".must-not-exist.mid.*.mid"))


@PIPELINES
def test_the_infill_prompt_numbers_extra_ids_in_mask_order(tmp_path: Path, vendor: Path) -> None:
    runtime, upstream = _upstream(vendor)
    tok = runtime.tokenizer(upstream)
    song = runtime.load_song(upstream, _song(tmp_path))
    masks = [(t, m) for m in (1, 2) for t in range(len(song.tracks))]  # the order generation builds them in
    (lo, hi), prompt = runtime.choose_slice(upstream, tok, song, masks, 1, 3)
    assert lo <= 1 and hi >= 3
    assert [int(n) for n in re.findall(r"<extra_id_(\d+)>", prompt)] == list(range(len(masks)))
    # each extra id sits in the measure of its mask: the ids of measure 1 come before the ";M" heading measure 2
    measures = prompt.split(";M:")
    first = next(i for i, part in enumerate(measures) if "<extra_id_0>" in part)
    assert all(f"<extra_id_{k}>" in measures[first] for k in range(len(song.tracks)))
    assert tok.unk_id() not in tok.Encode(prompt)


def test_the_1_1_3_builder_emits_no_2x_instructions(tmp_path: Path) -> None:
    runtime, v1 = _upstream(VENDOR_V1)
    _, v2 = _upstream(VENDOR)
    from arrietty.training.composers_assistant_data import epoch_examples

    path = _song(tmp_path)
    drawn = {}
    for name, upstream in (("1.1.3", v1), ("2.x", v2)):
        tok = runtime.tokenizer(upstream)
        random.seed(0)
        examples = epoch_examples(upstream, tok, [(path.name, runtime.save_dict(upstream, path))], 1, 1.0)
        assert examples, name
        drawn[name] = [tok.Decode(e["input_ids"]) for e in examples]
    assert not any("<instruction_" in text for text in drawn["1.1.3"])
    assert any("<instruction_" in text for text in drawn["2.x"])


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.config_composers_assistant import PIPELINES as pipelines, VARIANTS
    from arrietty.model_backends import composers_assistant as backend

    assert backend.ADAPTER_TARGETS == "q,k,v,o"
    assert backend_attribute("composers_assistant", "READINESS") is backend.READINESS
    assert set(pipelines) == set(VARIANTS)


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/composers_assistant.py", "src/arrietty/configs/composers_assistant.py",
                 "src/arrietty/assets/composers_assistant.py", "src/arrietty/training/composers_assistant.py",
                 "src/arrietty/training/composers_assistant_data.py", "src/arrietty/training/composers_assistant_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
