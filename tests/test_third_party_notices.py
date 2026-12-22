from __future__ import annotations

from dataclasses import replace
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
NOTICE = ROOT / 'THIRD_PARTY_NOTICES.md'
SCRIPT = ROOT / 'scripts/generate_third_party_notices.py'


def _load_generator():
    spec = importlib.util.spec_from_file_location('third_party_notice_generator', SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


GENERATOR = _load_generator()

# This reviewed baseline detects omission of any of the real 106 entries. New
# registry IDs remain permitted when their metadata is added; there is no cap.
BASELINE_IDS = frozenset('''
acestep anticipatory anyaccomp aria arranger audiogen audioldm audioldm2 audiox
chatmusician coconet composers_assistant dance_diffusion ddsp_piano ddsp_svc
ddsp_timbre deepafx_st diffrhythm diffrhythm2 diffsinger espnet_svs ezaudio
fish_diffusion fluxmusic folkrnn freesvc funmusic gansynth giantmusic heartlib
hq_svc jasco jukebox lada_band llambada lumina_t2music m2ugen magenta_rnn
magnet melodyt5 midi_ddsp midi_llm midigpt ming_omni_tts minimax_music3
mlp_singer moonbeam mulacover mupt muse musecoco musecontrollite musegran
musemorphose music_transformer musicgen musicgen_style musicldm musicon_gen
musicvae musika mustango nnsvs notagen notochord nsynth openmusic orpheus
phraseldm pop2piano prompt_singer rave riffusion rift_svc rule_guided_music rvc
samoye_svc seedvc shao songbloom songcomposer songecho songgen songgeneration
sonicmaster spectrogram_diffusion stable_audio3 stable_audio_open stylesinger
tango tango2 tangoflux tcsinger text2score textune themetransformer tria
tunesformer ultimate_drums vampnet versband vidmuse yingmusic_singer
yingmusic_singer_v1 yue yue2
'''.split())


def _inputs():
    from arrietty.backend_provenance import PROVENANCE
    from arrietty.backend_readiness import backend_release_readiness
    from arrietty.model_backends.registry import iter_backend_modules
    from arrietty.vendor_assets import BUNDLED_VENDOR_DIRS, USER_PROVISIONED_VENDOR_DIRS, VENDOR_SOURCES

    return (
        iter_backend_modules(), PROVENANCE, VENDOR_SOURCES,
        BUNDLED_VENDOR_DIRS, USER_PROVISIONED_VENDOR_DIRS, backend_release_readiness,
    )


def _row(table: str, backend: str) -> str:
    return next(line for line in table.splitlines() if line.startswith(f'| `{backend}` |'))


def test_real_metadata_covers_reviewed_106_and_exact_runtime_registry():
    modules, records, sources, bundled, users, readiness = _inputs()
    ids = [module.BACKEND for module in modules]
    metadata_ids = [record.backend for record in records]
    assert len(BASELINE_IDS) == 106
    assert BASELINE_IDS <= set(ids)
    assert len(ids) == len(set(ids))
    assert len(metadata_ids) == len(set(metadata_ids))
    assert set(metadata_ids) == set(ids)
    for record in records:
        assert record.upstreams and record.supply_note.strip() and record.source_paths
        assert record.source_paths[0] == f'src/arrietty/model_backends/{record.backend}.py'
        assert all(label.strip() and url.startswith('https://') for label, url in record.upstreams)
    table = GENERATOR.render_table(modules, records, sources, bundled, users, readiness)
    rows = table.splitlines()[2:]
    assert len(rows) == len(ids)
    assert [line.split('`')[1] for line in rows] == sorted(ids)
    assert all(line.count('|') == 5 for line in rows)


def test_actual_notice_cli_check_is_current_and_read_only():
    before = NOTICE.read_bytes()
    result = subprocess.run(
        [sys.executable, str(SCRIPT), '--check'], cwd=ROOT,
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert NOTICE.read_bytes() == before
    assert not GENERATOR.is_stale(before, GENERATOR.render_table(*_inputs()))


def test_missing_real_metadata_and_registry_drift_are_rejected():
    modules, records, sources, bundled, users, readiness = _inputs()
    omitted = tuple(record for record in records if record.backend != 'acestep')
    with pytest.raises(ValueError, match='missing metadata IDs.*acestep'):
        GENERATOR.render_table(modules, omitted, sources, bundled, users, readiness)
    with pytest.raises(ValueError, match='duplicate metadata IDs'):
        GENERATOR.render_table(modules, records + records[:1], sources, bundled, users, readiness)
    new_module = SimpleNamespace(BACKEND='new_backend', GRAPH_NAME='New backend')
    with pytest.raises(ValueError, match='missing metadata IDs.*new_backend'):
        GENERATOR.render_table(modules + (new_module,), records, sources, bundled, users, readiness)
    with pytest.raises(ValueError, match='stale metadata IDs'):
        GENERATOR.render_table(modules[1:], records, sources, bundled, users, readiness)


def test_omitted_actual_row_makes_check_fail_without_writing(tmp_path):
    table = GENERATOR.render_table(*_inputs())
    original = NOTICE.read_bytes()
    row = _row(table, 'acestep').encode('utf-8')
    assert original.count(row) == 1
    start = original.index(row)
    end = start + len(row)
    ending = b'\r\n' if original[end:end + 2] == b'\r\n' else b'\n'
    assert original[end:end + len(ending)] == ending
    omitted = original[:start] + original[end + len(ending):]
    assert GENERATOR.is_stale(omitted, table)
    path = tmp_path / 'THIRD_PARTY_NOTICES.md'
    path.write_bytes(omitted)
    assert GENERATOR.main(['--check'], notice_path=path) == 1
    assert path.read_bytes() == omitted


def test_changed_current_terms_make_actual_table_stale():
    modules, records, sources, bundled, users, readiness = _inputs()

    def changed(backend):
        descriptor = dict(readiness(backend))
        if backend == 'acestep':
            descriptor['terms'] = 'Changed terms for drift test.'
        return descriptor

    table = GENERATOR.render_table(modules, records, sources, bundled, users, changed)
    assert 'Changed terms for drift test.' in _row(table, 'acestep')
    assert GENERATOR.is_stale(NOTICE.read_bytes(), table)


def test_multiple_upstreams_and_correct_musika_project():
    table = GENERATOR.render_table(*_inputs())
    audiox = _row(table, 'audiox')
    for url in (
        'https://github.com/ZeyueT/AudioX',
        'https://huggingface.co/google-t5/t5-base',
        'https://huggingface.co/openai/clip-vit-base-patch32',
    ):
        assert '(' + url + ')' in audiox
    assert 'source project (VendorSource)' in audiox
    aria = _row(table, 'aria')
    assert '(https://github.com/EleutherAI/aria)' in aria
    assert '(https://github.com/EleutherAI/aria-utils)' in aria
    assert '4ed0749d2d70918610f03a5316bf283479ff9d09' in aria
    musika = _row(table, 'musika')
    for url in (
        'https://github.com/marcoppasini/musika',
        'https://huggingface.co/marcop/musika_ae',
        'https://huggingface.co/marcop/musika_misc',
        'https://huggingface.co/marcop/musika_techno',
        'https://huggingface.co/marcop/musika_misc_small',
    ):
        assert '(' + url + ')' in musika


def test_missing_url_fallback_and_vendor_identity_validation():
    from arrietty.backend_provenance import Provenance

    modules = (SimpleNamespace(BACKEND='demo', GRAPH_NAME='Demo'),)
    record = Provenance('demo', (), 'Locally supplied.', '', ('src/arrietty/model_backends/demo.py',))
    readiness = lambda backend: {'terms': 'Review terms.'}
    with pytest.raises(ValueError, match='missing upstream URL.*VendorSource'):
        GENERATOR.render_table(modules, (record,), {}, {}, {}, readiness)
    source = SimpleNamespace(repository='https://example.test/repo.git', revision='abc123', recursive=False)
    table = GENERATOR.render_table(modules, (record,), {'demo': source}, {}, {}, readiness)
    assert '(https://example.test/repo)' in table
    assert 'VendorSource revision: `abc123`' in table
    multiple = replace(record, upstreams=(('weights', 'https://example.test/weights'), ('source', source.repository)))
    table = GENERATOR.render_table(modules, (multiple,), {'demo': source}, {}, {}, readiness)
    assert '(https://example.test/weights)' in table
    assert '(https://example.test/repo)' in table
    wrong = replace(record, upstreams=(('weights', 'https://example.test/weights'),))
    with pytest.raises(ValueError, match='VendorSource repository'):
        GENERATOR.render_table(modules, (wrong,), {'demo': source}, {}, {}, readiness)


def test_vendor_pins_are_dynamic_and_missing_or_wrong_pins_are_visible():
    modules, records, sources, bundled, users, readiness = _inputs()
    table = GENERATOR.render_table(modules, records, sources, bundled, users, readiness)
    by_id = {record.backend: record for record in records}
    for backend, source in sources.items():
        row = _row(table, backend)
        assert '(' + GENERATOR._display_url(source.repository) + ')' in row
        if source.revision is not None:
            assert 'VendorSource revision: `' + source.revision + '`' in row
            assert source.revision not in by_id[backend].supply_note
    changed_sources = dict(sources)
    changed_sources['audiox'] = replace(sources['audiox'], revision='changed-pin')
    changed = GENERATOR.render_table(modules, records, changed_sources, bundled, users, readiness)
    assert 'VendorSource revision: `changed-pin`' in _row(changed, 'audiox')
    assert sources['audiox'].revision not in _row(changed, 'audiox')
    assert GENERATOR.is_stale(NOTICE.read_bytes(), changed)
    changed_sources['audiox'] = replace(sources['audiox'], revision=None)
    missing = GENERATOR.render_table(modules, records, changed_sources, bundled, users, readiness)
    assert 'VendorSource revision unknown.' in _row(missing, 'audiox')
    assert GENERATOR.is_stale(NOTICE.read_bytes(), missing)
    changed_sources['audiox'] = replace(sources['audiox'], repository='https://example.test/wrong.git')
    with pytest.raises(ValueError, match='audiox: VendorSource repository'):
        GENERATOR.render_table(modules, records, changed_sources, bundled, users, readiness)


def test_directory_mappings_and_reference_paths_follow_runtime():
    modules, records, sources, bundled, users, readiness = _inputs()
    changed_bundled = dict(bundled)
    changed_users = dict(users)
    changed_bundled['audiox'] = 'NewAudioX'
    changed_users['tango'] = 'NewTango'
    table = GENERATOR.render_table(modules, records, sources, changed_bundled, changed_users, readiness)
    audiox = _row(table, 'audiox')
    assert 'Bundled source mapping: `vendor/NewAudioX`' in audiox
    assert '`vendor/NewAudioX/UPSTREAM_NOTICE.md`' in audiox
    assert '`vendor/AudioX/UPSTREAM_NOTICE.md`' not in audiox
    assert 'User-provisioned source directory: `NewTango`' in _row(table, 'tango')
    assert GENERATOR.is_stale(NOTICE.read_bytes(), table)


def test_unknown_snapshot_revision_and_local_checkpoint_warnings():
    table = GENERATOR.render_table(*_inputs())
    songbloom = _row(table, 'songbloom')
    assert 'snapshot revision is unknown' in songbloom
    assert '0933517' in songbloom
    assert 'not a source snapshot revision' in songbloom
    assert 'VendorSource revision:' not in songbloom
    assert 'not the origin or rights of the local checkpoint' in _row(table, 'folkrnn')
    assert 'do not establish the origin or rights of local checkpoints' in _row(table, 'phraseldm')


def test_markdown_escaping():
    text = 'a|[b]*_`<x>&' + chr(92) + '~' + chr(10)
    assert GENERATOR.escape_markdown(text) == 'a&#124;&#91;b&#93;&#42;&#95;&#96;&lt;x&gt;&amp;&#92;&#126;&#10;'
    assert GENERATOR.markdown_link('source', 'https://example.test/a(b)|c') == '[source](https://example.test/a%28b%29%7Cc)'
    with pytest.raises(ValueError, match='HTTPS'):
        GENERATOR.markdown_link('source', 'javascript:alert(1)')


def test_actual_outside_table_bytes_are_preserved():
    original = NOTICE.read_bytes()
    table = GENERATOR.render_table(*_inputs())
    changed = table.replace('VendorSource revision:', 'Reviewed VendorSource revision:', 1)
    assert changed != table
    start, end = GENERATOR.table_bounds(original)
    updated = GENERATOR.replace_backend_table(original, changed)
    new_start, new_end = GENERATOR.table_bounds(updated)
    assert updated != original
    assert updated[:new_start] == original[:start]
    assert updated[new_end:] == original[end:]
    assert b'## Copied SongBloom code inside the Python package' in updated[new_end:]
    assert b'## Operator responsibilities' in updated[new_end:]


def test_crlf_table_and_mixed_outside_newlines_are_preserved():
    table = '\n'.join((*GENERATOR.HEADER_LINES, '| `a` | [A](https://example.test/a) | x | y |'))
    document = (
        b'Prefix\n# Notice\r\n\r\n## Backend inventory\r\n\r\n'
        + table.encode('utf-8').replace(b'\n', b'\r\n')
        + b'\r\n\r\nAttribution ' + 'é'.encode('utf-8') + b'\nMore\r\n'
    )
    changed = table.replace(' | x | ', ' | z | ', 1)
    start, end = GENERATOR.table_bounds(document)
    updated = GENERATOR.replace_backend_table(document, changed)
    new_start, new_end = GENERATOR.table_bounds(updated)
    assert updated[:new_start] == document[:start]
    assert updated[new_end:] == document[end:]
    assert b'\r\n| `a` |' in updated[new_start:new_end]
    assert not GENERATOR.is_stale(updated, changed)
    assert GENERATOR.is_stale(document, changed)
