from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlparse

from arrietty.backend_facts import backend_attribute
from arrietty.backend_licenses import BACKEND_LICENSES
from arrietty.backend_readiness import backend_release_readiness
from arrietty.config_music_captioning import MODELS as CAPTION_MODELS
from arrietty.model_backends.registry import all_backend_ids

ROOT = Path(__file__).resolve().parents[1]


def test_diffrhythm2_muq_terms_reach_studio_and_model_card() -> None:
    from arrietty.backend_model_cards import backend_model_card

    record = BACKEND_LICENSES["diffrhythm2"]
    readiness = backend_release_readiness("diffrhythm2")
    card = backend_model_card("diffrhythm2")
    assert readiness["license_status"] == "non_commercial"
    assert readiness["non_commercial"] is True
    assert "CC BY-NC 4.0" in readiness["license_note"]
    for repo in ("MuQ-MuLan-large", "MuQ-large-msd-iter"):
        url = f"https://huggingface.co/OpenMuQ/{repo}"
        assert url in record.sources
        assert any(source["url"] == url and source["revision"] for source in card["weights"]["sources"])


def test_registry_covers_dynamic_backend_ids_without_a_future_cap() -> None:
    ids = set(all_backend_ids())
    assert len(ids) >= 106
    assert set(BACKEND_LICENSES) == ids
    counts = Counter(record.status for record in BACKEND_LICENSES.values())
    assert set(counts) <= {'standard', 'non_commercial', 'conditional'}
    for record in BACKEND_LICENSES.values():
        assert record.note.strip() and record.sources
        if record.status == 'non_commercial':
            assert record.non_commercial
        if record.status == 'standard':
            assert not record.non_commercial
    if len(ids) == 107:
        assert dict(counts) == {'conditional': 54, 'standard': 32, 'non_commercial': 21}
        assert sum(record.non_commercial for record in BACKEND_LICENSES.values()) == 42


def test_music_captioning_model_and_component_terms() -> None:
    terms = {
        "acestep_captioner": ("standard", False, False, ("MIT",)),
        "moss_music": ("standard", False, False, ("Apache-2.0",)),
        "mufun": ("standard", False, False, ("Apache-2.0",)),
        "music_flamingo": ("conditional", True, True, ("NVIDIA OneWay Noncommercial", "Qwen Research License")),
        "audio_flamingo_3": ("non_commercial", True, False, ("NVIDIA OneWay Noncommercial",)),
        "qwen3_omni_30b": ("standard", False, False, ("Apache-2.0",)),
        "laion_music_whisper": ("standard", False, False, ("Apache-2.0", "CC-BY-4.0")),
        "musilingo": ("conditional", True, False, ("CC-BY-4.0", "CC-BY-NC-4.0", "Vicuna")),
        "songprep": ("conditional", True, False, ("Custom Tencent", "academic use only")),
        "songformer": ("standard", False, False, ("CC-BY-4.0",)),
        "tempo_rl_music": ("conditional", True, False, ("NVIDIA research-only",)),
        "sonicverse": ("conditional", True, False, ("Apache-2.0", "CC-BY-NC 4.0")),
        "futga": ("conditional", False, False, ("Apache-2.0", "Llama 2 Community License")),
        "blap": ("standard", False, False, ("MIT",)),
        "lp_music_caps": ("conditional", False, False, ("MIT model weights", "CC-BY-NC 4.0")),
    }
    for backend, models in CAPTION_MODELS.items():
        record = BACKEND_LICENSES[backend]
        status, non_commercial, gated, licenses = terms[backend]
        assert (record.status, record.non_commercial, record.gated) == (status, non_commercial, gated)
        assert {f"https://huggingface.co/{repo}" for repo in models.values()} <= set(record.sources)
        assert all(license_name in record.note for license_name in licenses)
    assert "https://huggingface.co/openai/whisper-large-v3" in BACKEND_LICENSES["mufun"].sources


def test_module_flags_and_operational_facts_do_not_drift() -> None:
    for backend, record in BACKEND_LICENSES.items():
        declared = backend_attribute(backend, 'READINESS')
        if not isinstance(declared, dict):
            continue
        assert bool(declared.get('gated', False)) == record.gated, backend
        assert bool(declared.get('non_commercial', False)) == record.non_commercial, backend
        descriptor = backend_release_readiness(backend)
        assert descriptor['support'] == declared['support'], backend
        assert descriptor['note'] == declared['note'], backend
        if record.terms_correction is None:
            assert descriptor['terms'] == declared['terms'], backend
        else:
            assert descriptor['terms'] == record.terms_correction, backend


def test_descriptors_and_catalog_carry_fields_and_are_independent(project_root: Path) -> None:
    from arrietty.graph import graph_catalog

    catalog = graph_catalog(project_root)
    assert set(catalog['backend_readiness']) == set(BACKEND_LICENSES)
    for backend, record in BACKEND_LICENSES.items():
        descriptor = backend_release_readiness(backend)
        assert descriptor['license_status'] == record.status
        assert descriptor['license_note'] == record.note
        assert descriptor['non_commercial'] == record.non_commercial
        assert descriptor['gated'] == record.gated
        assert catalog['backend_readiness'][backend] == descriptor
    for node in catalog['node_types']:
        if node.get('backend'):
            assert node['release_readiness'] == catalog['backend_readiness'][node['backend']]

    original = backend_release_readiness('songbloom')
    copy = backend_release_readiness('songbloom')
    copy['license_note'] = 'changed locally'
    assert backend_release_readiness('songbloom') == original
    assert catalog['backend_readiness']['songbloom'] == original
    catalog['backend_readiness']['songbloom']['license_note'] = 'changed in catalog'
    assert backend_release_readiness('songbloom') == original


def test_primary_conditional_examples_and_independent_access() -> None:
    stable = BACKEND_LICENSES['stable_audio_open']
    assert (stable.status, stable.non_commercial, stable.gated) == ('conditional', False, True)
    assert 'registration' in stable.note and 'USD1M' in stable.note
    assert 'https://huggingface.co/stabilityai/stable-audio-open-1.0/blob/main/LICENSE.md' in stable.sources
    echo = BACKEND_LICENSES['songecho']
    assert (echo.status, echo.non_commercial, echo.gated) == ('conditional', False, True)
    assert backend_attribute('songecho', 'READINESS')['gated'] is True
    sonic = BACKEND_LICENSES['sonicmaster']
    assert (sonic.status, sonic.non_commercial, sonic.gated) == ('conditional', False, False)
    assert 'mirror authorization is unverified' in sonic.note
    assert 'USD1M' not in BACKEND_LICENSES['stable_audio3'].note

    minimax = BACKEND_LICENSES['minimax_music3']
    assert minimax.status == 'conditional' and not minimax.non_commercial
    assert 'USD20M' in minimax.note and 'inspected revision' in minimax.note
    assert any('c2509fd6b60d1ae169cd1df27f78a53174ba17e8/LICENSE' in source for source in minimax.sources)
    midi = BACKEND_LICENSES['midi_llm']
    assert (midi.status, midi.non_commercial, midi.gated) == ('conditional', False, False)
    assert 'Llama 3.2' in midi.note and 'configured pin' in midi.note
    assert 'https://huggingface.co/meta-llama/Llama-3.2-1B/blob/main/LICENSE.txt' in midi.sources
    assert backend_attribute('midi_llm', 'READINESS')['non_commercial'] is False


def test_overlap_unknown_rights_and_copyleft() -> None:
    for backend in ('songbloom', 'fluxmusic'):
        record = BACKEND_LICENSES[backend]
        assert record.status == 'conditional' and record.non_commercial and not record.gated
    assert 'production' in BACKEND_LICENSES['songbloom'].note
    assert 'not mapped' in BACKEND_LICENSES['fluxmusic'].note
    lada = BACKEND_LICENSES['lada_band']
    assert (lada.status, lada.non_commercial, lada.gated) == ('conditional', True, True)
    jasco = BACKEND_LICENSES['jasco']
    assert (jasco.status, jasco.non_commercial, jasco.gated) == ('non_commercial', True, True)
    coconet = backend_release_readiness('coconet')
    assert coconet['license_status'] == 'conditional'
    assert 'unverified' in coconet['license_note'] and 'unverified' in coconet['terms']
    assert 'code and weights' not in coconet['terms']
    assert 'unverified' in BACKEND_LICENSES['notochord'].note
    seed = BACKEND_LICENSES['seedvc']
    assert seed.status == 'standard' and not seed.non_commercial
    assert 'copyleft' in seed.note
    assert 'CC BY 4.0' in backend_release_readiness('espnet_svs')['terms']
    assert 'separate-license' in backend_release_readiness('tangoflux')['terms']


def test_public_sources_and_selected_publisher_pins() -> None:
    for backend, record in BACKEND_LICENSES.items():
        for forbidden in ('readiness', 'audit', 'w1-'):
            assert forbidden not in record.note.lower(), backend
        for source in record.sources:
            lowered = source.lower()
            assert not any(item in lowered for item in ('w1-', 'facts.json', 'evidence', 'audit')), (backend, source)
            parsed = urlparse(source)
            if parsed.scheme:
                assert parsed.scheme == 'https' and parsed.hostname and not parsed.username, source
                assert parsed.hostname not in {'localhost', '127.0.0.1'}, source
            else:
                path = Path(source)
                assert not path.is_absolute() and '..' not in path.parts, source
                assert (ROOT / path).is_file(), source
    anticipatory = BACKEND_LICENSES['anticipatory']
    assert 'src/arrietty/assets/anticipatory.py' in anticipatory.sources
    assert any('music-small-800k/revision/fa800530aa1126dd6b58b38f3bdb8fcec9c9d4f5' in s for s in anticipatory.sources)
    assert any('jmann-large-580k/revision/a12d17b44e5855b62a13f8e4d5298d4f65106cc0' in s for s in BACKEND_LICENSES['dance_diffusion'].sources)
    assert any('MuPT-v0-8192-190M/revision/be1a482466b67e81a41383ffbdd5ea40ea12fea3' in s for s in BACKEND_LICENSES['mupt'].sources)


def test_license_metadata_import_remains_ml_light() -> None:
    script = '''
import builtins
real = builtins.__import__
blocked = ('torch', 'torchaudio', 'peft', 'transformers', 'diffusers')
def guarded(name, *args, **kwargs):
    if name in blocked or name.startswith(tuple(item + '.' for item in blocked)):
        raise ImportError('blocked heavy import: ' + name)
    return real(name, *args, **kwargs)
builtins.__import__ = guarded
import arrietty.backend_licenses
import arrietty.backend_readiness
'''
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(ROOT / 'src'))
    result = subprocess.run([sys.executable, '-B', '-c', script], cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
