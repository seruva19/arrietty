from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlparse

import pytest

from arrietty.backend_model_cards import (
    all_backend_model_cards,
    backend_comparison_title,
    backend_model_card,
    backend_model_card_ids,
)
from arrietty.backend_model_card_data import _PLATFORM_BACKENDS, _PLATFORMS, _TRITON_LOCKS
from arrietty.backend_provenance import PROVENANCE
from arrietty.backend_readiness import backend_release_readiness
from arrietty.backend_weight_source_data import _WEIGHT_SOURCES
from arrietty.model_backends.registry import all_backend_ids
from arrietty.training.muse_token_cache import read_messages_snapshot

ROOT = Path(__file__).resolve().parents[1]


def _reference_exists(reference: str) -> bool:
    parsed = urlparse(reference)
    if parsed.scheme:
        return parsed.scheme == 'https' and bool(parsed.hostname) and parsed.username is None
    path = Path(reference.split('#', 1)[0])
    return not path.is_absolute() and '..' not in path.parts and (ROOT / path).is_file()


def test_exact_registry_coverage() -> None:
    ids = set(all_backend_ids())
    assert len(ids) >= 106
    assert len(_WEIGHT_SOURCES) == 173
    assert set(_WEIGHT_SOURCES) == ids
    assert set(backend_model_card_ids()) == ids
    assert set(all_backend_model_cards()) == ids
    assert {row.backend for row in PROVENANCE} == ids
    assert len(_PLATFORM_BACKENDS) == len(set(_PLATFORM_BACKENDS)) == len(ids)
    assert set(_PLATFORM_BACKENDS) == set(_PLATFORMS) == ids


def test_public_schema_references_and_existing_readiness() -> None:
    provenance = {row.backend: row for row in PROVENANCE}
    cards = all_backend_model_cards()
    for backend, card in cards.items():
        assert card['schema_version'] == 1 and card['backend'] == backend
        assert card['display_name'] and card['task']['label'] and card['task']['group']
        assert card['platform']['release_target'] == 'Linux'
        assert set(card['platforms']) == {'linux', 'windows'}
        assert card['platforms']['linux']['status'] == 'release_target'
        assert card['platforms']['windows']['status'] in {'conditional', 'unverified'}
        for capability in card['platforms'].values():
            assert capability['note'] and capability['evidence']
            assert all(_reference_exists(ref) for ref in capability['evidence']), backend
        assert card['source']['upstreams']
        assert [(u['label'], u['url']) for u in card['source']['upstreams']] == list(provenance[backend].upstreams)
        assert card['provenance']['supply_note'] == provenance[backend].supply_note
        assert card['readiness'] == backend_release_readiness(backend)
        assert card['paper']['status'] in {'linked', 'unknown'}
        assert bool(card['paper']['urls']) == (card['paper']['status'] == 'linked')
        assert card['training_kinds'] and card['inference_modes'] and card['variants']
        assert len({v['id'] for v in card['variants']}) == len(card['variants'])
        for kind in card['training_kinds']:
            assert kind['kind'] in {'lora', 'full_finetune', 'adapter', 'scratch', 'native_training'}
            assert kind['status'] in {'supported', 'experimental', 'unsupported', 'unverified'}
            assert kind['label'] and kind['evidence']
        dataset = card['dataset']
        assert dataset['format'] and dataset['example_note'] and dataset['evidence']
        assert dataset['example'] is not None or dataset['notes']
        if isinstance(dataset['example'], dict):
            assert set(dataset['required_columns']) <= set(dataset['example'])
        for alternative in dataset['alternatives']:
            assert alternative['scope'] in {'native', 'preflight'}
            assert alternative['when'] and alternative['options']
            assert all(group for group in alternative['options'])
        references = [*card['source']['references'], card['source']['provenance_source'],
                      *card['paper']['urls'], *card['license_sources']]
        references += [u['url'] for u in card['source']['upstreams']]
        references += [p for variant in card['variants'] for p in variant['paths']]
        references += [p for preset in card['presets'] for p in preset['paths']]
        references += [p for kind in card['training_kinds'] for p in kind['evidence']]
        references += [p for mode in card['inference_modes'] for p in mode['evidence']]
        references += dataset['evidence']
        assert all(_reference_exists(ref) for ref in references), backend
        assert all(v['meaning'] and v['paths'] and v['availability'] in {'configured', 'unavailable'} for v in card['variants'])
        json.dumps(card)


def test_platform_constraints_are_scoped_to_the_actual_paths() -> None:
    audiox = backend_model_card('audiox')['platforms']
    assert 'bwrap' in audiox['linux']['note'] and 'bwrap' in audiox['windows']['note']
    assert 'snapshot' in audiox['windows']['note']
    for backend in ('ddsp_svc', 'diffsinger', 'songgeneration'):
        note = backend_model_card(backend)['platforms']['windows']['note']
        assert 'publication' in note and 'Linux' in note
    assert 'O_DIRECTORY' in backend_model_card('diffsinger')['platforms']['windows']['note']
    assert 'Essentia' in backend_model_card('pop2piano')['platforms']['windows']['note']
    assert 'MuCodec' in backend_model_card('lada_band')['platforms']['windows']['note']
    assert backend_model_card('anticipatory')['platforms']['windows']['status'] == 'unverified'
    for backend, version in _TRITON_LOCKS.items():
        capability = backend_model_card(backend)['platforms']['windows']
        assert capability['status'] == 'conditional'
        assert f'triton=={version}' in (ROOT / 'environments' / f'{backend}.txt').read_text(encoding='utf-8')
        assert 'historical' in capability['note'] and 'managed profiles are separate' in capability['note']


def test_weight_schema_and_portable_references() -> None:
    kinds = set()
    modes = {'managed_download', 'manual_download', 'local_only', 'mixed', 'runtime_resolved', 'unknown'}
    for backend, card in all_backend_model_cards().items():
        weights = card['weights']
        assert set(weights) == {'supply_mode', 'sources', 'local_input_keys', 'note', 'unknowns', 'evidence'}
        assert weights['supply_mode'] in modes
        assert weights['note'] and isinstance(weights['unknowns'], list)
        assert all(isinstance(item, str) and item for item in weights['unknowns'])
        assert all(
            len(key.split('.')) >= 2 and all(part.isidentifier() for part in key.split('.'))
            for key in weights['local_input_keys']
        )
        if not weights['sources']:
            assert weights['local_input_keys'] and weights['unknowns']
        references = weights['evidence'] + [
            ref for source in weights['sources'] for ref in source['evidence']
        ]
        assert weights['evidence']
        for ref in references:
            assert set(ref) == {'path', 'symbols'}
            assert ref['path'].startswith(('src/', 'configs/'))
            assert ':' not in ref['path'] and '#' not in ref['path']
            assert _reference_exists(ref['path']), (backend, ref)
            assert isinstance(ref['symbols'], list)
            assert all(symbol.isidentifier() for symbol in ref['symbols'])
        for source in weights['sources']:
            assert set(source) == {'kind', 'label', 'url', 'variant_ids', 'revision', 'evidence'}
            assert source['kind'] in {'main_model', 'auxiliary', 'dataset', 'configuration'}
            kinds.add(source['kind'])
            assert source['label'] and source['evidence'] and source['variant_ids']
            assert all(isinstance(item, str) and item for item in source['variant_ids'])
            assert len(source['variant_ids']) == len(set(source['variant_ids']))
            assert source['revision'] is None or (
                isinstance(source['revision'], str) and source['revision']
            )
            if source['url'] is None:
                assert weights['unknowns']
                continue
            parsed = urlparse(source['url'])
            assert parsed.scheme in {'http', 'https'} and parsed.hostname
            assert parsed.username is None and parsed.password is None
            assert parsed.path not in {'', '/'}
            if parsed.hostname == 'huggingface.co' and parsed.path.startswith('/datasets/'):
                assert source['kind'] == 'dataset'
            if parsed.hostname == 'github.com':
                assert '/releases/download/' in parsed.path or '/raw/' in parsed.path
                assert '.' in parsed.path.rsplit('/', 1)[-1]
            if parsed.hostname in {'raw.githubusercontent.com', 'media.githubusercontent.com'}:
                assert '.' in parsed.path.rsplit('/', 1)[-1]
    assert kinds == {'main_model', 'auxiliary', 'dataset', 'configuration'}


def test_weight_modes_and_selected_dispatcher_sources() -> None:
    yue2 = backend_model_card('yue2')['weights']
    assert yue2['supply_mode'] == 'managed_download'
    by_url = {source['url']: source for source in yue2['sources']}
    main = by_url['https://huggingface.co/m-a-p/YuE2-3B']
    vae = by_url['https://huggingface.co/m-a-p/YuE2-Vae']
    assert main['kind'] == 'main_model' and main['revision'] == '1a96eca688d6ae5d7f0feb88573fec89920fcd19'
    assert vae['kind'] == 'auxiliary' and vae['revision'] == '95535e72a97bc0f09b8ada125d26b4009428c0e8'
    assert by_url['https://huggingface.co/datasets/Mothersuperior/yue2-minted-corpus']['kind'] == 'dataset'
    assert 'trainer.vendor_repo' not in yue2['local_input_keys']

    folk = backend_model_card('folkrnn')['weights']
    phrase = backend_model_card('phraseldm')['weights']
    assert folk['supply_mode'] == phrase['supply_mode'] == 'local_only'
    assert not folk['sources'] and 'folkrnn.checkpoint_path' in folk['local_input_keys']
    assert not phrase['sources'] and 'phraseldm.vae_dir' in phrase['local_input_keys']
    assert backend_model_card('musegran')['weights']['supply_mode'] == 'manual_download'
    assert backend_model_card('stable_audio3')['weights']['supply_mode'] == 'runtime_resolved'
    assert backend_model_card('musecontrollite')['weights']['supply_mode'] == 'unknown'
    assert backend_model_card('mulacover')['weights']['supply_mode'] == 'mixed'
    versband = backend_model_card('versband')['weights']
    assert versband['supply_mode'] == 'mixed'
    assert not any(source['kind'] == 'main_model' for source in versband['sources'])
    assert 'versband.base_checkpoint_path' in versband['local_input_keys']

    diff2 = backend_model_card('diffrhythm2')['weights']['sources']
    assert any(
        source['url'] == 'https://huggingface.co/OpenMuQ/MuQ-large-msd-iter'
        and source['revision'] == '0562a57814f6f8bbd9fdea0a25921a2fce1a841a'
        for source in diff2
    )
    songgen = backend_model_card('songgen')['weights']['sources']
    assert any(
        source['url'] == 'https://huggingface.co/ZhenYe234/xcodec'
        and source['revision'] is None
        for source in songgen
    )


def test_legacy_weight_sources_use_identified_artifacts() -> None:
    from arrietty.config_ultimate_drums import CHECKPOINT_FILENAME, CHECKPOINT_REVISION

    drums = backend_model_card("ultimate_drums")["weights"]
    assert drums["sources"][0]["revision"] == CHECKPOINT_REVISION
    assert drums["sources"][0]["url"].endswith(f"/{CHECKPOINT_REVISION}/{CHECKPOINT_FILENAME}")
    for backend in ("mlp_singer", "openmusic", "versband"):
        weights = backend_model_card(backend)["weights"]
        assert any(source["url"].startswith("https://drive.google.com/") for source in weights["sources"])
    assert backend_model_card("musicgen")["weights"]["unknowns"] == []
    assert backend_model_card("jasco")["weights"]["sources"][0]["revision"] == "3ea0c25218ff419fd3744575a3b8da5f71378884"


def test_nested_cards_are_independent() -> None:
    original = backend_model_card('muse')
    changed = backend_model_card('muse')
    changed['dataset']['example']['messages'][0]['content'] = 'changed'
    changed['training_kinds'][0]['evidence'].append('changed')
    changed['variants'][0]['paths'].clear()
    changed['source']['upstreams'][0]['url'] = 'changed'
    changed['readiness']['note'] = 'changed'
    changed['weights']['sources'][0]['variant_ids'].append('changed')
    changed['weights']['sources'][0]['evidence'][0]['symbols'].append('changed')
    changed['weights']['evidence'][0]['path'] = 'changed'
    changed['weights']['unknowns'].append('changed')
    changed['platforms']['linux']['evidence'].append('changed')
    assert backend_model_card('muse') == original
    all_cards = all_backend_model_cards()
    all_cards['muse']['dataset']['notes'].append('changed')
    all_cards['muse']['weights']['sources'][0]['revision'] = 'changed'
    original_yue2 = backend_model_card('yue2')
    all_cards['yue2']['weights']['sources'][-1]['evidence'][0]['symbols'].append('changed')
    assert backend_model_card('muse') == original
    assert backend_model_card('yue2') == original_yue2
    with pytest.raises(KeyError):
        backend_model_card('not-a-registered-backend')


def test_training_classes_and_explicit_limits() -> None:
    assert backend_model_card('musicgen')['comparison_title'] == 'Base vs LoRA'
    assert backend_model_card('muse')['training_kinds'][0]['kind'] == 'lora'
    assert backend_model_card('ddsp_svc')['comparison_title'] == 'Base vs Fine-tuned'
    assert backend_model_card('songecho')['training_kinds'][0]['kind'] == 'adapter'
    assert backend_model_card('lada_band')['comparison_title'] == 'Base vs Fine-tuned'
    assert {x['kind'] for x in backend_model_card('versband')['training_kinds']} == {'scratch', 'lora'}
    diff = backend_model_card('diffrhythm2')
    assert {x['status'] for x in diff['training_kinds']} == {'experimental', 'unsupported'}
    assert diff['comparison_title'] == 'Base vs Fine-tuned'
    assert backend_model_card('stable_audio3')['training_kinds'][0]['status'] == 'unverified'
    assert backend_model_card('musecontrollite')['training_kinds'][0]['kind'] == 'adapter'
    assert 'seccond' in ' '.join(backend_model_card('phraseldm')['limitations'])
    assert 'WaveNet' in ' '.join(backend_model_card('nsynth')['limitations'])
    assert 'DPO' in ' '.join(backend_model_card('songbloom')['limitations'])
    assert 'ControlNet' in ' '.join(backend_model_card('ezaudio')['limitations'])


def test_comparison_titles_match_training_kinds_for_entire_catalog() -> None:
    cards = all_backend_model_cards()
    assert len(cards) == 173
    assert sum(len(card['variants']) for card in cards.values()) == 295
    observed: set[str] = set()
    for backend, card in cards.items():
        relevant = [
            item for item in card['training_kinds']
            if item['status'] != 'unsupported'
        ]
        exclusively_supported_lora = (
            bool(relevant)
            and any(item['status'] == 'supported' for item in relevant)
            and all(item['kind'] == 'lora' for item in relevant)
        )
        expected = (
            'Base vs LoRA' if exclusively_supported_lora else 'Base vs Fine-tuned'
        )
        if backend == 'magenta_rt':
            expected = 'Base vs Conditioning Preset'
        observed.add(expected)
        assert backend_comparison_title(backend) == expected
        assert card['comparison_title'] == expected
    assert observed == {'Base vs LoRA', 'Base vs Fine-tuned', 'Base vs Conditioning Preset'}


def test_dataset_alternatives_and_conditional_contracts() -> None:
    midi = backend_model_card('midi_ddsp')['dataset']
    assert {'audio_path', 'midi_path'} <= set(midi['required_columns'])
    lada = backend_model_card('lada_band')['dataset']
    assert lada['alternatives'][0]['options'] == [
        ['vocal_path', 'accompaniment_path'],
        ['vocal_tokens_path', 'accompaniment_tokens_path'],
    ]
    phrase = backend_model_card('phraseldm')['dataset']
    assert set(phrase['required_columns']) == {'latent_path', 'midi_path'}
    assert phrase['alternatives'][0]['rule'] == 'exactly_one'
    audiox = backend_model_card('audiox')['dataset']
    assert audiox['example']['video_path'] == audiox['example']['audio_condition_path'] == ''
    tango = backend_model_card('tango2')['dataset']
    dpo = next(item for item in tango['conditional_requirements'] if item['when'] == 'objective=dpo')
    assert set(dpo['required_columns']) == {'chosen_audio_path', 'rejected_audio_path'}
    assert 'Parquet' in backend_model_card('funmusic')['dataset']['format']
    assert 'messages' in backend_model_card('muse')['dataset']['example']
    assert backend_model_card('diffsinger')['dataset']['format'] == 'OpenCpop raw data directory'
    assert 'transcriptions.txt' in ' '.join(backend_model_card('diffsinger')['dataset']['notes'])
    songgen = backend_model_card('songgen')['dataset']
    assert {'caption', 'lyrics'} <= set(songgen['required_columns'])
    assert songgen['alternatives'][0]['options'] == [['caption'], ['lyrics']]
    yue2 = backend_model_card('yue2')['dataset']
    assert any('acoustic preflight' in note for note in yue2['notes'])






def test_muse_snapshot_rules_with_stub(tmp_path: Path) -> None:
    class StubTokenizer:
        def __init__(self) -> None:
            self.calls: list[tuple[object, bool, bool]] = []
            self.result: object = 'rendered'

        def apply_chat_template(
            self, messages: object, *, tokenize: bool, add_generation_prompt: bool,
        ) -> object:
            self.calls.append((messages, tokenize, add_generation_prompt))
            return self.result

    example = backend_model_card('muse')['dataset']['example']
    extra = {'messages': [None]}
    text = '\n' + json.dumps(example, ensure_ascii=False) + '\n\n' + json.dumps(extra) + '\n'
    path = tmp_path / 'train.jsonl'
    path.write_bytes(text.encode('utf-8'))
    tokenizer = StubTokenizer()
    raw, formatted = read_messages_snapshot(path, tokenizer)
    assert raw == text.encode('utf-8')
    assert formatted == ['rendered', 'rendered']
    assert tokenizer.calls == [
        (example['messages'], False, False), (extra['messages'], False, False),
    ]

    invalid_rows = (
        '', '\n', json.dumps({}), json.dumps({'messages': []}),
        json.dumps({'messages': {}}), json.dumps([]), 'not-json',
    )
    for invalid in invalid_rows:
        path.write_text(invalid, encoding='utf-8')
        with pytest.raises(ValueError):
            read_messages_snapshot(path, tokenizer)
    path.write_text(json.dumps(example), encoding='utf-8')
    tokenizer.result = None
    with pytest.raises(ValueError, match='chat template must return a string'):
        read_messages_snapshot(path, tokenizer)
    path.write_bytes(b'\xff')
    with pytest.raises(UnicodeDecodeError):
        read_messages_snapshot(path, tokenizer)


def test_variant_and_preset_distinctions() -> None:
    flux = {v['id']: v for v in backend_model_card('fluxmusic')['variants']}
    assert flux['biggiant']['availability'] == 'unavailable'
    magnet = {v['id']: v for v in backend_model_card('magnet')['variants']}
    assert '10-second' in magnet['magnet-small-30secs']['meaning']
    musicgen = backend_model_card('musicgen')
    assert len(musicgen['variants']) == 6
    assert 'not fresh generation' in ' '.join(musicgen['limitations'])
    yue2 = backend_model_card('yue2')
    assert [v['id'] for v in yue2['variants']] == ['YuE2-3B']
    assert {p['id'] for p in yue2['presets']} == {'semantic', 'acoustic', 'joint', 'paired'}
    assert backend_model_card('stylesinger')['paper']['urls'] == ['https://arxiv.org/abs/2312.10741']


def test_smoke_data_is_scoped_and_not_a_requirement() -> None:
    cards = all_backend_model_cards()
    observations = [
        (backend, observation)
        for backend, card in cards.items()
        for observation in card['vram']['observations']
    ]
    rtx_obs = [(b, o) for b, o in observations if o['gpu'] == 'NVIDIA GeForce RTX 5090']
    t4_obs = [(b, o) for b, o in observations if o['gpu'] == 'Tesla T4 (Google Colab)']
    a100_obs = [(b, o) for b, o in observations if o['gpu'] == 'NVIDIA A100-SXM4-40GB (Google Colab)']
    l4_obs = [(b, o) for b, o in observations if o['gpu'] == 'NVIDIA L4 (Google Colab)']
    assert len(rtx_obs) == 4
    assert len(a100_obs) == 10
    assert len(l4_obs) == 5
    assert {b for b, _ in a100_obs} == {'audio_flamingo_3', 'deformer', 'xcodec2'}
    assert {
        (b, o['variant'], o['mode'], o['peak_allocated_mib'])
        for b, o in l4_obs
    } == {
        ('audio_omni', 'audio_omni_base', 'generate', 18368.1),
        ('audio_omni', 'audio_omni_base', 'edit', 18368.1),
        ('musicgen_stem', 'musicgen_stem_6cb', 'generate', 5249.2),
        ('stage', 'stage_stem_base', 'generate', 3904.8),
        ('open_qwen_music', 'open_qwen_music_3b', 'generate', 13238.4),
    }
    assert {
        (backend, o['variant'], o['mode'], o['interface'], o['peak_allocated_mib'])
        for backend, o in rtx_obs
    } == {
        ('musegran', 'Co', 'train', 'native', 10817.3),
        ('musegran', 'Co', 'generate', 'native', 10673.7),
        ('musicon_gen', 'musicongen', 'train', 'native', 7471.4),
        ('musicon_gen', 'musicongen', 'generate', 'native', 3604.9),
    }
    expected_t4_backends = {
        'auffusion', 'bs_roformer', 'clearervoice', 'demucs', 'flashsr', 'groovamusic', 'melodyflow',
        'mimi', 'mimo_audio', 'moss_soundeffect_v2', 'scnet', 'step_audio_editx',
        'vevo_1_5', 'yourmt3_plus',
    }
    assert {b for b, _ in t4_obs} == expected_t4_backends
    assert len(t4_obs) == 55
    assert len(observations) == len(rtx_obs) + len(t4_obs) + len(a100_obs) + len(l4_obs)
    t4_index = {
        (b, o['variant'], o['mode'], o['peak_allocated_mib'])
        for b, o in t4_obs
    }
    for required_obs in (
        ('groovamusic', 'groovamusic_producer_3b', 'generate', 6350.7),
        ('scnet', 'scnet_4stems_bleedless', 'generate', 650.9),
        ('scnet', 'scnet_4stems_bleedless', 'train', 2717.6),
        ('mimo_audio', 'mimo_audio_7b_instruct', 'generate', 5760.5),
        ('mimo_audio', 'mimo_audio_7b_instruct', 'generate', 4251.8),
        ('mimo_audio', 'mimo_audio_7b_instruct', 'train', 9413.6),
        ('moss_soundeffect_v2', 'moss_soundeffect_v2_base', 'generate', 6879.9),
        ('vevo_1_5', 'vevo_1_5_singing', 'generate', 7438.9),
        ('step_audio_editx', 'step_audio_editx_3b', 'generate', 2067.2),
        ('yourmt3_plus', 'yourmt3_plus_moe', 'generate', 364.8),
        ('mimi', 'mimi_24k_8q', 'train', 176.7),
    ):
        assert required_obs in t4_index
    for backend, card in cards.items():
        valid_variants = {v['id'] for v in card['variants']}
        for obs in card['vram']['observations']:
            assert obs['variant'] in valid_variants, f"{backend}: unknown variant {obs['variant']}"
        vram = card['vram']
        gpus = list(dict.fromkeys(obs['gpu'] for obs in vram['observations']))
        if not gpus:
            expected_label = 'Not measured'
        elif gpus == ['NVIDIA GeForce RTX 5090']:
            expected_label = 'Measured on RTX 5090 (listed smoke cases only)'
        elif gpus == ['Tesla T4 (Google Colab)']:
            expected_label = 'Measured on Colab Tesla T4 (listed smoke cases only)'
        else:
            expected_label = f"Measured on {', '.join(gpus)} (listed smoke cases only)"
        assert vram['ui_label'] == expected_label
        assert 'minimum or full-training VRAM requirement' in vram['note']
    unknown_conditions = 'One-step native smoke; batch settings, duration and precision not established.'
    musicon_generation_conditions = (
        'One-step native smoke; 4.0-second output; batch settings and precision not established.'
    )
    for backend, observation in observations:
        assert observation['gpu'] in {
            'NVIDIA GeForce RTX 5090',
            'Tesla T4 (Google Colab)',
            'NVIDIA A100-SXM4-40GB (Google Colab)',
            'NVIDIA L4 (Google Colab)',
        }
        assert observation['metric'] == 'torch.cuda.max_memory_allocated in MiB'
        assert observation['peak_allocated_mib'] > 0
        assert 'not a minimum' in observation['limitation']
        assert 'reserved peak' in observation['limitation']
        assert 'full-training requirement' in observation['limitation']
        assert observation['review_status'] == 'Measured; same-attempt device identity and peak reviewed and accepted.'
        if observation['gpu'] == 'NVIDIA GeForce RTX 5090':
            if backend == 'musicon_gen' and observation['mode'] == 'generate':
                assert observation['conditions'] == musicon_generation_conditions
            else:
                assert observation['conditions'] == unknown_conditions
        elif observation['gpu'] == 'NVIDIA A100-SXM4-40GB (Google Colab)':
            assert observation['conditions'].startswith('Colab A100-40GB ')
        elif observation['gpu'] == 'NVIDIA L4 (Google Colab)':
            assert observation['conditions'].startswith('Colab L4 ')
        else:
            assert observation['conditions'].startswith('Colab T4 ')
        text = json.dumps(observation).lower()
        assert not any(token in text for token in ('.dev/', 'receipt', 'sha256', 'workflow'))


def test_no_private_paths_and_no_checkout_data_read(monkeypatch, tmp_path: Path) -> None:
    cards = all_backend_model_cards()
    text = json.dumps(cards, ensure_ascii=False).lower()
    for forbidden in ('.dev/', '.private/', '/home/', '/mnt/', '/srv/'):
        assert forbidden not in text
    monkeypatch.chdir(tmp_path)
    def fail_read(*args, **kwargs):
        raise AssertionError('card lookup must not read a data file')
    monkeypatch.setattr(Path, 'read_text', fail_read)
    monkeypatch.setattr(Path, 'read_bytes', fail_read)
    assert backend_model_card('muse')['dataset']['format'] == 'JSONL messages'
    assert backend_model_card('yue2')['weights']['sources']
