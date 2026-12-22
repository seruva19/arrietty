from __future__ import annotations

from argparse import Namespace
from dataclasses import replace
from pathlib import Path
import shlex
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]

import backend_run_docs  # noqa: E402
from arrietty.cli import _apply_generate_overrides, build_parser  # noqa: E402
from arrietty.config_base import ConfigError  # noqa: E402
from arrietty.config_io import load_run_config  # noqa: E402
from arrietty.generation_capabilities import (  # noqa: E402
    GENERATION_ADAPTER_POLICIES,
    generation_adapter_policy,
)
from arrietty.model_backends.registry import all_backend_ids  # noqa: E402


BACKENDS = tuple(sorted(all_backend_ids()))
PLACEHOLDER = 'path/to/your/trained-adapter'
SAMPLE_ADAPTER = 'fixture adapters/final artifact'


def _parsed_commands(lines: list[str]) -> list[tuple[list[str], Namespace]]:
    '''Parse every rendered command without executing a shell or a job.'''
    parser = build_parser()
    commands: list[tuple[list[str], Namespace]] = []
    placeholders = 0
    in_bash = False
    for line in lines:
        if line == '```bash':
            assert not in_bash
            in_bash = True
            continue
        if line == '```':
            assert in_bash
            in_bash = False
            continue
        if not in_bash:
            continue
        raw = shlex.split(line)
        placeholders += raw.count(PLACEHOLDER)
        tokens = [SAMPLE_ADAPTER if token == PLACEHOLDER else token for token in raw]
        assert tokens and tokens[0] == 'arrietty'
        assert all('$' not in token for token in tokens)
        args = parser.parse_args(tokens[1:])
        assert args.command in {'train', 'generate'}
        allowed = {
            'train': {'--config'},
            'generate': {'--config', '--adapter', '--base-model'},
        }
        # argparse accepts abbreviations; the documentation must use exact flags.
        assert all(token in allowed[args.command] for token in tokens[2:] if token.startswith('--'))
        commands.append((tokens, args))
    assert not in_bash
    assert placeholders == 1
    return commands


def test_registry_policies_and_examples_cover_all_registered_backends() -> None:
    assert len(BACKENDS) >= 165
    assert set(BACKENDS) == set(GENERATION_ADAPTER_POLICIES)
    assert set(GENERATION_ADAPTER_POLICIES.values()) == {'required', 'optional-base', 'branch-specific'}
    assert {backend for backend in BACKENDS if generation_adapter_policy(backend) == 'branch-specific'} == {'yue2'}
    assert set(backend_run_docs._GENERATION_NOTES) <= set(BACKENDS)
    assert all((ROOT / 'configs' / backend / 'example.yaml').is_file() for backend in BACKENDS)


@pytest.mark.parametrize('backend', BACKENDS)
def test_rendered_commands_parse_and_follow_policy(backend: str) -> None:
    lines = backend_run_docs.render_run_section(backend)
    text = '\n'.join(lines)
    commands = _parsed_commands(lines)
    config = f'configs/{backend}/example.yaml'
    readme_dir = ROOT / 'docs' / 'backends' / backend

    assert lines[0] == '## Run from the CLI'
    assert f'[example configuration](../../../{config})' in text
    assert '[dataset paths](../../common/datasets.md)' in text
    assert (readme_dir / '../../../' / config).resolve() == (ROOT / config).resolve()
    assert (readme_dir / '../../common/datasets.md').resolve() == (ROOT / 'docs/common/datasets.md').resolve()
    assert text.count('Relative YAML paths') == 1
    assert 'shell working directory' in text
    assert 'complete existing `eval` recipe' in text
    assert 'training-only example or empty `eval`' in text
    assert '`generate` selects `run_mode: generate`' in text
    assert text.count('`eval.compare_base`') == 1
    assert '`--adapter` overrides `eval.adapter_path`' in text
    assert 'does not clear other adapter paths' in text
    assert '.private' not in text
    assert all(args.config == config for _, args in commands)
    assert commands[0][0] == ['arrietty', 'train', '--config', config]
    assert commands[1][0] == ['arrietty', 'generate', '--config', config, '--adapter', SAMPLE_ADAPTER]
    assert commands[1][1].adapter == SAMPLE_ADAPTER
    assert commands[1][1].output is None and not commands[1][1].base_model

    policy = generation_adapter_policy(backend)
    if policy == 'required':
        assert len(commands) == 2
        assert 'Standalone base generation is unsupported' in text
    elif policy == 'optional-base':
        assert len(commands) == 3
        assert '**Standalone base generation:**' in text
        assert '`eval.adapter_path`' in text and 'backend-specific fields' in text
        assert '`null`' in text
        assert commands[2][0] == ['arrietty', 'generate', '--config', config]
        assert commands[2][1].adapter is None and not commands[2][1].base_model
    else:
        assert backend == 'yue2' and policy == 'branch-specific'
        assert len(commands) == 4
        assert '`yue2.generation_mode: adapter`' in text
        assert '`eval.ar_adapter_path`' in text and '`eval.nar_adapter_path`' in text
        assert 'does not clear branch paths' in text
        assert commands[2][0] == ['arrietty', 'generate', '--config', config]
        assert commands[2][1].adapter is None and not commands[2][1].base_model
        assert commands[3][0] == ['arrietty', 'generate', '--config', config, '--base-model']
        assert commands[3][1].base_model and commands[3][1].adapter is None


@pytest.mark.parametrize('backend', BACKENDS)
def test_examples_and_common_adapter_gate_match_rendered_policy(backend: str) -> None:
    # This checks the common config contract, not native loaders or model assets.
    config = load_run_config(ROOT / 'configs' / backend / 'example.yaml', validate=False)
    assert config.trainer.backend == backend
    assert config.run_mode == 'train'
    config = _apply_generate_overrides(config, adapter=None, output=None)
    assert config.run_mode == 'generate'
    object.__setattr__(config, 'eval', replace(
        config.eval, adapter_path=None, ar_adapter_path=None, nar_adapter_path=None,
    ))
    policy = generation_adapter_policy(backend)
    if backend == 'yue2':
        object.__setattr__(config, 'yue2', replace(config.yue2, generation_mode='adapter'))
    if policy == 'optional-base':
        config._validate_generation_adapter_policy(policy)
    else:
        with pytest.raises(ConfigError, match='eval.adapter_path is required'):
            config._validate_generation_adapter_policy(policy)

    args = _parsed_commands(backend_run_docs.render_run_section(backend))[1][1]
    before = config.eval
    updated = _apply_generate_overrides(
        config, adapter=args.adapter, output=args.output, base_model=args.base_model,
    )
    assert updated.eval == replace(before, adapter_path=Path(SAMPLE_ADAPTER).resolve())
    updated._validate_generation_adapter_policy(policy)
    if backend == 'yue2':
        assert updated.yue2.generation_mode == 'adapter'


@pytest.mark.parametrize(('backend', 'missing_allowed'), [('acestep', True), ('musecontrollite', False), ('musicgen', True)])
@pytest.mark.parametrize('comparison', [False, True])
def test_compare_base_does_not_select_standalone_base_mode(
    backend: str, missing_allowed: bool, comparison: bool,
) -> None:
    config = load_run_config(ROOT / 'configs' / backend / 'example.yaml', run_mode='generate', validate=False)
    object.__setattr__(config, 'eval', replace(
        config.eval, adapter_path=None, ar_adapter_path=None, nar_adapter_path=None,
        compare_base=comparison,
    ))
    policy = generation_adapter_policy(backend)
    if missing_allowed:
        config._validate_generation_adapter_policy(policy)
    else:
        with pytest.raises(ConfigError, match='eval.adapter_path is required'):
            config._validate_generation_adapter_policy(policy)


def test_cli_override_preserves_eval_and_uses_shell_path_base(tmp_path: Path, monkeypatch) -> None:
    source = ROOT / 'configs' / 'musicgen' / 'example.yaml'
    config = load_run_config(source, validate=False)
    assert config.trainer.checkpoints_dir == (source.parent / '../../checkpoints/musicgen').resolve()
    before = replace(config.eval, candidate_count=4, compare_base=True, seeds_per_prompt=3)
    object.__setattr__(config, 'eval', before)
    args = _parsed_commands(backend_run_docs.render_run_section('musicgen'))[1][1]
    monkeypatch.chdir(tmp_path)
    updated = _apply_generate_overrides(
        config, adapter=args.adapter, output=args.output, base_model=args.base_model,
    )
    assert updated.run_mode == 'generate'
    assert updated.eval == replace(before, adapter_path=(tmp_path / SAMPLE_ADAPTER).resolve())


def test_moving_config_changes_relative_yaml_path_base(tmp_path: Path) -> None:
    source = ROOT / 'configs' / 'midi_llm' / 'example.yaml'
    copied = tmp_path / 'relocated' / 'example.yaml'
    copied.parent.mkdir()
    copied.write_text(source.read_text(encoding='utf-8'), encoding='utf-8')
    original = load_run_config(source, validate=False)
    relocated = load_run_config(copied, validate=False)
    relative = Path('../../output/midi-llm/final_adapter')
    assert original.eval.adapter_path == (source.parent / relative).resolve()
    assert relocated.eval.adapter_path == (copied.parent / relative).resolve()
    assert original.eval.adapter_path != relocated.eval.adapter_path


def test_lumina_rendered_override_passes_config_validation_without_models() -> None:
    source = ROOT / 'configs' / 'lumina_t2music' / 'example.yaml'
    config = load_run_config(source, run_mode='generate', validate=False)
    args = _parsed_commands(backend_run_docs.render_run_section('lumina_t2music'))[1][1]
    updated = _apply_generate_overrides(
        config, adapter=args.adapter, output=args.output, base_model=args.base_model,
    )
    updated.validate()


def test_yue2_base_and_branch_overrides(tmp_path: Path) -> None:
    config = load_run_config(ROOT / 'configs' / 'yue2' / 'example.yaml', validate=False)
    before = replace(
        config.eval, adapter_path=tmp_path / 'generic', ar_adapter_path=tmp_path / 'ar',
        nar_adapter_path=tmp_path / 'nar', candidate_count=3, compare_base=True, seeds_per_prompt=2,
    )
    object.__setattr__(config, 'eval', before)
    commands = _parsed_commands(backend_run_docs.render_run_section('yue2'))

    adapter_args = commands[1][1]
    adapted = _apply_generate_overrides(
        config, adapter=adapter_args.adapter, output=adapter_args.output, base_model=adapter_args.base_model,
    )
    assert adapted.yue2.generation_mode == 'adapter'
    assert adapted.eval == replace(before, adapter_path=Path(SAMPLE_ADAPTER).resolve())

    object.__setattr__(adapted, 'eval', before)
    base_args = commands[3][1]
    updated = _apply_generate_overrides(
        adapted, adapter=base_args.adapter, output=base_args.output, base_model=base_args.base_model,
    )
    assert updated.yue2.generation_mode == 'base'
    assert updated.eval == replace(before, adapter_path=None)
    with pytest.raises(ConfigError, match='must not set'):
        updated._validate_generation_adapter_policy('branch-specific')

    cleared = replace(updated.eval, ar_adapter_path=None, nar_adapter_path=None)
    object.__setattr__(updated, 'eval', cleared)
    updated._validate_generation_adapter_policy('branch-specific')
    object.__setattr__(updated, 'yue2', replace(updated.yue2, generation_mode='adapter'))
    with pytest.raises(ConfigError, match='eval.adapter_path is required'):
        updated._validate_generation_adapter_policy('branch-specific')
    for field in ('ar_adapter_path', 'nar_adapter_path'):
        object.__setattr__(updated, 'eval', replace(cleared, **{field: tmp_path / field}))
        updated._validate_generation_adapter_policy('branch-specific')


def test_base_flag_is_yue2_only_and_mutually_exclusive_with_adapter() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(['generate', '--config', 'run.yaml', '--adapter', 'adapter', '--base-model'])
    args = parser.parse_args(['generate', '--config', 'run.yaml', '--base-model'])
    config = load_run_config(ROOT / 'configs' / 'musicgen' / 'example.yaml', validate=False)
    with pytest.raises(ConfigError, match='only for YuE2'):
        _apply_generate_overrides(config, adapter=args.adapter, output=args.output, base_model=args.base_model)


@pytest.mark.parametrize(('backend', 'fragments'), [
    ('anyaccomp', ('`anyaccomp.condition_path`',)),
    ('aria', ('`aria.prompt_midi`',)),
    ('deepafx_st', ('`deepafx_st.source_wav_path`', '`deepafx_st.reference_wav_path`')),
    ('folkrnn', ('`folkrnn.checkpoint_path`', '`folkrnn.output_path`', 'ABC')),
    ('jukebox', ('coarse_preview', 'hierarchical', 'unsupported')),
    ('lada_band', ('`lada_band.vocal_path`', '`lada_band.vocal_tokens_path`', '`lada_band.codec_component_root`')),
    ('midi_llm', ('`eval.style_prompt`',)),
    ('moonbeam', ('continuation', 'infill', 'unsupported')),
    ('mulacover', ('`mulacover.conditioning_mode`', '`mulacover.melody_midi`')),
    ('musecontrollite', ('`dataset.manifest_csv`', '`musecontrol.reference_audio_column`')),
    ('musicvae', ('`musicvae.mode`', '`musicvae.input_midi_end`')),
    ('pop2piano', ('recording',)),
    ('seedvc', ('`seedvc.source_audio`', '`seedvc.reference_audio`')),
    ('songbloom', ('`reference_audio`', '`style_prompt`')),
    ('spectrogram_diffusion', ('MIDI score',)),
    ('tcsinger', ('`tcsinger.mode`', 'reference annotations')),
    ('ultimate_drums', ('`ultimate_drums.condition_midi`', '`ultimate_drums.output_midi`')),
    ('vidmuse', ('video input',)),
    ('yue2', ('`eval.ar_adapter_path`', '`eval.nar_adapter_path`', '`--base-model`')),
])
def test_generation_details_include_mode_specific_guidance(backend: str, fragments: tuple[str, ...]) -> None:
    text = '\n'.join(backend_run_docs.render_run_section(backend))
    assert all(fragment.casefold() in text.casefold() for fragment in fragments)


def test_unknown_backends_and_future_policies_fail_closed(monkeypatch) -> None:
    with pytest.raises(ValueError, match='Unknown backend'):
        backend_run_docs.render_run_section('not_a_backend')
    monkeypatch.setattr(backend_run_docs, 'generation_adapter_policy', lambda _backend: 'branch-specific')
    with pytest.raises(ValueError, match='Unhandled generation adapter policy'):
        backend_run_docs.render_run_section('musicgen')
    monkeypatch.setattr(backend_run_docs, 'generation_adapter_policy', lambda _backend: 'future-policy')
    with pytest.raises(ValueError, match='Unhandled generation adapter policy'):
        backend_run_docs.render_run_section('musicgen')
