#!/usr/bin/env python
'''Generate and check the public setup pages and runtime-derived node references.'''
from __future__ import annotations

import argparse
import csv
import html
import io
import json
from pathlib import Path, PurePosixPath
import re
import sys
from urllib.parse import quote

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]

from arrietty.backend_install_policy import backend_install_policy  # noqa: E402
from arrietty.backend_model_cards import backend_model_card, backend_model_card_ids  # noqa: E402
from arrietty.model_backends.registry import iter_backend_modules  # noqa: E402
from arrietty.assets.vendor import BUNDLED_VENDOR_DIRS, USER_PROVISIONED_VENDOR_DIRS  # noqa: E402
from backend_doc_templates import (  # noqa: E402
    ASSET_NOTES,
    DATA_INPUTS,
    GENERATED_BANNER,
    INFERENCE_NOTES,
    MAIN_README as BASE_MAIN_README,
    RELATED_BACKEND_PAIRS,
)
from backend_run_docs import render_run_section  # noqa: E402
from generate_node_docs import expected_node_documents, sync_documents  # noqa: E402
from node_doc_templates import REFERENCE_LINKS  # noqa: E402


README_CATEGORY_EXAMPLES = {
    'Music & Song Generation': 'ACE-Step, ACE Music V1 Flash, YuE, YuE2, DiffRhythm, HeartMuLa, MusicGen, Stable Audio Open',
    'MIDI & Symbolic Music': 'NotaGen, MIDI-GPT, Aria, Anticipatory Music Transformer, Folk-RNN',
    'Analysis & Transcription': 'Qwen3-Omni-30B Captioner, Audio Flamingo 3, YourMT3+, Basic Pitch, SongFormer',
    'Vocals, Singing & Speech': 'RVC, Seed-VC, DiffSinger, NNSVS, YingMusic-Singer-Plus, VoxCPM2',
    'Sound Effects & Foley': 'AudioLDM 2, TangoFlux, AudioGen, MMAudio, AudioX',
    'Audio Processing & Stems': 'DeFormer, BS-RoFormer, Demucs, SCNet, SonicMaster, RAVE, FlashSR',
}


def _render_category_table(backend_ids: list[str]) -> str:
    grouped: dict[str, list[str]] = {}
    for backend in backend_ids:
        card = backend_model_card(backend)
        group = str(card['task']['group'])
        grouped.setdefault(group, []).append(str(card.get('display_name') or card.get('label') or backend))
    rows = [
        '| Category | Backends | Representative models |',
        '| --- | :---: | --- |',
    ]
    ordered = sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0]))
    for group, names in ordered:
        examples = README_CATEGORY_EXAMPLES.get(group) or ', '.join(names[:6])
        rows.append(f'| {group} | {len(names)} | {examples} |')
    return '\n'.join(rows)


def render_main_readme() -> str:
    marker = '\n## License\n'
    if BASE_MAIN_README.count(marker) != 1:
        raise ValueError('The main README template must contain one License heading')
    backend_ids = list(backend_model_card_ids())
    category_count = len({backend_model_card(backend)['task']['group'] for backend in backend_ids})
    rendered = BASE_MAIN_README.replace('{BACKEND_COUNT}', str(len(backend_ids)))
    rendered = rendered.replace('{CATEGORY_COUNT}', str(category_count))
    rendered = rendered.replace('{CATEGORY_TABLE}', _render_category_table(backend_ids))
    return rendered.replace(marker, '\n' + REFERENCE_LINKS + '\n' + marker)


MAIN_README = render_main_readme()


def markdown_label(value: object) -> str:
    text = html.escape(' '.join(str(value).splitlines()), quote=False)
    for char in ('\\', '[', ']', '*', '_', '`', '|'):
        text = text.replace(char, '\\' + char)
    return text


URL_SAFE = ':/?#@!$&+,;=%-._~'


def code_span(value: object) -> str:
    text = ' '.join(str(value).splitlines())
    if not text:
        return '<code></code>'
    runs = re.findall(r'`+', text)
    fence = '`' * max(1, max((len(run) for run in runs), default=0) + 1)
    if text.startswith(('`', ' ')) or text.endswith(('`', ' ')):
        text = f' {text} '
    return f'{fence}{text}{fence}'


def columns(values) -> str:
    return ', '.join(code_span(value) for value in values) if values else 'None listed'


def fenced_block(content: str, language: str) -> list[str]:
    runs = re.findall(r'`+', content)
    fence = '`' * max(3, max((len(run) for run in runs), default=0) + 1)
    return [f'{fence}{language}', content.rstrip('\n'), fence]


def external_link(label: str, url: str | None) -> str:
    text = markdown_label(label)
    if not url or not url.lower().startswith(('http://', 'https://')):
        return f'{text} (URL not identified)'
    return f'[{text}]({quote(url, safe=URL_SAFE)})'


def _config_target(path: str) -> PurePosixPath:
    if not isinstance(path, str) or '\\' in path or '\x00' in path:
        raise ValueError(f'Invalid configuration path: {path!r}')
    target = PurePosixPath(path)
    if target.is_absolute() or len(target.parts) < 3 or target.parts[0] != 'configs' or '..' in target.parts:
        raise ValueError(f'Invalid configuration path: {path!r}')
    return target


def config_link(path: str) -> str:
    target = _config_target(path)
    destination = quote(target.as_posix(), safe='/-._~')
    name = markdown_label(target.name)
    return f'[{name}](../../../{destination})'


_CONFIG_PATTERNS = (
    'variant-*.yaml',
    'workflow-training-*.json',
    'workflow-inference-*.json',
)
_STANDARD_CONFIG_NAMES = ('example.yaml', 'workflow-training.json', 'workflow-inference.json')


def _config_location(path: Path) -> Path:
    root = ROOT.resolve()
    configs = (root / 'configs').resolve()
    if configs == root or not configs.is_relative_to(root):
        raise ValueError('configs directory resolves outside ROOT/configs')
    resolved = path.resolve()
    if not resolved.is_relative_to(configs):
        raise ValueError('Configuration resolves outside ROOT/configs')
    return resolved


def _configuration_paths(card: dict) -> list[str]:
    backend = card['backend']
    if not isinstance(backend, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', backend):
        raise ValueError(f'Invalid backend ID for configuration discovery: {backend!r}')
    folder = ROOT / 'configs' / backend
    _config_location(folder)
    paths = {
        _config_target(path).as_posix()
        for item in (*card['variants'], *card['presets'])
        for path in item['paths']
    }
    for pattern in _CONFIG_PATTERNS:
        for path in folder.rglob(pattern):
            if _config_location(path).is_file():
                paths.add(path.relative_to(ROOT).as_posix())
    for name in _STANDARD_CONFIG_NAMES:
        path = folder / name
        if _config_location(path).is_file():
            paths.add(path.relative_to(ROOT).as_posix())
    return sorted(paths)


def _variant_token(params: object) -> tuple[str, str]:
    if not isinstance(params, dict) or 'model_variant' not in params:
        return ('unknown', 'model_variant not specified')
    value = params['model_variant']
    if value is None:
        return ('null', '')
    if not isinstance(value, str):
        return ('unknown', 'model_variant is not a string')
    if not value.strip():
        return ('unknown', 'model_variant is empty')
    return ('value', value)


def _configuration_metadata(path: str, backend: str) -> tuple[list[tuple[str, str]], str | None, str | None]:
    target = _config_target(path)
    source = _config_location(ROOT.joinpath(*target.parts))
    if not source.is_file():
        return [('unknown', 'configuration file not found')], None, None
    if target.suffix not in ('.yaml', '.json'):
        return [('unknown', 'unsupported configuration format')], None, None
    try:
        text = source.read_text(encoding='utf-8-sig')
        document = yaml.safe_load(text) if target.suffix == '.yaml' else json.loads(text)
    except (OSError, UnicodeError, json.JSONDecodeError, yaml.YAMLError) as exc:
        raise ValueError(f'Cannot read or parse configuration {target.as_posix()!r}') from exc
    if target.suffix == '.yaml':
        trainer = document.get('trainer') if isinstance(document, dict) else None
        mode = 'run_mode not specified'
        if isinstance(document, dict) and 'run_mode' in document:
            setting = document['run_mode']
            mode = 'run_mode is null' if setting is None else f'run_mode: {setting}'
        return [_variant_token(trainer)], mode, None
    name = document.get('name') if isinstance(document, dict) else None
    if not isinstance(name, str) or not name.strip():
        name = None
    pending = [document]
    variants: list[tuple[str, str]] = []
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            if item.get('type') == f'model_{backend}':
                variants.append(_variant_token(item.get('params')))
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    if not variants:
        variants.append(('unknown', 'backend model node not found'))
    return sorted(set(variants)), None, name


def _configuration_kind(path: str) -> str:
    name = _config_target(path).name
    if name.endswith('.yaml'):
        if name.startswith('variant-'):
            return 'Variant branch (YAML)'
        if name == 'example.yaml':
            return 'Example (YAML)'
        return 'YAML configuration'
    if name.endswith('.json'):
        for mode in ('training', 'inference'):
            if name == f'workflow-{mode}.json' or name.startswith(f'workflow-{mode}-'):
                label = mode.capitalize()
                return f'{label} preset workflow' if name.endswith('-preset.json') else f'{label} workflow'
        return 'JSON configuration'
    return 'Configuration'


def render_sources(card: dict) -> list[str]:
    upstreams = '; '.join(
        external_link(item['label'], item['url']) for item in card['source']['upstreams']
    ) or 'Not identified'
    paper = card['paper']
    if paper['status'] == 'linked':
        if not paper['urls']:
            raise ValueError('A linked paper must have a URL')
        paper_text = '; '.join(external_link('Paper', url) for url in paper['urls']) + '.'
    else:
        paper_text = 'Unknown. ' + markdown_label(paper['note'])
    weights = card['weights']
    supply = code_span(weights['supply_mode'])
    note = markdown_label(weights['note'])
    rows = [
        '## Sources', '',
        f'**Upstream references:** {upstreams}.',
        f'**Paper:** {paper_text}', '',
        f'**Weights and related-asset supply:** {supply}. {note}', '',
    ]
    kinds = {
        'main_model': 'Main model',
        'auxiliary': 'Auxiliary asset',
        'configuration': 'Configuration (not weights)',
        'dataset': 'Dataset (not weights)',
    }
    if weights['sources']:
        for source in weights['sources']:
            kind = markdown_label(kinds.get(source['kind'], source['kind']))
            link = external_link(source['label'], source['url'])
            variants = columns(source['variant_ids'])
            applies = f'; applies to {variants}' if source['variant_ids'] else ''
            revision = code_span(source['revision']) if source['revision'] is not None else 'not recorded'
            rows.append(f'- {kind}: {link}{applies}; revision {revision}.')
        rows.append('')
    else:
        rows.extend(['No weight or related-asset source URL is listed.', ''])
    if weights['local_input_keys']:
        local_keys = columns(weights['local_input_keys'])
        rows.extend([f'**Local input keys:** {local_keys}.', ''])
    if weights['unknowns']:
        rows.extend(['**Unresolved asset details:**', ''])
        rows.extend(f'- {markdown_label(item)}' for item in weights['unknowns'])
        rows.append('')
    return rows


def render_training(card: dict) -> list[str]:
    rows = ['## Training and inference', '', '**Training:**', '']
    if not card['training_kinds']:
        rows.append('Not specified.')
    for item in card['training_kinds']:
        kind = code_span(item['kind'])
        status = markdown_label(item['status'])
        label = markdown_label(item['label'])
        rows.append(f'- {kind} ({status}): {label}')
    rows.extend(['', '**Inference modes:**', ''])
    if not card['inference_modes']:
        rows.append('Not specified.')
    rows.extend(f'- {markdown_label(item["label"])}' for item in card['inference_modes'])
    rows.append('')
    return rows


def render_configurations(card: dict) -> list[str]:
    rows = ['## Variants and presets', '', '**Variants:**', '']
    if not card['variants']:
        rows.append('None listed.')
    for variant in card['variants']:
        ident = code_span(variant['id'])
        availability = markdown_label(variant['availability'])
        meaning = markdown_label(variant['meaning'])
        rows.append(f'- {ident} ({availability}): {meaning}')
    rows.extend([
        '', '**Configurations:**', '',
        'Model variants come from YAML trainer.model_variant or matching JSON backend model nodes. '
        'Workflow types reflect filenames; null or unknown does not mean unavailable.', '',
        '| Configuration | Type | Model variant | Meaning |',
        '| --- | --- | --- | --- |',
    ])
    facts: dict[str, list[dict]] = {}
    for variant in card['variants']:
        facts.setdefault(variant['id'], []).append(variant)
    preset_paths: dict[str, list[str]] = {}
    for preset in card['presets']:
        for path in preset['paths']:
            normalized = _config_target(path).as_posix()
            preset_paths.setdefault(normalized, []).append(preset['id'])
    paths = _configuration_paths(card)
    if not paths:
        rows.append('| None listed | Configuration | Unknown | No configuration path listed or discovered. |')
    for path in paths:
        variants, mode, name = _configuration_metadata(path, card['backend'])
        labels = []
        details = []
        for state, value in variants:
            if state == 'value':
                labels.append(markdown_label(value))
                matching = facts.get(value, [])
                if matching:
                    for fact in matching:
                        meaning = markdown_label(fact['meaning'])
                        details.append(f'{markdown_label(value)}: {meaning}')
                else:
                    details.append(f'No card description recorded for {markdown_label(value)}.')
            elif state == 'null':
                labels.append('Null (model_variant is null)')
                details.append('No model variant specified.')
            else:
                labels.append(f'Unknown ({markdown_label(value)})')
                details.append('Model variant not identified.')
        if mode is not None:
            details.append(markdown_label(mode) + '.')
        if name is not None:
            details.append('Workflow name: ' + markdown_label(name) + '.')
        associated = preset_paths.get(path, [])
        if associated:
            preset_names = ', '.join(markdown_label(value) for value in dict.fromkeys(associated))
            details.append(f'Card preset: {preset_names}.')
        kind = markdown_label(_configuration_kind(path))
        variant_text = '; '.join(labels)
        meaning = ' '.join(details)
        rows.append(f'| {config_link(path)} | {kind} | {variant_text} | {meaning} |')
    if card['presets']:
        rows.extend(['', '**Presets:**', ''])
        for preset in card['presets']:
            ident = code_span(preset['id'])
            meaning = markdown_label(preset['meaning'])
            rows.append(f'- {ident}: {meaning}')
    rows.append('')
    return rows


def render_dataset_example(dataset: dict) -> list[str]:
    example = dataset['example']
    fmt = dataset['format'].upper()
    if 'CSV' in fmt:
        if not isinstance(example, dict):
            raise ValueError('CSV examples must be mappings')
        stream = io.StringIO(newline='')
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(example.keys())
        writer.writerow(example.values())
        return fenced_block(stream.getvalue(), 'csv')
    if fmt.startswith('JSONL'):
        content = json.dumps(example, ensure_ascii=False, separators=(',', ':'))
        return fenced_block(content, 'jsonl')
    if isinstance(example, dict):
        return [f'- {code_span(key)}: {code_span(value)}' for key, value in example.items()]
    return fenced_block(str(example), 'text')


def render_dataset(dataset: dict) -> list[str]:
    fmt = markdown_label(dataset['format'])
    is_csv = 'CSV' in dataset['format'].upper()
    unit = 'headers' if is_csv else 'fields'
    rows = ['## Dataset', '', f'**Format:** {fmt}', '']
    if not is_csv:
        rows.extend(['Column headers do not apply to this format.', ''])
    for label, key in (
        ('Native required', 'required_columns'),
        ('Native optional', 'optional_columns'),
        ('Preflight required', 'preflight_required_columns'),
    ):
        values = columns(dataset[key])
        rows.append(f'**{label} {unit}:** {values}.')
    rows.append('')
    rules = {
        'at_least_one': 'at least one of',
        'exactly_one': 'exactly one of',
        'at_most_one': 'at most one of',
        'complete_group': 'at least one complete group from',
        'configured': 'selected by configuration from',
    }
    if dataset['alternatives']:
        rows.extend(['**Alternatives / configured selection:**', ''])
        for alternative in dataset['alternatives']:
            scope = markdown_label(alternative['scope'])
            when = markdown_label(alternative['when'])
            rule = rules[alternative['rule']]
            choices = []
            for group in alternative['options']:
                names = ' and '.join(code_span(name) for name in group)
                choices.append(f'({names})' if len(group) > 1 else names)
            choice_text = ' or '.join(choices) or 'none listed'
            note = markdown_label(alternative['note'])
            suffix = f' {note}' if note else ''
            rows.append(f'- {scope}, {when}: {rule} {choice_text}.{suffix}')
        rows.append('')
    if dataset['conditional_requirements']:
        rows.extend(['**Conditional requirements:**', ''])
        for requirement in dataset['conditional_requirements']:
            when = markdown_label(requirement['when'])
            required = columns(requirement['required_columns'])
            note = markdown_label(requirement['note'])
            suffix = f' {note}' if note else ''
            rows.append(f'- {when}: {required} required.{suffix}')
        rows.append('')
    if dataset['notes']:
        rows.extend(['**Input notes:**', ''])
        rows.extend(f'- {markdown_label(note)}' for note in dataset['notes'])
        rows.append('')
    rows.extend(['**Illustrative example:**', '', *render_dataset_example(dataset), ''])
    rows.extend([markdown_label(dataset['example_note']), ''])
    return rows


_COMMON_LIMITATIONS = frozenset({
    'Implementation and readiness declarations do not prove execution or output quality.',
    'Weights supply modes describe enabled implementation paths, not current access, availability, or automatic supply of every component.',
    'Source, model, component, and dataset rights must be considered separately.',
})


def license_status(readiness: dict) -> str:
    labels = {
        'standard': 'Declared license (not a rights guarantee)',
        'conditional': 'Conditional',
        'non_commercial': 'Non-commercial',
    }
    status = labels[readiness['license_status']]
    if readiness['non_commercial'] and readiness['license_status'] != 'non_commercial':
        status += ' · Non-commercial'
    if readiness['gated']:
        status += ' · **Access:** Gated'
    return status


def render_readiness(card: dict) -> list[str]:
    readiness = card['readiness']
    support = code_span(readiness['support'])
    note = markdown_label(readiness['note'])
    status = license_status(readiness)
    license_note = markdown_label(readiness['license_note'])
    terms = markdown_label(readiness['terms'])
    rows = [
        '## Readiness, rights and platform', '',
        f'**Readiness:** {support} — {note}', '',
        f'**License status:** {status}', '',
        f'**License note:** {license_note}', '',
        f'**Declared terms:** {terms}', '',
    ]
    additional_terms = card['provenance']['additional_terms']
    if additional_terms:
        rows.extend([f'**Additional terms:** {markdown_label(additional_terms)}', ''])
    if not readiness['gated']:
        rows.extend(['**Access:** Not flagged as gated; individual components may have access conditions.', ''])
    platform = card['platform']
    target = markdown_label(platform['release_target'])
    platform_note = markdown_label(platform['note'])
    rows.extend([f'**Release target:** {target}. {platform_note}', ''])
    for name in ('linux', 'windows'):
        capability = card['platforms'][name]
        label = 'Linux' if name == 'linux' else 'Windows'
        status = markdown_label(capability['status'].replace('_', ' '))
        note = markdown_label(capability['note'])
        rows.extend([f'**{label}:** {status} — {note}', ''])
    vram = card['vram']
    if not vram['observations']:
        rows.extend(['**Measured VRAM:** Not measured.', ''])
    else:
        label = markdown_label(vram['ui_label'])
        rows.extend([f'**Measured VRAM:** {label}.', ''])
        for observation in vram['observations']:
            variant = code_span(observation['variant'])
            mode = markdown_label(observation['mode'])
            interface = markdown_label(observation['interface'])
            gpu = markdown_label(observation['gpu'])
            peak = observation['peak_allocated_mib']
            metric = code_span(observation['metric'])
            conditions = markdown_label(observation['conditions'])
            limitation = markdown_label(observation['limitation'])
            rows.append(
                f'- {variant}; {mode}; {interface}: {peak} MiB peak allocated on {gpu} '
                f'({metric}). {conditions} {limitation}'
            )
        rows.extend(['', markdown_label(vram['note']), ''])
    limitations = [item for item in card['limitations'] if item not in _COMMON_LIMITATIONS]
    if limitations:
        rows.extend(['**Model cautions:**', ''])
        rows.extend(f'- {markdown_label(item)}' for item in limitations)
        rows.append('')
    rows.extend([
        'Readiness does not prove execution or output quality; provisioning paths do not guarantee '
        'current access or availability. Code rights do not establish weight rights; check model, '
        'component, and dataset terms separately.', '',
    ])
    return rows


def render_model_card(card: dict) -> list[str]:
    task = markdown_label(card['task']['label'])
    return [
        f'**Task:** {task}', '',
        *render_sources(card),
        *render_training(card),
        *render_configurations(card),
        *render_dataset(card['dataset']),
        *render_readiness(card),
    ]


def training_index_summary(card: dict) -> str:
    labels = {
        'lora': 'LoRA',
        'full_finetune': 'Full fine-tune',
        'adapter': 'Adapter',
        'scratch': 'From scratch',
        'native_training': 'Native training',
    }
    seen = set()
    parts = []
    for item in card['training_kinds']:
        desc = str(item.get('label') or '').lower()
        if 'cpu preset' in desc:
            label = 'CPU preset'
        elif 'cpu speaker adapter' in desc:
            label = 'CPU speaker adapter'
        elif 'cpu caption projection' in desc or 'cpu projection' in desc:
            label = 'CPU projection'
        elif (
            'output-projection' in desc
            or 'output projection' in desc
            or 'waveform projection' in desc
            or 'low-rank projection' in desc
        ):
            label = 'Output projection'
        else:
            label = labels.get(item['kind'], item['kind'].replace('_', ' '))
        status = item['status']
        key = (label, status)
        if key in seen:
            continue
        seen.add(key)
        parts.append(f'{label} ({status})')
    return ', '.join(parts) or 'Not specified'


def index_license_label(readiness: dict) -> str:
    labels = {'standard': 'Declared', 'conditional': 'Conditional', 'non_commercial': 'Non-commercial'}
    status = labels[readiness['license_status']]
    if readiness['non_commercial'] and readiness['license_status'] != 'non_commercial':
        status += ' · Non-commercial'
    if readiness['gated']:
        status += ' · Gated'
    return status


def render_backend_index(cards: list[dict]) -> str:
    from arrietty.backend_manifest import BACKEND_MANIFESTS

    licenses = [BACKEND_MANIFESTS[card["backend"]].license for card in cards]
    overlap = sum(item.non_commercial and item.status == "conditional" for item in licenses)
    groups: dict[str, list[dict]] = {}
    for card in cards:
        groups.setdefault(card['task']['group'], []).append(card)
    rows = [
        GENERATED_BANNER, '# Backends', '',
        'Choose a backend for setup, inputs, and terms. See also the [common node reference](../common/nodes.md).',
        'License flags are summaries, not rights guarantees; code, weights, components, and data have separate terms.', '',
        '| Manifest status or flag | Backends |', '| --- | --- |',
        *(f'| `{status}` | {sum(item.status == status for item in licenses)} |'
          for status in ('standard', 'conditional', 'non_commercial')),
        f'| `non_commercial=True` | {sum(item.non_commercial for item in licenses)} |',
        f'| `gated=True` | {sum(item.gated for item in licenses)} |', '',
        f'Flags overlap with status. {overlap} conditional backends also carry the non-commercial flag.', '',
        'Stable Audio 3 and MuseControlLite default to official Stability AI sources. '
        '[Stable Audio Open](stable_audio_open/README.md) can use a verified fallback mirror. '
        'The Stability AI Community License still applies.', '',
    ]
    for group in sorted(groups, key=str.casefold):
        rows.extend([
            f'## {markdown_label(group)}', '',
            '| Backend | Task | Training | License / access |',
            '| --- | --- | --- | --- |',
        ])
        ordered = sorted(groups[group], key=lambda item: (item['display_name'].casefold(), item['backend']))
        for card in ordered:
            title = markdown_label(card['display_name'])
            destination = quote(card['backend'], safe='-._~') + '/README.md'
            task = markdown_label(card['task']['label'])
            training = markdown_label(training_index_summary(card))
            license_label = markdown_label(index_license_label(card['readiness']))
            rows.append(f'| [{title}]({destination}) | {task} | {training} | {license_label} |')
        rows.append('')
    return '\n'.join(rows)


def asset_guidance(backend: str, config: dict, card: dict) -> list[str]:
    trainer = config.get('trainer') or {}
    lines: list[str] = []
    special_only = {'folkrnn', 'jukebox', 'lada_band', 'mulacover', 'musegran', 'phraseldm', 'stable_audio3', 'yue2'}
    setting = trainer.get('auto_download_checkpoints')
    if backend not in special_only and isinstance(setting, bool):
        value = 'true' if setting else 'false'
        lines.append(f'The example sets `trainer.auto_download_checkpoints: {value}`; see [asset supply details](#sources).')
    if backend in ASSET_NOTES:
        lines.append(ASSET_NOTES[backend])
    if backend in USER_PROVISIONED_VENDOR_DIRS:
        lines.extend([
            'This backend also needs separate source files:', '', '```bash',
            f'arrietty vendors fetch --backend {backend} --root ./vendor', '```',
            f'For the Model node, select `./vendor/{USER_PROVISIONED_VENDOR_DIRS[backend]}`; '
            'YAML paths resolve from the configuration file.',
        ])
    if card['readiness']['gated'] and backend not in {'jasco', 'lada_band', 'sonicmaster', 'stable_audio3', 'stable_audio_open'}:
        lines.append('A required model or component is gated; obtain access and authenticate with its publisher.')
    return lines


def render_related_backends(backend: str) -> list[str]:
    for left, right, note in RELATED_BACKEND_PAIRS:
        if backend == left:
            other = right
        elif backend == right:
            other = left
        else:
            continue
        name = markdown_label(backend_model_card(other)['display_name'])
        target = quote(other, safe='-._~')
        return ['## Related backend', '', f'See [{name}](../{target}/README.md). {note}', '']
    return []


def render_backend(module) -> str:
    backend = str(module.BACKEND)
    card = backend_model_card(backend)
    title = markdown_label(card['display_name'])
    config_path = f'configs/{backend}/example.yaml'
    example = ROOT / config_path
    config = (yaml.safe_load(example.read_text(encoding='utf-8')) or {}) if example.is_file() else {}
    policy = backend_install_policy(backend)
    if policy.profile:
        profile = f'The default dependency profile is `{policy.profile}`.'
    else:
        profile = f'The dependency policy uses the `{policy.extra}` extra with `{policy.installer}`.'
    if backend == 'magenta_rt':
        profile += (
            ' CPU preset fitting and mock transport use the Arrietty environment. For cached-weight inference, '
            'install the [Linux CUDA or Apple Silicon profile](../../../environments/magenta_rt.toml) into a separate '
            'Python 3.12 environment and set `ARRIETTY_MAGENTA_RT_PYTHON` to that environment’s Python executable.'
        )
    # Keep the task summary up front and the detailed card after launch guidance.
    card_rows = render_model_card(card)
    rows = [
        GENERATED_BANNER, f'# {title}', '',
        f'Backend ID: `{backend}`. Start with the [main setup](../../../README.md#quick-start).', '',
        *card_rows[:2],
        '## Quick start', '',
        'Online, starting a training or generation job automatically prepares the managed, '
        'isolated backend environment as needed; you do not need to activate it manually. '
        'This command is optional online: use it to prewarm the environment or prepare it '
        'before enabling model assets offline mode:', '',
        '```bash', f'arrietty environments prepare --backend {backend}', '```', '',
        profile + ' Host-aware selection and system requirements are described in the [environment guide](../../common/environments.md).', '',
        *asset_guidance(backend, config, card), '',
        *([DATA_INPUTS[backend], ''] if backend in DATA_INPUTS else []),
        f'Use the [{title} training](../../../configs/{backend}/workflow-training.json) or '
        f'[inference](../../../configs/{backend}/workflow-inference.json) template in the UI. '
        'Set the inputs, asset paths, and output location before running.', '',
        *([INFERENCE_NOTES[backend], ''] if backend in INFERENCE_NOTES else []),
        f'The [example configuration](../../../{config_path}) shows the available starting fields. '
        'Replace its example paths with your own; [dataset paths](../../common/datasets.md) explains how relative paths resolve.', '',
        *render_run_section(backend, config_path=config_path),
        *render_related_backends(backend),
        *card_rows[2:],
        '[Backend node reference](nodes.md) · [Common node reference](../../common/nodes.md).', '',
    ]
    bundled = BUNDLED_VENDOR_DIRS.get(backend)
    source_notice = ''
    if bundled:
        notice = 'UPSTREAM_NOTICE' if bundled == 'LuminaT2X' else 'UPSTREAM_NOTICE.md'
        if (ROOT / 'vendor' / bundled / notice).is_file():
            source_notice = f'[Bundled source notice](../../../vendor/{bundled}/{notice}) · '
        else:
            source_notice = f'Bundled source: `vendor/{bundled}`. '
    rows.extend([
        source_notice + 'Review [third-party notices](../../../THIRD_PARTY_NOTICES.md) and the terms of your model assets and data.',
        '',
    ])
    return '\n'.join(rows)


def expected_documents(*, backend: str | None = None, index_only: bool = False) -> dict[Path, str]:
    if backend and index_only:
        raise ValueError('--backend and --index-only cannot be combined')
    modules = sorted(iter_backend_modules(), key=lambda item: str(item.GRAPH_NAME).casefold())
    module_ids = {str(module.BACKEND) for module in modules}
    card_ids = set(backend_model_card_ids())
    if len(modules) != len(module_ids) or module_ids != card_ids:
        missing = sorted(module_ids - card_ids)
        unregistered = sorted(card_ids - module_ids)
        raise ValueError(f'Backend registry/card mismatch: missing cards={missing}, unregistered cards={unregistered}')
    if backend:
        module = next((item for item in modules if str(item.BACKEND) == backend), None)
        if module is None:
            raise ValueError(f'Unknown backend: {backend}')
        result = {Path('docs/backends') / backend / 'README.md': render_backend(module)}
        result.update(expected_node_documents(backend=backend, include_common=False))
        return result
    cards = [backend_model_card(str(module.BACKEND)) for module in modules]
    index = render_backend_index(cards)
    result = {Path('docs/backends/README.md'): index}
    if not index_only:
        result[Path('README.md')] = MAIN_README
        for module in modules:
            result[Path('docs/backends') / str(module.BACKEND) / 'README.md'] = render_backend(module)
        result.update(expected_node_documents())
    return result


def main(output_root: Path | None = None, *, backend: str | None = None,
         index_only: bool = False, check: bool = False) -> int:
    documents = expected_documents(backend=backend, index_only=index_only)
    full = backend is None and not index_only
    return sync_documents(Path(output_root) if output_root else ROOT, documents, check=check,
                          scan_nodes=full, scan_setups=full)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--backend')
    parser.add_argument('--index-only', action='store_true')
    parser.add_argument('--check', action='store_true', help='Report missing, stale, and obsolete generated pages')
    args = parser.parse_args()
    try:
        raise SystemExit(main(args.output_root, backend=args.backend, index_only=args.index_only, check=args.check))
    except ValueError as exc:
        parser.error(str(exc))
