from __future__ import annotations

import csv
from copy import deepcopy
import importlib.util
import io
import json
import re
import sys
from pathlib import Path
from urllib.parse import quote, unquote

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
MACHINE_PATH = re.compile(r"(^|[^A-Za-z0-9])[A-Za-z]:[\\/]|/home/|/mnt/")
LINK = re.compile(r"\[(?:\\.|[^\\\]])*\]\(([^)\s]+)\)")


def _generator():
    spec = importlib.util.spec_from_file_location("backend_doc_generator", ROOT / "scripts/generate_backend_docs.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _pages():
    return [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]


def test_generated_docs_match_sources(tmp_path):
    generator = _generator()
    assert generator.main(tmp_path) == 0
    generated = sorted(path for path in tmp_path.rglob("*") if path.is_file())
    from arrietty.model_backends.registry import all_backend_ids

    backend_ids = all_backend_ids()
    expected = {"README.md", "docs/backends/README.md", "docs/common/nodes.md"}
    expected.update(f"docs/backends/{backend}/README.md" for backend in backend_ids)
    expected.update(f"docs/backends/{backend}/nodes.md" for backend in backend_ids)
    assert {path.relative_to(tmp_path).as_posix() for path in generated} == expected
    for path in generated:
        original = ROOT / path.relative_to(tmp_path)
        assert original.is_file(), path
        assert original.read_text(encoding="utf-8") == path.read_text(encoding="utf-8"), original


def test_public_documentation_categories():
    from arrietty.model_backends.registry import all_backend_ids

    node_references = {
        ("docs", "backends", backend, "nodes.md")
        for backend in all_backend_ids()
    }
    for path in _pages():
        if path.name == "README.md" and path.parent == ROOT:
            continue
        relative = path.relative_to(ROOT).parts
        assert (
            relative == ("docs", "backends", "README.md")
            or (relative[:2] == ("docs", "common") and len(relative) == 3)
            or (relative[:2] == ("docs", "backends") and len(relative) == 4 and path.name == "README.md")
            or relative in node_references
        ), path


@pytest.mark.parametrize("path", _pages(), ids=lambda path: str(path.relative_to(ROOT)))
def test_public_docs_have_no_local_paths_or_internal_records(path):
    text = path.read_text(encoding="utf-8")
    for number, line in enumerate(text.splitlines(), 1):
        without_urls = re.sub(r"https?://[^)\s]+", "", line)
        assert not MACHINE_PATH.search(without_urls), (path, number)
    assert not re.search(
        r"docs/internal|\.dev/|internal-host-alias|private-gateway|gpu-verified|retained.*evidence|prototype.feature.freeze",
        text,
        re.I,
    )


@pytest.mark.parametrize("path", _pages(), ids=lambda path: str(path.relative_to(ROOT)))
def test_public_relative_links_resolve(path):
    for target in LINK.findall(path.read_text(encoding="utf-8")):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        resolved = path.parent / unquote(target.split("#", 1)[0])
        assert resolved.exists(), (path, target)


def test_every_backend_has_factual_reference_and_examples():
    from arrietty.backend_install_policy import backend_install_policy
    from arrietty.model_backends.registry import iter_backend_modules
    index = (ROOT / "docs/backends/README.md").read_text(encoding="utf-8")
    for module in iter_backend_modules():
        backend = str(module.BACKEND)
        page = ROOT / "docs" / "backends" / backend / "README.md"
        text = page.read_text(encoding="utf-8")
        assert f"({backend}/README.md)" in index
        assert f"`{backend}`" in text
        assert f"arrietty environments prepare --backend {backend}" in text
        policy = backend_install_policy(backend)
        if policy.profile:
            assert f"`{policy.profile}`" in text
        else:
            assert f"`{policy.extra}`" in text and f"`{policy.installer}`" in text
        assert "../../common/environments.md" in text
        assert "../../../THIRD_PARTY_NOTICES.md" in text
        for name in ("example.yaml", "workflow-training.json", "workflow-inference.json"):
            assert (ROOT / "configs" / backend / name).is_file()
            assert f"../../../configs/{backend}/{name}" in text, (backend, name)


def test_environment_guide_distinguishes_automatic_and_custom_preparation():
    text = " ".join((ROOT / "docs/common/environments.md").read_text(encoding="utf-8").split())
    assert "arrietty environments prepare --backend BACKEND" in text
    assert "Model assets offline mode disables this network-capable preparation" in text
    assert "--config-file /path/to/uv.toml" in text
    assert "rather than choosing the backend's registered automatic profile" in text


def test_dac_profiles_preserve_upstream_dependency_bounds():
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    profile = tomllib.loads((ROOT / "environments/dac-legacy-uv.toml").read_text(encoding="utf-8"))
    assert profile["override-dependencies"] == ["protobuf>=3.9.2,<3.20", "tensorboard>=2.10,<2.12"]


def test_backend_setup_renders_license_status_and_independent_flags():
    from arrietty.backend_readiness import backend_release_readiness
    from arrietty.model_backends.registry import iter_backend_modules

    generator = _generator()
    modules = {str(module.BACKEND): module for module in iter_backend_modules()}
    expected = {
        'anticipatory': '**License status:** Declared license (not a rights guarantee)',
        'coconet': '**License status:** Conditional',
        'musicgen': '**License status:** Non-commercial',
        'songbloom': '**License status:** Conditional · Non-commercial',
        'songecho': '**License status:** Conditional · **Access:** Gated',
        'stable_audio_open': '**License status:** Conditional · **Access:** Gated',
    }
    pages = {}
    for backend, status_line in expected.items():
        page = generator.render_backend(modules[backend])
        pages[backend] = page
        readiness = backend_release_readiness(backend)
        assert status_line in page
        note = generator.markdown_label(readiness['license_note'])
        terms = generator.markdown_label(readiness['terms'])
        assert f'**License note:** {note}' in page
        assert f'**Declared terms:** {terms}' in page
        assert '[third-party notices](../../../THIRD_PARTY_NOTICES.md)' in page
    assert 'checkpoint rights remain unverified' in pages['coconet'].lower()
    assert 'A required model or component is gated' in pages['songecho']
    assert 'USD1M' in pages['stable_audio_open']


def _dataset_section(page):
    return page.split('## Dataset\n', 1)[1].split('\n## ', 1)[0]


def _fenced_content(section, language):
    pattern = r'(?ms)^(`{3,})' + re.escape(language) + r'\n(.*?)\n\1$'
    match = re.search(pattern, section)
    assert match, (language, section)
    return match.group(2)


def test_complete_model_card_rendering_for_all_backends():
    from arrietty.backend_model_cards import all_backend_model_cards
    from arrietty.model_backends.registry import iter_backend_modules

    generator = _generator()
    cards = all_backend_model_cards()
    modules = {str(module.BACKEND): module for module in iter_backend_modules()}
    assert len(cards) == 172
    assert cards.keys() == modules.keys()
    for backend, card in cards.items():
        page = generator.render_backend(modules[backend])
        assert card['schema_version'] == 1 and card['backend'] == backend
        assert f'**Task:** {generator.markdown_label(card["task"]["label"])}' in page
        for heading in ('Sources', 'Training and inference', 'Variants and presets', 'Dataset',
                        'Readiness, rights and platform', 'Quick start'):
            assert page.count(f'## {heading}\n') == 1, (backend, heading)
        assert page.count('**Task:**') == 1, backend
        assert page.count('**License note:**') == 1, backend
        assert page.count('**Declared terms:**') == 1, backend
        quick = page.index('## Quick start\n')
        run = '\n'.join(generator.render_run_section(backend)).strip()
        assert run and page.count(run) == 1, backend
        assert page.index('**Task:**') < quick < page.index(run) < page.index('## Sources\n'), backend
        for upstream in card['source']['upstreams']:
            assert quote(upstream['url'], safe=':/?#@!$&+,;=%-._~') in page
        weights = card['weights']
        assert generator.code_span(weights['supply_mode']) in page
        assert generator.markdown_label(weights['note']) in page
        for source in weights['sources']:
            if source['url'] is None:
                assert 'URL not identified' in page
            else:
                assert quote(source['url'], safe=':/?#@!$&+,;=%-._~') in page
            if source['revision'] is None:
                assert 'revision not recorded' in page
            else:
                assert generator.code_span(source['revision']) in page
            for variant in source['variant_ids']:
                assert generator.code_span(variant) in page
        for key in weights['local_input_keys']:
            assert generator.code_span(key) in page
        for unknown in weights['unknowns']:
            assert generator.markdown_label(unknown) in page
        if card['paper']['status'] == 'linked':
            assert card['paper']['urls']
            for url in card['paper']['urls']:
                assert quote(url, safe=':/?#@!$&+,;=%-._~') in page
        else:
            assert '**Paper:** Unknown.' in page
            assert generator.markdown_label(card['paper']['note']) in page
        for item in card['training_kinds']:
            kind = generator.code_span(item['kind'])
            label = generator.markdown_label(item['label'])
            status = item['status']
            assert f'- {kind} ({status}): {label}' in page
        for item in card['inference_modes']:
            assert generator.markdown_label(item['label']) in page
        for item in [*card['variants'], *card['presets']]:
            assert generator.code_span(item['id']) in page
            assert generator.markdown_label(item['meaning']) in page
            for path in item['paths']:
                assert (ROOT / path).is_file(), (backend, path)
                assert f'(../../../{quote(path, safe="/-._~")})' in page
        for variant in card['variants']:
            assert f'({variant["availability"]})' in page
        dataset = card['dataset']
        section = _dataset_section(page)
        assert generator.markdown_label(dataset['format']) in section
        unit = 'headers' if 'CSV' in dataset['format'].upper() else 'fields'
        for label, key in (('Native required', 'required_columns'), ('Native optional', 'optional_columns'),
                           ('Preflight required', 'preflight_required_columns')):
            values = ', '.join(f'`{value}`' for value in dataset[key]) or 'None listed'
            assert f'**{label} {unit}:** {values}.' in section, (backend, key)
        for alternative in dataset['alternatives']:
            scope = generator.markdown_label(alternative['scope'])
            when = generator.markdown_label(alternative['when'])
            assert f'- {scope}, {when}:' in section
            for group in alternative['options']:
                for name in group:
                    assert f'`{name}`' in section
            if alternative['note']:
                assert generator.markdown_label(alternative['note']) in section
        for requirement in dataset['conditional_requirements']:
            assert generator.markdown_label(requirement['when']) in section
            for name in requirement['required_columns']:
                assert f'`{name}`' in section
            if requirement['note']:
                assert generator.markdown_label(requirement['note']) in section
        for note in dataset['notes']:
            assert generator.markdown_label(note) in section
        assert generator.markdown_label(dataset['example_note']) in section
        readiness = card['readiness']
        status_line = next(line for line in page.splitlines() if line.startswith('**License status:**'))
        assert ('Conditional' in status_line) == (readiness['license_status'] == 'conditional'), backend
        assert ('Non-commercial' in status_line) == (
            readiness['license_status'] == 'non_commercial' or readiness['non_commercial']
        ), backend
        assert ('**Access:** Gated' in status_line) == readiness['gated'], backend
        for key in ('note', 'license_note', 'terms'):
            assert generator.markdown_label(readiness[key]) in page
        if card['provenance']['additional_terms']:
            assert generator.markdown_label(card['provenance']['additional_terms']) in page
        assert 'Code rights do not establish weight rights' in page
        if readiness['gated']:
            assert '**Access:** Gated' in page
        else:
            assert '**Access:** Not flagged as gated' in page
        target = card['platform']['release_target']
        assert target == 'Linux' and f'**Release target:** {target}.' in page
        assert generator.markdown_label(card['platform']['note']) in page
        for name, label in (('linux', 'Linux'), ('windows', 'Windows')):
            capability = card['platforms'][name]
            status = capability['status'].replace('_', ' ')
            assert f'**{label}:** {status} — {generator.markdown_label(capability["note"])}' in page
        if not card['vram']['observations']:
            assert '**Measured VRAM:** Not measured.' in page
        else:
            assert generator.markdown_label(card['vram']['ui_label']) in page
            assert generator.markdown_label(card['vram']['note']) in page
            for observation in card['vram']['observations']:
                assert generator.code_span(observation['variant']) in page
                assert observation['mode'] in page and observation['interface'] in page
                assert observation['gpu'] in page and observation['metric'] in page
                peak = observation['peak_allocated_mib']
                assert f'{peak} MiB peak allocated' in page
                assert generator.markdown_label(observation['conditions']) in page
                assert generator.markdown_label(observation['limitation']) in page


def test_index_groups_every_card_by_task_with_training_and_rights():
    from arrietty.backend_model_cards import all_backend_model_cards

    generator = _generator()
    cards = all_backend_model_cards()
    index = generator.render_backend_index(list(cards.values()))
    assert '| Backend | Task | Training | License / access |' in index
    sections = {}
    current = None
    for line in index.splitlines():
        if line.startswith('## '):
            current = line[3:]
            sections[current] = []
        elif line.startswith('| ['):
            sections[current].append(line)
    groups = sorted({card['task']['group'] for card in cards.values()}, key=str.casefold)
    assert list(sections) == [generator.markdown_label(group) for group in groups]
    assert sum(map(len, sections.values())) == 172
    kind_labels = {'lora': 'LoRA', 'full_finetune': 'Full fine-tune', 'adapter': 'Adapter',
                   'scratch': 'From scratch', 'native_training': 'Native training'}
    license_labels = {'standard': 'Declared', 'conditional': 'Conditional',
                      'non_commercial': 'Non-commercial'}
    for backend, card in cards.items():
        group = generator.markdown_label(card['task']['group'])
        target = quote(backend, safe='-._~')
        matching = [row for row in sections[group] if f']({target}/README.md)' in row]
        assert len(matching) == 1, backend
        row = matching[0]
        assert generator.markdown_label(card['task']['label']) in row
        assert generator.markdown_label(generator.training_index_summary(card)) in row
        for item in card['training_kinds']:
            desc = str(item.get('label') or '').lower()
            status = item['status']
            if 'cpu preset' in desc:
                assert f'CPU preset ({status})' in row
            elif 'cpu speaker adapter' in desc:
                assert f'CPU speaker adapter ({status})' in row
            elif 'cpu caption projection' in desc or 'cpu projection' in desc:
                assert f'CPU projection ({status})' in row
            elif any(tok in desc for tok in ('output-projection', 'output projection', 'waveform projection', 'low-rank projection')):
                assert f'Output projection ({status})' in row
            else:
                label = kind_labels[item['kind']]
                assert f'{label} ({status})' in row
        readiness = card['readiness']
        assert license_labels[readiness['license_status']] in row
        if readiness['non_commercial']:
            assert 'Non-commercial' in row
        if readiness['gated']:
            assert 'Gated' in row


def test_csv_examples_round_trip_for_every_csv_card():
    from arrietty.backend_model_cards import all_backend_model_cards
    from arrietty.model_backends.registry import iter_backend_modules

    generator = _generator()
    modules = {str(module.BACKEND): module for module in iter_backend_modules()}
    for backend, card in all_backend_model_cards().items():
        dataset = card['dataset']
        if 'CSV' not in dataset['format'].upper():
            continue
        section = _dataset_section(generator.render_backend(modules[backend]))
        content = _fenced_content(section, 'csv')
        rows = list(csv.DictReader(io.StringIO(content, newline='')))
        expected = {str(key): '' if value is None else str(value)
                    for key, value in dataset['example'].items()}
        assert rows == [expected], backend


def test_native_dataset_examples_are_not_rendered_as_csv():
    from arrietty.backend_model_cards import backend_model_card
    from arrietty.model_backends.registry import iter_backend_modules

    generator = _generator()
    modules = {str(module.BACKEND): module for module in iter_backend_modules()}
    sections = {backend: _dataset_section(generator.render_backend(modules[backend]))
                for backend in ('diffsinger', 'folkrnn', 'muse')}
    for section in sections.values():
        assert '```csv' not in section
        assert 'Column headers do not apply' in section
    assert '`transcriptions.txt`: `clip001|啊|a|C4|0.5|0.5|0`' in sections['diffsinger']
    assert 'wavs/clip001.wav' in sections['diffsinger']
    assert _fenced_content(sections['folkrnn'], 'text') == backend_model_card('folkrnn')['dataset']['example']
    assert json.loads(_fenced_content(sections['muse'], 'jsonl')) == backend_model_card('muse')['dataset']['example']


def test_scoped_measurements_dataset_conditions_and_rights_cautions():
    from arrietty.model_backends.registry import iter_backend_modules

    generator = _generator()
    modules = {str(module.BACKEND): module for module in iter_backend_modules()}
    pages = {backend: generator.render_backend(modules[backend]) for backend in (
        'musegran', 'musicon_gen', 'notochord', 'folkrnn', 'phraseldm', 'text2score',
        'diffrhythm2', 'stable_audio3', 'stylesinger', 'aria', 'yue')}
    assert '10817.3 MiB peak allocated' in pages['musegran']
    assert '10673.7 MiB peak allocated' in pages['musegran']
    assert 'batch settings, duration and precision not established' in pages['musegran']
    assert '7471.4 MiB peak allocated' in pages['musicon_gen']
    assert '3604.9 MiB peak allocated' in pages['musicon_gen']
    assert '4.0-second output' in pages['musicon_gen']
    assert 'not a minimum, reserved peak, or full-training requirement' in pages['musicon_gen']
    assert '**Measured VRAM:** Not measured.' in pages['notochord']
    assert 'not bundled' in pages['notochord']
    assert 'does not establish weight rights' in pages['notochord']
    assert 'rights remain unverified' in pages['notochord']
    assert 'local checkpoint origin and revision are unresolved' in pages['folkrnn']
    assert 'official v2 checkpoint' not in pages['folkrnn']
    assert '**Native required headers:** `latent_path`, `midi_path`.' in pages['phraseldm']
    assert 'exactly one of `latent_path` or `midi_path`' in pages['phraseldm']
    assert 'Both headers are required' in pages['phraseldm']
    assert '**Native required headers:** `plan`, `abc`.' in pages['text2score']
    assert '**Preflight required headers:** `id`, `abc_path`.' in pages['text2score']
    assert '`lora` (experimental)' in pages['diffrhythm2']
    assert '`native_training` (unsupported)' in pages['diffrhythm2']
    assert '`runtime_resolved`' in pages['stable_audio3'] and '(unverified)' in pages['stable_audio3']
    assert 'https://arxiv.org/abs/2312.10741' in pages['stylesinger']
    assert '**Paper:** Unknown.' in pages['aria']
    assert 'legacy JSONL training consumer is not established' in pages['yue']


def test_markdown_escaping_and_private_evidence_omission():
    from arrietty.backend_model_cards import backend_model_card

    generator = _generator()
    card = deepcopy(backend_model_card('audiogen'))
    card['display_name'] = 'Odd [backend] | <script>'
    card['task']['group'] = 'Group | <b>\n## Injected'
    card['task']['label'] = 'Sound | [label] <script>\n## Injected'
    card['source']['upstreams'] = [
        {'label': 'code ] | <b>', 'url': 'https://example.test/path(name)?x=1&y=two words'}
    ]
    card['source']['references'] = ['docs/internal/PRIVATE-CARD-EVIDENCE']
    card['task']['evidence'] = ['docs/internal/PRIVATE-CARD-EVIDENCE']
    card['dataset']['evidence'] = ['docs/internal/PRIVATE-CARD-EVIDENCE']
    card['license_sources'] = ['/home/example/PRIVATE-CARD-EVIDENCE']
    card['weights']['sources'][0]['url'] = 'javascript:alert(1)'
    card['variants'][0]['paths'] = ['configs/audiogen/special name(1).yaml']
    page = '\n'.join(generator.render_model_card(card))
    index = generator.render_backend_index([card])
    assert '&lt;script&gt;' in page and '<script>' not in page + index
    assert not re.search(r'(?m)^## Injected$', page + index)
    assert 'PRIVATE-CARD-EVIDENCE' not in page + index
    assert 'javascript:' not in page and 'URL not identified' in page
    assert 'https://example.test/path%28name%29?x=1&y=two%20words' in page
    assert '(../../../configs/audiogen/special%20name%281%29.yaml)' in page
    row = next(line for line in index.splitlines() if line.startswith('| ['))
    assert row.replace(r'\|', '').count('|') == 5
    dataset = deepcopy(card['dataset'])
    dataset['example'] = {'audio_path': 'audio/a,b.wav', 'caption': 'a "quote"\n```csv\nnext'}
    section = '\n'.join(generator.render_dataset(dataset))
    assert '````csv' in section
    content = _fenced_content(section, 'csv')
    assert list(csv.DictReader(io.StringIO(content, newline=''))) == [dataset['example']]


def _configuration_section(page):
    return page.split('## Variants and presets\n', 1)[1].split('\n## ', 1)[0]


def _matching_configuration_paths(root, backend):
    directory = root / 'configs' / backend
    result = set()
    for path in directory.rglob('*'):
        name = path.name
        matches = (
            (name.startswith('variant-') and name.endswith('.yaml'))
            or (name.startswith(('workflow-training-', 'workflow-inference-')) and name.endswith('.json'))
        )
        if matches and path.is_file():
            result.add(path.relative_to(root).as_posix())
    return result


def _configuration_table_rows(page):
    section = _configuration_section(page)
    assert '| Configuration | Type | Model variant | Meaning |' in section
    prefix = '../../../'
    rows = {}
    for line in section.splitlines():
        if not line.startswith('| ['):
            continue
        links = LINK.findall(line)
        assert len(links) == 1, line
        assert links[0].startswith(prefix + 'configs/'), line
        path = unquote(links[0][len(prefix):])
        rows.setdefault(path, []).append(line)
    section_links = [
        unquote(link[len(prefix):]) for link in LINK.findall(section)
        if link.startswith(prefix + 'configs/')
    ]
    table_links = [path for path, lines in rows.items() for _ in lines]
    assert sorted(section_links) == sorted(table_links)
    return rows


def _assert_configuration_coverage(root, card, page):
    expected = _matching_configuration_paths(root, card['backend'])
    for item in (*card['variants'], *card['presets']):
        expected.update(item['paths'])
    for name in ('example.yaml', 'workflow-training.json', 'workflow-inference.json'):
        path = root / 'configs' / card['backend'] / name
        if path.is_file():
            expected.add(path.relative_to(root).as_posix())
    rows = _configuration_table_rows(page)
    actual = {path: len(lines) for path, lines in rows.items()}
    assert actual == {path: 1 for path in expected}, card['backend']
    return rows


def _expected_variant_label(generator, params):
    if not isinstance(params, dict) or 'model_variant' not in params:
        reason = 'model_variant not specified'
    else:
        value = params['model_variant']
        if value is None:
            return 'Null (model_variant is null)'
        if not isinstance(value, str):
            reason = 'model_variant is not a string'
        elif not value.strip():
            reason = 'model_variant is empty'
        else:
            return generator.markdown_label(value)
    return f'Unknown ({generator.markdown_label(reason)})'


def _workflow_model_nodes(document, backend):
    found = []
    pending = [document]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            if item.get('type') == f'model_{backend}':
                found.append(item)
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    return found


def _table_separator_count(row):
    slashes = 0
    count = 0
    for character in row:
        if character == '\\':
            slashes += 1
            continue
        if character == '|' and slashes % 2 == 0:
            count += 1
        slashes = 0
    return count


def _expected_yaml_mode(document):
    # RunConfig.run_mode is top-level, while model_variant is under trainer.
    if not isinstance(document, dict) or 'run_mode' not in document:
        return 'run_mode not specified'
    setting = document['run_mode']
    return 'run_mode is null' if setting is None else f'run_mode: {setting}'


def test_actual_acestep_yaml_uses_runconfig_layout():
    from arrietty.backend_model_cards import backend_model_card

    generator = _generator()
    page = '\n'.join(generator.render_configurations(backend_model_card('acestep')))
    rows = _configuration_table_rows(page)
    configs_root = (ROOT / 'configs').resolve()
    matches = []
    for path in sorted((ROOT / 'configs' / 'acestep').rglob('*.yaml')):
        if not path.is_file() or not path.resolve().is_relative_to(configs_root):
            continue
        document = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
        if not isinstance(document, dict):
            continue
        trainer = document.get('trainer')
        if (
            document.get('project_name') == 'ACE-Step'
            and document.get('run_mode') == 'train'
            and isinstance(trainer, dict)
            and trainer.get('backend') == 'acestep'
            and trainer.get('model_variant') == 'base'
        ):
            matches.append(path)
    assert matches, 'No actual ACE-Step YAML matches the supplied config prefix'
    for path in matches:
        relative = path.relative_to(ROOT).as_posix()
        assert generator._configuration_metadata(relative, 'acestep') == (
            [('value', 'base')], 'run_mode: train', None
        ), relative
        if relative in rows:
            row = rows[relative][0]
            assert row.split(' | ')[2] == 'base', relative
            assert r' run\_mode: train.' in row, relative


def test_configuration_inventory_and_content_match_rendered_tables():
    from arrietty.backend_model_cards import all_backend_model_cards

    generator = _generator()
    total = 0
    yaml_total = 0
    configs_root = (ROOT / 'configs').resolve()
    for backend, card in all_backend_model_cards().items():
        generated = '\n'.join(generator.render_configurations(card))
        rows = _assert_configuration_coverage(ROOT, card, generated)
        published = (ROOT / 'docs' / 'backends' / backend / 'README.md').read_text(encoding='utf-8')
        _assert_configuration_coverage(ROOT, card, published)
        if not card['presets']:
            assert '**Presets:**' not in _configuration_section(generated)
        assert f'configs/{backend}/example.yaml' in rows, backend
        # Check every actual backend YAML, not just paths discovered for the table.
        for path in sorted((ROOT / 'configs' / backend).rglob('*.yaml')):
            if not path.is_file() or not path.resolve().is_relative_to(configs_root):
                continue
            relative = path.relative_to(ROOT).as_posix()
            document = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
            mode = _expected_yaml_mode(document)
            assert generator._configuration_metadata(relative, backend)[1] == mode, (backend, relative)
            yaml_total += 1
        total += len(_matching_configuration_paths(ROOT, backend))
        for relative in sorted(rows):
            path = ROOT / relative
            row = rows[relative][0]
            fields = row.split(' | ')
            assert len(fields) == 4, row
            variant_cell = fields[2]
            if path.suffix == '.yaml':
                document = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
                trainer = document.get('trainer') if isinstance(document, dict) else None
                labels = {_expected_variant_label(generator, trainer)}
                mode = _expected_yaml_mode(document)
                assert generator._configuration_metadata(relative, backend)[1] == mode, (backend, relative)
                assert f' {generator.markdown_label(mode)}.' in fields[3], (backend, relative)
                if path.name.startswith('variant-'):
                    assert fields[1] == 'Variant branch (YAML)', relative
                elif path.name == 'example.yaml':
                    assert fields[1] == 'Example (YAML)', relative
                else:
                    assert fields[1] == 'YAML configuration', relative
            elif path.suffix == '.json':
                document = json.loads(path.read_text(encoding='utf-8-sig'))
                nodes = _workflow_model_nodes(document, backend)
                labels = {_expected_variant_label(generator, node.get('params')) for node in nodes}
                if not labels:
                    labels = {'Unknown (backend model node not found)'}
                if path.name == 'workflow-training.json' or path.name.startswith('workflow-training-'):
                    assert fields[1] in ('Training workflow', 'Training preset workflow')
                elif path.name == 'workflow-inference.json' or path.name.startswith('workflow-inference-'):
                    assert fields[1] in ('Inference workflow', 'Inference preset workflow')
                else:
                    assert fields[1] == 'JSON configuration'
                if (
                    path.name.startswith(('workflow-training-', 'workflow-inference-'))
                    and path.name.endswith('-preset.json')
                ):
                    assert 'preset' in fields[1]
            else:
                assert variant_cell == 'Unknown (unsupported configuration format)', (backend, relative)
                continue
            if len(labels) == 1:
                assert variant_cell == next(iter(labels)), (backend, relative, variant_cell, labels)
            else:
                assert all(label in variant_cell for label in labels), (backend, relative, labels)
    assert total, 'No variant configurations found'
    assert yaml_total, 'No actual backend YAML configurations found'


def test_named_configuration_modes_presets_and_actual_variants():
    from arrietty.backend_model_cards import backend_model_card

    generator = _generator()
    cases = [
        ('acestep', 'workflow-inference-preset.json', 'base', 'Inference preset workflow',
         'Base variant with xl_base as base_model.'),
        ('magenta_rnn', 'workflow-training-preset.json', 'melody-rnn-basic', 'Training preset workflow',
         'Basic Melody RNN.'),
        ('songgeneration', 'workflow-training-preset.json', 'songgeneration_base', 'Training preset workflow',
         'Base checkpoint.'),
        ('songgeneration', 'workflow-training.json', 'songgeneration_v2_large', 'Training workflow',
         'V2 large checkpoint selected by generic workflows.'),
        ('funmusic', 'workflow-inference-1.5b-24khz.json', 'InspireMusic-1.5B-24kHz', 'Inference workflow',
         '1.5B checkpoint with 24 kHz inference output.'),
        ('musicgen', 'workflow-inference-stereo-small.json', 'musicgen-stereo-small', 'Inference workflow',
         'Stereo-small model with two channels and eight codebooks.'),
        ('mulacover', 'workflow-training-low-memory.json', 'mulacover-4b', 'Training workflow',
         '4B model; low-memory files retain this variant.'),
        ('stable_audio3', 'variant-medium-base.yaml', 'medium-base', 'Variant branch (YAML)',
         'Medium base; preset uses dora-rows.'),
    ]
    pages = {}
    for backend, name, variant, kind, meaning in cases:
        if backend not in pages:
            page = '\n'.join(generator.render_configurations(backend_model_card(backend)))
            pages[backend] = _configuration_table_rows(page)
        path = f'configs/{backend}/{name}'
        row = pages[backend][path][0]
        fields = row.split(' | ')
        assert fields[1] == kind
        assert fields[2] == generator.markdown_label(variant)
        assert generator.markdown_label(meaning) in fields[3]
    low_memory = pages['mulacover']['configs/mulacover/workflow-training-low-memory.json'][0]
    assert 'MuLaCover Low-Memory Training' in low_memory

    card = backend_model_card('yue2')
    page = '\n'.join(generator.render_configurations(card))
    section = _configuration_section(page)
    rows = _configuration_table_rows(page)
    assert '**Presets:**' in section
    for preset in card['presets']:
        assert generator.code_span(preset['id']) in section
        assert generator.markdown_label(preset['meaning']) in section
        for path in preset['paths']:
            row = rows[path][0]
            assert 'Card preset:' in row
            assert generator.markdown_label(preset['id']) in row


def test_configuration_table_escapes_names_and_separates_modes(tmp_path, monkeypatch):
    generator = _generator()
    monkeypatch.setattr(generator, 'ROOT', tmp_path)
    folder = tmp_path / 'configs' / 'odd'
    folder.mkdir(parents=True)
    actual = r'Actual<xml>\|[id]_`'
    branch = 'variant-A & [branch](1).yaml'
    branch_path = f'configs/odd/{branch}'
    example_path = 'configs/odd/example.yaml'

    def write_yaml(name, document):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(document), encoding='utf-8')

    def write_json(name, document):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document), encoding='utf-8')

    # Nested run_mode values are deliberately contradictory and must be ignored.
    write_yaml(branch, {
        'run_mode': 'generate',
        'trainer': {'model_variant': actual, 'run_mode': 'train'},
    })
    write_yaml('example.yaml', {
        'run_mode': 'train',
        'trainer': {'model_variant': actual, 'run_mode': 'generate'},
    })
    write_yaml('variant-null.yaml', {
        'run_mode': None,
        'trainer': {'model_variant': None, 'run_mode': 'generate'},
    })
    write_yaml('variant-missing.yaml', {'trainer': {'model_variant': actual, 'run_mode': 'generate'}})
    write_yaml('variant-no-trainer.yaml', {'run_mode': 'generate'})
    train = 'workflow-training-filename-is-not-variant.json'
    write_json(train, {
        'name': 'Training <graph> | [label]\n## Injected',
        'nodes': [
            {'type': 'model_other', 'params': {'model_variant': 'wrong'}},
            {'type': 'model_odd', 'params': {'model_variant': actual}},
            {'type': 'trainer', 'params': {}},
        ],
    })
    write_json('workflow-inference-preset.json', {
        'name': 'Inference <preset>',
        'nodes': [{'type': 'model_odd', 'params': {'model_variant': None}}],
    })
    write_json('workflow-training-unset.json', {'nodes': [{'type': 'model_odd', 'params': {}}]})
    write_json('workflow-inference-no-model.json', {
        'nodes': [{'type': 'model_other', 'params': {'model_variant': 'ignored'}}],
    })
    multiple = 'nested/workflow-inference-multiple.json'
    write_json(multiple, {'nodes': [
        {'type': 'model_odd', 'params': {'model_variant': actual}},
        {'type': 'model_odd', 'params': {'model_variant': 'Second<xml>|[id]'}},
        {'type': 'model_odd', 'params': {'model_variant': None}},
        {'type': 'model_odd', 'params': {'model_variant': actual}},
    ]})
    preset_id = r'objective\|<semantic>'
    card = {
        'backend': 'odd',
        'variants': [{
            'id': actual, 'availability': 'configured',
            'meaning': 'Model <description> | [detail].',
            'paths': [branch_path, example_path],
        }],
        'presets': [{
            'id': preset_id, 'meaning': 'Objective <meaning> | [detail].',
            'paths': [branch_path, example_path],
        }],
    }
    page = '\n'.join(generator.render_configurations(card))
    rows = _assert_configuration_coverage(tmp_path, card, page)

    def row(name):
        return rows[f'configs/odd/{name}'][0]

    assert row(branch).split(' | ')[2] == generator.markdown_label(actual)
    assert r' run\_mode: generate.' in row(branch)
    assert r' run\_mode: train.' not in row(branch)
    assert r' run\_mode: train.' in row('example.yaml')
    assert r' run\_mode: generate.' not in row('example.yaml')
    assert r' run\_mode is null.' in row('variant-null.yaml')
    assert r' run\_mode not specified.' in row('variant-missing.yaml')
    assert r' run\_mode: generate.' not in row('variant-null.yaml')
    assert r' run\_mode: generate.' not in row('variant-missing.yaml')
    assert r' run\_mode: generate.' in row('variant-no-trainer.yaml')
    for name in (branch, 'example.yaml', 'variant-null.yaml', 'variant-missing.yaml', 'variant-no-trainer.yaml'):
        assert r'trainer.run\_mode' not in row(name)
    assert row('variant-missing.yaml').split(' | ')[2] == generator.markdown_label(actual)
    assert row('variant-no-trainer.yaml').split(' | ')[2] == r'Unknown (model\_variant not specified)'
    assert 'Null (model_variant is null)' in row('variant-null.yaml')
    assert generator.markdown_label(card['variants'][0]['meaning']) in row(branch)
    assert 'Card preset: ' + generator.markdown_label(preset_id) in row(branch)
    assert row(train).split(' | ')[1] == 'Training workflow'
    assert row(train).split(' | ')[2] == generator.markdown_label(actual)
    assert generator.markdown_label('Training <graph> | [label]\n## Injected') in row(train)
    assert '<graph>' not in row(train)
    assert not re.search(r'(?m)^## Injected$', page)
    null_row = row('workflow-inference-preset.json')
    assert null_row.split(' | ')[1] == 'Inference preset workflow'
    assert null_row.split(' | ')[2] == 'Null (model_variant is null)'
    assert 'unavailable' not in null_row.lower()
    unset = row('workflow-training-unset.json').split(' | ')[2]
    assert unset == 'Unknown (' + generator.markdown_label('model_variant not specified') + ')'
    assert row('workflow-inference-no-model.json').split(' | ')[2] == 'Unknown (backend model node not found)'
    multi_cell = row(multiple).split(' | ')[2]
    assert generator.markdown_label(actual) in multi_cell
    assert generator.markdown_label('Second<xml>|[id]') in multi_cell
    assert 'Null (model_variant is null)' in multi_cell
    assert len(rows[f'configs/odd/{multiple}']) == 1
    assert '(../../../configs/odd/variant-A%20%26%20%5Bbranch%5D%281%29.yaml)' in page
    for lines in rows.values():
        for line in lines:
            assert _table_separator_count(line) == 5, line
    assert '**Presets:**' in page
    assert '**Presets:**' not in '\n'.join(generator.render_configurations(dict(card, presets=[])))


def test_configuration_coverage_detects_added_and_removed_workflows(tmp_path, monkeypatch):
    generator = _generator()
    monkeypatch.setattr(generator, 'ROOT', tmp_path)
    folder = tmp_path / 'configs' / 'odd'
    folder.mkdir(parents=True)
    (folder / 'variant-initial.yaml').write_text(
        yaml.safe_dump({'run_mode': 'train', 'trainer': {'model_variant': 'initial'}}), encoding='utf-8'
    )
    card = {'backend': 'odd', 'variants': [], 'presets': []}
    initial = '\n'.join(generator.render_configurations(card))
    _assert_configuration_coverage(tmp_path, card, initial)
    workflow = folder / 'workflow-training-added.json'
    workflow.write_text(json.dumps({'nodes': [
        {'type': 'model_odd', 'params': {'model_variant': 'initial'}},
    ]}), encoding='utf-8')
    with pytest.raises(AssertionError):
        _assert_configuration_coverage(tmp_path, card, initial)
    updated = '\n'.join(generator.render_configurations(card))
    _assert_configuration_coverage(tmp_path, card, updated)
    workflow.unlink()
    with pytest.raises(AssertionError):
        _assert_configuration_coverage(tmp_path, card, updated)
    cleaned = '\n'.join(generator.render_configurations(card))
    _assert_configuration_coverage(tmp_path, card, cleaned)


def test_configuration_discovery_confines_reads_to_configs(tmp_path, monkeypatch):
    generator = _generator()
    root = tmp_path / 'checkout'
    folder = root / 'configs' / 'odd'
    folder.mkdir(parents=True)
    monkeypatch.setattr(generator, 'ROOT', root)
    for unsafe in ('configs/odd/../../outside.yaml', r'configs\odd\variant.yaml'):
        with pytest.raises(ValueError):
            generator.config_link(unsafe)
    outside = tmp_path / 'outside.yaml'
    outside.write_text('trainer: {model_variant: private}', encoding='utf-8')
    link = folder / 'variant-link.yaml'
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip('symlinks not supported')
    card = {'backend': 'odd', 'variants': [], 'presets': []}
    with pytest.raises(ValueError, match='outside ROOT/configs'):
        generator.render_configurations(card)


def test_rendered_card_links_and_existing_commands():
    from arrietty.backend_model_cards import all_backend_model_cards
    from arrietty.model_backends.registry import iter_backend_modules
    from arrietty.vendor_assets import USER_PROVISIONED_VENDOR_DIRS

    generator = _generator()
    cards = all_backend_model_cards()
    modules = {str(module.BACKEND): module for module in iter_backend_modules()}
    pages = [(Path('docs/backends/README.md'), generator.render_backend_index(list(cards.values())))]
    for backend, module in modules.items():
        page = generator.render_backend(module)
        pages.append((Path('docs/backends') / backend / 'README.md', page))
        assert page.count(f'arrietty environments prepare --backend {backend}') == 1
        if backend in USER_PROVISIONED_VENDOR_DIRS:
            assert f'arrietty vendors fetch --backend {backend} --root ./vendor' in page
        if backend in generator.INFERENCE_NOTES:
            assert generator.INFERENCE_NOTES[backend] in page
    for path, text in pages:
        for target in LINK.findall(text):
            if target.startswith(('http://', 'https://', 'mailto:', '#')):
                continue
            resolved = ROOT / path.parent / unquote(target.split('#', 1)[0])
            assert resolved.exists(), (path, target)


def _rendered_backend_pages(*backends):
    from arrietty.model_backends.registry import iter_backend_modules

    generator = _generator()
    modules = {str(module.BACKEND): module for module in iter_backend_modules()}
    return {backend: generator.render_backend(modules[backend]) for backend in backends}


def _backend_section(page, heading):
    return page.split(f'## {heading}\n', 1)[1].split('\n## ', 1)[0]


@pytest.mark.parametrize(
    ('left', 'right', 'facts'),
    [
        ('tango', 'tango2', ('SFT only', 'DPO', '`chosen_audio_path`', '`rejected_audio_path`',
                             '`bias=none`', 'preflight')),
        ('yingmusic_singer', 'yingmusic_singer_v1',
         ('sung melody', 'MIDI melody', '`audio_path`', '`lyrics`', '`line_starts`', 'without requiring')),
        ('diffrhythm', 'diffrhythm2',
         ('song audio', '`lyrics`', '`caption`', 'transformer LoRA', 'log-mel',
          'explicit opt-in', 'not faithful v2 training')),
        ('yue', 'yue2',
         ('Stage-1', 'ICL', 'CoT', '`semantic_tokens_path`', 'non-none', 'approximate',
          '`latents_path`', 'ABC')),
    ],
)
def test_related_backend_links_are_reciprocal_and_describe_differences(left, right, facts):
    pages = _rendered_backend_pages(left, right)
    for source, target in ((left, right), (right, left)):
        page = pages[source]
        assert page.count('## Related backend\n') == 1
        section = _backend_section(page, 'Related backend')
        links = LINK.findall(section)
        assert links == [f'../{target}/README.md']
        assert (ROOT / 'docs' / 'backends' / source / links[0]).is_file()
        assert 'These are separate' in section
        for fact in facts:
            assert fact in section, (source, fact)


def test_related_backend_pairs_are_unique_and_bounded():
    generator = _generator()
    pairs = generator.RELATED_BACKEND_PAIRS
    assert {(left, right) for left, right, _ in pairs} == {
        ('tango', 'tango2'),
        ('yingmusic_singer', 'yingmusic_singer_v1'),
        ('diffrhythm', 'diffrhythm2'),
        ('yue', 'yue2'),
    }
    ids = [backend for left, right, _ in pairs for backend in (left, right)]
    assert len(ids) == len(set(ids)) == 8


def test_musicgen_and_minimax_input_and_acceptance_guidance():
    pages = _rendered_backend_pages('musicgen', 'minimax_music3')
    musicgen = pages['musicgen']
    quick = _backend_section(musicgen, 'Quick start')
    assert '`melody_audio_path`' in quick and 'falling back to training audio' in quick
    assert 'Fresh generation in this integration accepts text prompts only, not melody audio.' in quick
    inference = musicgen.split('**Inference modes:**', 1)[1].split('\n## ', 1)[0]
    assert 'text prompts' in inference and 'melody' not in inference.lower()

    minimax = pages['minimax_music3']
    quick = _backend_section(minimax, 'Quick start')
    assert 'Before use, read and accept' in quick and 'your selected revision' in quick
    assert 'https://huggingface.co/MiniMaxAI/MiniMax-Music3/blob/c2509fd6b60d1ae169cd1df27f78a53174ba17e8/LICENSE' in quick
    assert '`production-check`' in quick and '`--accept-conditional-terms`' in quick
    assert 'only a preflight acknowledgment' in quick
    assert "not acceptance of the publisher's license or Hugging Face access approval" in quick
    assert 'accept_license' not in minimax
    for role in ('Renderer training accepts audio', 'DAV encoder', 'DiT renderer', 'DAV decoder',
                 'autoregressive conditioner', 'optional depth decoder'):
        assert role in quick
    assert 'exact compatible RVQ tokens' in quick
    assert '`rvq_tokens_column`' in quick and '`rvq_tokens_path`' in quick
    assert 'canonical preflight requires `audio_path` even for AR' in quick
    assert '**License status:** Conditional\n' in minimax


def test_gated_guidance_uses_component_specific_sources_and_steps():
    names = ('shao', 'stable_audio_open', 'stable_audio3', 'sonicmaster', 'jasco')
    pages = _rendered_backend_pages(*names)
    for backend in names:
        quick = _backend_section(pages[backend], 'Quick start')
        for text in ('https://huggingface.co/docs/hub/models-gated', 'browser', 'request access',
                     'accept any presented terms', 'approve automatically or manually',
                     'approval is not guaranteed', 'same account', '`hf auth login`',
                     'token for that account'):
            assert text in quick, (backend, text)

    shao = _backend_section(pages['shao'], 'Quick start')
    for text in ('does not ship the prompt tokenizer', 'loader is local-only', '`tokenizer.json`',
                 '`tokenizer/`', '`models/Tokenizer/`', 'https://github.com/Shao-Music-AI/Shao',
                 'https://huggingface.co/meta-llama/Meta-Llama-3-8B',
                 'The 8B model weights are not needed.'):
        assert text in shao
    assert '**Access:** Not flagged as gated' in pages['shao']

    stable_open = _backend_section(pages['stable_audio_open'], 'Quick start')
    for text in ('https://huggingface.co/stabilityai/stable-audio-open-1.0',
                 'https://huggingface.co/AEmotionStudio/stable-audio-open-models',
                 'https://huggingface.co/stabilityai/stable-audio-open-1.0/blob/main/LICENSE.md',
                 'only on an access error', 'identical bytes do not remove them or grant approval'):
        assert text in stable_open

    sonic = _backend_section(pages['sonicmaster'], 'Quick start')
    for text in ('https://huggingface.co/stabilityai/stable-audio-open-1.0',
                 'https://huggingface.co/AEmotionStudio/stable-audio-open-models',
                 'https://huggingface.co/stabilityai/stable-audio-open-1.0/blob/main/LICENSE.md',
                 'identical bytes do not remove those terms or grant approval'):
        assert text in sonic
    assert 'SonicMaster and flan-t5-large are Apache-2.0' in pages['sonicmaster']
    assert '**Access:** Not flagged as gated' in pages['sonicmaster']

    audio3 = _backend_section(pages['stable_audio3'], 'Quick start')
    for text in ('public at the listed pins',
                 'https://huggingface.co/stabilityai/stable-audio-3-small-music-base/blob/4249e9179cd64a03fc016919c88d0e6f2c5617f3/model_config.json',
                 'https://huggingface.co/stabilityai/stable-audio-3-small-music',
                 '`t5gemma-b-b-ul2`', 'https://huggingface.co/google/t5gemma-b-b-ul2',
                 '`model_path` or `repo_id`', 'https://huggingface.co/stabilityai/SAME-S',
                 'https://huggingface.co/stabilityai/SAME-L', 'explicit local-asset route',
                 'verified matching shared encoder', 'gated flag refers to the default component route'):
        assert text in audio3
    for repo, revision in (
        ('stabilityai/stable-audio-3-small-music-base', '4249e9179cd64a03fc016919c88d0e6f2c5617f3'),
        ('stabilityai/stable-audio-3-small-sfx-base', 'b332479a012f83c24c4381f331ce594284ec8a81'),
        ('stabilityai/stable-audio-3-medium-base', 'c397d9a6912dc8b1f71a80e7b9673f4d307e7f8c'),
    ):
        assert f'https://huggingface.co/{repo}' in pages['stable_audio3']
        assert f'`{revision}`' in pages['stable_audio3']
    assert 'gated base checkpoint' not in pages['stable_audio3'].lower()
    assert 'gated base weights' not in pages['stable_audio3'].lower()
    assert 'gated weights use' not in pages['stable_audio3'].lower()

    jasco = _backend_section(pages['jasco'], 'Quick start')
    for text in ('https://huggingface.co/facebook/jasco-chords-drums-400M', 'manual',
                 '../../../configs/jasco/variant-jasco-chords-drums-1b.yaml',
                 'do not assume 400M approval transfers',
                 'unavailable to the account, not by itself a runtime failure'):
        assert text in jasco


def test_special_backend_license_and_access_flags_remain_independent():
    from arrietty.backend_readiness import backend_release_readiness

    expected = {
        'musicgen': ('non_commercial', True, False),
        'minimax_music3': ('conditional', False, False),
        'shao': ('conditional', True, False),
        'stable_audio_open': ('conditional', False, True),
        'stable_audio3': ('conditional', False, True),
        'sonicmaster': ('conditional', False, False),
        'jasco': ('non_commercial', True, True),
    }
    for backend, flags in expected.items():
        readiness = backend_release_readiness(backend)
        assert (readiness['license_status'], readiness['non_commercial'], readiness['gated']) == flags, backend


def test_backend_docs_describe_available_inference_modes():
    import html
    from pathlib import Path

    from arrietty.backend_manifest import BACKEND_MANIFESTS
    from arrietty.generation_capabilities import generation_adapter_policy

    root = Path(__file__).resolve().parents[1] / "docs/backends"
    for backend in BACKEND_MANIFESTS:
        forbidden = ["the cpu engine provides a deterministic reference render",
                     "over cpu or local native", "deterministic 12-band cpu separation"]
        if generation_adapter_policy(backend) == "optional-base":
            forbidden.extend(["required adapter", "adapter required", "required peft adapter",
                              "adapter-backed", "with a saved adapter", "adapter-conditioned",
                              "generation with an adapter", "accompaniment with adapter"])
        for name in ("README.md", "nodes.md"):
            path = root / backend / name
            text = " ".join(html.unescape(path.read_text(encoding="utf-8")).lower().split())
            for phrase in forbidden:
                assert phrase not in text, (path, phrase)
