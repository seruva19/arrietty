from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import posixpath
import re
import subprocess
import sys
from html import unescape
from urllib.parse import unquote, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import export_release  # noqa: E402
import generate_backend_docs as backend_docs  # noqa: E402
import generate_node_docs as node_docs  # noqa: E402
from arrietty.graph import graph_catalog  # noqa: E402


@pytest.fixture(scope='module')
def catalog():
    return node_docs.runtime_catalog(ROOT)


@pytest.fixture(scope='module')
def documents():
    return backend_docs.expected_documents()


def test_actual_catalog_classification_and_coverage(catalog, documents):
    modules, definitions, ordered, common, backends = catalog
    assert {str(module.BACKEND) for module in modules} == set(backends)
    assert 'dataset_source' in common
    assert 'group_split' in common
    assert 'model_songbloom' in backends['songbloom']
    assert 'model_acestep' in backends['acestep']
    assert 'conditioning' not in definitions
    assert 'acestep_tensor_cache' not in definitions
    all_types = common + [item for values in backends.values() for item in values]
    assert len(all_types) == len(set(all_types))
    assert set(all_types) == set(definitions)
    assert {str(item['type']) for item in graph_catalog()['node_types']} <= set(definitions)
    assert ordered <= set(definitions)
    for node_type in all_types:
        owner = next((backend for backend, values in backends.items() if node_type in values), None)
        path = (Path('docs/backends') / owner / 'nodes.md'
                if owner else Path('docs/common/nodes.md'))
        text = documents[path]
        assert f'<a id="{node_docs.anchor("node", node_type)}"></a>' in text
        for section in ('fields', 'inputs', 'outputs'):
            for item in definitions[node_type].get(section, []):
                assert node_docs.inline_code(item['key']) in text


def test_glossary_is_embedded_in_existing_pages(documents):
    common = documents[Path('docs/common/nodes.md')]
    readme = documents[Path('README.md')]
    assert common.count('<a id="glossary"></a>') == 1
    assert '- [Glossary](#glossary)' in common
    assert common.index('## Glossary') < common.index('## Memory controls')
    for phrase in (
        '**Workflow:** An editable graph.',
        '**Template:** A reusable graph starting point.',
        '**Run:** A single execution of a workflow.',
        '**Validate:** Checks and compiles a workflow without starting a job',
        '**Trainer:**', '**Sampler:**', '**Runtime:**',
    ):
        assert phrase in common
    assert 'does not guarantee runtime success or model quality' in ' '.join(common.split())
    assert '(docs/common/nodes.md#glossary)' in readme
    assert Path('docs/common/glossary.md') not in documents


def test_classification_rejects_unknown_and_uses_builder_ownership():
    with pytest.raises(ValueError, match='unknown backend'):
        node_docs.classify({'x': {'type': 'x', 'backend': 'missing'}}, {'known'}, {})
    common, backends = node_docs.classify({'x': {'type': 'x'}}, {'known'}, {'x': {'known'}})
    assert common == []
    assert backends == {'known': ['x']}
    with pytest.raises(ValueError, match='ambiguous'):
        node_docs.classify({'x': {'type': 'x'}}, {'a', 'b'}, {'x': {'a', 'b'}})


def test_metadata_and_markdown_escaping(catalog):
    _, definitions, ordered, _, _ = catalog
    node = deepcopy(definitions['dataset_filter'])
    node.pop('category', None)
    field = node['fields'][0]
    field['help'] = 'A | B <script> ` [*]'
    text = node_docs.render_node('dataset_filter', node, ordered, ROOT)
    assert node_docs.inline_code(field['key']) in text
    if node_docs._has_content(field['options']):
        assert node_docs.json_cell(field['options'], ROOT) in text
    if node_docs._has_content(field['default']):
        assert node_docs.json_cell(field['default'], ROOT) in text
    assert '&#124;' in text and '&#60;script&#62;' in text and '&#96;' in text
    assert '<script>' not in text
    assert '**Category:** —<br>' in text


def test_all_empty_optional_table_columns_are_hidden():
    fields = [
        {'key': 'first', 'label': None, 'kind': '', 'section': ' \t',
         'default': None, 'required': None, 'options': [], 'help': '', 'unused_extra': None},
        {'key': 'second', 'label': '', 'kind': ' ', 'section': None,
         'default': '', 'required': '', 'options': {}, 'help': None, 'unused_extra': ''},
        {'key': 'third', 'default': [], 'options': None, 'help': {}, 'unused_extra': []},
    ]
    assert node_docs.field_table(fields, ROOT) == [
        '| Key |', '| --- |', '| <code>first</code> |',
        '| <code>second</code> |', '| <code>third</code> |',
    ]
    ports = [
        {'key': 'input', 'label': None, 'kind': '', 'required': None, 'multi': None,
         'allowed_source_roles': [], 'allowed_source_backends': [], 'unused_extra': None},
        {'key': 'other', 'label': ' ', 'kind': None, 'required': '', 'multi': '',
         'allowed_source_roles': (), 'allowed_source_backends': {}, 'unused_extra': ''},
    ]
    assert node_docs.port_table(ports, ROOT) == [
        '| Key |', '| --- |', '| <code>input</code> |', '| <code>other</code> |',
    ]
    assert node_docs.field_table([], ROOT) == ['No fields declared.']
    assert node_docs.port_table([], ROOT) == ['No ports declared.']
    assert node_docs.field_table([{'key': ''}], ROOT) == ['—']


@pytest.mark.parametrize('table', [node_docs.field_table, node_docs.port_table])
def test_table_input_validation_is_unchanged(table):
    with pytest.raises(ValueError, match='must be a list'):
        table({}, ROOT)
    with pytest.raises(ValueError, match='missing its key'):
        table([{}], ROOT)


def test_tables_keep_false_zero_and_show_mixed_missing_cells():
    fields = [
        {'key': 'a', 'label': 'Choice', 'default': 0, 'required': False,
         'options': ['a|b'], 'help': 'Use | <tag>', 'extra_zero': 0, 'extra_empty': None},
        {'key': 'b', 'label': None, 'default': None, 'required': None,
         'options': [], 'help': '', 'extra_zero': None},
        {'key': 'c', 'label': '', 'default': False, 'required': 0,
         'options': None, 'help': ' ', 'extra_zero': ''},
    ]
    rows = node_docs.field_table(fields, ROOT)
    assert rows[0] == '| Key | Label | Default | Required | Options | Help | Additional metadata |'
    assert rows[2] == '| ' + ' | '.join([
        node_docs.inline_code('a'), node_docs.inline_code('Choice'),
        node_docs.json_cell(0, ROOT), node_docs.json_cell(False, ROOT),
        node_docs.json_cell(['a|b'], ROOT), node_docs.escape_text('Use | <tag>'),
        node_docs.json_cell({'extra_zero': 0, 'extra_empty': None}, ROOT),
    ]) + ' |'
    assert rows[3] == '| <code>b</code> | — | — | — | — | — | — |'
    assert rows[4] == '| <code>c</code> | — | <code>false</code> | <code>0</code> | — | — | — |'
    assert '&#124;' in rows[2] and '<tag>' not in rows[2]

    ports = [
        {'key': 'one', 'required': False, 'multi': 0, 'allowed_source_roles': ['data|source'],
         'allowed_source_backends': None, 'flag': False},
        {'key': 'two', 'required': '', 'multi': None, 'allowed_source_roles': [],
         'allowed_source_backends': [], 'flag': None},
    ]
    rows = node_docs.port_table(ports, ROOT)
    assert rows[0] == '| Key | Required | Multi | Allowed source roles | Additional metadata |'
    assert rows[2] == '| ' + ' | '.join([
        node_docs.inline_code('one'), node_docs.json_cell(False, ROOT), node_docs.json_cell(0, ROOT),
        node_docs.json_cell(['data|source'], ROOT), node_docs.json_cell({'flag': False}, ROOT),
    ]) + ' |'
    assert rows[3] == '| <code>two</code> | — | — | — | — |'


def test_backend_summary_escapes_card_content_and_links_setup():
    card = node_docs.backend_model_card('acestep')
    card['display_name'] = 'Fake | <img src=x>'
    card['task']['group'] = 'audio'
    card['task']['label'] = 'Audio | <script>alert(1)</script>\n[bad](javascript:alert(1))'
    card['training_kinds'] = [
        {'kind': 'lora', 'label': 'LoRA | <b>x</b>', 'status': 'experimental', 'evidence': []},
    ]
    card['inference_modes'] = [{'label': 'Mode | <i>x</i>', 'evidence': []}]
    card['readiness']['note'] = 'Needs /home/alice/private/model | <script>review</script>'
    definitions = {
        'assets_fake': {'type': 'assets_fake', 'category': 'Models', 'role': 'asset_provisioner',
                        'description': 'generic asset description'},
        'inference_fake': {'type': 'inference_fake', 'category': 'Models', 'role': 'inference_sink',
                           'description': 'generic inference description'},
    }
    text = node_docs.render_reference('Fake node reference', list(definitions), definitions, set(), ROOT,
                                      common=False, model_card=card)
    for value in (card['display_name'], card['task']['label'], card['training_kinds'][0]['label'],
                  card['inference_modes'][0]['label'], card['readiness']['note']):
        assert node_docs.escape_text(node_docs.portable(value, ROOT)) in text
    readiness = card['readiness']
    assert (f'- **Readiness:** {node_docs._summary_value(readiness["support"], ROOT)}'
            f' — {node_docs._summary_value(readiness["note"], ROOT)}') in text
    assert '<script>' not in text and '<img' not in text and 'javascript:' not in text
    assert '/home/alice/private/model' not in text
    assert node_docs.escape_text('<environment-dependent path>') in text
    assert text.count('For backend context, see the [model summary](#backend-model-summary).') == 2
    assert '[Backend setup](README.md)' in text
    assert 'generic asset description' not in text and 'generic inference description' not in text
    assert 'backend setup for operation and asset details' not in text
    assert 'experimental' in text


def test_backend_reference_requires_a_card():
    with pytest.raises(ValueError, match='requires a model card'):
        node_docs.render_reference('Fake', [], {}, set(), ROOT, common=False)


def test_backend_references_include_actual_card_facts(catalog, documents):
    for module in catalog[0]:
        backend = str(module.BACKEND)
        card = node_docs.backend_model_card(backend)
        readiness = card['readiness']
        assert {'support', 'note'} <= readiness.keys()
        page = documents[Path('docs/backends') / backend / 'nodes.md']
        assert page.count('<a id="backend-model-summary"></a>') == 1
        assert '[Backend setup](README.md)' in page
        assert '[Common nodes](../../common/nodes.md)' in page
        assert 'backend setup for operation and asset details' not in page
        summary = page.split('## Model summary\n', 1)[1].split('\n## Contents\n', 1)[0]
        assert f'- **Model:** {node_docs._summary_value(card["display_name"], ROOT)}' in summary
        assert f'- **Task:** {node_docs._summary_value(card["task"]["label"], ROOT)}' in summary
        for item in card['training_kinds']:
            label = item['label'] if node_docs._has_content(item['label']) else item['kind']
            assert (f'{node_docs._summary_value(label, ROOT)} '
                    f'({node_docs._summary_value(item["status"], ROOT)})') in summary
        for item in card['inference_modes']:
            if node_docs._has_content(item['label']):
                assert node_docs._summary_value(item['label'], ROOT) in summary
        expected = '- **Readiness:** ' + node_docs._summary_value(readiness['support'], ROOT)
        if node_docs._has_content(readiness['note']):
            expected += ' — ' + node_docs._summary_value(readiness['note'], ROOT)
        assert expected in summary
    assert '<a id="backend-model-summary"></a>' not in documents[Path('docs/common/nodes.md')]


def test_selected_backend_uses_its_card_and_missing_cards_fail(catalog, monkeypatch):
    name = str(catalog[0][0].BACKEND)
    card = node_docs.backend_model_card(name)
    card['display_name'] = 'A test model'
    card['task']['group'] = 'audio'
    card['task']['label'] = 'Audio generation'
    card['training_kinds'] = [
        {'kind': 'lora', 'label': 'LoRA', 'status': 'experimental', 'evidence': []},
    ]
    card['inference_modes'] = [{'label': 'Generate', 'evidence': []}]
    card['readiness']['note'] = 'Review assets'
    calls = []

    def fake_card(backend):
        calls.append(backend)
        return deepcopy(card)

    monkeypatch.setattr(node_docs, 'backend_model_card', fake_card)
    pages = node_docs.expected_node_documents(ROOT, backend=name, include_common=False)
    path = Path('docs/backends') / name / 'nodes.md'
    assert set(pages) == {path}
    assert calls == [name]
    assert '- **Task:** Audio generation (audio)' in pages[path]
    assert '- **Training kinds:** LoRA (experimental)' in pages[path]
    assert (f'- **Readiness:** {node_docs._summary_value(card["readiness"]["support"], ROOT)}'
            ' — Review assets') in pages[path]

    def missing_card(backend):
        raise KeyError(backend)

    monkeypatch.setattr(node_docs, 'backend_model_card', missing_card)
    with pytest.raises(ValueError, match='missing or incomplete backend model card'):
        node_docs.expected_node_documents(ROOT, backend=name, include_common=False)


def test_determinism_and_portable_defaults(tmp_path):
    first = node_docs.expected_node_documents()
    assert first == node_docs.expected_node_documents()
    one = node_docs.expected_node_documents(tmp_path / 'project-one')
    two = node_docs.expected_node_documents(tmp_path / 'project-two')
    assert one == two
    all_text = '\n'.join(first.values())
    assert str(ROOT) not in all_text
    assert not re.search(r'(?i)(?:[a-z]:[\\/]|/home/|/mnt/)', all_text)


def test_check_reports_missing_stale_and_obsolete_without_deleting(tmp_path, documents, capsys):
    assert node_docs.sync_documents(tmp_path, documents, check=True) == 1
    assert 'missing: README.md' in capsys.readouterr().err
    assert node_docs.sync_documents(tmp_path, documents) == 0
    assert node_docs.sync_documents(tmp_path, documents, check=True, scan_nodes=True, scan_setups=True) == 0
    changed = tmp_path / 'docs/common/nodes.md'
    changed.write_text('locally edited\n', encoding='utf-8')
    assert node_docs.sync_documents(tmp_path, documents, check=True) == 1
    assert 'stale: docs/common/nodes.md' in capsys.readouterr().err
    result = subprocess.run(
        [sys.executable, str(ROOT / 'scripts/generate_backend_docs.py'), '--output-root', str(tmp_path), '--check'],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1
    assert 'stale: docs/common/nodes.md' in result.stderr
    orphan = tmp_path / 'docs/backends/retired/nodes/README.md'
    orphan.parent.mkdir(parents=True)
    orphan.write_text(node_docs.NODE_BANNER + '\nold\n', encoding='utf-8')
    assert node_docs.sync_documents(tmp_path, documents, check=True, scan_nodes=True) == 1
    assert 'obsolete: docs/backends/retired/nodes/README.md' in capsys.readouterr().err
    assert orphan.read_text(encoding='utf-8').endswith('old\n')


def _anchors(text: str) -> set[str]:
    result = set(re.findall(r'<a id="([^"]+)"></a>', text))
    for heading in re.findall(r'^#{1,6}\s+(.+?)\s*$', text, re.MULTILINE):
        slug = re.sub(r'[^\w -]', '', unescape(heading).lower()).strip().replace(' ', '-')
        result.add(slug)
    return result


def test_generated_links_and_release_selection(documents):
    for page, content in documents.items():
        for link in re.findall(r'\]\(([^)\s]+)\)', content):
            parsed = urlsplit(link)
            if parsed.scheme or parsed.netloc or link.startswith('//'):
                continue
            target = page if not parsed.path else Path(posixpath.normpath(
                posixpath.join(page.parent.as_posix(), unquote(parsed.path))))
            if target in documents:
                destination = documents[target]
            else:
                target_file = ROOT / target
                assert target_file.is_file(), (page, link, target)
                destination = target_file.read_text(encoding='utf-8') if parsed.fragment else ''
            if parsed.fragment:
                assert unquote(parsed.fragment) in _anchors(destination), (page, link, target)
    for asset in re.findall(r'(?:src|srcset)="([^"]+)"', documents[Path('README.md')]):
        parsed = urlsplit(asset)
        if parsed.scheme or parsed.netloc:
            assert asset == 'https://colab.research.google.com/assets/colab-badge.svg'
        else:
            assert (ROOT / asset).is_file()
    assert export_release._allowed('docs/backends/acestep/nodes.md')
    assert not export_release._allowed('docs/backends/acestep/nodes/README.md')
    assert not export_release._allowed('docs/backends/acestep/nodes/other.md')
    assert not export_release._allowed('.private/docs/retired-common/score-editor.md')


def test_catalog_generation_does_not_import_torch_or_use_network():
    program = '''
import importlib.abc
import platform
import socket
import subprocess
import sys

class BlockML(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchaudio'}:
            raise AssertionError('ML import: ' + fullname)
        return None

class NoNetwork(socket.socket):
    def connect(self, *args, **kwargs):
        raise AssertionError('network access')
    def connect_ex(self, *args, **kwargs):
        raise AssertionError('network access')

process_attempts = []

def no_process(*args, **kwargs):
    process_attempts.append('subprocess.run')
    raise AssertionError('external process')

def audit_no_process(event, _args):
    if event in {
        'subprocess.Popen', 'os.system', 'os.exec', 'os.spawn',
        'os.posix_spawn', 'os.fork', 'os.forkpty', 'os.startfile',
        'os.startfile/2', '_winapi.CreateProcess',
    }:
        process_attempts.append(event)
        raise AssertionError('external process: ' + event)

assert 'torch' not in sys.modules
assert 'torchaudio' not in sys.modules
sys.meta_path.insert(0, BlockML())
socket.socket = NoNetwork
# Warm stdlib host identity, including the lazy processor, before process guards.
# On Windows, uname may run cmd /c ver once.
platform.uname()
platform.processor()
sys.addaudithook(audit_no_process)
subprocess.run = no_process
from generate_node_docs import expected_node_documents
assert expected_node_documents()
assert 'torch' not in sys.modules
assert 'torchaudio' not in sys.modules
assert not process_attempts, process_attempts
'''
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join((str(ROOT / 'scripts'), str(ROOT / 'src')))
    result = subprocess.run([sys.executable, '-c', program], cwd=ROOT, env=env,
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
