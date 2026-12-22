#!/usr/bin/env python
'''Generate the backend inventory without changing surrounding notice bytes.'''
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
import html
from pathlib import Path
import re
import sys
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit


ROOT = Path(__file__).resolve().parents[1]
NOTICE_PATH = ROOT / 'THIRD_PARTY_NOTICES.md'
HEADER_LINES = (
    '| Backend ID | Upstream project or model | Supply mode | Declared terms and release boundary |',
    '|---|---|---|---|',
)
_BACKEND_ID = re.compile(r'[a-z0-9][a-z0-9_-]*\Z')
_SAFE_TOKEN = re.compile(r'[A-Za-z0-9_./+-]+\Z')
_HEADING = re.compile(rb'(?m)^## Backend inventory\r?$')
_BUNDLED_SLOT = '{bundled}/'


def escape_markdown(value: str) -> str:
    '''Escape plain text for a single Markdown table cell.'''
    text = html.escape(value, quote=False)
    for character, replacement in (
        (chr(92), '&#92;'),
        ('|', '&#124;'),
        ('[', '&#91;'),
        (']', '&#93;'),
        ('*', '&#42;'),
        ('_', '&#95;'),
        ('`', '&#96;'),
        ('~', '&#126;'),
        (chr(13), '&#13;'),
        (chr(10), '&#10;'),
    ):
        text = text.replace(character, replacement)
    return text


def _display_url(value: str) -> str:
    if not isinstance(value, str) or not value or any(ord(c) <= 32 or ord(c) == 127 for c in value):
        raise ValueError(f'Invalid upstream URL: {value!r}')
    if chr(92) in value:
        raise ValueError(f'Invalid upstream URL: {value!r}')
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        username = parsed.username
        password = parsed.password
        parsed.port  # Validate an explicitly supplied port.
    except ValueError as exc:
        raise ValueError(f'Invalid upstream URL: {value!r}') from exc
    if parsed.scheme != 'https' or not hostname or username is not None or password is not None:
        raise ValueError(f'Upstream URL must be HTTPS without credentials: {value!r}')
    path = parsed.path
    if path.endswith('.git'):
        path = path[:-4]
    elif path.endswith('.git/'):
        path = path[:-5] + '/'
    return urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, parsed.fragment))


def markdown_link(label: str, url: str) -> str:
    if not isinstance(label, str) or not label.strip():
        raise ValueError('Upstream link label is missing')
    destination = quote(_display_url(url), safe=':/?=&%#@+,-.;~_')
    return f'[{escape_markdown(label)}]({destination})'


def assert_exact_ids(actual: Iterable[str], expected: Iterable[str]) -> None:
    actual_counts = Counter(actual)
    expected_counts = Counter(expected)
    problems = []
    duplicates = sorted(key for key, count in expected_counts.items() if count > 1)
    if duplicates:
        problems.append(f'duplicate registry IDs: {duplicates}')
    duplicates = sorted(key for key, count in actual_counts.items() if count > 1)
    if duplicates:
        problems.append(f'duplicate metadata IDs: {duplicates}')
    missing = sorted(set(expected_counts) - set(actual_counts))
    stale = sorted(set(actual_counts) - set(expected_counts))
    if missing:
        problems.append(f'missing metadata IDs: {missing}')
    if stale:
        problems.append(f'stale metadata IDs: {stale}')
    if problems:
        raise ValueError('; '.join(problems))


def _code(value: str) -> str:
    if not isinstance(value, str) or _SAFE_TOKEN.fullmatch(value) is None:
        raise ValueError(f'Unsafe or empty code token: {value!r}')
    return f'`{value}`'


def _directory(backend: str, kind: str, value: Any) -> str:
    if (
        not isinstance(value, str)
        or _SAFE_TOKEN.fullmatch(value) is None
        or '/' in value
        or value in {'.', '..'}
    ):
        raise ValueError(f'{backend}: invalid {kind} directory mapping: {value!r}')
    return value


def _source_path(backend: str, path: Any, bundled: str | None) -> str:
    if not isinstance(path, str):
        raise ValueError(f'{backend}: invalid source reference: {path!r}')
    if path.startswith(_BUNDLED_SLOT):
        if bundled is None:
            raise ValueError(f'{backend}: source reference requires a bundled directory mapping')
        path = 'vendor/' + bundled + '/' + path[len(_BUNDLED_SLOT):]
    if (
        _SAFE_TOKEN.fullmatch(path) is None
        or path.startswith('/')
        or any(part in {'', '.', '..'} for part in path.split('/'))
    ):
        raise ValueError(f'{backend}: invalid repository-relative source reference: {path!r}')
    return path


def render_table(
    modules: Iterable[Any],
    provenance: Iterable[Any],
    sources: Mapping[str, Any],
    bundled_dirs: Mapping[str, str],
    user_dirs: Mapping[str, str],
    readiness: Callable[[str], Mapping[str, Any]],
) -> str:
    '''Render one row per runtime backend; no existing table is used as input.'''
    modules = tuple(modules)
    records = tuple(provenance)
    ids = []
    for module in modules:
        backend = getattr(module, 'BACKEND', None)
        if not isinstance(backend, str) or _BACKEND_ID.fullmatch(backend) is None:
            raise ValueError(f'Invalid runtime backend ID: {backend!r}')
        ids.append(backend)
    assert_exact_ids((record.backend for record in records), ids)
    id_set = set(ids)
    for name, mapping in (
        ('VendorSource', sources),
        ('bundled directory', bundled_dirs),
        ('user-provisioned directory', user_dirs),
    ):
        unknown = sorted(set(mapping) - id_set)
        if unknown:
            raise ValueError(f'{name} mappings have unregistered backend IDs: {unknown}')
    by_id = {record.backend: record for record in records}
    rows = list(HEADER_LINES)

    for module in sorted(modules, key=lambda item: item.BACKEND):
        backend = module.BACKEND
        record = by_id[backend]
        title = getattr(module, 'GRAPH_NAME', None)
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f'{backend}: missing GRAPH_NAME')
        if not isinstance(record.supply_note, str) or not record.supply_note.strip():
            raise ValueError(f'{backend}: missing supply metadata')
        if not isinstance(record.additional_terms, str):
            raise ValueError(f'{backend}: additional terms must be text')
        if not isinstance(record.source_paths, tuple) or not record.source_paths:
            raise ValueError(f'{backend}: missing source references')

        source = sources.get(backend)
        if backend in sources and source is None:
            raise ValueError(f'{backend}: empty VendorSource mapping')
        repository = None
        if source is not None:
            repository = _display_url(getattr(source, 'repository', None))
        upstreams = list(record.upstreams)
        if not upstreams:
            if source is None:
                raise ValueError(f'{backend}: missing upstream URL and no VendorSource fallback')
            upstreams = [('source project', source.repository)]
        links = []
        seen_urls = set()
        vendor_matches = 0
        for upstream in upstreams:
            if not isinstance(upstream, (tuple, list)) or len(upstream) != 2:
                raise ValueError(f'{backend}: malformed upstream entry: {upstream!r}')
            label, url = upstream
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f'{backend}: upstream link label is missing')
            normalized = _display_url(url)
            if normalized in seen_urls:
                raise ValueError(f'{backend}: duplicate upstream URL: {normalized}')
            seen_urls.add(normalized)
            if repository is not None and normalized == repository:
                vendor_matches += 1
                label += ' (VendorSource)'
            links.append(markdown_link(label, url))
        if repository is not None and vendor_matches != 1:
            raise ValueError(f'{backend}: VendorSource repository {repository} is absent from upstream links')
        project_cell = escape_markdown(title) + ': ' + '; '.join(links)

        bundled = None
        user = None
        if backend in bundled_dirs:
            bundled = _directory(backend, 'bundled', bundled_dirs[backend])
        if backend in user_dirs:
            user = _directory(backend, 'user-provisioned', user_dirs[backend])
        if bundled is not None and user is not None:
            raise ValueError(f'{backend}: both bundled and user-provisioned directories are mapped')
        supply = []
        if bundled is not None:
            supply.append('Bundled source mapping: ' + _code('vendor/' + bundled) + '.')
        if user is not None:
            supply.append('User-provisioned source directory: ' + _code(user) + '; not redistributed by Arrietty.')
        if source is not None:
            revision = getattr(source, 'revision', None)
            if revision is None:
                supply.append('VendorSource revision unknown.')
            else:
                supply.append('VendorSource revision: ' + _code(revision) + '.')
            if getattr(source, 'recursive', False):
                supply.append('Recursive submodules.')
        supply.append(escape_markdown(record.supply_note))
        paths = [_source_path(backend, path, bundled) for path in record.source_paths]
        if len(set(paths)) != len(paths):
            raise ValueError(f'{backend}: duplicate source references')
        supply.append('Source references: ' + ', '.join(_code(path) for path in paths) + '.')
        supply_cell = ' '.join(supply)

        try:
            terms = readiness(backend)['terms']
        except (KeyError, TypeError) as exc:
            raise ValueError(f'{backend}: missing release-readiness terms') from exc
        if not isinstance(terms, str) or not terms.strip():
            raise ValueError(f'{backend}: empty release-readiness terms')
        terms_cell = escape_markdown(terms)
        if record.additional_terms:
            terms_cell += ' Additional: ' + escape_markdown(record.additional_terms)
        rows.append(f'| `{backend}` | {project_cell} | {supply_cell} | {terms_cell} |')
    return '\n'.join(rows)


def runtime_table() -> str:
    # Running the script directly from a checkout does not require an editable install.
    src = str(ROOT / 'src')
    if src not in sys.path:
        sys.path.insert(0, src)
    from arrietty.backend_provenance import PROVENANCE
    from arrietty.backend_readiness import backend_release_readiness
    from arrietty.model_backends.registry import iter_backend_modules
    from arrietty.assets.vendor import BUNDLED_VENDOR_DIRS, USER_PROVISIONED_VENDOR_DIRS, VENDOR_SOURCES

    return render_table(
        iter_backend_modules(), PROVENANCE, VENDOR_SOURCES,
        BUNDLED_VENDOR_DIRS, USER_PROVISIONED_VENDOR_DIRS, backend_release_readiness,
    )


def _line_at(document: bytes, position: int) -> tuple[bytes, int, int, bytes]:
    newline = document.find(b'\n', position)
    if newline < 0:
        raise ValueError('Backend inventory has no terminating blank line')
    end = newline
    if end > position and document[end - 1:end] == b'\r':
        end -= 1
    return document[position:end], end, newline + 1, document[end:newline + 1]


def table_bounds(document: bytes) -> tuple[int, int]:
    '''Return the table body bounds; its final newline belongs to the suffix.'''
    headings = list(_HEADING.finditer(document))
    if len(headings) != 1:
        raise ValueError('Expected exactly one Backend inventory heading')
    heading_end = headings[0].end()
    if document[heading_end:heading_end + 1] != b'\n':
        raise ValueError('Backend inventory heading has no newline')
    blank, _, start, _ = _line_at(document, heading_end + 1)
    if blank:
        raise ValueError('Expected a blank line after Backend inventory heading')
    position = start
    count = 0
    last_end = None
    while True:
        line, end, next_position, _ = _line_at(document, position)
        if not line:
            break
        if b'\r' in line:
            raise ValueError('Backend inventory contains a malformed line ending')
        if count < 2:
            if line != HEADER_LINES[count].encode('utf-8'):
                raise ValueError('Backend inventory header is missing or malformed')
        elif not line.startswith(b'|') or not line.endswith(b'|'):
            raise ValueError('Backend inventory contains a malformed table line')
        count += 1
        last_end = end
        position = next_position
    if count < 3 or last_end is None:
        raise ValueError('Backend inventory must contain at least one row')
    return start, last_end


def _validate_generated_table(table: str) -> None:
    if not isinstance(table, str) or chr(13) in table:
        raise ValueError('Generated inventory must use LF internally')
    lines = table.split('\n')
    if len(lines) < 3 or tuple(lines[:2]) != HEADER_LINES:
        raise ValueError('Generated inventory header is missing or malformed')
    for line in lines[2:]:
        if not line.startswith('|') or not line.endswith('|') or line.count('|') != 5:
            raise ValueError('Generated inventory contains a malformed row')


def replace_backend_table(document: bytes, generated_table: str) -> bytes:
    '''Replace only table content, retaining every byte before and after it.'''
    _validate_generated_table(generated_table)
    start, end = table_bounds(document)
    _, _, _, newline = _line_at(document, start)
    body = generated_table.encode('utf-8').replace(b'\n', newline)
    return document[:start] + body + document[end:]


def is_stale(document: bytes, generated_table: str) -> bool:
    return replace_backend_table(document, generated_table) != document


OPTIONAL_REWARD_DEPENDENCIES = (
    ("Meta Audiobox Aesthetics", "audiobox-aesthetics", "https://github.com/facebookresearch/audiobox-aesthetics", "CC-BY-4.0"),
    ("Microsoft WavLM (vendored by Audiobox)", "unilm", "https://github.com/microsoft/unilm/tree/master/wavlm", "MIT"),
)


def replace_reward_section(document: bytes) -> bytes:
    start = b"<!-- BEGIN OPTIONAL_REWARD_DEPENDENCIES -->"
    end = b"<!-- END OPTIONAL_REWARD_DEPENDENCIES -->"
    newline = b"\r\n" if b"\r\n" in document else b"\n"
    lines = ["## Optional reward dependencies", "", "| Component | Source | License |", "| --- | --- | --- |"]
    for name, source, url, license_id in OPTIONAL_REWARD_DEPENDENCIES:
        lines.append(f"| {name} | {markdown_link(source, url)} | {license_id} |")
    section = newline.join([start, *(line.encode() for line in lines), end])
    if start not in document and end not in document:
        return document + newline * 2 + section + newline
    if document.count(start) != 1 or document.count(end) != 1 or document.index(start) >= document.index(end):
        raise ValueError("Malformed optional reward dependency markers")
    return document[:document.index(start)] + section + document[document.index(end) + len(end):]


def main(argv: list[str] | None = None, *, notice_path: Path | None = None) -> int:
    parser = argparse.ArgumentParser(description='Generate the third-party backend inventory')
    parser.add_argument('--check', action='store_true', help='fail if the inventory is stale')
    args = parser.parse_args(argv)
    path = NOTICE_PATH if notice_path is None else Path(notice_path)
    try:
        table = runtime_table()
        original = path.read_bytes()
        updated = replace_reward_section(replace_backend_table(original, table))
    except (ImportError, KeyError, OSError, UnicodeError, ValueError) as exc:
        print(f'Cannot generate third-party inventory: {exc}', file=sys.stderr)
        return 2
    if updated == original:
        print('Third-party backend inventory is current.')
        return 0
    if args.check:
        print('Third-party backend inventory is stale; run python scripts/generate_third_party_notices.py', file=sys.stderr)
        return 1
    try:
        path.write_bytes(updated)
    except OSError as exc:
        print(f'Cannot write third-party inventory: {exc}', file=sys.stderr)
        return 2
    print(f'Updated backend inventory in {path}.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
