'''Portable, source-backed facts for backend model cards.

The card describes the selected Arrietty integration, not every capability of
an upstream project. Readiness and rights remain separate from implementation
facts. Source paths are references; this module does not read those paths.
'''
from __future__ import annotations

from copy import deepcopy
from typing import Any, Literal, TypedDict, cast

from arrietty.backend_licenses import BACKEND_LICENSES
from arrietty.backend_model_card_data import _CARDS, _PLATFORMS
from arrietty.backend_provenance import PROVENANCE
from arrietty.backend_readiness import ReleaseReadiness, backend_release_readiness
from arrietty.backend_weight_source_data import _WEIGHT_SOURCES


class Task(TypedDict):
    group: str
    subtask: str
    label: str
    evidence: list[str]


class TrainingKind(TypedDict):
    kind: Literal['lora', 'full_finetune', 'adapter', 'scratch', 'native_training']
    status: Literal['supported', 'experimental', 'unsupported', 'unverified']
    label: str
    evidence: list[str]


class InferenceMode(TypedDict):
    label: str
    evidence: list[str]


class Variant(TypedDict):
    id: str
    meaning: str
    paths: list[str]
    availability: Literal['configured', 'unavailable']


class Preset(TypedDict):
    id: str
    meaning: str
    paths: list[str]


class ColumnAlternative(TypedDict):
    scope: Literal['native', 'preflight']
    when: str
    options: list[list[str]]
    rule: str
    note: str


class ConditionalRequirement(TypedDict):
    when: str
    required_columns: list[str]
    note: str


class Dataset(TypedDict):
    format: str
    required_columns: list[str]
    optional_columns: list[str]
    preflight_required_columns: list[str]
    alternatives: list[ColumnAlternative]
    conditional_requirements: list[ConditionalRequirement]
    example: Any
    example_note: str
    notes: list[str]
    evidence: list[str]


class Upstream(TypedDict):
    label: str
    url: str


class CardSources(TypedDict):
    upstreams: list[Upstream]
    references: list[str]
    provenance_source: str


class WeightEvidence(TypedDict):
    path: str
    symbols: list[str]


class WeightSource(TypedDict):
    '''A recorded weight or related-asset source, not a code-project link.'''

    kind: Literal['main_model', 'auxiliary', 'dataset', 'configuration']
    label: str
    url: str | None
    variant_ids: list[str]
    revision: str | None
    evidence: list[WeightEvidence]


class Weights(TypedDict):
    '''Sources for weights and related assets.

    A null revision means no revision was supplied; an artifact may still
    have a file digest. A null URL is an unresolved locator. Dataset and
    configuration entries are not model weights. Component identifiers in
    variant_ids need not be card model variants. Evidence paths are tracked,
    repository-relative files; symbols are separate informational names.
    Mixed supply can include a separately invoked helper, not necessarily
    the central automatic dispatcher.
    '''

    supply_mode: Literal[
        'managed_download', 'manual_download', 'local_only', 'mixed',
        'runtime_resolved', 'unknown',
    ]
    sources: list[WeightSource]
    local_input_keys: list[str]
    note: str
    unknowns: list[str]
    evidence: list[WeightEvidence]


class Paper(TypedDict):
    status: Literal['linked', 'unknown']
    urls: list[str]
    note: str


class CardProvenance(TypedDict):
    supply_note: str
    additional_terms: str
    source: str


class Platform(TypedDict):
    release_target: str
    note: str


class PlatformCapability(TypedDict):
    status: Literal['release_target', 'conditional', 'unverified']
    note: str
    evidence: list[str]


class Platforms(TypedDict):
    linux: PlatformCapability
    windows: PlatformCapability


class SmokeObservation(TypedDict):
    variant: str
    mode: Literal['train', 'generate']
    interface: Literal['native', 'workflow']
    gpu: str
    peak_allocated_mib: float
    metric: str
    conditions: str
    review_status: str
    limitation: str


class Vram(TypedDict):
    ui_label: str
    note: str
    observations: list[SmokeObservation]


class BackendModelCard(TypedDict):
    schema_version: int
    backend: str
    display_name: str
    task: Task
    source: CardSources
    weights: Weights
    paper: Paper
    training_kinds: list[TrainingKind]
    inference_modes: list[InferenceMode]
    variants: list[Variant]
    presets: list[Preset]
    dataset: Dataset
    comparison_title: str
    platform: Platform
    platforms: Platforms
    vram: Vram
    provenance: CardProvenance
    readiness: ReleaseReadiness
    license_sources: list[str]
    limitations: list[str]


_PROVENANCE = {row.backend: row for row in PROVENANCE}


def backend_model_card_ids() -> tuple[str, ...]:
    '''Return the IDs with card data, in stable order.'''
    return tuple(sorted(_CARDS))


def backend_comparison_title(backend: str) -> str:
    '''Return the comparison label derived from stored training-kind metadata.

    This reads _CARDS directly without constructing a public card. Unknown
    backends raise KeyError.
    '''
    training = _CARDS[backend]['training_kinds']
    if backend == 'magenta_rt':
        return 'Base vs Conditioning Preset'
    relevant = [item for item in training if item['status'] != 'unsupported']
    exclusively_supported_lora = (
        bool(relevant)
        and any(item['status'] == 'supported' for item in relevant)
        and all(item['kind'] == 'lora' for item in relevant)
    )
    return 'Base vs LoRA' if exclusively_supported_lora else 'Base vs Fine-tuned'


def _vram_ui_label(observations: list[dict[str, Any]]) -> str:
    if not observations:
        return 'Not measured'
    gpus = list(dict.fromkeys(obs['gpu'] for obs in observations))
    if gpus == ['NVIDIA GeForce RTX 5090']:
        return 'Measured on RTX 5090 (listed smoke cases only)'
    if gpus == ['Tesla T4 (Google Colab)']:
        return 'Measured on Colab Tesla T4 (listed smoke cases only)'
    return f"Measured on {', '.join(gpus)} (listed smoke cases only)"


def backend_model_card(backend: str) -> BackendModelCard:
    '''Return an independent card; unknown IDs raise KeyError.

    Alternatives describe groups of columns, not simultaneous requirements.
    Examples are illustrative and are not runtime or dataset certification.
    '''
    data = deepcopy(_CARDS[backend])
    provenance = _PROVENANCE[backend]
    readiness = backend_release_readiness(backend)
    training = data['training_kinds']
    paper_urls = data['paper_urls']
    return {
        'schema_version': 1,
        'backend': backend,
        'display_name': data['display_name'],
        'task': data['task'],
        'source': {
            'upstreams': [{'label': label, 'url': url} for label, url in provenance.upstreams],
            'references': list(data['task']['evidence']),
            'provenance_source': 'src/arrietty/backend_provenance.py',
        },
        'weights': cast(Weights, deepcopy(_WEIGHT_SOURCES[backend])),
        'paper': {
            'status': 'linked' if paper_urls else 'unknown',
            'urls': paper_urls,
            'note': 'An explicit paper URL is linked.' if paper_urls else
                    'No paper URL identified; publication status is unknown.',
        },
        'training_kinds': training,
        'inference_modes': data['inference_modes'],
        'variants': data['variants'],
        'presets': data['presets'],
        'dataset': data['dataset'],
        'comparison_title': backend_comparison_title(backend),
        'platform': {
            'release_target': 'Linux',
            'note': 'Release target; native Windows and macOS support is not promised.',
        },
        'platforms': cast(Platforms, deepcopy(_PLATFORMS[backend])),
        'vram': {
            'ui_label': _vram_ui_label(data['smoke']),
            'note': (
                'When present, measurements cover only the listed variant and mode in short native smoke tests; '
                'they do not establish a minimum or full-training VRAM requirement.'
            ),
            'observations': data['smoke'],
        },
        'provenance': {
            'supply_note': provenance.supply_note,
            'additional_terms': provenance.additional_terms,
            'source': 'src/arrietty/backend_provenance.py',
        },
        'readiness': readiness,
        'license_sources': list(BACKEND_LICENSES[backend].sources),
        'limitations': data['limitations'] + [
            'Implementation and readiness declarations do not prove execution or output quality.',
            'Weights supply modes describe enabled implementation paths, not current access, availability, or automatic supply of every component.',
            'Source, model, component, and dataset rights must be considered separately.',
        ],
    }


def all_backend_model_cards() -> dict[str, BackendModelCard]:
    '''Return an independent card for each ID in the data mapping.'''
    return {backend: backend_model_card(backend) for backend in backend_model_card_ids()}
