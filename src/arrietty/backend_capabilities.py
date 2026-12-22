'''Versioned source declarations, not runtime or hardware readiness certificates.'''

from __future__ import annotations

from types import ModuleType
from typing import Any


CAPABILITY_SCHEMA_VERSION = 1
SUPPORTED = 'supported'
UNSUPPORTED = 'unsupported'
UNKNOWN = 'unknown'

_MISSING = object()
_UNRESOLVED = object()
_INFERENCE_SOURCE = 'src/arrietty/inference_capabilities.py'
_DATASET_SOURCE = 'src/arrietty/data/dataset_validation.py'
_GENERATION_SOURCE = 'src/arrietty/generation_capabilities.py'
_GRAPH_SOURCE = 'src/arrietty/graph_catalog.py'
_REGISTRY_SOURCE = 'src/arrietty/model_backends/registry.py'


def _evidence(source: str, symbol: str, detail: str) -> dict[str, str]:
    return {'source': source, 'symbol': symbol, 'detail': detail}


def _make_record(
    backend: str | None,
    operation: str,
    feature: str,
    status: str,
    detail: str,
    *,
    evidence: list[dict[str, str]] | None = None,
    value: Any = _MISSING,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        'schema_version': CAPABILITY_SCHEMA_VERSION,
        'backend': backend,
        'operation': operation,
        'feature': feature,
        'status': status,
        'provenance': 'source-declared' if status != UNKNOWN else 'unknown',
        'verification': 'not-verified',
        'verified': False,
        'evidence': list(evidence or []),
        'detail': detail,
    }
    if value is not _MISSING:
        record['value'] = value
    return record


def _module_source(module: ModuleType) -> str:
    suffix = '/__init__.py' if hasattr(module, '__path__') else '.py'
    return 'src/' + module.__name__.replace('.', '/') + suffix


def _backend_module(backend: str | None) -> ModuleType | None:
    if backend is None:
        return None
    from arrietty.model_backends.registry import get_backend_module

    try:
        return get_backend_module(backend)
    except KeyError:
        return None


def _runtime_record(backend: str | None, operation: str, module: ModuleType | None) -> dict[str, Any]:
    if module is None:
        return _make_record(
            backend, operation, 'runtime', UNKNOWN,
            'No backend module was selected or found; registration alone is not support.',
            evidence=[_evidence(_REGISTRY_SOURCE, 'iter_backend_modules', 'No module was selected or found.')],
        )
    source = _module_source(module)
    contract = getattr(module, 'RUNTIME_CONTRACT', None)
    if not isinstance(contract, dict) or operation not in contract:
        return _make_record(
            backend, operation, 'runtime', UNKNOWN,
            'No recognized runtime entry was declared for this operation.',
            evidence=[_evidence(source, 'RUNTIME_CONTRACT', 'The operation entry was not found.')],
        )
    route = contract[operation]
    valid = (
        isinstance(route, (tuple, list))
        and len(route) == 3
        and all(isinstance(part, str) and part.strip() for part in route)
    )
    if not valid:
        return _make_record(
            backend, operation, 'runtime', UNKNOWN,
            'The declared runtime entry has an unrecognized shape.',
            evidence=[_evidence(source, 'RUNTIME_CONTRACT', 'The operation entry is not a three-string route.')],
        )
    mode, implementation, entrypoint = route
    value = {'mode': mode, 'module': implementation, 'entrypoint': entrypoint}
    if mode not in {'native', 'managed', 'subprocess'}:
        return _make_record(
            backend, operation, 'runtime', UNKNOWN,
            'The runtime entry uses a mode this registry does not interpret.',
            evidence=[_evidence(source, 'RUNTIME_CONTRACT', 'The route declares an unrecognized mode.')],
            value=value,
        )
    return _make_record(
        backend, operation, 'runtime', SUPPORTED,
        'A runtime route is declared; its handler and execution have not been verified here.',
        evidence=[_evidence(source, 'RUNTIME_CONTRACT', 'The operation has a declared runtime route.')],
        value=value,
    )


def _training_graph_record(backend: str | None, module: ModuleType | None) -> dict[str, Any]:
    if module is None:
        return _make_record(
            backend, 'train', 'graph', UNKNOWN,
            'No backend module was selected or found.',
            evidence=[_evidence(_REGISTRY_SOURCE, 'iter_backend_modules', 'No module was selected or found.')],
        )
    source = _module_source(module)
    attributes = vars(module)
    flag = attributes.get('TRAINING_SUPPORTED', _MISSING)
    if flag is False:
        return _make_record(
            backend, 'train', 'graph', UNSUPPORTED,
            'The backend explicitly disables training in the graph catalog.',
            evidence=[_evidence(source, 'TRAINING_SUPPORTED', 'The explicit value is false.')],
        )
    trainer = attributes.get('TRAINER_NODE_TYPE')
    builder = attributes.get('build_node_definitions')
    if (flag is _MISSING or flag is True) and isinstance(trainer, str) and trainer.strip() and callable(builder):
        return _make_record(
            backend, 'train', 'graph', SUPPORTED,
            'A trainer node and builder are declared under the graph training policy; execution is not verified.',
            evidence=[
                _evidence(source, 'TRAINER_NODE_TYPE', 'A trainer node type and builder are declared.'),
                _evidence(_GRAPH_SOURCE, '_backend_node_map', 'The graph policy enables an undeclared flag by default.'),
            ],
            value={'trainer_node_type': trainer},
        )
    return _make_record(
        backend, 'train', 'graph', UNKNOWN,
        'An enabled trainer node and builder were not both established.',
        evidence=[_evidence(source, 'TRAINER_NODE_TYPE', 'The graph training declaration is incomplete or unrecognized.')],
    )


def _inference_record(backend: str | None) -> dict[str, Any]:
    from arrietty.inference_capabilities import BACKEND_INFERENCE_CAPABILITIES

    labels = None if backend is None else BACKEND_INFERENCE_CAPABILITIES.get(backend)
    if labels is None:
        return _make_record(
            backend, 'generate', 'inference_capabilities', UNKNOWN,
            'No descriptive inference capability list is declared for this backend.',
            evidence=[_evidence(_INFERENCE_SOURCE, 'BACKEND_INFERENCE_CAPABILITIES', 'No backend entry was found.')],
        )
    return _make_record(
        backend, 'generate', 'inference_capabilities', SUPPORTED,
        'A descriptive inference list is declared; it is not a verification of execution.',
        evidence=[_evidence(_INFERENCE_SOURCE, 'BACKEND_INFERENCE_CAPABILITIES', 'A backend entry is declared.')],
        value=list(labels),
    )


def _prompt_fields_record(backend: str | None) -> dict[str, Any]:
    from arrietty.inference_capabilities import _PROMPT_FIELDS

    fields = None if backend is None else _PROMPT_FIELDS.get(backend)
    if fields is None:
        return _make_record(
            backend, 'generate', 'prompt_fields', UNKNOWN,
            'No generic prompt-field allowlist is declared; individual fields remain unknown.',
            evidence=[_evidence(_INFERENCE_SOURCE, '_PROMPT_FIELDS', 'No backend allowlist entry was found.')],
        )
    return _make_record(
        backend, 'generate', 'prompt_fields', SUPPORTED,
        'A generic prompt-field allowlist is declared; individual fields have separate records.',
        evidence=[_evidence(_INFERENCE_SOURCE, '_PROMPT_FIELDS', 'A backend allowlist entry is declared.')],
        value=sorted(fields),
    )


def _prompt_field_record(backend: str | None, field: str) -> dict[str, Any]:
    from arrietty.inference_capabilities import _PROMPT_FIELDS, _REFERENCE_AUDIO_BACKENDS

    feature = f'prompt.{field}'
    fields = None if backend is None else _PROMPT_FIELDS.get(backend)
    if fields is None:
        return _make_record(
            backend, 'generate', feature, UNKNOWN,
            'The backend has no declared generic prompt-field allowlist.',
            evidence=[_evidence(_INFERENCE_SOURCE, '_PROMPT_FIELDS', 'No backend allowlist entry was found.')],
        )
    present = field in fields
    evidence = [_evidence(_INFERENCE_SOURCE, '_PROMPT_FIELDS', 'The backend has an explicit prompt-field allowlist.')]
    if field == 'reference_audio':
        reference_declared = backend in _REFERENCE_AUDIO_BACKENDS
        agrees = reference_declared == present
        evidence.append(_evidence(
            _INFERENCE_SOURCE, '_REFERENCE_AUDIO_BACKENDS',
            'The reference-audio whitelist agrees with the allowlist.' if agrees
            else 'The reference-audio whitelist conflicts with the allowlist.',
        ))
        if not agrees:
            return _make_record(
                backend, 'generate', feature, UNKNOWN,
                'The two source declarations disagree about this prompt field.',
                evidence=evidence,
            )
    return _make_record(
        backend, 'generate', feature, SUPPORTED if present else UNSUPPORTED,
        'The field is included in the declared allowlist.' if present
        else 'The field is excluded by the declared allowlist.',
        evidence=evidence,
    )


def _dataset_record(backend: str | None) -> dict[str, Any]:
    from arrietty.data.dataset_validation import REQUIREMENTS

    if backend is None or backend not in REQUIREMENTS:
        return _make_record(
            backend, 'train', 'canonical_dataset_schema', UNKNOWN,
            'No backend-specific canonical validation entry was found.',
            evidence=[_evidence(_DATASET_SOURCE, 'REQUIREMENTS', 'No backend entry was found.')],
        )
    return _make_record(
        backend, 'train', 'canonical_dataset_schema', SUPPORTED,
        'A canonical preflight rule entry exists; this does not certify any dataset or native training run.',
        evidence=[_evidence(_DATASET_SOURCE, 'REQUIREMENTS', 'A backend-specific entry is declared.')],
        value={'requirement_key': backend},
    )


def _adapter_policy_record(backend: str | None) -> dict[str, Any]:
    from arrietty.generation_capabilities import GENERATION_ADAPTER_POLICIES

    policy = None if backend is None else GENERATION_ADAPTER_POLICIES.get(backend)
    if policy not in {'optional-base', 'required', 'branch-specific'}:
        return _make_record(
            backend, 'generate', 'adapter_policy', UNKNOWN,
            'No recognized generation adapter policy is declared.',
            evidence=[_evidence(_GENERATION_SOURCE, 'GENERATION_ADAPTER_POLICIES', 'No recognized backend entry was found.')],
        )
    return _make_record(
        backend, 'generate', 'adapter_policy', SUPPORTED,
        'An adapter selection policy is declared; adapter loading and individual branches are not verified.',
        evidence=[_evidence(_GENERATION_SOURCE, 'GENERATION_ADAPTER_POLICIES', 'A backend policy is declared.')],
        value=policy,
    )


def _record_for(
    backend: str | None, operation: str, feature: str, module: Any = _UNRESOLVED,
) -> dict[str, Any]:
    if operation == 'generate' and feature == 'adapter_strength' and backend == 'stable_audio3':
        return _make_record(
            backend, operation, feature, SUPPORTED,
            'The generation command forwards a distinct LoRA strength; execution is not verified.',
            evidence=[_evidence(
                'src/arrietty/training/stable_audio3.py', 'build_stable_audio3_generate_commands',
                'stable_audio3.lora_strength is forwarded separately from CFG.',
            )],
        )
    if operation in {'train', 'generate'} and feature == 'runtime':
        if module is _UNRESOLVED:
            module = _backend_module(backend)
        return _runtime_record(backend, operation, module)
    if operation == 'train' and feature == 'graph':
        if module is _UNRESOLVED:
            module = _backend_module(backend)
        return _training_graph_record(backend, module)
    if operation == 'train' and feature == 'canonical_dataset_schema':
        return _dataset_record(backend)
    if operation == 'generate' and feature == 'inference_capabilities':
        return _inference_record(backend)
    if operation == 'generate' and feature == 'prompt_fields':
        return _prompt_fields_record(backend)
    if operation == 'generate' and feature.startswith('prompt.'):
        return _prompt_field_record(backend, feature.removeprefix('prompt.'))
    if operation == 'generate' and feature == 'adapter_policy':
        return _adapter_policy_record(backend)
    return _make_record(
        backend, operation, feature, UNKNOWN,
        'No source declaration has been recorded for this capability slot.',
    )


def capability_record(backend: str | None, operation: str, feature: str) -> dict[str, Any]:
    '''Return a fresh record; unrecognized operations and features remain unknown.'''
    return _record_for(backend, operation, feature)


def prompt_field_capability(backend: str | None, field: str) -> dict[str, Any]:
    return capability_record(backend, 'generate', f'prompt.{field}')


def inference_capability_labels(backend: str) -> list[str]:
    record = capability_record(backend, 'generate', 'inference_capabilities')
    if record['status'] == SUPPORTED:
        return list(record['value'])
    return ['inference capabilities unknown']


def _slots() -> tuple[tuple[str, str], ...]:
    from arrietty.inference_capabilities import _PROMPT_FIELDS

    fields = {'reference_audio'}
    for supported in _PROMPT_FIELDS.values():
        fields.update(supported)
    return (
        ('train', 'runtime'),
        ('generate', 'runtime'),
        ('train', 'graph'),
        ('train', 'canonical_dataset_schema'),
        ('generate', 'inference_capabilities'),
        ('generate', 'prompt_fields'),
        *(( 'generate', f'prompt.{field}') for field in sorted(fields)),
        ('train', 'optimizer'),
        ('train', 'adapter'),
        ('generate', 'adapter'),
        ('generate', 'adapter_policy'),
        ('generate', 'adapter_strength'),
        ('generate', 'adapter_stacking'),
        ('train', 'resume'),
        ('train', 'validation_loss'),
    )


def _contract(
    backend: str | None,
    module: ModuleType | None,
    slots: tuple[tuple[str, str], ...] | None = None,
) -> dict[str, Any]:
    if slots is None:
        slots = _slots()
    return {
        'schema_version': CAPABILITY_SCHEMA_VERSION,
        'backend': backend,
        'scope': 'Source declarations only; not a readiness or hardware verification.',
        'records': [_record_for(backend, operation, feature, module) for operation, feature in slots],
    }


def backend_capability_contract(backend: str | None) -> dict[str, Any]:
    '''Return a fresh contract, including an all-unknown fallback for no backend.'''
    return _contract(backend, _backend_module(backend))


def registered_backend_capabilities() -> dict[str, Any]:
    '''Resolve registered modules lazily; registration itself declares no capability.'''
    from arrietty.model_backends.registry import iter_backend_modules

    slots = _slots()
    return {
        'schema_version': CAPABILITY_SCHEMA_VERSION,
        'backends': {
            str(module.BACKEND): _contract(str(module.BACKEND), module, slots)
            for module in iter_backend_modules()
        },
        'unknown_backend': _contract(None, None, slots),
    }
