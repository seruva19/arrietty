#!/usr/bin/env python
"""Generate portable visual workflows and fill missing YAML examples.

Existing YAML and visual workflows are preserved. Missing workflows are derived
from the registered graph editor templates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arrietty.configs.audio_midi import VOCAL_VARIANTS  # noqa: E402
from arrietty.config_run import BACKEND_CONFIG_SECTIONS  # noqa: E402
from arrietty.graph_compile import compile_graph_spec  # noqa: E402
from arrietty.graph_catalog import _backend_node_map, _node_type_map  # noqa: E402
from arrietty.graph_paths import _default_paths  # noqa: E402
from arrietty.graph_templates import (  # noqa: E402
    _inference_review_node_types, _inference_template_graph, _review_inference_from_simple,
    _scope_template_graph, _simple_inference_from_review, _symbolic_inference_output, _template_graph,
)
from arrietty.model_backends.registry import get_backend_module, iter_backend_modules  # noqa: E402


COMMON_CONFIG_SECTIONS = ("eval", "dataset", "trainer", "lora")


def _portable(value: Any, *, base: Path, relative_to: Path) -> Any:
    if isinstance(value, dict):
        return {key: _portable(item, base=base, relative_to=relative_to) for key, item in value.items()}
    if isinstance(value, list):
        return [_portable(item, base=base, relative_to=relative_to) for item in value]
    if not isinstance(value, str) or not value:
        return value
    try:
        candidate = Path(value)
    except (TypeError, ValueError):
        return value
    if not candidate.is_absolute():
        return value
    try:
        candidate.relative_to(base)
    except ValueError:
        cache_link = base / "cache"
        try:
            cache_target = cache_link.resolve()
        except OSError:
            cache_target = None
        if cache_target is not None and cache_target != cache_link:
            try:
                candidate = cache_link / candidate.relative_to(cache_target)
            except ValueError:
                return value
        else:
            return value
    try:
        relative = os.path.relpath(candidate, relative_to)
    except ValueError:
        # Windows cannot express a relative path between different volumes.
        return candidate.as_posix()
    return Path(relative).as_posix()


def _model_node(graph: dict[str, Any], module: Any) -> dict[str, Any]:
    return next(node for node in graph["nodes"] if node["type"] == module.MODEL_NODE_TYPE)


def _with_variant(graph: dict[str, Any], module: Any, variant: str) -> dict[str, Any]:
    _model_node(graph, module).setdefault("params", {})["model_variant"] = variant
    return graph


def _config_payload(
    backend: str, output_dir: Path, *, training_supported: bool = True, variant: str | None = None,
) -> dict[str, Any]:
    graph = _template_graph(ROOT, backend) if training_supported else _inference_template_graph(ROOT, backend)
    if variant is not None:
        module = get_backend_module(backend)
        _with_variant(graph, module, variant)
        prefix = f'{module.GRAPH_NAME} {variant}'
        name = f'{prefix} Training' if training_supported else f'{prefix} Inference'
        _scope_template_graph(graph, module, name=name, training_name=f'{prefix} Training')
    config = compile_graph_spec(graph, project_root=ROOT).config.to_dict()
    section = BACKEND_CONFIG_SECTIONS.get(backend, backend)
    common_sections = COMMON_CONFIG_SECTIONS if training_supported else ("eval", "trainer")
    keys = ("project_name", "output_dir", "run_mode", *common_sections, section)
    payload = {key: config[key] for key in keys if key in config}
    return _portable(payload, base=ROOT, relative_to=output_dir)


def _graph_payload(
    backend: str, *, inference: bool, variant: str | None = None, review: bool = False,
    label: str | None = None, training_name: str | None = None,
    definitions: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if review and not inference:
        raise ValueError('Review is an inference form, not a training form.')
    module = get_backend_module(backend)
    graph = (_inference_template_graph(ROOT, backend, definitions, review=review)
             if inference else _template_graph(ROOT, backend, definitions))
    if variant is not None:
        _with_variant(graph, module, variant)
    prefix = label or (f'{module.GRAPH_NAME} {variant}' if variant is not None else str(module.GRAPH_NAME))
    name = f'{prefix} Inference' if inference else f'{prefix} Training'
    if review:
        name += ' + Review'
    if not inference:
        training_name = name
    _scope_template_graph(graph, module, name=name, training_name=training_name or f'{prefix} Training')
    if inference:
        stack = next(node for node in graph['nodes'] if node['id'] == 'checkpoint-stack')
        if backend not in VOCAL_VARIANTS and bool(getattr(module, 'TRAINING_SUPPORTED', True)):
            stack.setdefault('params', {})['selected_checkpoint_path'] = (
                'output/node-deepafx-st/final_adapter' if backend == 'deepafx_st'
                else 'output/node-mulacover/final_adapter' if backend == 'mulacover'
                else f'output/{backend}-example-lora/final_adapter'
            )
            stack['params']['selected_checkpoint_step'] = 1
        else:
            stack.setdefault('params', {})['selected_checkpoint_path'] = ''
            stack['params']['selected_checkpoint_step'] = None
    return _portable(graph, base=ROOT, relative_to=ROOT)


def _declared_variants(path: Path) -> set[str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8")) if path.suffix == ".json" else yaml.safe_load(
            path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError, yaml.YAMLError):
        return set()

    def visit(value: Any) -> set[str]:
        if isinstance(value, dict):
            found = {str(value["model_variant"])} if isinstance(value.get("model_variant"), str) else set()
            for child in value.values():
                found.update(visit(child))
            return found
        if isinstance(value, list):
            found: set[str] = set()
            for child in value:
                found.update(visit(child))
            return found
        return set()

    return visit(payload)


def _variant_slugs(variants: list[str]) -> dict[str, str]:
    grouped: dict[str, list[str]] = {}
    for variant in variants:
        slug = re.sub(r"[^a-z0-9]+", "-", variant.lower()).strip("-") or "variant"
        grouped.setdefault(slug, []).append(variant)
    return {
        variant: (slug if len(grouped[slug]) == 1 else f"{slug}-{hashlib.sha256(variant.encode()).hexdigest()[:8]}")
        for slug, values in grouped.items()
        for variant in values
    }


def _variant_options(module: Any, definitions: dict[str, dict[str, Any]]) -> list[str]:
    model = definitions[str(module.MODEL_NODE_TYPE)]
    field = next(field for field in model["fields"] if field["key"] == "model_variant")
    return list(dict.fromkeys(str(value) for value in field["options"]))


def _has_variant_file(directory: Path, variant: str) -> bool:
    return any(variant in _declared_variants(path) for path in directory.glob('*.yaml'))


def _read_workflow(path: Path) -> dict[str, Any]:
    graph = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(graph, dict) or not isinstance(graph.get('nodes'), list) or not isinstance(graph.get('edges'), list):
        raise ValueError(f'{path}: invalid workflow graph')
    return graph


def _workflow_form(module: Any, graph: dict[str, Any]) -> str:
    nodes = graph['nodes']
    trainers = [node for node in nodes if node.get('type') == str(module.TRAINER_NODE_TYPE)]
    if trainers:
        return 'training' if len(trainers) == 1 else 'invalid'
    sinks = [node for node in nodes if node.get('type') == f'inference_{module.BACKEND}']
    if len(sinks) != 1:
        return 'invalid'
    types = {node.get('type') for node in nodes}
    compare = sinks[0].get('params', {}).get('compare_base')
    if compare is False and not types.intersection(_inference_review_node_types(module)):
        return 'simple'
    sample_types = {'epoch_sample_stack', str(getattr(module, 'SAMPLE_REVIEW_NODE_TYPE', 'epoch_sample_stack'))}
    audio_gate = 'audio_quality_gate' in types
    if (compare is True and 'adapter_quality_gate' in types and 'training_monitor' in types
            and types.intersection(sample_types) and audio_gate is not _symbolic_inference_output(module)):
        return 'review'
    return 'invalid'


def _checkpoint_scope(graph: dict[str, Any]) -> str:
    stacks = [node for node in graph['nodes'] if node.get('type') == 'checkpoint_index']
    if len(stacks) != 1:
        raise ValueError('Expected one checkpoint stack; preserve and review this workflow manually.')
    name = str(stacks[0].get('params', {}).get('workflow_name') or '').strip()
    if not name:
        raise ValueError('Checkpoint stack requires a training workflow name.')
    return name


def _validate_training(module: Any, graph: dict[str, Any]) -> None:
    if _workflow_form(module, graph) != 'training' or not str(graph.get('name', '')).endswith(' Training'):
        raise ValueError('Existing training workflow needs the guarded preset migration.')
    scoped = {'checkpoint_index', 'training_monitor', 'epoch_sample_stack',
              str(getattr(module, 'SAMPLE_REVIEW_NODE_TYPE', 'epoch_sample_stack'))}
    if any(node.get('params', {}).get('workflow_name') != graph['name']
           for node in graph['nodes'] if node.get('type') in scoped):
        raise ValueError('Existing training workflow has mismatched review scopes; run the guarded migration.')


def _write_graph(path: Path, graph: dict[str, Any], counts: dict[str, int]) -> None:
    if path.exists():
        raise ValueError(f'{path}: refusing to overwrite an existing workflow')
    path.write_text(json.dumps(graph, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    counts['workflows_written'] += 1


def _save_training(
    path: Path, graph: dict[str, Any], module: Any, counts: dict[str, int],
) -> dict[str, Any]:
    if path.exists():
        existing = _read_workflow(path)
        _validate_training(module, existing)
        if _model_node(existing, module).get('params', {}).get('model_variant') != _model_node(graph, module).get('params', {}).get('model_variant'):
            raise ValueError(f'{path}: existing training variant differs; refusing to overwrite it')
        counts['workflows_preserved'] += 1
        return existing
    _validate_training(module, graph)
    _write_graph(path, graph, counts)
    return graph


def _ensure_inference_pair(
    simple_path: Path, review_path: Path, default: dict[str, Any], module: Any,
    training_name: str, definitions: dict[str, dict[str, Any]], counts: dict[str, int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    simple = _read_workflow(simple_path) if simple_path.exists() else None
    review = _read_workflow(review_path) if review_path.exists() else None
    if simple is not None and _workflow_form(module, simple) != 'simple':
        raise ValueError(f'{simple_path}: existing workflow is not simple; run the guarded migration')
    if review is not None and _workflow_form(module, review) != 'review':
        raise ValueError(f'{review_path}: existing workflow is not a review form; run the guarded migration')
    if simple is not None:
        simple_name = str(simple.get('name') or '')
    elif review is not None:
        review_name = str(review.get('name') or '')
        if not review_name.endswith(' Inference + Review'):
            raise ValueError(f'{review_path}: review name does not match its actual mode')
        simple_name = review_name[:-len(' + Review')]
    else:
        simple_name = str(default['name'])
    if not simple_name.endswith(' Inference'):
        raise ValueError('Simple workflow name must end in Inference.')
    if review is not None and review.get('name') != f'{simple_name} + Review':
        raise ValueError('Existing simple and review workflow names do not match.')
    for existing in (simple, review):
        if existing is not None and _checkpoint_scope(existing) != training_name:
            raise ValueError('Existing inference workflow points at a different training workflow.')
    if review is not None:
        scoped = {'training_monitor', 'epoch_sample_stack',
                  str(getattr(module, 'SAMPLE_REVIEW_NODE_TYPE', 'epoch_sample_stack'))}
        if any(node.get('params', {}).get('workflow_name') != review['name']
               for node in review['nodes'] if node.get('type') in scoped):
            raise ValueError('Existing inference review scopes do not match its name.')
    if simple is None:
        simple = _simple_inference_from_review(review, module) if review is not None else deepcopy(default)
        _scope_template_graph(simple, module, name=simple_name, training_name=training_name)
    if review is None:
        review = _review_inference_from_simple(simple, module, ROOT, definitions)
        _scope_template_graph(review, module, name=f'{simple_name} + Review', training_name=training_name)
    for path, graph in ((simple_path, simple), (review_path, review)):
        if path.exists():
            counts['workflows_preserved'] += 1
        else:
            _write_graph(path, graph, counts)
    return simple, review


def _variant_workflows(directory: Path, module: Any, variant: str, form: str) -> list[tuple[Path, dict[str, Any]]]:
    result = []
    for path in sorted(directory.glob('workflow-*.json')):
        if path.name.startswith('workflow-chain-'):
            continue
        graph = _read_workflow(path)
        models = [node for node in graph['nodes'] if node.get('type') == str(module.MODEL_NODE_TYPE)]
        if len(models) != 1:
            raise ValueError(f'{path}: expected exactly one backend model')
        if str(models[0].get('params', {}).get('model_variant') or '') != variant:
            continue
        actual = _workflow_form(module, graph)
        if actual == 'invalid':
            raise ValueError(f'{path}: workflow form needs the guarded preset migration')
        if actual == form:
            result.append((path, graph))
    return result


def _write_variant_coverage(
    directory: Path, module: Any, variants: list[str], *, overwrite_configs: bool,
    graph_definitions: dict[str, dict[str, Any]],
) -> dict[str, int]:
    backend = str(module.BACKEND)
    training_supported = bool(getattr(module, 'TRAINING_SUPPORTED', True))
    counts = {'configs_written': 0, 'configs_preserved': 0, 'workflows_written': 0, 'workflows_preserved': 0}
    for variant, slug in _variant_slugs(variants).items():
        config_path = directory / f'variant-{slug}.yaml'
        if not _has_variant_file(directory, variant):
            payload = _config_payload(backend, directory, training_supported=training_supported, variant=variant)
            config_path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=False),
                                   encoding='utf-8', newline='\n')
            counts['configs_written'] += 1
        else:
            counts['configs_preserved'] += 1
        training_names: set[str] = set()
        if training_supported:
            trainings = _variant_workflows(directory, module, variant, 'training')
            if not trainings:
                path = directory / f'workflow-training-{slug}.json'
                graph = _graph_payload(backend, inference=False, variant=variant, definitions=graph_definitions)
                _save_training(path, graph, module, counts)
                trainings = [(path, graph)]
            else:
                counts['workflows_preserved'] += 1
            for _, graph in trainings:
                _validate_training(module, graph)
                training_names.add(str(graph['name']))
            default_name = f'{module.GRAPH_NAME} Training'
            variant_name = f'{module.GRAPH_NAME} {variant} Training'
            if default_name in training_names:
                training_name = default_name
            elif variant_name in training_names:
                training_name = variant_name
            elif len(training_names) == 1:
                training_name = next(iter(training_names))
            else:
                raise ValueError(f'{backend} {variant}: ambiguous training workflow scope')
        else:
            training_name = f'{module.GRAPH_NAME} {variant} Training'
        simples = _variant_workflows(directory, module, variant, 'simple')
        reviews = _variant_workflows(directory, module, variant, 'review')
        pairs = [(simple, review) for simple in simples for review in reviews
                 if review[1].get('name') == f"{simple[1].get('name')} + Review"
                 and _checkpoint_scope(simple[1]) == _checkpoint_scope(review[1])]
        if pairs:
            simple_entry, review_entry = pairs[0]
        elif simples and reviews:
            raise ValueError(f'{backend} {variant}: existing simple and review workflows are not paired')
        else:
            simple_entry = simples[0] if simples else None
            review_entry = reviews[0] if reviews else None
        source = simple_entry or review_entry
        if source is not None:
            training_name = _checkpoint_scope(source[1])
            if training_supported and training_name not in training_names:
                raise ValueError(f'{backend} {variant}: checkpoint scope does not match a training variant')
            simple_name = str(source[1]['name']).removesuffix(' + Review')
            if not simple_name.endswith(' Inference'):
                raise ValueError(f'{source[0]}: inference name needs migration')
            label = simple_name[:-len(' Inference')]
        else:
            label = training_name.removesuffix(' Training')
        simple_path = simple_entry[0] if simple_entry else directory / f'workflow-inference-{slug}.json'
        review_path = review_entry[0] if review_entry else directory / f'workflow-inference-review-{slug}.json'
        default = _graph_payload(backend, inference=True, variant=variant, label=label,
                                 training_name=training_name, definitions=graph_definitions)
        _ensure_inference_pair(simple_path, review_path, default, module, training_name, graph_definitions, counts)
    return counts


def generate(root: Path, *, overwrite_configs: bool = False, backend_filter: str | None = None) -> dict[str, int]:
    counts = {'configs_written': 0, 'configs_preserved': 0, 'workflows_written': 0, 'workflows_preserved': 0}
    definitions = _backend_node_map(ROOT, _default_paths(ROOT))
    graph_definitions = _node_type_map(ROOT)
    for module in iter_backend_modules():
        backend = str(module.BACKEND)
        training_supported = bool(getattr(module, 'TRAINING_SUPPORTED', True))
        if backend_filter is not None and backend != backend_filter:
            continue
        directory = root / 'configs' / backend
        directory.mkdir(parents=True, exist_ok=True)
        config_path = directory / 'example.yaml'
        if overwrite_configs or not config_path.exists():
            payload = _config_payload(backend, directory, training_supported=training_supported)
            config_path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=False),
                                   encoding='utf-8', newline='\n')
            counts['configs_written'] += 1
        else:
            counts['configs_preserved'] += 1
        training_name = f'{module.GRAPH_NAME} Training'
        if training_supported:
            training = _graph_payload(backend, inference=False, definitions=graph_definitions)
            training = _save_training(directory / 'workflow-training.json', training, module, counts)
            training_name = str(training['name'])
        simple = _graph_payload(backend, inference=True, training_name=training_name, definitions=graph_definitions)
        _ensure_inference_pair(directory / 'workflow-inference.json', directory / 'workflow-inference-review.json',
                               simple, module, training_name, graph_definitions, counts)
        if backend == 'mulacover':
            reference = _graph_payload(backend, inference=True, label='MuLaCover Reference Audio',
                                       training_name=training_name, definitions=graph_definitions)
            source = next(node for node in reference['nodes'] if node['id'] == 'source')
            source['params'].update({
                'conditioning_mode': 'reference_audio', 'ref_audio': 'datasets/mulacover/reference.wav',
                'bpm': None, 'melody_midi': '', 'chord_midi': '', 'drum_midi': '',
                'symbolic_save_dir': 'output/mulacover-symbolic',
            })
            _ensure_inference_pair(directory / 'workflow-reference-audio.json',
                                   directory / 'workflow-reference-audio-review.json', reference, module,
                                   training_name, graph_definitions, counts)
            low_config = directory / 'low-memory.yaml'
            if overwrite_configs or not low_config.exists():
                payload = _config_payload(backend, directory)
                payload['project_name'] = 'MuLaCover Low-Memory Training'
                payload['output_dir'] = '../../output/node-mulacover-low-memory'
                payload['trainer']['quantization_mode'] = 'convrot8'
                payload['trainer']['block_swap_count'] = 31
                payload['mulacover']['token_source'] = 'heartcodec_encoder'
                for key in ('codec_device', 'qwen_device', 'transcriptor_device'):
                    payload['mulacover'][key] = 'cpu'
                low_config.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=False),
                                      encoding='utf-8', newline='\n')
                counts['configs_written'] += 1
            else:
                counts['configs_preserved'] += 1
            low_training = _graph_payload(backend, inference=False, label='MuLaCover Low-Memory',
                                          definitions=graph_definitions)
            nodes = {node['id']: node for node in low_training['nodes']}
            nodes['runtime']['params'].update(codec_device='cpu', qwen_device='cpu', transcriptor_device='cpu')
            nodes['model-optimization']['params'].update(quantization_mode='convrot8', block_swap_count=31)
            nodes['token-source']['params']['token_source'] = 'heartcodec_encoder'
            nodes['artifact-output']['params']['output_dir'] = 'output/node-mulacover-low-memory'
            low_training = _save_training(directory / 'workflow-training-low-memory.json', low_training, module, counts)
            low_training_name = str(low_training['name'])
            low = _graph_payload(backend, inference=True, label='MuLaCover Low-Memory',
                                 training_name=low_training_name, definitions=graph_definitions)
            nodes = {node['id']: node for node in low['nodes']}
            nodes['runtime']['params'].update(codec_device='cpu', qwen_device='cpu', transcriptor_device='cpu')
            nodes['model-optimization']['params'].update(quantization_mode='convrot8', block_swap_count=31)
            nodes['sampling']['params'].update(max_audio_length_ms=8000, cfg_scale=1.0,
                                               output_audio='output/mulacover-low-memory.wav')
            nodes['inference']['params']['output_policy'] = 'legacy_explicit'
            nodes['checkpoint-stack']['params']['selected_checkpoint_path'] = 'output/node-mulacover-low-memory/final_adapter'
            low, _ = _ensure_inference_pair(directory / 'workflow-inference-low-memory.json',
                                             directory / 'workflow-inference-review-low-memory.json', low, module,
                                             low_training_name, graph_definitions, counts)
            low_inference_config = directory / 'low-memory-inference.yaml'
            if overwrite_configs or not low_inference_config.exists():
                compiled = compile_graph_spec(low, project_root=ROOT).config.to_dict()
                keys = ('project_name', 'output_dir', 'run_mode', 'eval', 'trainer', 'lora', backend)
                payload = _portable({key: compiled[key] for key in keys if key in compiled},
                                    base=ROOT, relative_to=directory)
                low_inference_config.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=False),
                                                encoding='utf-8', newline='\n')
                counts['configs_written'] += 1
            else:
                counts['configs_preserved'] += 1
        if backend == 'musicgen':
            stereo_config = directory / 'stereo-small.yaml'
            if overwrite_configs or not stereo_config.exists():
                payload = _config_payload(backend, directory)
                payload['project_name'] = 'MusicGen Stereo Small'
                payload['output_dir'] = '../../output/node-musicgen-stereo-small'
                payload['trainer']['model_variant'] = 'musicgen-stereo-small'
                stereo_config.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=False),
                                         encoding='utf-8', newline='\n')
                counts['configs_written'] += 1
            else:
                counts['configs_preserved'] += 1
            stereo = _graph_payload(backend, inference=False, variant='musicgen-stereo-small',
                                    label='MusicGen Stereo Small', definitions=graph_definitions)
            next(node for node in stereo['nodes'] if node['id'] == 'artifact-output')['params']['output_dir'] = 'output/node-musicgen-stereo-small'
            stereo = _save_training(directory / 'workflow-training-stereo-small.json', stereo, module, counts)
            stereo_training_name = str(stereo['name'])
            stereo_inference = _graph_payload(backend, inference=True, variant='musicgen-stereo-small',
                                              label='MusicGen Stereo Small', training_name=stereo_training_name,
                                              definitions=graph_definitions)
            next(node for node in stereo_inference['nodes'] if node['id'] == 'checkpoint-stack')['params']['selected_checkpoint_path'] = 'output/node-musicgen-stereo-small/final_adapter'
            _ensure_inference_pair(directory / 'workflow-inference-stereo-small.json',
                                   directory / 'workflow-inference-review-stereo-small.json', stereo_inference,
                                   module, stereo_training_name, graph_definitions, counts)
        if backend == 'funmusic':
            for variant, slug in (('InspireMusic-Base-24kHz', 'base-24khz'),
                                  ('InspireMusic-1.5B-24kHz', '1.5b-24khz')):
                label = f'FunMusic {variant}'
                training = _graph_payload(backend, inference=False, variant=variant, label=label,
                                          definitions=graph_definitions)
                next(node for node in training['nodes'] if node['id'] == 'artifact-output')['params']['output_dir'] = f'output/node-funmusic-{slug}'
                training = _save_training(directory / f'workflow-training-{slug}.json', training, module, counts)
                variant_training_name = str(training['name'])
                inference = _graph_payload(backend, inference=True, variant=variant, label=label,
                                           training_name=variant_training_name, definitions=graph_definitions)
                next(node for node in inference['nodes'] if node['id'] == 'checkpoint-stack')['params']['selected_checkpoint_path'] = f'output/node-funmusic-{slug}/final_adapter'
                _ensure_inference_pair(directory / f'workflow-inference-{slug}.json',
                                       directory / f'workflow-inference-review-{slug}.json', inference, module,
                                       variant_training_name, graph_definitions, counts)
                variant_config = directory / f'{slug}.yaml'
                if overwrite_configs or not variant_config.exists():
                    compiled = compile_graph_spec(training, project_root=ROOT).config.to_dict()
                    keys = ('project_name', 'output_dir', 'run_mode', 'dataset', 'eval', 'trainer', 'lora', backend)
                    payload = _portable({key: compiled[key] for key in keys if key in compiled},
                                        base=ROOT, relative_to=directory)
                    variant_config.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=False),
                                              encoding='utf-8', newline='\n')
                    counts['configs_written'] += 1
                else:
                    counts['configs_preserved'] += 1
        coverage = _write_variant_coverage(directory, module, _variant_options(module, definitions),
                                           overwrite_configs=overwrite_configs, graph_definitions=graph_definitions)
        for key, value in coverage.items():
            counts[key] += value
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--overwrite-configs", action="store_true")
    parser.add_argument("--backend", help="Generate only one registered backend")
    args = parser.parse_args()
    print(json.dumps(generate(args.root.resolve(), overwrite_configs=args.overwrite_configs,
                              backend_filter=args.backend), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
