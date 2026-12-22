from __future__ import annotations

import base64
import json
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.contracts import discover_project_paths
from arrietty.config import ConfigError
from arrietty.configs.eval import backend_output_fields
from arrietty.configs.music_captioning import MODELS as MUSIC_CAPTIONERS
from arrietty.data.manifest_paths import GENERATION_MANIFEST_BACKENDS
from arrietty.graph_catalog import _node_type_map
from arrietty.graph_shared import BACKEND_TO_RECIPE_NODE_TYPE, GRAPH_VERSION
from arrietty.model_backends.registry import get_backend_module, iter_backend_modules
from arrietty.model_backends.template_helpers import node_payload
from arrietty.runtime_capabilities import logging_hidden_fields
from arrietty.training.optimization_capabilities import optimization_hidden_fields, precompute_hidden_fields
from arrietty.training.resume_capabilities import resume_hidden_fields


# These native generation paths may read a manifest; five also accept an
# explicit score/audio source. Keep training-only manifest dependencies out of
# inference templates.
INFERENCE_MANIFEST_BACKENDS = GENERATION_MANIFEST_BACKENDS | {"musicon_gen"} | MUSIC_CAPTIONERS.keys()


# These are presentation rules for generated templates. The backend hooks
# resolve each named policy before the recipe; the recipe remains a compiler
# fallback when the policy is absent.
_TEMPLATE_RECIPE_FIELD_OWNERS = {
    'acestep': {
        'guidance': ('guidance_policy', ('cfg_ratio',)),
    },
    'songbloom': {
        'prompt': ('prompt_policy', ('prompt_seconds', 'random_crop')),
        'lyrics': ('lyrics_policy', ('lyric_processor', 'caption_fallback', 'metadata_fallback')),
        'sketch': ('sketch_policy', ('sketch_method', 'sketch_seed')),
        'loss': ('loss_policy', ('ar_loss_weight', 'nar_loss_weight')),
        'condition_dropout': ('dropout_policy', ('cfg_dropout', 'h_dropout')),
        'timestep': ('timestep_policy', ('timestep_sampler',)),
        'attribute_dropout': ('attribute_policy', ('lyrics_dropout', 'prompt_wav_dropout')),
    },
    'yue': {
        'schema': ('schema_policy', (
            'id_columns', 'codec_columns', 'vocals_codec_columns', 'instrumental_codec_columns',
            'duration_columns', 'msa_json_columns', 'msa_path_columns',
            'segmented_lyrics_json_columns', 'segmented_lyrics_path_columns', 'genres_columns',
            'tags_columns', 'language_columns', 'artist_columns', 'title_columns', 'caption_columns',
        )),
        'preprocess': ('preprocess_policy', (
            'tokenizer_model', 'mmap_dir', 'preprocess_mode', 'audio_prompt_modes',
            'audio_prompt_path', 'prompt_start_time', 'prompt_end_time', 'workers', 'partitions',
            'split_sentences', 'keep_newlines', 'append_eod', 'instruction',
            'instruction_dropout_rate', 'order', 'use_token_level_interleave',
            'keep_sequential_samples', 'audio_prompt_len', 'min_icl_song_duration_sec',
        )),
        'data': ('data_policy', (
            'data_cache_dir', 'data_split', 'sequence_length', 'train_iters',
            'reset_position_ids', 'reset_attention_mask', 'eod_mask_loss', 'enable_shuffle',
        )),
        'tracking': ('tracking_policy', ('model_cache_dir', 'use_wandb', 'wandb_project')),
    },
}

# These fields describe training objectives, training dataset conversion or
# training/experiment settings, rather than generation controls. The existing
# inference hooks still serialize them; this set only governs presentation.
# In particular, model_cache_dir is not classified as training-only.
_TEMPLATE_INFERENCE_TRAINING_ONLY_RECIPE_FIELDS = {
    'songbloom': {'ar_loss_weight', 'nar_loss_weight'},
    'yue': {
        *_TEMPLATE_RECIPE_FIELD_OWNERS['yue']['schema'][1],
        'data_split', 'train_iters', 'eod_mask_loss', 'enable_shuffle',
        'use_wandb', 'wandb_project',
    },
}


def _hide_owned_template_recipe_fields(
    graph: dict[str, Any], backend: str, definitions: dict[str, dict[str, Any]],
    *, inference_only: bool = False,
) -> None:
    rules = _TEMPLATE_RECIPE_FIELD_OWNERS.get(backend)
    recipe_type = BACKEND_TO_RECIPE_NODE_TYPE.get(backend)
    if not rules or not recipe_type:
        return

    nodes = {node['id']: node for node in graph['nodes']}
    edges = graph['edges']
    recipe_fields = {field['key'] for field in definitions[recipe_type].get('fields', [])}
    inference_irrelevant = _TEMPLATE_INFERENCE_TRAINING_ONLY_RECIPE_FIELDS.get(backend, set())

    def add_hidden(node: dict[str, Any], keys: list[str]) -> None:
        hidden = list(node.get('hidden_fields') or [])
        seen = set(hidden)
        for key in keys:
            if key not in seen:
                hidden.append(key)
                seen.add(key)
        if hidden:
            node['hidden_fields'] = hidden

    def owns(sink: str, port: str, role: str, key: str) -> bool:
        sink_node = nodes.get(sink)
        if sink_node is None:
            return False
        sink_definition = definitions.get(str(sink_node.get('type')), {})
        if not any(item.get('key') == port for item in sink_definition.get('inputs', [])):
            return False
        for edge in edges:
            if edge['target'] != sink or edge['target_port'] != port:
                continue
            source = nodes.get(edge['source'])
            if source is None:
                continue
            definition = definitions.get(str(source.get('type')), {})
            params = source.get('params')
            if (
                definition.get('backend') == backend
                and definition.get('role') == role
                and isinstance(params, dict)
                and key in params
                and any(field.get('key') == key for field in definition.get('fields', []))
                and any(output.get('key') == edge['source_port'] for output in definition.get('outputs', []))
            ):
                return True
        return False

    for recipe in nodes.values():
        if recipe.get('type') != recipe_type:
            continue
        sinks = {
            edge['target'] for edge in edges
            if edge['source'] == recipe['id'] and edge['source_port'] == 'recipe'
            and edge['target_port'] == 'recipe' and edge['target'] in {'trainer', 'inference'}
            and edge['target'] in nodes
        }
        if not sinks:
            continue
        hidden: list[str] = []
        for port, (role, fields) in rules.items():
            for key in fields:
                if key not in recipe_fields:
                    continue
                # A shared field stays editable if any sink can meaningfully
                # use its recipe fallback. An inference sink does not keep a
                # training-only fallback visible in a shared training graph.
                if all(
                    (sink == 'inference' and key in inference_irrelevant)
                    or owns(sink, port, role, key)
                    for sink in sinks
                ):
                    hidden.append(key)
        add_hidden(recipe, hidden)

    if inference_only and inference_irrelevant:
        # Do not expose an otherwise inert training-only policy field in a
        # standalone generation template, including on an unwired policy.
        for node in nodes.values():
            definition = definitions.get(str(node.get('type')), {})
            if definition.get('backend') != backend:
                continue
            node_fields = {field['key'] for field in definition.get('fields', [])}
            for role, fields in rules.values():
                if definition.get('role') == role:
                    add_hidden(node, [key for key in fields if key in inference_irrelevant and key in node_fields])


def _standalone_target_is_source(definitions: dict[str, dict[str, Any]]) -> bool:
    # Some catalogues require a trainer's artifacts on Output Target. Do not
    # construct a dangling required input in a standalone inference component.
    return all(not port.get("required", True) for port in definitions["output_target"].get("inputs", []))


def _clear_template_backend_outputs(graph: dict[str, Any], backend: str) -> None:
    # These are defaults in newly created templates, not edits to saved graphs.
    # Other backend-specific inputs remain untouched.
    keys = backend_output_fields(backend)
    for node in graph["nodes"]:
        params = node.get("params")
        if isinstance(params, dict):
            for key in keys:
                if key in params:
                    params[key] = ""


# These backends generate symbolic scores or MIDI. Some can optionally render
# audio, but an audio gate must not make their symbolic output depend on it.
_SYMBOLIC_INFERENCE_BACKENDS = frozenset({
    'anticipatory', 'aria', 'arranger', 'chatmusician', 'coconet',
    'composers_assistant', 'giantmusic', 'magenta_rnn', 'melodyt5',
    'midi_llm', 'moonbeam', 'mupt', 'musecoco', 'musemorphose',
    'music_transformer', 'musicvae', 'notagen', 'notochord', 'orpheus',
    'phraseldm', 'pop2piano', 'songcomposer', 'text2score', 'textune',
    'themetransformer', 'tunesformer',
})


def _symbolic_inference_output(module: Any) -> bool:
    from arrietty.configs.audio_midi import MIDI_OUTPUT, REPRESENTATION

    if module.BACKEND in MIDI_OUTPUT | REPRESENTATION:
        return True
    return bool(getattr(module, 'SYMBOLIC_DATA_ONLY', False)) or str(module.BACKEND) in _SYMBOLIC_INFERENCE_BACKENDS


def _inference_review_node_types(module: Any) -> set[str]:
    return {
        'adapter_quality_gate', 'audio_quality_gate', 'epoch_sample_stack',
        'training_monitor', str(getattr(module, 'SAMPLE_REVIEW_NODE_TYPE', 'epoch_sample_stack')),
    }


def _scope_template_graph(
    graph: dict[str, Any], module: Any, *, name: str, training_name: str,
) -> None:
    graph['name'] = name
    review_types = {
        'epoch_sample_stack', 'training_monitor',
        str(getattr(module, 'SAMPLE_REVIEW_NODE_TYPE', 'epoch_sample_stack')),
    }
    for node in graph['nodes']:
        if node['type'] == 'checkpoint_index':
            node.setdefault('params', {})['workflow_name'] = training_name
        elif node['type'] in review_types:
            node.setdefault('params', {})['workflow_name'] = name


def _omit_symbolic_audio_review(graph: dict[str, Any]) -> None:
    gates = [node for node in graph['nodes'] if node['type'] == 'audio_quality_gate']
    if not gates:
        return
    if len(gates) != 1:
        raise ConfigError('Symbolic inference has multiple audio quality gates.')
    gate_id = gates[0]['id']
    incoming = [edge for edge in graph['edges'] if edge['target'] == gate_id]
    outgoing = [edge for edge in graph['edges'] if edge['source'] == gate_id]
    if (len(incoming) != 1 or len(outgoing) != 1
            or incoming[0]['target_port'] != 'samples' or outgoing[0]['source_port'] != 'samples'):
        raise ConfigError('Cannot safely remove the symbolic audio quality gate.')
    graph['nodes'] = [node for node in graph['nodes'] if node['id'] != gate_id]
    graph['edges'] = [
        edge for edge in graph['edges']
        if edge['source'] != gate_id and edge['target'] != gate_id
    ]
    graph['edges'].append({
        'source': incoming[0]['source'], 'source_port': incoming[0]['source_port'],
        'target': outgoing[0]['target'], 'target_port': outgoing[0]['target_port'],
    })


def _simple_inference_from_review(graph: dict[str, Any], module: Any) -> dict[str, Any]:
    result = deepcopy(graph)
    nodes = result['nodes']
    index = {node['id']: node for node in nodes}
    if len(index) != len(nodes):
        raise ConfigError('Inference template contains duplicate node IDs.')
    sinks = [node for node in nodes if node['type'] == f'inference_{module.BACKEND}']
    if len(sinks) != 1:
        raise ConfigError('Expected exactly one inference sink.')
    sink = sinks[0]
    incoming = [
        edge for edge in result['edges']
        if edge['target'] == sink['id'] and edge['target_port'] == 'checkpoints'
    ]
    if len(incoming) != 1:
        raise ConfigError('Expected one inference checkpoint connection.')
    source = index.get(incoming[0]['source'], {})
    if source.get('type') == 'adapter_quality_gate':
        gate_id = source['id']
        upstream = [edge for edge in result['edges'] if edge['target'] == gate_id]
        downstream = [edge for edge in result['edges'] if edge['source'] == gate_id]
        if (len(upstream) != 1 or len(downstream) != 1
                or upstream[0]['target_port'] != 'checkpoints'
                or index.get(upstream[0]['source'], {}).get('type') != 'checkpoint_index'):
            raise ConfigError('Cannot safely bypass the inference adapter quality gate.')
        direct = {
            'source': upstream[0]['source'], 'source_port': upstream[0]['source_port'],
            'target': sink['id'], 'target_port': 'checkpoints',
        }
    elif source.get('type') == 'checkpoint_index':
        direct = dict(incoming[0])
    else:
        raise ConfigError('Inference checkpoints must come from a checkpoint stack.')
    removed = {node['id'] for node in nodes if node['type'] in _inference_review_node_types(module)}
    result['nodes'] = [node for node in nodes if node['id'] not in removed]
    result['edges'] = [
        edge for edge in result['edges']
        if edge['source'] not in removed and edge['target'] not in removed
    ]
    if direct not in result['edges']:
        result['edges'].append(direct)
    sink.setdefault('params', {})['compare_base'] = False
    remaining = {node['id'] for node in result['nodes']}
    if any(edge['source'] not in remaining or edge['target'] not in remaining for edge in result['edges']):
        raise ConfigError('Inference template contains a dangling edge.')
    return result


def _review_inference_from_simple(
    graph: dict[str, Any], module: Any, root: Path,
    definitions: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    from arrietty.graph_normalize import _apply_default_layout

    result = deepcopy(graph)
    index = {node['id']: node for node in result['nodes']}
    if len(index) != len(result['nodes']):
        raise ConfigError('Inference template contains duplicate node IDs.')
    if any(node['type'] in _inference_review_node_types(module) for node in result['nodes']):
        raise ConfigError('Expected a simple inference graph without review nodes.')
    sinks = [node for node in result['nodes'] if node['type'] == f'inference_{module.BACKEND}']
    if len(sinks) != 1:
        raise ConfigError('Expected exactly one inference sink.')
    sink = sinks[0]
    incoming = [
        edge for edge in result['edges']
        if edge['target'] == sink['id'] and edge['target_port'] == 'checkpoints'
    ]
    if len(incoming) != 1 or index.get(incoming[0]['source'], {}).get('type') != 'checkpoint_index':
        raise ConfigError('Simple inference requires a directly connected checkpoint stack.')
    name = str(result.get('name') or '').strip()
    if not name.endswith(' Inference'):
        raise ConfigError('Simple inference must have an Inference name before adding review.')
    checkpoint = index[incoming[0]['source']]
    training_name = str(checkpoint.get('params', {}).get('workflow_name') or '').strip()
    if not training_name:
        raise ConfigError('Inference checkpoint stack requires a training workflow name.')
    definitions = _node_type_map(root) if definitions is None else definitions
    standard = _inference_template_graph(root, str(module.BACKEND), definitions, review=True)
    additions = [deepcopy(node) for node in standard['nodes']
                 if node['type'] in _inference_review_node_types(module)]
    addition_ids = {node['id'] for node in additions}
    if len(addition_ids) != len(additions) or addition_ids.intersection(index):
        raise ConfigError('Review node IDs conflict with existing inference nodes.')
    result['nodes'].extend(additions)
    result['edges'] = [edge for edge in result['edges'] if edge != incoming[0]]
    for edge in standard['edges']:
        if edge['source'] not in addition_ids and edge['target'] not in addition_ids:
            continue
        mapped = dict(edge)
        if mapped['source'] == 'checkpoint-stack':
            mapped['source'] = incoming[0]['source']
            mapped['source_port'] = incoming[0]['source_port']
        if mapped['source'] == 'inference':
            mapped['source'] = sink['id']
        if mapped['target'] == 'inference':
            mapped['target'] = sink['id']
        result['edges'].append(mapped)
    sink.setdefault('params', {})['compare_base'] = True
    _scope_template_graph(result, module, name=f'{name} + Review', training_name=training_name)
    ids = {node['id'] for node in result['nodes']}
    if any(edge['source'] not in ids or edge['target'] not in ids for edge in result['edges']):
        raise ConfigError('Inference template contains a dangling edge.')
    _apply_default_layout(result, preserve_existing=True, avoid_collisions=True)
    return result


@dataclass(frozen=True)
class _TemplateEntry:
    template_id: str
    backend: str
    module: Any
    mode: str | None = None
    path: Path | None = None
    review: bool = False


def _id_token(value: str) -> str:
    return base64.urlsafe_b64encode(value.encode('utf-8')).rstrip(b'=').decode('ascii')


def _template_presets_root(root: Path) -> Path:
    source_configs = Path(__file__).resolve().parents[2] / 'configs'
    return source_configs if source_configs.is_dir() else discover_project_paths(root).configs


def _preset_paths(root: Path, backend: str) -> list[tuple[str, Path]]:
    if not backend or backend in {'.', '..'} or '/' in backend or chr(92) in backend:
        raise ConfigError('Invalid backend identity for graph templates.')
    presets = _template_presets_root(root).resolve()
    directory = (presets / backend).resolve()
    try:
        directory.relative_to(presets)
    except ValueError:
        raise ConfigError('Graph template backend directory is outside the presets root.') from None

    result: list[tuple[str, Path]] = []
    for path in sorted(directory.glob('workflow-*.json')):
        if path.name in {'workflow-training.json', 'workflow-inference.json', 'workflow-inference-review.json'}:
            continue
        try:
            resolved = path.resolve(strict=True)
            resolved.relative_to(directory)
            if not resolved.is_file():
                continue
        except (OSError, ValueError):
            # A preset entry must not resolve to an arbitrary external file.
            continue
        result.append((path.name, resolved))
    return result


def _template_entries(root: Path) -> list[_TemplateEntry]:
    modules = iter_backend_modules()
    entries: list[_TemplateEntry] = []
    for module in modules:
        backend = str(module.BACKEND)
        token = _id_token(backend)
        if bool(getattr(module, 'TRAINING_SUPPORTED', True)):
            entries.append(_TemplateEntry(f'generated.{token}.training', backend, module, 'training'))
        entries.append(_TemplateEntry(f'generated.{token}.inference', backend, module, 'inference'))
        entries.append(_TemplateEntry(
            f'generated.{token}.inference-review', backend, module, 'inference', review=True,
        ))
    for module in modules:
        backend = str(module.BACKEND)
        for filename, path in _preset_paths(root, backend):
            entries.append(_TemplateEntry(
                f'preset.{_id_token(backend)}.{_id_token(filename)}', backend, module, path=path,
            ))
    ids = [entry.template_id for entry in entries]
    if len(ids) != len(set(ids)):
        raise ConfigError('Graph template identities are not unique.')
    return entries


def _read_template_preset(path: Path) -> dict[str, Any]:
    graph = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(graph, dict):
        raise ConfigError(f'Graph template {path} must be a mapping with version {GRAPH_VERSION}.')
    version = graph.get('version')
    if type(version) is not int or version != GRAPH_VERSION:
        raise ConfigError(f'Graph template {path} must declare version {GRAPH_VERSION}; got {version!r}.')
    return graph


def _build_template_entry(
    root: Path, entry: _TemplateEntry, definitions: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if entry.path is not None:
        return _read_template_preset(entry.path)
    if entry.mode == 'training':
        return _template_graph(root, entry.backend, definitions)
    return _inference_template_graph(root, entry.backend, definitions, review=entry.review)


def _variant_text(value: Any) -> str | None:
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        return str(value)
    return None


def _template_descriptor(
    entry: _TemplateEntry, definitions: dict[str, dict[str, Any]] | None = None,
    *, graph: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if graph is None and entry.path is not None:
        graph = _read_template_preset(entry.path)
    if graph is None:
        name = str(entry.module.GRAPH_NAME)
        if entry.mode == 'training':
            name = f'{name} Training'
        elif entry.mode == 'inference':
            name = f'{name} Inference'
            if entry.review:
                name += ' + Review'
        definition = (definitions or {}).get(str(entry.module.MODEL_NODE_TYPE), {})
        variant = None
        for field in definition.get('fields', []):
            if isinstance(field, dict) and field.get('key') == 'model_variant':
                variant = _variant_text(field.get('default'))
                break
        mode = entry.mode
    else:
        name = graph['name']
        nodes = graph.get('nodes')
        variant = None
        if isinstance(nodes, list):
            model_type = str(entry.module.MODEL_NODE_TYPE)
            for node in nodes:
                if isinstance(node, dict) and node.get('type') == model_type:
                    params = node.get('params')
                    if isinstance(params, dict):
                        variant = _variant_text(params.get('model_variant'))
                    break
        if entry.path is None:
            mode = entry.mode
        elif isinstance(nodes, list):
            types = {node.get('type') for node in nodes if isinstance(node, dict)}
            if str(entry.module.TRAINER_NODE_TYPE) in types:
                mode = 'training'
            elif f'inference_{entry.backend}' in types:
                mode = 'inference'
            else:
                mode = None
        else:
            mode = None
    return {
        'id': entry.template_id, 'name': name, 'backend': entry.backend,
        'mode': mode, 'variant': variant,
    }


def _template_descriptors(
    root: Path, definitions: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    definitions = _node_type_map(root) if definitions is None else definitions
    return [_template_descriptor(entry, definitions) for entry in _template_entries(root)]


class MalformedTemplateId(ValueError):
    """A request does not contain a well-formed template identity."""


_TEMPLATE_ID = re.compile(
    r'(?:generated[.][A-Za-z0-9_-]+[.](?:training|inference|inference-review)|preset[.][A-Za-z0-9_-]+[.][A-Za-z0-9_-]+)'
)


def _template_by_id(
    root: Path, template_id: str, definitions: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    if not isinstance(template_id, str) or len(template_id) > 1024 or not _TEMPLATE_ID.fullmatch(template_id):
        raise MalformedTemplateId('Malformed template ID.')
    # Match an enumerated identity; never turn request input into a file path.
    for entry in _template_entries(root):
        if entry.template_id == template_id:
            graph = _build_template_entry(root, entry, definitions)
            return {**_template_descriptor(entry, definitions, graph=graph), 'graph': graph}
    return None


def _graph_templates(root: Path, definitions: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    # Retained for internal full-graph validation and existing generation callers.
    definitions = _node_type_map(root) if definitions is None else definitions
    templates: list[dict[str, Any]] = []
    for entry in _template_entries(root):
        graph = _build_template_entry(root, entry, definitions)
        templates.append({'name': graph['name'], 'graph': graph})
    return templates


def _template_graph(root: Path, backend: str, definitions: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    from arrietty.graph_normalize import _apply_default_layout

    module = get_backend_module(backend)
    definitions = _node_type_map(root) if definitions is None else definitions
    output_root = str((root / "output" / str(module.OUTPUT_SUFFIX)).resolve())
    target_is_source = _standalone_target_is_source(definitions)
    training_name = f'{module.GRAPH_NAME} Training'
    extra_nodes = module.build_template_extra_nodes(definitions, root)
    training_edges = _template_edges(module)
    inference_edges = _embedded_inference_edges(module, definitions)
    recipe_type = BACKEND_TO_RECIPE_NODE_TYPE.get(backend)
    if recipe_type:
        recipes = [node for node in extra_nodes if node.get("type") == recipe_type]
        if len(recipes) > 1:
            raise ValueError(f"{backend}: multiple template recipe nodes")
        recipe = recipes[0] if recipes else node_payload(definitions[recipe_type], "recipe")
        if not recipes:
            extra_nodes.append(recipe)
        if not any(edge["target"] == "trainer" and edge["target_port"] == "recipe" for edge in training_edges):
            training_edges.append({"source": recipe["id"], "source_port": "recipe", "target": "trainer", "target_port": "recipe"})
        inference_inputs = {port["key"] for port in definitions[f"inference_{backend}"]["inputs"]}
        if "recipe" in inference_inputs and not any(
            edge["target"] == "inference" and edge["target_port"] == "recipe" for edge in inference_edges
        ):
            inference_edges.append({"source": recipe["id"], "source_port": "recipe", "target": "inference", "target_port": "recipe"})
    graph = {
        "version": GRAPH_VERSION,
        "name": training_name,
        "nodes": [
            node_payload(
                definitions["dataset_source"], "dataset-source",
                hidden_fields=list(getattr(module, "DATASET_SOURCE_HIDDEN_FIELDS", [])),
            ),
            node_payload(
                definitions["dataset_validator"],
                "dataset-validator",
                {"target_backend": "connected", "check_files": True, "fail_on_error": True, "validation_only": False},
            ),
            node_payload(
                definitions["caption_policy"],
                "caption-policy",
                {"custom_tag": "mystyle", "all_instrumental": True},
            ),
            node_payload(
                definitions["clip_window"],
                "clip-window",
                dict(getattr(module, "CLIP_WINDOW_OVERRIDES", {})),
            ),
            node_payload(definitions[str(module.MODEL_NODE_TYPE)], "model"),
            node_payload(definitions[f"assets_{backend}"], "model-assets", dict(getattr(module, "ASSET_OVERRIDES", {}))),
            node_payload(
                definitions["lora_adapter"],
                "lora",
                dict(getattr(module, "LORA_OVERRIDES", {})),
            ),
            node_payload(
                definitions["adapter_targeting"],
                "adapter-targeting",
                {"target_modules": _format_adapter_targets(getattr(module, "ADAPTER_TARGETS", ""))},
            ),
            node_payload(
                definitions["optimizer"],
                "optimizer",
                dict(getattr(module, "OPTIMIZER_OVERRIDES", {})),
                hidden_fields=list(getattr(module, "OPTIMIZER_HIDDEN_FIELDS", [])),
            ),
            node_payload(
                definitions["lr_scheduler"],
                "scheduler",
                dict(getattr(module, "SCHEDULER_OVERRIDES", {})),
                hidden_fields=list(getattr(module, "SCHEDULER_HIDDEN_FIELDS", [])),
            ),
            node_payload(
                definitions[str(module.RUNTIME_NODE_TYPE)],
                "runtime",
                dict(getattr(module, "RUNTIME_OVERRIDES", {})),
                hidden_fields=["auto_download_checkpoints"],
            ),
            node_payload(
                definitions["model_optimization"],
                "model-optimization",
                dict(getattr(module, "OPTIMIZATION_OVERRIDES", {})),
                hidden_fields=optimization_hidden_fields(backend),
            ),
            node_payload(
                definitions["precompute_cache"],
                "precompute-cache",
                dict(getattr(module, "PRECOMPUTE_OVERRIDES", {})),
                hidden_fields=precompute_hidden_fields(backend),
            ),
            node_payload(
                definitions["training_log"],
                "training-log",
                dict(getattr(module, "LOG_OVERRIDES", {})),
                hidden_fields=logging_hidden_fields(backend),
            ),
            node_payload(
                definitions["checkpointing"],
                "checkpointing",
                dict(getattr(module, "CHECKPOINT_OVERRIDES", {})),
                hidden_fields=resume_hidden_fields(backend),
            ),
            node_payload(
                definitions["output_target"],
                "artifact-output",
                {"output_dir": str((root / "output" / str(module.OUTPUT_SUFFIX)).resolve())},
            ),
            node_payload(definitions["adapter_quality_gate"], "adapter-quality"),
            node_payload(definitions["adapter_quality_gate"], "inference-adapter-quality"),
            node_payload(
                definitions["sample_output"],
                "sample-output",
                dict(getattr(module, "SAMPLE_OVERRIDES", {})),
            ),
            node_payload(definitions[str(module.TRAINER_NODE_TYPE)], "trainer"),
            node_payload(
                definitions["sample_plan"],
                "sample-plan",
                {"prompt_id": "training-review", "seed": 42, "duration_seconds": 10},
            ),
            node_payload(
                definitions["checkpoint_index"],
                "checkpoint-stack",
                {"workflow_name": training_name, "run_scope": "all"},
            ),
            node_payload(
                definitions["evaluation_matrix"],
                "checkpoint-audio-evaluator",
                {"evaluate_saved_checkpoints": True, "compare_base": True, "compare_base_once": True},
            ),
            node_payload(definitions["audio_quality_gate"], "audio-quality"),
            node_payload(
                definitions["generation_prompt"], "generation-prompt",
                dict(getattr(module, "GENERATION_PROMPT_OVERRIDES", {})),
            ),
            node_payload(
                definitions[f"inference_{backend}"],
                "inference",
                {"compare_base": True, "output_policy": "run_relative",
                 "workflow_output_dir": "" if target_is_source else output_root},
            ),
            node_payload(
                definitions[getattr(module, "SAMPLE_REVIEW_NODE_TYPE", "epoch_sample_stack")],
                "sample-stack",
                {"workflow_name": training_name, "run_scope": "all"},
            ),
            node_payload(
                definitions["training_monitor"],
                "training-monitor",
                {"workflow_name": training_name, "window_points": 120},
            ),
            node_payload(definitions["training_preflight"], "training-preflight"),
            *extra_nodes,
        ],
        "edges": [*training_edges, *inference_edges],
    }
    existing_nodes = {node["id"]: node for node in graph["nodes"]}
    inference_nodes = getattr(module, "build_inference_extra_nodes", module.build_template_extra_nodes)(definitions, root)
    for node in inference_nodes:
        existing = existing_nodes.get(node["id"])
        if existing is not None:
            if existing["type"] != node["type"]:
                raise ValueError(f"{backend}: inference node {node['id']} conflicts with {existing['type']}")
        else:
            graph["nodes"].append(node)
            existing_nodes[node["id"]] = node
    if getattr(module, "SYMBOLIC_DATA_ONLY", False) or getattr(module, "DIRECT_DATA_ONLY", False):
        datasetless = not getattr(module, "DATASET_MANIFEST_INPUT", False)
        audio_only_nodes = {"sample-plan", "checkpoint-audio-evaluator", "audio-quality", "generation-prompt"}
        if datasetless:
            audio_only_nodes |= {"dataset-source", "dataset-validator", "caption-policy", "clip-window"}
        inference_inputs = {port["key"] for port in definitions[f"inference_{backend}"]["inputs"]}
        if "generation" in inference_inputs:
            audio_only_nodes.remove("generation-prompt")
        graph["nodes"] = [node for node in graph["nodes"] if node["id"] not in audio_only_nodes]
        graph["edges"] = [edge for edge in graph["edges"]
                          if edge["source"] not in audio_only_nodes and edge["target"] not in audio_only_nodes
                          and not (edge["target"] == "inference" and edge["target_port"] == "symbolic_data")]
        graph["edges"].append({"source": "sample-output", "source_port": "samples",
                               "target": "sample-stack", "target_port": "samples"})
    _clear_template_backend_outputs(graph, backend)
    _hide_owned_template_recipe_fields(graph, backend, definitions)
    # `node_payload` has already resolved every catalog definition's canvas
    # position.  Preserve those positions here: recomputing them by node type
    # discards backend-specific policy positions and stacks unknown types at the
    # generic (120, 120) fallback.
    _apply_default_layout(graph, preserve_existing=True, avoid_collisions=True)
    return graph


def _format_adapter_targets(value: Any) -> str:
    if isinstance(value, str):
        # PEFT's all-linear is a selector, not a module-name suffix list. An
        # empty Arrietty field preserves the runtime's all-linear default.
        if value == "all-linear":
            return ""
        return value
    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(item).strip() for item in value if str(item).strip())
    return str(value or "")


def _inference_template_graph(
    root: Path, backend: str, definitions: dict[str, dict[str, Any]] | None = None,
    *, review: bool = False,
) -> dict[str, Any]:
    from arrietty.graph_normalize import _apply_default_layout
    from arrietty.inference_capabilities import unsupported_prompt_fields

    module = get_backend_module(backend)
    definitions = _node_type_map(root) if definitions is None else definitions
    output_root = str((root / "output" / str(module.OUTPUT_SUFFIX)).resolve())
    target_is_source = _standalone_target_is_source(definitions)
    training_name = f'{module.GRAPH_NAME} Training'
    name = f'{module.GRAPH_NAME} Inference' + (' + Review' if review else '')
    inference_type = f"inference_{backend}"
    prompt_definition = definitions["generation_prompt"]
    prompt_hidden = unsupported_prompt_fields(
        backend,
        [str(field["key"]) for field in prompt_definition.get("fields", [])],
    )
    inference_nodes = getattr(module, "build_inference_extra_nodes", module.build_template_extra_nodes)(definitions, root)
    inference_edges_builder = getattr(module, "build_inference_extra_edges", None)
    inference_edges = (
        inference_edges_builder()
        if callable(inference_edges_builder)
        else [
            {**edge, "target": "inference" if edge["target"] == "trainer" else edge["target"]}
            for edge in module.build_template_extra_edges()
        ]
    )
    recipe_type = BACKEND_TO_RECIPE_NODE_TYPE.get(backend)
    inference_inputs = {port["key"] for port in definitions[inference_type]["inputs"]}
    if recipe_type and "recipe" in inference_inputs:
        recipes = [node for node in inference_nodes if node.get("type") == recipe_type]
        if len(recipes) > 1:
            raise ValueError(f"{backend}: multiple inference template recipe nodes")
        recipe = recipes[0] if recipes else node_payload(definitions[recipe_type], "recipe")
        if not recipes:
            inference_nodes.append(recipe)
        if not any(edge["target"] == "inference" and edge["target_port"] == "recipe" for edge in inference_edges):
            inference_edges.append({"source": recipe["id"], "source_port": "recipe", "target": "inference", "target_port": "recipe"})
    manifest_nodes = (
        [node_payload(definitions["dataset_source"], "dataset-source", {"manifest_csv": ""})]
        if backend in INFERENCE_MANIFEST_BACKENDS
        else []
    )
    manifest_edges = (
        [{"source": "dataset-source", "source_port": "dataset_source",
          "target": "inference", "target_port": "dataset_source"}]
        if backend in INFERENCE_MANIFEST_BACKENDS
        else []
    )
    graph = {
        "version": GRAPH_VERSION,
        "name": name,
        "nodes": [
            *manifest_nodes,
            node_payload(definitions[str(module.MODEL_NODE_TYPE)], "model"),
            node_payload(definitions[f"assets_{backend}"], "model-assets", dict(getattr(module, "ASSET_OVERRIDES", {}))),
            node_payload(
                definitions[str(module.RUNTIME_NODE_TYPE)],
                "runtime",
                dict(getattr(module, "RUNTIME_OVERRIDES", {})),
                hidden_fields=[
                    "auto_download_checkpoints",
                    "batch_size",
                    "gradient_accumulation",
                    "epochs",
                    "max_grad_norm",
                    "num_workers",
                    "gradient_checkpointing",
                    "offload_encoder",
                ],
            ),
            node_payload(
                definitions["model_optimization"],
                "model-optimization",
                dict(getattr(module, "OPTIMIZATION_OVERRIDES", {})),
                hidden_fields=optimization_hidden_fields(backend, "generate"),
            ),
            node_payload(
                definitions["checkpoint_index"],
                "checkpoint-stack",
                {"workflow_name": training_name, "run_scope": "all"},
            ),
            node_payload(
                prompt_definition, "generation-prompt",
                dict(getattr(module, "GENERATION_PROMPT_OVERRIDES", {})),
                hidden_fields=prompt_hidden,
            ),
            node_payload(definitions["adapter_quality_gate"], "adapter-quality"),
            *([node_payload(definitions["output_target"], "artifact-output", {"output_dir": output_root})]
              if target_is_source else []),
            node_payload(definitions[inference_type], "inference", {
                "compare_base": True,
                "output_policy": "run_relative",
                "workflow_output_dir": "" if target_is_source else output_root,
            }),
            node_payload(definitions["audio_quality_gate"], "audio-quality"),
            node_payload(
                definitions[getattr(module, "SAMPLE_REVIEW_NODE_TYPE", "epoch_sample_stack")],
                "sample-stack",
                {"workflow_name": name, "run_scope": "all"},
            ),
            node_payload(
                definitions["training_monitor"],
                "inference-monitor",
                {"workflow_name": name, "window_points": 120},
            ),
            *inference_nodes,
        ],
        "edges": [
            *manifest_edges,
            *([{"source": "artifact-output", "source_port": "artifacts", "target": "inference", "target_port": "workflow_output"}]
              if target_is_source else []),
            {"source": "model", "source_port": "model", "target": "inference", "target_port": "model"},
            {"source": "model-assets", "source_port": "assets", "target": "inference", "target_port": "assets"},
            {"source": "runtime", "source_port": "runtime", "target": "inference", "target_port": "runtime"},
            {"source": "model-optimization", "source_port": "optimization", "target": "inference", "target_port": "optimization"},
            {"source": "checkpoint-stack", "source_port": "checkpoints", "target": "adapter-quality", "target_port": "checkpoints"},
            {"source": "adapter-quality", "source_port": "checkpoints", "target": "inference", "target_port": "checkpoints"},
            {"source": "generation-prompt", "source_port": "prompt", "target": "inference", "target_port": "generation"},
            {"source": "inference", "source_port": "samples", "target": "audio-quality", "target_port": "samples"},
            {"source": "audio-quality", "source_port": "samples", "target": "sample-stack", "target_port": "samples"},
            {"source": "inference", "source_port": "metrics", "target": "inference-monitor", "target_port": "metrics"},
            *inference_edges,
        ],
    }
    no_generation_prompt = bool(getattr(module, 'NO_GENERATION_PROMPT', False))
    if getattr(module, 'SYMBOLIC_DATA_ONLY', False) or no_generation_prompt:
        graph['nodes'] = [node for node in graph['nodes'] if node['id'] != 'generation-prompt']
        graph['edges'] = [edge for edge in graph['edges']
                          if edge['source'] != 'generation-prompt' and edge['target'] != 'generation-prompt']
    if _symbolic_inference_output(module):
        _omit_symbolic_audio_review(graph)
    if not review:
        graph = _simple_inference_from_review(graph, module)
    _clear_template_backend_outputs(graph, backend)
    _hide_owned_template_recipe_fields(graph, backend, definitions, inference_only=True)
    _apply_default_layout(graph, preserve_existing=True, avoid_collisions=True)
    return graph


def _template_edges(module: Any) -> list[dict[str, str]]:
    return [
        {"source": "dataset-source", "source_port": "dataset_source", "target": "dataset-validator", "target_port": "dataset_source"},
        {"source": "dataset-validator", "source_port": "dataset_source", "target": "caption-policy", "target_port": "dataset_source"},
        {"source": "caption-policy", "source_port": "dataset_recipe", "target": "clip-window", "target_port": "dataset_recipe"},
        {"source": "clip-window", "source_port": "dataset", "target": "trainer", "target_port": "dataset"},
        {"source": "model", "source_port": "model", "target": "lora", "target_port": "model"},
        {"source": "model-assets", "source_port": "assets", "target": "trainer", "target_port": "assets"},
        {"source": "lora", "source_port": "adapter", "target": "adapter-targeting", "target_port": "adapter"},
        {"source": "adapter-targeting", "source_port": "adapter", "target": "optimizer", "target_port": "adapter"},
        {"source": "optimizer", "source_port": "optimizer", "target": "scheduler", "target_port": "optimizer"},
        {"source": "scheduler", "source_port": "scheduler", "target": "trainer", "target_port": "scheduler"},
        {"source": "runtime", "source_port": "runtime", "target": "training-log", "target_port": "runtime"},
        {"source": "training-log", "source_port": "runtime", "target": "trainer", "target_port": "runtime"},
        {"source": "checkpointing", "source_port": "checkpointing", "target": "trainer", "target_port": "checkpointing"},
        {"source": "model-optimization", "source_port": "optimization", "target": "trainer", "target_port": "optimization"},
        {"source": "precompute-cache", "source_port": "cache", "target": "trainer", "target_port": "precompute_cache"},
        {"source": "trainer", "source_port": "artifacts", "target": "adapter-quality", "target_port": "artifacts"},
        {"source": "adapter-quality", "source_port": "artifacts", "target": "artifact-output", "target_port": "artifacts"},
        {"source": "trainer", "source_port": "samples", "target": "sample-output", "target_port": "samples"},
        {"source": "sample-plan", "source_port": "plan", "target": "sample-output", "target_port": "plan"},
        {"source": "artifact-output", "source_port": "artifacts", "target": "checkpoint-stack", "target_port": "artifacts"},
        {"source": "checkpoint-stack", "source_port": "checkpoints", "target": "checkpoint-audio-evaluator", "target_port": "checkpoints"},
        {"source": "sample-plan", "source_port": "plan", "target": "checkpoint-audio-evaluator", "target_port": "plan"},
        {"source": "checkpoint-audio-evaluator", "source_port": "samples", "target": "audio-quality", "target_port": "samples"},
        {"source": "sample-output", "source_port": "samples", "target": "audio-quality", "target_port": "samples"},
        {"source": "audio-quality", "source_port": "samples", "target": "sample-stack", "target_port": "samples"},
        {"source": "sample-plan", "source_port": "plan", "target": "sample-stack", "target_port": "plan"},
        {"source": "trainer", "source_port": "metrics", "target": "training-monitor", "target_port": "metrics"},
        *module.build_template_extra_edges(),
    ]


def _embedded_inference_edges(module: Any, definitions: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
    inputs = {port["key"] for port in definitions[f"inference_{module.BACKEND}"]["inputs"]}
    builder = getattr(module, "build_inference_extra_edges", None)
    if callable(builder):
        extra_edges = builder()
    else:
        extra_edges = [
            {**edge, "target": "inference" if edge["target"] == "trainer" else edge["target"]}
            for edge in module.build_template_extra_edges()
            if edge["target"] != "trainer" or edge["target_port"] in inputs
        ]
    edges = [
        {"source": "model", "source_port": "model", "target": "inference", "target_port": "model"},
        {"source": "model-assets", "source_port": "assets", "target": "inference", "target_port": "assets"},
        {"source": "runtime", "source_port": "runtime", "target": "inference", "target_port": "runtime"},
        {"source": "model-optimization", "source_port": "optimization", "target": "inference", "target_port": "optimization"},
        {"source": "checkpoint-stack", "source_port": "checkpoints", "target": "inference-adapter-quality", "target_port": "checkpoints"},
        {"source": "inference-adapter-quality", "source_port": "checkpoints", "target": "inference", "target_port": "checkpoints"},
    ]
    if _standalone_target_is_source(definitions):
        edges.append({"source": "artifact-output", "source_port": "artifacts",
                      "target": "inference", "target_port": "workflow_output"})
    if "generation" in inputs and not any(
        edge["target"] == "inference" and edge["target_port"] == "generation" for edge in extra_edges
    ):
        edges.append({"source": "generation-prompt", "source_port": "prompt", "target": "inference", "target_port": "generation"})
    return [*edges, *extra_edges]
