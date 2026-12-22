from copy import deepcopy
from pathlib import Path

import pytest

from arrietty.graph_catalog import _node_type_map
from arrietty.graph_field_help import apply_graph_field_help
from arrietty.model_backends.registry import iter_backend_modules


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def catalog():
    return _node_type_map(ROOT)


@pytest.fixture(scope='module')
def annotated(catalog):
    before = deepcopy(catalog)
    result = apply_graph_field_help(catalog)
    assert catalog == before
    return result


def _field(definitions, node_type, key):
    return next(field for field in definitions[node_type]['fields'] if field.get('key') == key)


def _has_help(field):
    return isinstance(field.get('help'), str) and bool(field['help'].strip())


# Independent role/key coverage manifest, based on the 32 inventoried groups.
_SHARED_GROUPS = (
    ('model_source', 'model_variant'),
    ('model_source', 'checkpoints_dir'),
    ('model_source', 'vendor_repo source_dir source_path'),
    ('model_source data_policy base_initialization', 'checkpoint_path model_checkpoint vae_checkpoint diffusion_checkpoint acoustic_checkpoint pitch_checkpoint vocoder_checkpoint dit_path dav_decoder_path dav_encoder_path bridge_path ae_checkpoint_path base_checkpoint_path vocoder_path text_encoder_snapshot'),
    ('model_source adapter_source base_initialization', 'base_model vae_model ar_model text_encoder'),
    ('model_source', 'asset_manifest'),
    ('model_source backend_recipe tracking_policy', 'cache_dir model_cache_dir'),
    ('backend_recipe preprocess_policy', 'tokenizer_model'),
    ('checkpoint_collection', 'workflow_name run_scope'),
    ('checkpoint_policy', 'resume_from'),
    ('adapter_source', 'adapter_path checkpoint_step'),
    ('sample_collection', 'evaluate_saved_checkpoints compare_base seeds_per_prompt'),
    ('eval_prompt sample_plan', 'lyrics style_prompt'),
    ('prompt_policy sampler_policy', 'prompt negative_prompt'),
    ('sampler_policy prompt_policy eval_prompt sample_plan conditioning_policy', 'duration_seconds duration seconds preview_seconds generate_seconds audio_seconds'),
    ('sampler_policy prompt_policy', 'max_audio_length_ms max_audio_seconds max_seconds'),
    ('prompt_policy conditioning_policy sampler_policy backend_recipe', 'prompt_duration_seconds prompt_seconds conditioning_seconds style_excerpt_seconds audio_prompt_len'),
    ('sampler_policy timestep_policy conditioning_policy eval_prompt sample_plan', 'steps inference_steps num_inference_steps sample_steps sampling_steps nfe_steps ode_steps denoise_steps k_step gibbs_steps decoder_steps'),
    ('sampler_policy prompt_policy conditioning_policy eval_prompt sample_plan', 'temperature semantic_temperature coarse_temperature pitch_temperature rhythm_temperature timing_temperature'),
    ('sampler_policy guidance_policy conditioning_policy eval_prompt sample_plan', 'cfg_ratio cfg_scale cfg_strength guidance_scale guidance_text guidance_control guidance_audio ds_cfg_strength spk_cfg_strength skip_cfg_strength'),
    ('sampler_policy', 'rescale_cfg cfg_rescale'),
    ('sampler_policy eval_prompt sample_plan', 'seed'),
    ('sampler_policy conditioning_policy', 'top_k topk top_p min_p typical_filtering typical_mass repetition_penalty'),
    ('sampler_policy prompt_policy', 'max_new_tokens max_tokens max_gen_len generate_tokens decode_length max_generated_patches max_patch max_new_events max_events'),
    ('sampler_policy prompt_policy', 'candidates num_outputs num_samples tunes scores'),
    ('sampler_policy', 'sampler_type method solver'),
    ('sampler_policy', 'sigma_min sigma_max'),
    ('prompt_policy sampler_policy audio_pair_policy', 'source_path source_audio source_wav_path init_audio init_audio_path source_audio_end'),
    ('prompt_policy conditioning_policy audio_pair_policy sampler_policy backend_recipe preprocess_policy eval_prompt sample_plan', 'reference_path reference_audio ref_audio reference_wav_path prompt_audio_path'),
    ('prompt_policy sampler_policy conditioning_policy', 'midi_path input_midi midi_source prompt_midi primer_midi prime_midi melody_midi condition_midi source_midi_path score_path'),
    ('prompt_policy sampler_policy conditioning_policy', 'condition_path video_path audio_condition_path variation_source rhythm_wav timbre_wav melody_path'),
    ('conditioning_policy', 'prompt_audio_column auto_prompt_column'),
)

# The inventory calls the MiniMax node model_minimax_music3_rvq; the actual
# catalog type is minimax_music3_rvq. AudioX currently lacks the two edit fields.
_REQUIRED = {
    'dataset_source': ('dataset_source_origin', 'manifest_csv dataset_json audio_dir yue_jsonl'),
    'checkpointing': ('checkpoint_policy', 'resume_from'),
    'adapter_source': ('adapter_source', 'adapter_path checkpoint_step'),
    'checkpoint_index': ('checkpoint_collection', 'workflow_name run_scope'),
    'evaluation_matrix': ('sample_collection', 'evaluate_saved_checkpoints compare_base seeds_per_prompt'),
    'model_acestep': ('model_source', 'base_model'),
    'model_deepafx_st': ('model_source', 'asset_manifest'),
    'model_ezaudio': ('model_source', 'asset_manifest model_config vae_config'),
    'model_lada_band': ('model_source', 'codec_component_root'),
    'minimax_music3_rvq': ('adapter_source', 'ar_adapter_path ar_model'),
    'diffsinger_data': ('data_policy', 'vocoder_config'),
    'yue_recipe': ('backend_recipe', 'tokenizer_model prompt_start_time prompt_end_time'),
    'yue_mmap_prep': ('preprocess_policy', 'tokenizer_model prompt_start_time prompt_end_time'),
    'model_yue2': ('model_source', 'vae_model'),
    'mulacover_source': ('conditioning_policy', 'conditioning_mode'),
    'musicvae_prompt': ('prompt_policy', 'mode input_midi_end'),
    'coconet_completion': ('sampler_policy', 'completion_mode schedule_pmin schedule_pmax schedule_alpha'),
    'dance_diffusion_sampling': ('sampler_policy', 'generation_mode'),
    'songgeneration_output_mode': ('generation_mode_policy', 'generate_type'),
    'tcsinger_score': ('prompt_policy', 'mode'),
    'moonbeam_sampling': ('prompt_policy', 'generation_mode conditional_adapter_path indexed_tokens_path metadata_json'),
    'diffsinger_prompt': ('prompt_policy', 'input_json'),
    'text2score_plan': ('prompt_policy', 'plan'),
    'melodyt5_score': ('prompt_policy', 'input_abc'),
    'nsynth_reconstruction': ('prompt_policy', 'source_audio_end'),
    'midigpt_sampling': ('prompt_policy', 'adapter_path'),
    'audiox_prompt': ('prompt_policy', 'edit_start edit_end'),
    'ezaudio_prompt': ('prompt_policy', 'edit_start edit_end'),
    'ming_omni_tts_sampling': ('sampler_policy', 'cfg sigma temperature'),
    'acestep_timestep': ('timestep_policy', 'shift'),
    'audiox_sampling': ('sampler_policy', 'init_noise_level mask_cropfrom mask_pastefrom mask_pasteto'),
    'tria_sampling': ('sampler_policy', 'mask_temperature causal_bias'),
    'lada_band_sampling': ('sampler_policy', 'mask_temperature'),
    'rule_guided_music_sampling': ('prompt_policy', 'guidance_start guidance_end guidance_interval target_rules_json rule_weights_json'),
    'musecoco_sampling': ('sampler_policy', 'positions'),
    'magnet_sampling': ('sampler_policy', 'decoding_steps'),
    'musika_sampling': ('sampler_policy', 'truncation'),
    'songbloom_prompt': ('prompt_policy', 'prompt_seconds'),
    'rave_source': ('prompt_policy', 'temperature'),
}


def test_all_registered_backend_variants_have_help(catalog):
    modules = list(iter_backend_modules())
    backends = {str(module.BACKEND) for module in modules}
    assert len(modules) == len(backends) == 172
    seen = {}
    for node_type, node in catalog.items():
        backend = node.get('backend')
        if node.get('role') != 'model_source' or backend not in backends:
            continue
        variants = [field for field in node['fields'] if field.get('key') == 'model_variant']
        assert len(variants) == 1, node_type
        assert backend not in seen, backend
        seen[backend] = node_type
        assert _has_help(_field(catalog, node_type, 'model_variant')), node_type
    assert set(seen) == backends


def test_inventoried_role_and_exact_key_groups(catalog):
    assert len(_SHARED_GROUPS) == 32
    for role_text, key_text in _SHARED_GROUPS:
        roles, keys = set(role_text.split()), set(key_text.split())
        hits = 0
        for node_type, node in catalog.items():
            if node.get('role') not in roles:
                continue
            for index, field in enumerate(node.get('fields', [])):
                if field.get('key') not in keys:
                    continue
                hits += 1
                assert _has_help(catalog[node_type]['fields'][index]), (node_type, field['key'])
        assert hits, (role_text, key_text)


def test_explicit_required_manifest(catalog):
    assert sum(len(keys.split()) for _, keys in _REQUIRED.values()) == 72
    missing = set()
    for node_type, (role, key_text) in _REQUIRED.items():
        assert node_type in catalog
        assert catalog[node_type].get('role') == role
        for key in key_text.split():
            matches = [field for field in catalog[node_type]['fields'] if field.get('key') == key]
            if not matches:
                missing.add((node_type, key))
                continue
            assert len(matches) == 1, (node_type, key)
            assert _has_help(_field(catalog, node_type, key)), (node_type, key)
    assert missing <= {('audiox_prompt', 'edit_start'), ('audiox_prompt', 'edit_end')}


def test_catalog_changes_only_field_help_and_is_idempotent(catalog, annotated):
    assert catalog.keys() == annotated.keys()
    for node_type, before in catalog.items():
        after = annotated[node_type]
        assert before.keys() == after.keys()
        for name, value in before.items():
            if name != 'fields':
                assert after[name] == value, (node_type, name)
        old_fields, new_fields = before.get('fields'), after.get('fields')
        if not isinstance(old_fields, list):
            assert old_fields == new_fields
            continue
        assert len(old_fields) == len(new_fields), node_type
        for old, new in zip(old_fields, new_fields):
            if not isinstance(old, dict):
                assert old == new
                continue
            assert {k: v for k, v in old.items() if k != 'help'} == {k: v for k, v in new.items() if k != 'help'}, node_type
            help_value = old.get('help')
            if help_value is not None and (not isinstance(help_value, str) or help_value.strip()):
                assert new.get('help') == help_value, (node_type, old.get('key'))
    assert apply_graph_field_help(annotated) == annotated


def test_real_existing_notes_and_unrelated_fields_are_preserved(catalog, annotated):
    existing_notes = (
        ('model_songbloom', 'model_variant'),
        ('model_mulacover', 'checkpoints_dir'),
        ('model_mulacover', 'source_dir'),
        ('model_musegran', 'checkpoints_dir'),
        ('model_vampnet', 'stage'),
        ('checkpointing', 'resume_mode'),
        ('checkpointing', 'save_every'),
        ('generation_prompt', 'reference_audio'),
        ('generation_prompt', 'candidate_count'),
        ('inference_stable_audio3', 'lora_strength'),
        ('anticipatory_infill', 'source_midi_path'),
        ('yue2_sampling', 'score'),
    )
    for node_type, key in existing_notes:
        original = _field(catalog, node_type, key)
        assert _has_help(original)
        assert _field(annotated, node_type, key)['help'] == original['help']
    unrelated = (
        ('optimizer', 'learning_rate'),
        ('evaluation_coverage_report', 'seed'),
        ('stable_audio3_lora', 'steps'),
        ('precompute_cache', 'cache_dir'),
        ('clip_window', 'max_duration'),
        ('model_deepafx_st', 'max_steps'),
        ('songbloom_sketch', 'sketch_seed'),
    )
    for node_type, key in unrelated:
        assert _field(annotated, node_type, key) == _field(catalog, node_type, key)


def test_special_cases_backed_by_catalog_labels(catalog, annotated):
    sentinels = (
        ('rave_source', 'temperature', '0', 'mean'),
        ('coconet_completion', 'gibbs_steps', '0', 'slot'),
        ('ddsp_piano_score', 'max_seconds', '0', 'whole'),
        ('vampnet_sampling', 'top_p', '0', 'off'),
        ('music_transformer_prompt', 'top_k', '-1', 'disabl'),
        ('sonicmaster_sampling', 'guidance_scale', '1.0', 'disabl'),
    )
    for node_type, key, value, meaning in sentinels:
        label = _field(catalog, node_type, key)['label'].lower()
        help_text = _field(annotated, node_type, key)['help'].lower()
        assert value in label and meaning in label
        assert value in help_text and meaning in help_text
    for key in ('cfg', 'sigma', 'temperature'):
        original = _field(catalog, 'ming_omni_tts_sampling', key)
        help_text = _field(annotated, 'ming_omni_tts_sampling', key)['help'].lower()
        assert original['kind'] == 'string' and original['default'] == ''
        assert 'empty' in help_text and 'task default' in help_text
    assert 'checkout' in _field(annotated, 'model_deepafx_st', 'source_path')['help'].lower()
    assert 'recording' in _field(annotated, 'ddsp_svc_source', 'source_path')['help'].lower()
    ultimate = _field(annotated, 'model_ultimate_drums', 'source_dir')['help'].lower()
    assert 'asset' in ultimate and 'checkout' not in ultimate
    assert 'maximum' in _field(catalog, 'songgen_sampling', 'duration_seconds')['label'].lower()
    assert 'limit' in _field(annotated, 'songgen_sampling', 'duration_seconds')['help'].lower()


def test_shared_input_fields_copy_isolation_falsy_values_and_exact_scope():
    shared = {'key': 'source_path', 'default': '', 'options': [0, False, '', None], 'extra': {'items': [1]}}
    original = {
        'model_case': {
            'type': 'model_case', 'role': 'model_source', 'category': 'model',
            'capability_contract': {'features': [{'ready': False}]},
            'fields': [
                shared,
                {'key': 'model_variant', 'help': 'Caller supplied help.', 'default': 0, 'options': [0, False, '', None]},
                {'key': 'checkpoints_dir', 'help': '  ', 'default': False, 'options': []},
                {'key': 'model_variant_extra'},
                {'key': 'seed'},
            ],
        },
        'prompt_case': {'type': 'prompt_case', 'role': 'prompt_policy', 'fields': [shared, {'key': 'top_k'}]},
        'wrong_case': {'type': 'wrong_case', 'role': 'training_sink', 'fields': [shared, {'key': 'model_variant'}, {'key': 'steps'}, {'key': 'seed'}]},
        'model_acestep': {'type': 'model_acestep', 'role': 'model_source', 'fields': [{'key': 'base_model', 'help': 'Caller owns this note.', 'default': ''}]},
    }
    before = deepcopy(original)
    result = apply_graph_field_help(original)
    assert original == before and 'help' not in shared
    model_fields = result['model_case']['fields']
    prompt_fields = result['prompt_case']['fields']
    assert model_fields[0] is not shared and prompt_fields[0] is not shared
    assert model_fields[0] is not prompt_fields[0]
    assert _has_help(model_fields[0]) and _has_help(prompt_fields[0])
    assert model_fields[0]['help'] != prompt_fields[0]['help']
    assert model_fields[1]['help'] == 'Caller supplied help.'
    assert result['model_acestep']['fields'][0]['help'] == 'Caller owns this note.'
    assert type(model_fields[1]['default']) is int and model_fields[1]['default'] == 0
    assert type(model_fields[1]['options'][0]) is int
    assert model_fields[1]['options'][1] is False
    assert model_fields[1]['options'][2] == '' and model_fields[1]['options'][3] is None
    assert _has_help(model_fields[2]) and model_fields[2]['default'] is False and model_fields[2]['options'] == []
    assert 'help' not in model_fields[3] and 'help' not in model_fields[4]
    assert 'help' not in prompt_fields[1]
    assert all('help' not in field for field in result['wrong_case']['fields'])
    assert apply_graph_field_help(result) == result
    model_fields[0]['options'].append('changed')
    model_fields[0]['extra']['items'].append(2)
    result['model_case']['capability_contract']['features'][0]['ready'] = True
    assert original == before
    assert prompt_fields[0]['options'] == [0, False, '', None]
    assert prompt_fields[0]['extra']['items'] == [1]
