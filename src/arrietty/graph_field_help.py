'''Shared, metadata-only field help for graph catalog definitions.'''
from __future__ import annotations

from copy import deepcopy
from typing import Any

_VARIANT = 'Choose the listed model variant for this workflow. Use matching assets; a catalog choice does not establish their availability or compatibility.'
_CHECKPOINT_ROOT = 'Choose the model checkpoint or asset root. Keep its contents consistent with the selected variant; the path alone does not verify the assets.'
_CHECKOUT = 'Choose the backend source checkout, separate from the model assets. Use a revision compatible with the configured integration.'
_COMPONENT = 'Choose the local path for the component named by this field. Keep it compatible with the selected model and related assets; accepted layouts depend on the backend.'
_CACHE = 'Choose the local cache location for model assets. This setting does not by itself select a different model.'
_TOKENIZER = 'Choose the tokenizer model file for this preparation node. Keep it compatible with the preparation setup and resulting data; accepted formats depend on the backend.'
_DURATION = 'Set the requested output duration in seconds. The actual length can depend on the model and decoder.'
_EXCERPT = 'Set the length of the named prompt or conditioning input, rather than the output length. Handling and units depend on the node.'
_STEPS = 'Set the number of sampler, solver or decoder iterations named by this field. Counts are model-specific and are not seconds.'
_TEMPERATURE = 'Temperature adjusts randomness at the named sampling stage. Its effect and accepted values depend on the model; Seed is a separate setting.'
_GUIDANCE = 'Adjust the named conditioning-guidance contribution, not adapter strength. Its effect and scale depend on the backend.'
_RESCALE = 'Adjust guidance rescaling separately from guidance strength. Its effect and accepted values depend on the sampler.'
_SEED = 'Set the sampler random seed. Reusing a fixed seed helps compare the same setup, but does not guarantee identical output across runs or backends.'
_TOP_K = 'Restrict sampling to a number of highest-ranked candidates. Accepted values and disabling behavior depend on the backend.'
_TOP_P = 'Filter candidates using a cumulative-probability threshold. Accepted values and disabling behavior depend on the backend.'
_MIN_P = 'Filter candidates using a minimum-probability threshold. Its interpretation and accepted values depend on the backend.'
_BUDGET = 'Set a model-native generation budget. The field label gives its unit, such as tokens, events, patches or bars; it is not a duration in seconds.'
_OUTPUT_COUNT = 'Choose how many separate outputs this node generates. This does not set the length of each result.'
_METHOD = 'Choose a listed sampling method for this backend. Settings and step counts need not transfer between methods or models.'
_INPUT_AUDIO = 'Choose the input recording to process or use as starting material. Keep it separate from reference and output locations.'
_REFERENCE = 'Choose the reference for the condition named here. Its use and interaction with other inputs depend on the model; it is not an output location.'
_SCORE = 'Choose the score input indicated by this field. It is not an output path; its format and role depend on the node and selected mode.'
_CONDITION = 'Choose the input file supplying the named condition, not an output destination. Required combinations depend on the node and mode.'

# The cross-products below are deliberately limited to the inventoried roles and
# exact keys. The node exceptions below take precedence over these shared texts.
_ROLE_GROUPS = (
    (('model_source',), {
        'model_variant': _VARIANT,
        'checkpoints_dir': _CHECKPOINT_ROOT,
        'vendor_repo': _CHECKOUT,
        'source_dir': _CHECKOUT,
        'source_path': _CHECKOUT,
        'asset_manifest': 'Choose the manifest for this backend source or assets. Its expected contents and checks depend on the backend.',
    }),
    (('model_source', 'data_policy', 'base_initialization'), dict.fromkeys('checkpoint_path model_checkpoint vae_checkpoint diffusion_checkpoint acoustic_checkpoint pitch_checkpoint vocoder_checkpoint dit_path dav_decoder_path dav_encoder_path bridge_path ae_checkpoint_path base_checkpoint_path vocoder_path text_encoder_snapshot'.split(), _COMPONENT)),
    (('model_source', 'adapter_source', 'base_initialization'), {
        'base_model': 'Enter the base-model identifier for this setup. Accepted identifiers and compatibility depend on the backend.',
        'vae_model': 'Enter the VAE model identifier. Keep it compatible with the selected model and related assets.',
        'ar_model': 'Enter the autoregressive model identifier. Keep it compatible with the selected model and adapter.',
        'text_encoder': 'Enter the text-encoder model identifier. Keep it compatible with the selected model and related assets.',
    }),
    (('model_source', 'backend_recipe', 'tracking_policy'), dict.fromkeys(('cache_dir', 'model_cache_dir'), _CACHE)),
    (('backend_recipe', 'preprocess_policy'), {'tokenizer_model': _TOKENIZER}),
    (('checkpoint_collection',), {
        'workflow_name': 'Enter the workflow name whose saved checkpoints this collection should reference, rather than a checkpoint path.',
        'run_scope': 'Choose All or Latest to set the checkpoint collection run scope. How Latest selects saved entries depends on the collection binding.',
    }),
    (('checkpoint_policy',), {
        'resume_from': 'Choose a saved training checkpoint to resume. Accepted artifacts depend on Resume Mode and the backend; a standalone base model or inference adapter is not necessarily resumable.',
    }),
    (('adapter_source',), {
        'adapter_path': 'Choose the trained adapter artifact for the connected model, not the base checkpoint. Accepted layouts and compatibility depend on the backend.',
        'checkpoint_step': 'Use this to identify the adapter checkpoint step. Step resolution and the meaning of an empty value depend on the workflow.',
    }),
    (('sample_collection',), {
        'evaluate_saved_checkpoints': 'Include saved checkpoints from the connected checkpoint collection in the evaluation matrix.',
        'compare_base': 'Include a base-model comparison in the matrix, separate from saved adapter checkpoints.',
        'seeds_per_prompt': 'Set how many seeded samples are evaluated for each prompt. The evaluation setup determines which seeds are used.',
    }),
    (('eval_prompt', 'sample_plan'), {
        'lyrics': 'Enter the words to be sung here; put the desired sound or style in Style Prompt. Separate cases can use separate text.',
        'style_prompt': 'Describe the desired sound or style here; put sung words in Lyrics. Separate cases can use separate prompts.',
    }),
    (('prompt_policy', 'sampler_policy'), {
        'prompt': 'Describe the desired content, sound or instruction for this node. Supply separate audio, video or score inputs in their own fields.',
        'negative_prompt': 'Describe traits to reduce or avoid. The effect of negative text depends on the selected model and sampler.',
    }),
    (('sampler_policy', 'prompt_policy', 'eval_prompt', 'sample_plan', 'conditioning_policy'), dict.fromkeys('duration_seconds duration seconds preview_seconds generate_seconds audio_seconds'.split(), _DURATION)),
    (('sampler_policy', 'prompt_policy'), {
        'max_audio_length_ms': 'Set an upper audio-length limit in milliseconds, not a guaranteed target. The result can be shorter.',
        'max_audio_seconds': 'Set an upper audio-length limit in seconds, not a guaranteed target. The result can be shorter.',
        'max_seconds': 'Set an upper output-length limit in seconds, not a guaranteed target. The result can be shorter.',
    }),
    (('prompt_policy', 'conditioning_policy', 'sampler_policy', 'backend_recipe'), dict.fromkeys('prompt_duration_seconds prompt_seconds conditioning_seconds style_excerpt_seconds audio_prompt_len'.split(), _EXCERPT)),
    (('sampler_policy', 'timestep_policy', 'conditioning_policy', 'eval_prompt', 'sample_plan'), dict.fromkeys('steps inference_steps num_inference_steps sample_steps sampling_steps nfe_steps ode_steps denoise_steps k_step gibbs_steps decoder_steps'.split(), _STEPS)),
    (('sampler_policy', 'prompt_policy', 'conditioning_policy', 'eval_prompt', 'sample_plan'), dict.fromkeys('temperature semantic_temperature coarse_temperature pitch_temperature rhythm_temperature timing_temperature'.split(), _TEMPERATURE)),
    (('sampler_policy', 'guidance_policy', 'conditioning_policy', 'eval_prompt', 'sample_plan'), dict.fromkeys('cfg_ratio cfg_scale cfg_strength guidance_scale guidance_text guidance_control guidance_audio ds_cfg_strength spk_cfg_strength skip_cfg_strength'.split(), _GUIDANCE)),
    (('sampler_policy',), dict.fromkeys(('rescale_cfg', 'cfg_rescale'), _RESCALE)),
    (('sampler_policy', 'eval_prompt', 'sample_plan'), {'seed': _SEED}),
    (('sampler_policy', 'conditioning_policy'), {
        'top_k': _TOP_K,
        'topk': _TOP_K,
        'top_p': _TOP_P,
        'min_p': _MIN_P,
        'typical_filtering': 'Enable or disable typical-candidate filtering for this sampler. Its effect depends on the backend.',
        'typical_mass': 'Set the probability mass used by typical filtering. Its interpretation depends on the sampler.',
        'repetition_penalty': 'Adjust the penalty for repeated candidates during sampling. Its neutral value and scale depend on the backend.',
    }),
    (('sampler_policy', 'prompt_policy'), dict.fromkeys('max_new_tokens max_tokens max_gen_len generate_tokens decode_length max_generated_patches max_patch max_new_events max_events'.split(), _BUDGET)),
    (('sampler_policy', 'prompt_policy'), dict.fromkeys('candidates num_outputs num_samples tunes scores'.split(), _OUTPUT_COUNT)),
    (('sampler_policy',), dict.fromkeys(('sampler_type', 'method', 'solver'), _METHOD)),
    (('sampler_policy',), {
        'sigma_min': 'Set the lower sigma bound for the sampler. Its scale and valid combinations depend on the selected sampler.',
        'sigma_max': 'Set the upper sigma bound for the sampler. Its scale and valid combinations depend on the selected sampler.',
    }),
    (('prompt_policy', 'sampler_policy', 'audio_pair_policy'), dict.fromkeys('source_path source_audio source_wav_path init_audio init_audio_path source_audio_end'.split(), _INPUT_AUDIO)),
    (('prompt_policy', 'conditioning_policy', 'audio_pair_policy', 'sampler_policy', 'backend_recipe', 'preprocess_policy', 'eval_prompt', 'sample_plan'), dict.fromkeys('reference_path reference_audio ref_audio reference_wav_path prompt_audio_path'.split(), _REFERENCE)),
    (('prompt_policy', 'sampler_policy', 'conditioning_policy'), dict.fromkeys('midi_path input_midi midi_source prompt_midi primer_midi prime_midi melody_midi condition_midi source_midi_path score_path'.split(), _SCORE)),
    (('prompt_policy', 'sampler_policy', 'conditioning_policy'), dict.fromkeys('condition_path video_path audio_condition_path variation_source rhythm_wav timbre_wav melody_path'.split(), _CONDITION)),
    (('conditioning_policy',), {
        'prompt_audio_column': 'Enter the manifest column header for the prompt-audio value, not an audio file path.',
        'auto_prompt_column': 'Enter the manifest column header for the auto-prompt setting, not an audio file path. Accepted column values depend on the backend.',
    }),
)
_ROLE_KEY_HELP = {
    (role, key): text
    for roles, messages in _ROLE_GROUPS
    for role in roles
    for key, text in messages.items()
}

_NODE_KEY_HELP = {
    ('dataset_source', 'dataset_source_origin', 'manifest_csv'): 'Choose a CSV dataset manifest. Its interaction with Dataset JSON, YuE JSONL and Audio Dir depends on the workflow.',
    ('dataset_source', 'dataset_source_origin', 'dataset_json'): 'Choose a dataset JSON source. Its schema and interaction with the other source settings depend on the workflow.',
    ('dataset_source', 'dataset_source_origin', 'audio_dir'): 'Choose an audio directory for the dataset source. How it interacts with manifest paths depends on the workflow.',
    ('dataset_source', 'dataset_source_origin', 'yue_jsonl'): 'Choose a YuE dataset JSONL source. Its expected records and interaction with the other source settings depend on the workflow.',
    ('model_acestep', 'model_source', 'base_model'): 'ACE-Step base-model setting, shown separately from Variant. The relationship between the two is not specified here.',
    ('model_ezaudio', 'model_source', 'model_config'): 'Choose the S3 model YAML, separately from S3 Checkpoint. Pairing requirements depend on the model setup.',
    ('model_ezaudio', 'model_source', 'vae_config'): 'Choose the VAE configuration JSON, separately from VAE Checkpoint. Pairing and requirements depend on the model setup.',
    ('model_ezaudio', 'model_source', 'text_encoder_snapshot'): 'Choose the local text-encoder snapshot path, separate from the S3 and VAE checkpoints. Accepted layout and compatibility depend on the model setup.',
    ('model_ultimate_drums', 'model_source', 'source_dir'): 'Choose the root of the provisioned Ultimate Drums assets, separate from the checkpoint path. The expected layout depends on the setup.',
    ('model_lada_band', 'model_source', 'codec_component_root'): 'Choose the MuCodec component path. Its directory layout and when it is needed depend on the model setup.',
    ('minimax_music3_rvq', 'adapter_source', 'ar_adapter_path'): 'Choose the AR LoRA artifact, separately from AR Model. Its layout and interaction with other adapters depend on the setup.',
    ('minimax_music3_rvq', 'adapter_source', 'ar_model'): 'Enter the autoregressive model identifier, separately from the AR LoRA path. Accepted identifiers and compatibility depend on the setup.',
    ('diffsinger_data', 'data_policy', 'vocoder_config'): 'Choose the vocoder configuration, separately from the vocoder checkpoint. Pairing and requirements depend on the synthesis setup.',
    ('mulacover_source', 'conditioning_policy', 'conditioning_mode'): 'Choose MIDI or reference-audio conditioning. Related inputs are in the MIDI and Reference audio sections; required combinations depend on the model.',
    ('musicvae_prompt', 'prompt_policy', 'mode'): 'Choose sample, reconstruct or interpolate. Input MIDI and Second MIDI are separate settings; the latter is labelled for interpolation. Input requirements depend on the mode.',
    ('musicvae_prompt', 'prompt_policy', 'input_midi_end'): 'Choose the second MIDI interpolation endpoint, separately from Input MIDI. File requirements depend on the model.',
    ('musicvae_prompt', 'prompt_policy', 'num_outputs'): 'Choose how many outputs to generate in sample or reconstruct mode, separately from Interpolation Steps.',
    ('coconet_completion', 'sampler_policy', 'completion_mode'): 'Choose harmonize, inpaint or unconditional. Score to Complete and the rewrite interval are separate settings; input requirements depend on the mode.',
    ('coconet_completion', 'sampler_policy', 'gibbs_steps'): 'Set the number of Gibbs sampling steps. A value of 0 uses one step per slot.',
    ('coconet_completion', 'sampler_policy', 'schedule_pmin'): 'Set the lower bound of the Coconet sampling schedule. Its quantity and relationship to Schedule Alpha depend on the sampler.',
    ('coconet_completion', 'sampler_policy', 'schedule_pmax'): 'Set the upper bound of the Coconet sampling schedule. Its quantity and relationship to Schedule Alpha depend on the sampler.',
    ('coconet_completion', 'sampler_policy', 'schedule_alpha'): 'Set Alpha for the Coconet sampling schedule. Its effect and scale depend on the sampler; the schedule bounds are separate settings.',
    ('dance_diffusion_sampling', 'sampler_policy', 'generation_mode'): 'Choose unconditional generation or variation. Variation Source and Variation Strength are separate settings; requirements depend on the mode.',
    ('songgeneration_output_mode', 'generation_mode_policy', 'generate_type'): 'Choose an output type from the listed options. What each produces and its input requirements depend on the model setup.',
    ('tcsinger_score', 'prompt_policy', 'mode'): 'Choose transfer or control mode. Reference, Score and Control inputs are configured separately; requirements depend on the mode.',
    ('moonbeam_sampling', 'prompt_policy', 'generation_mode'): 'Choose continuation, infill or conditional mode. Prompt, Infill and Conditional inputs are separate; requirements depend on the mode and model.',
    ('moonbeam_sampling', 'prompt_policy', 'conditional_adapter_path'): 'Choose the conditional adapter path, separately from the base model. Requirements and accepted artifacts depend on the mode and model.',
    ('moonbeam_sampling', 'prompt_policy', 'indexed_tokens_path'): 'Choose the condition-token dictionary for the Conditional settings, separately from Metadata JSON. Its accepted format depends on the model.',
    ('moonbeam_sampling', 'prompt_policy', 'metadata_json'): 'Enter metadata as JSON for the Conditional settings. Its expected shape and applicable mode depend on the model.',
    ('diffsinger_prompt', 'prompt_policy', 'input_json'): 'Choose the JSON input for DiffSinger prompting. Its expected content and compatibility with the selected singer depend on the model setup.',
    ('text2score_plan', 'prompt_policy', 'plan'): 'Enter a plan as text or a .txt path. The displayed example illustrates a plan; parsing and required structure depend on the backend.',
    ('melodyt5_score', 'prompt_policy', 'input_abc'): 'Enter ABC notation or a path to an .abc score. The selected Task determines its use; accepted ABC details depend on the backend.',
    ('nsynth_reconstruction', 'prompt_policy', 'source_audio_end'): 'Choose an optional second recording alongside Source Audio. Interpolation Alpha is a separate setting; pairing requirements depend on the backend.',
    ('midigpt_sampling', 'prompt_policy', 'adapter_path'): 'Choose the MIDI-GPT adapter directory, separately from the base model. Its layout and interaction with an attached adapter depend on the workflow.',
    ('ming_omni_tts_sampling', 'sampler_policy', 'cfg'): 'Leave empty to use the task default for guidance. Accepted override values depend on the task.',
    ('ming_omni_tts_sampling', 'sampler_policy', 'sigma'): 'Leave empty to use the task default for sigma. Accepted override values depend on the task.',
    ('ming_omni_tts_sampling', 'sampler_policy', 'temperature'): 'Leave empty to use the task default for temperature. Accepted override values depend on the task.',
    ('acestep_timestep', 'timestep_policy', 'shift'): 'Set the timestep-policy shift. Its interpretation and effect on sampling depend on the selected model.',
    ('audiox_sampling', 'sampler_policy', 'init_noise_level'): 'Set the initial noise level for sampling. Init Audio is configured separately; the effect on editing depends on the sampler.',
    ('audiox_sampling', 'sampler_policy', 'mask_cropfrom'): 'Set the mask crop start as a percentage. Its relationship to the paste boundaries depends on the sampler.',
    ('audiox_sampling', 'sampler_policy', 'mask_pastefrom'): 'Set the mask paste start as a percentage. Use it alongside Mask Paste To; boundary handling depends on the sampler.',
    ('audiox_sampling', 'sampler_policy', 'mask_pasteto'): 'Set the mask paste end as a percentage. Use it alongside Mask Paste From; boundary handling depends on the sampler.',
    ('tria_sampling', 'sampler_policy', 'causal_bias'): 'Set the TRIA causal-bias sampling control. Its effect and scale depend on the sampler.',
    ('rule_guided_music_sampling', 'prompt_policy', 'guidance_start'): 'Set the start of the rule-guidance schedule. Units and ordering relative to Guidance End depend on the sampler.',
    ('rule_guided_music_sampling', 'prompt_policy', 'guidance_end'): 'Set the end of the rule-guidance schedule. Units and ordering relative to Guidance Start depend on the sampler.',
    ('rule_guided_music_sampling', 'prompt_policy', 'guidance_interval'): 'Set the interval for scheduled rule guidance. Its unit and interaction with the start and end depend on the sampler.',
    ('rule_guided_music_sampling', 'prompt_policy', 'target_rules_json'): 'Enter target rules as JSON for rule-guided sampling. Accepted rule names and JSON shape depend on the sampler; weights are configured separately.',
    ('rule_guided_music_sampling', 'prompt_policy', 'rule_weights_json'): 'Enter rule-guidance weights as JSON, separately from Target Rules JSON. The accepted mapping depends on the sampler.',
    ('musecoco_sampling', 'sampler_policy', 'positions'): 'Choose a listed position convention for sampling. Compatibility with inputs and checkpoints depends on the model setup.',
    ('magnet_sampling', 'sampler_policy', 'decoding_steps'): 'Set the decoding steps. The default illustrates comma-separated values; the meaning and accepted number of entries depend on the sampler.',
    ('musika_sampling', 'sampler_policy', 'truncation'): 'Set the truncation control with the standard-deviation bound shown in the label. Its distribution and effect depend on the sampler.',
    ('rave_source', 'prompt_policy', 'temperature'): 'Set the latent temperature for reconstruction. A value of 0 selects the mean; the effect of nonzero values depends on the model.',
    ('songgen_sampling', 'sampler_policy', 'duration_seconds'): 'Set the maximum output duration. This is a limit, not a guaranteed target; the result can be shorter.',
    ('musicldm_conditioning', 'conditioning_policy', 'duration_seconds'): 'Set the audio duration for this MusicLDM conditioning node. How the value is used depends on the model setup.',
    ('ddsp_piano_score', 'prompt_policy', 'max_seconds'): 'Set the maximum rendering duration in seconds. A value of 0 renders the whole file.',
    ('vampnet_sampling', 'sampler_policy', 'top_p'): 'Filter candidates using a cumulative-probability threshold. For this node, 0 turns the filter off.',
    ('music_transformer_prompt', 'prompt_policy', 'top_k'): 'Restrict sampling to highest-ranked candidates. For this node, -1 disables top-k filtering.',
    ('sonicmaster_sampling', 'sampler_policy', 'guidance_scale'): 'Adjust guidance for this solver. For this node, 1.0 disables guidance.',
    ('fluxmusic_conditioning', 'conditioning_policy', 'negative_prompt'): 'Describe traits to reduce or avoid. The effect of negative text depends on the selected model and sampler.',
    ('phraseldm_sampling', 'prompt_policy', 'inference_steps'): _STEPS,
    ('aria_sampling', 'prompt_policy', 'min_p'): _MIN_P,
    ('aria_sampling', 'prompt_policy', 'top_p'): _TOP_P,
    ('moonbeam_sampling', 'prompt_policy', 'top_p'): _TOP_P,
    ('notochord_sampling', 'prompt_policy', 'top_p'): _TOP_P,
}
_ACEMUSIC_POLICY_HELP = {
    'music_tokens_column': 'Manifest column with paths to precomputed 25 Hz music token arrays (.npy).',
    'training_target': 'Train the DiT on audio, the LM on prompts and music tokens, or both in sequence. DiT requires audio_path and music tokens for every row.',
    'use_closed_loop_encoder': 'Refine encoded audio with the decoder when available. Disable for one-pass encoding.',
    'allow_non_commercial_tokenizer_download': 'Allow downloading HoppouAI/ACE-Music-v1-Flash-Audio-Tokenizer for non-commercial research, learning and personal use only. Alternatively, supply precomputed .npy files in music_tokens_path.',
    'dit_timestep_sampling': 'Choose how to sample noise levels during DiT flow-matching training.',
    'dit_continuation_prob': 'Probability of training the DiT to continue a known audio prefix. Zero disables continuation training.',
    'dit_max_audio_frames': 'Limit each DiT training window to an even number of audio frames.',
    'dit_cache_dir': 'Store encoded audio and conditioning tensors here. Defaults to dit_cache in the run directory.',
    'lm_use_loop': 'Reuse the shared Flash LM layers across loop visits during training.',
    'lm_mask_prompt_loss': 'Exclude prompt tokens from the LM loss when music tokens are available.',
    'dit_adapter_path': 'Optional DiT adapter for generation, alone or alongside an LM adapter. Leave blank if the main adapter already includes DiT.',
    'caption_column': 'Select the manifest column holding the natural-language music caption. Empty captions are rejected during training.',
    'lyrics_column': 'Select the manifest column holding lyrics. Empty or section-only lyrics are normalized to [Instrumental].',
    'max_seq_length': 'Maximum formatted language-model prompt length used during native causal-LM LoRA training.',
    'lm_backend': 'Choose the upstream ACE Music language-model backend. LM adapters require transformers.',
    'staged': 'Run the upstream pipeline in staged mode rather than streaming windows.',
    'whole_song': 'Render the whole song at once instead of streaming decoder windows.',
    'dit_steps': 'Number of DiT integration steps accepted by the upstream ACE Music audio pipeline.',
    'cfg_scale': 'Classifier-free guidance scale passed to the upstream ACE Music DiT sampler.',
    'abc_mode': 'Ask the language model to emit an ABC score before music tokens.',
    'score_path': 'Optional ABC score file supplied to the upstream generation options.',
}
for key, text in _ACEMUSIC_POLICY_HELP.items():
    _NODE_KEY_HELP[('acemusic_flash_policy', 'conditioning_policy', key)] = text
_ACEMUSIC_MODEL_HELP = {
    'spec_encoder_path': 'AceSpecEncoderV2 checkpoint for encoding training audio into DiT latents. Leave blank for the shared checkpoint directory.',
    'audio_tokenizer_path': 'Local audio tokenizer checkpoint for rows without precomputed music tokens. Leaving this blank does not authorize a download.',
    'lm_dir': 'Language-model component directory. Leave blank to use the selected managed variant layout.',
    'dit_dir': 'Flow-matching DiT component directory. Leave blank to use the selected managed variant layout.',
    'decoder_dir': '48 kHz stereo decoder component directory. Leave blank to use the selected managed variant layout.',
    'drafter_dir': 'Optional upstream drafter component; the required PyTorch asset set does not use it.',
}
for key, text in _ACEMUSIC_MODEL_HELP.items():
    _NODE_KEY_HELP[('model_acemusic_flash', 'model_source', key)] = text


for node_type, role in (('yue_recipe', 'backend_recipe'), ('yue_mmap_prep', 'preprocess_policy')):
    _NODE_KEY_HELP[(node_type, role, 'audio_prompt_path')] = _REFERENCE
    _NODE_KEY_HELP[(node_type, role, 'prompt_start_time')] = 'Set the start of the Reference Audio interval in seconds. Set Reference End separately; boundary handling depends on the backend.'
    _NODE_KEY_HELP[(node_type, role, 'prompt_end_time')] = 'Set the end of the Reference Audio interval in seconds. Set Reference Start separately; boundary handling depends on the backend.'

for node_type in ('audiox_prompt', 'ezaudio_prompt'):
    _NODE_KEY_HELP[(node_type, 'prompt_policy', 'edit_start')] = 'Set the start of the initial-audio edit interval in seconds. Set Edit End separately; empty-input and boundary handling depend on the model.'
    _NODE_KEY_HELP[(node_type, 'prompt_policy', 'edit_end')] = 'Set the end of the initial-audio edit interval in seconds. Set Edit Start separately; empty-input and boundary handling depend on the model.'

for node_type in ('tria_sampling', 'lada_band_sampling'):
    _NODE_KEY_HELP[(node_type, 'sampler_policy', 'mask_temperature')] = 'Set the mask-sampling temperature, separately from the ordinary Temperature setting. Its effect and scale depend on the model.'

for node_type, role in (('songbloom_prompt', 'prompt_policy'), ('songbloom_recipe', 'backend_recipe')):
    _NODE_KEY_HELP[(node_type, role, 'prompt_seconds')] = 'Set the SongBloom prompt duration in seconds. The input it applies to and its handling depend on the workflow.'

_TOP_K_ZERO = 'Restrict sampling to highest-ranked candidates. For this node, 0 disables top-k filtering.'
for node_type in ('folkrnn_sampling', 'melodyt5_sampling', 'mupt_sampling', 'prompt_singer_sampling', 'text2score_sampling', 'tria_sampling', 'tunesformer_sampling', 'ultimate_drums_sampling'):
    _NODE_KEY_HELP[(node_type, 'sampler_policy', 'top_k')] = _TOP_K_ZERO
_NODE_KEY_HELP[('midigpt_sampling', 'prompt_policy', 'top_k')] = _TOP_K_ZERO


for node_type, entries in {
    'preference_rl': {
        'grpo_mode': 'Choose the original single step, a Mix-GRPO sampling window or temporally weighted TempFlow-GRPO.',
        'grpo_temporal_decay': 'Higher powers give noisier TempFlow steps more weight relative to cleaner steps.',
        'grpo_min_temporal_weight': 'Set the TempFlow weight floor before normalization, from zero to less than one.',
        'grpo_branch_steps': 'Set the number of stochastic steps per branch or Mix-GRPO window.',
        'grpo_diversity_penalty_weight': 'Penalize similar candidates within a group. Zero disables the penalty.',
        'grpo_ode_solver': 'Choose Euler or midpoint integration for deterministic rollout steps.',
    },
    'music_flow': {
        'midi_repa_weight': 'Weight representation alignment with MIDI features. Zero disables MIDI-REPA.',
        'self_flow_weight': 'Weight consistency across two noise levels. Positive values require an extra forward pass.',
        'self_flow_t_gap': 'Set the distance between Self-Flow timesteps, strictly between zero and one.',
        'self_flow_loss_mode': 'Compare Self-Flow features by cosine distance or mean squared error.',
        'self_flow_allow_extra_forward': 'Allow the additional model pass needed to compute the Self-Flow target.',
    },
    'few_shot': {
        'few_shot_preset': 'Select a preset for 5–15 or 16–50 tracks. Choose none to keep manual settings.',
        'vram_budget_gb': 'Set the estimated peak VRAM limit in GB. Zero disables this check.',
        'max_crop_seconds': 'Limit training clip length in seconds. Zero disables this limit.',
        'freeze_ar_branch': 'Keep the autoregressive branch fixed on supported models.',
        'vocal_separation_prestep': 'Request vocal separation before training when a separator is available.',
        'spectral_delta_w_diagnostics': 'Inspect the singular values of adapter weight changes during training.',
    },
}.items():
    for key, text in entries.items():
        _NODE_KEY_HELP[(node_type, 'conditioning_policy', key)] = text

for key, text in {
    'lora_pro_enabled': 'Apply LoRA-Pro gradient correction to standard LoRA adapters without PiSSA.',
    'lora_pro_eps': 'Set a positive regularization term to stabilize the LoRA-Pro matrix solve.',
    'lora_pro_allow_loraplus_compose': 'Allow LoRA-Pro correction with separate LoRA+ learning rates.',
}.items():
    _NODE_KEY_HELP[('lora_adapter', 'adapter_builder', key)] = text


def apply_graph_field_help(definitions: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    '''Return independent definitions with missing field help filled in.

    The input and output are keyed catalog-definition mappings. Each field is
    copied separately because source builders can share field dictionaries.
    Existing nonblank help and all non-help metadata remain authoritative.
    '''
    result: dict[str, dict[str, Any]] = {}
    for map_key, definition in definitions.items():
        node = {
            name: [deepcopy(field) for field in value]
            if name == 'fields' and isinstance(value, list)
            else deepcopy(value)
            for name, value in definition.items()
        }
        result[map_key] = node
        role = node.get('role')
        node_type = node.get('type', map_key)
        fields = node.get('fields')
        if not isinstance(role, str) or not isinstance(node_type, str) or not isinstance(fields, list):
            continue
        for field in fields:
            if not isinstance(field, dict):
                continue
            key = field.get('key')
            if not isinstance(key, str):
                continue
            current = field.get('help')
            if current is not None and (not isinstance(current, str) or current.strip()):
                continue
            text = _NODE_KEY_HELP.get((node_type, role, key))
            if text is None:
                text = _ROLE_KEY_HELP.get((role, key))
            if text is not None:
                field['help'] = text
    return result
