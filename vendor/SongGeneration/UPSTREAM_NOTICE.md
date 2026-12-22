# SongGeneration (LeVo) — upstream notice

- Original project: SongGeneration, Tencent AI Lab
- Original repository: <https://github.com/tencent-ailab/SongGeneration> (no longer available)
- Preserved revision: `b1b03ec93a38ae4a566ad8a22010f51dd49cb803`
- Pinned mirror: <https://github.com/syang1993/SongGeneration>
- License: custom “License Terms of SongGeneration,” Copyright (C) 2025 Tencent (`LICENSE`)

The license permits copying, modification, publication and distribution but limits use to academic, research and education purposes and expressly prohibits commercial or production use. This restriction applies to the bundled upstream code and must be reviewed before using the backend or its outputs.

The original Tencent repository was unavailable when this revision was preserved. The pinned mirror carries the upstream-authored history and exact revision; continued mirror availability is not guaranteed. The retained license is the text shipped at that revision. Whether Tencent published a later unmirrored revision or different terms is unknown.

This snapshot retains the importable `codeclm/` package, runtime configuration and vocabulary, and required third-party helper licenses. Demo media, sample data, Gradio UI, notebooks and upstream launch scripts are omitted. Model, tokenizer and configuration weights remain external.

`tools/new_auto_prompt.pt` is a required external runtime table. The upstream Git-LFS pointer records 14,959,842 bytes and SHA-256 `616dbe27c99ac8ce7447423b6baa102f8c19d35e35d9020f32ad27e9a52134e7`. It is not committed in the public snapshot and must be fetched from the pinned source with digest verification.

Arrietty removes an obsolete Transformers version assertion from `codeclm/models/levo.py`, updates the FlashAttention availability helper name in the vendored Llama implementation, and omits full feature-extractor tensor values from checkpoint-loading logs. Other retained upstream files remain attributed to their original authors. The Demucs and Stable Audio Tools helpers under `third_party/` derive from `lglg666/SongGeneration-Runtime` revision `3ed02124b9547a625ed3dbcf650ef5e02624972f`; their MIT and component license texts are retained beside the code.

The retained offline codec-extraction scripts take an explicit dataset root for
manifest-relative audio paths instead of falling back to an upstream mount.
Arrietty also removes inactive commented implementation branches from the retained Flow1dVAE extraction scripts and `our_MERT_BESTRQ/mert_fairseq/models/mert/mert_model.py`; active extraction behavior and resource gates are unchanged.

The retained MERT model comments describe layer selection and attention dimension checks without subjective development commentary; executable code is unchanged.

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `codeclm/tokenizer/Flow1dVAE/models/transformer_2d.py`, `codeclm/tokenizer/Flow1dVAE/models/transformer_2d_additionalemb.py`, `codeclm/tokenizer/Flow1dVAE/models/transformer_2d_flow.py`, `codeclm/tokenizer/Flow1dVAE/models/transformer_2d_rot_emb.py`, `codeclm/tokenizer/Flow1dVAE/models_gpt/models/transformer_2d.py`, `codeclm/tokenizer/Flow1dVAE/models_gpt/models/transformer_2d_flow.py`, `codeclm/tokenizer/Flow1dVAE/models_gpt/models/transformer_2d_flow_diff_height_width.py`, `codeclm/tokenizer/Flow1dVAE/models_gpt/models/transformer_2d_rot_emb.py`, `codeclm/tokenizer/Flow1dVAE/models_gpt/models/llama.py`, `codeclm/tokenizer/Flow1dVAE/models_gpt/models/llama_crossattn.py`, `codeclm/tokenizer/Flow1dVAE/models_gpt/models/llama_crossattn_timeemb.py`, `codeclm/tokenizer/Flow1dVAE/models_gpt/models/llama_crossattn_timeemb_3rope.py`, `codeclm/tokenizer/Flow1dVAE/models_gpt/models/llama_crossattn_timeemb_ori.py`, `codeclm/tokenizer/Flow1dVAE/models_gpt/models/llama_crossattn_timeemb_wo_all.py`, `codeclm/tokenizer/Flow1dVAE/models_gpt/models/llama_crossattn_timeemb_wo_all_valuerope.py`, `codeclm/tokenizer/Flow1dVAE/models_gpt/models/llama_crossattn_timeemb_wo_mask.py`, `codeclm/tokenizer/Flow1dVAE/models_gpt/models/llama_crossattn_timeemb_wo_rope.py`.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `third_party/stable_audio_tools/stable_audio_tools/models/factory.py`, `third_party/stable_audio_tools/stable_audio_tools/inference/sampling.py`, `codeclm/tokenizer/Flow1dVAE/our_MERT_BESTRQ/mert_fairseq/tasks/mert_pretraining.py`.
