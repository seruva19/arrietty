# Upstream notice — YuE

- **Upstream project:** YuE (Multimodal Art Projection / M-A-P, HKUST)
- **Upstream repository:** https://github.com/multimodal-art-projection/YuE
- **Pinned revision:** `9f1394bae1d8d218fea750c1413c2d9d731c7310`
  (recorded in `src/arrietty/assets/vendor.py`, `VENDOR_SOURCES["yue"]`).
  This directory is a tracked snapshot: it carries no `.git` metadata of its own.
- **Snapshot date:** 2026-09-05
- **License:** Apache License 2.0 — full text retained at `LICENSE`; the
  upstream attribution and model-use terms are retained at `NOTICE`.
  No separate embedded third-party license directory exists in this project.
  `finetune/core/datasets/indexed_dataset.py` carries a per-file header
  attributing that file to Facebook/fairseq under the MIT license; upstream
  ships no copy of that MIT text, so none was removed here.

This directory is a static source snapshot of the upstream project, vendored so
that the Arrietty `yue` backend runs without a separate clone step. All code
here remains the property of its original authors. Refer to the upstream
repository at the pinned revision for the authoritative source, issues, and
updates. The Apache 2.0 license permits redistribution and modification
provided the license, copyright, and NOTICE terms are retained — they are.

## How Arrietty uses this tree

- `src/arrietty/training/yue_infer.py` puts `inference/`,
  `inference/xcodec_mini_infer/` and `inference/xcodec_mini_infer/descriptaudiocodec/`
  on `sys.path`, reads `inference/infer.py` as source, applies narrow
  compatibility rewrites, and executes it in-process for the
  stage-1 → stage-2 → xcodec decode → vocoder pipeline.
- `src/arrietty/training/yue_native.py` imports `mmtokenizer` and
  `codecmanipulator` from `inference/`, then loads the xcodec `SoundStream`
  implementation bundled under `inference/xcodec_mini_infer/` with separately
  downloaded model weights.
- `src/arrietty/graph_paths.py`, `src/arrietty/graph_migrate_trainer.py` and the
  YuE graph nodes point at `inference/mm_tokenizer_v0.2_hf/tokenizer.model`.
- `src/arrietty/training/yue_train.py` (Megatron-style bridge) puts the vendor
  repo on `sys.path` and imports `core.datasets.gpt_dataset` /
  `core.datasets.blended_megatron_dataset_builder` from `finetune/`.
- `src/arrietty/vendor_contracts.py` validates the presence markers
  `inference/mmtokenizer.py`, `inference/codecmanipulator.py`, and
  `inference/mm_tokenizer_v0.2_hf/tokenizer.model`.
- `src/arrietty/production_preflight.py` requires an `*xcodec*` path under the
  vendor repo before a production run.

## Retained from upstream

| Path | Why |
| --- | --- |
| `LICENSE`, `NOTICE` | Legally required; Apache-2.0 text and upstream attribution/model terms. |
| `inference/` (`infer.py`, `mmtokenizer.py`, `codecmanipulator.py`, `mm_tokenizer_v0.2_hf/tokenizer.model`) | The generation pipeline Arrietty executes, the tokenizer/codec modules it imports, and the SentencePiece multimodal tokenizer it loads. Also the vendor-contract presence markers. |
| `inference/xcodec_mini_infer/` | Runtime source and YAML/JSON configuration from Hugging Face `m-a-p/xcodec_mini_infer`, pinned at `fe781a67815ab47b4a3a5fce1e8d0a692da7e4e5`. The model repository declares Apache-2.0; its embedded `RepCodec/LICENSE` is retained. Model weights are excluded and downloaded separately. |
| `finetune/core/`, `finetune/tools/`, `finetune/scripts/train_lora.py`, `finetune/config/ds_config_zero2.json`, `finetune/__init__.py` | Megatron dataset/tokenizer/preprocessing packages imported by the `yue_train.py` bridge, plus the upstream trainer and its DeepSpeed config. Kept whole because upstream packages import their own submodules. |
| `requirements.txt`, `finetune/requirements.txt` | Declare the upstream dependency set; cited by Arrietty's backend extras. |
| `.gitignore`, `.gitattributes` | Upstream ignore rules, notably the ones that keep the fetched `xcodec_mini_infer` checkpoints out of the commit. |

## Trimmed from this snapshot

Users who need any of the paths below should fetch the upstream repository at
the pinned revision above.

| Removed path | Group | Why |
| --- | --- | --- |
| `README.md`, `finetune/README.md` | Docs | Project and finetune documentation; no code path reads them. |
| `assets/logo/` (`.png`, `.svg`, `yue.mp3`) | Media | Brand logos and a demo song rendered by the upstream README only. |
| `prompt_egs/` (`genre.txt`, `lyrics.txt`, `pop.00001*.mp3`) | Demo media | Upstream README demo prompts and pop-clip audio prompts. Arrietty writes its own lyrics/genre files at generation time (`src/arrietty/yue_runner.py`). |
| `evals/pitch_range/` (extracted pitch traces, plots, analysis scripts, `vocal_range_analysis.csv`, `vocal_ranges.png`) | Evaluation dataset | ~46 MB research corpus comparing YuE against other music models. Not used for inference, training, or the Arrietty adapter. |
| `finetune/example/` (`dummy*.npy`, `dummy.msa.xcodec_16k.jsonl`, `dummy_data_mixture_cfg.yml`) | Sample data | Dummy tutorial dataset for the upstream finetune walkthrough. |
| `finetune/scripts/*.sh` (`run_finetune.sh`, `preprocess_data.sh`, `count_tokens.sh`) | Demo launchers | Upstream shell entry points; Arrietty drives training through its own `arrietty.training.yue_train` / `yue_native` entries. |
| `top_200_tags.json` | Docs data | README-only reference list of genre tags; opened by no code path. |

No model weights (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`, `*.bin`, `*.onnx`)
are retained in this source snapshot.

## Arrietty modifications

Arrietty's runtime adapters, the `infer.py` source rewrites, and the
`core.datasets.helpers` substitute live outside this snapshot under
`src/arrietty/`. Changes to retained xcodec source and configuration files,
including removal of inactive implementation comments, are disclosed in
`inference/xcodec_mini_infer/UPSTREAM_NOTICE.md`.

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `finetune/core/arguments.py`, `finetune/core/preprocess_data_conditional_xcodec_segment.py`.
