# Upstream notice — ACE-Step-1.5

- **Upstream project:** ACE-Step 1.5
- **Upstream repository:** https://github.com/ACE-Step/ACE-Step-1.5
- **Snapshot reference revision:** `ca1e85fe9430179831e6bc6be790c332190a3866`
  (recorded in `src/arrietty/assets/vendor.py`, `VENDOR_SOURCES["acestep"]`;
  no `.git` directory is retained inside this snapshot)
- **Snapshot date:** 2026-09-05
- **License:** MIT for the upstream project, with the Apache-2.0 model-file
  exceptions listed below. MIT text is retained at `LICENSE`.

This directory is a trimmed source snapshot of the upstream project, with
the model-file source revisions listed below. All code here is the property of its original authors (ACEStep and
contributors) and is included in this repository so that the Arrietty `acestep`
backend runs without a separate clone step, and so users can modify it. Refer to
the upstream repository at the pinned revision for the authoritative source,
issues, and updates.

The MIT license permits redistribution and modification, provided the copyright
notice and license text in `LICENSE` are retained.

## Embedded third-party code and license copies

The snapshot vendors third-party code that carries its own license file. The
root `LICENSE` does not replace those terms.

| Component | Location in this snapshot | License copy | Upstream project |
| --- | --- | --- | --- |
| Apache-licensed model definitions | The six `acestep/models/{base,sft,turbo,xl_base,xl_sft,xl_turbo}/modeling_*.py` files and `acestep/models/common/configuration_acestep_v15.py` | [Apache License 2.0](LICENSE-APACHE-2.0); existing per-file copyright and license headers remain authoritative | [ACE-Step pinned source](https://github.com/ACE-Step/ACE-Step-1.5/tree/ca1e85fe9430179831e6bc6be790c332190a3866/acestep/models) |
| nano-vLLM | `acestep/third_parts/nano-vllm/` (the `nanovllm` package plus its `pyproject.toml`) | MIT, Copyright (c) 2025 Xingkai Yu: [`acestep/third_parts/nano-vllm/LICENSE`](acestep/third_parts/nano-vllm/LICENSE) | [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) |

The six `modeling_*.py` files in `acestep/models/{base,sft,turbo,xl_base,
xl_sft,xl_turbo}/` derive from the upstream versions at
[`79f34f3a5f62fc83e5beb6e079af1dcba45ac2ac`](https://github.com/ACE-Step/ACE-Step-1.5/tree/79f34f3a5f62fc83e5beb6e079af1dcba45ac2ac/acestep/models),
with LF line endings converted to CRLF. These model implementations therefore
use that earlier source revision rather than the snapshot reference above.
Selected comments describe current mask and training behavior; inactive
commented statements and their attached description are removed. Executable
code, docstrings and original copyright/license text are unchanged. Prominent
distribution notices record the source revision, line-ending normalization and
comment modifications in each of these six file headers.

The vendored nano-vLLM copy carries no upstream revision marker, so the exact
nano-vLLM commit it was taken from cannot be stated from this snapshot alone.

The model-file headers attribute the six modeling implementations to the
ACESTEO Team (2025), and the shared configuration to the Qwen team, Alibaba
Group and the HuggingFace Inc. team (2024). These Apache-2.0 files are not
relicensed by the project-level MIT license. `LICENSE-APACHE-2.0` reproduces
the Apache Software Foundation license text. The pinned upstream tree supplies
no `NOTICE` file; existing source headers are retained.

## Retained from upstream

| Path | Why it is kept |
| --- | --- |
| `LICENSE` | Project-level MIT terms; model-file exceptions above. |
| `train.py` | Executed by Arrietty: `src/arrietty/training/acestep_train.py` loads it with `importlib` and calls `main()` for preprocessing and LoRA training. |
| `acestep/` | The Python package placed on `sys.path` by `acestep_train.py` / `src/arrietty/training/acestep_infer.py`. Arrietty imports `acestep.handler`, `acestep.inference`, `acestep.llm_inference`, `acestep.training_v2.trainer_fixed` and `acestep.training_v2.optim`; `train.py` reaches `acestep.training_v2.cli.*`, `.preprocess`, `.estimate` and `.ui.wizard`. The package's own subpackages (`core`, `models`, `training`, `training_v2`, `text_tasks`, `dataset`, `third_parts`) are kept whole because upstream imports across them lazily. |
| `acestep/genres_vocab.txt` | Genre vocabulary table read at runtime by the text/caption path. |
| `acestep/training_v2/presets/*.json` | Training presets loaded by the vendored trainer. |
| `pyproject.toml`, `requirements.txt`, `requirements-rocm.txt`, `requirements-rocm-linux.txt`, `requirements-sidestep.txt`, `requirements-xpu.txt` | Document the upstream dependency set that Arrietty's `acestep` extra mirrors. |
| `.gitignore` | Keeps runtime artifacts written inside the vendor tree out of the Arrietty working copy. |

## Trimmed from this snapshot

Nothing in Arrietty reads the paths below. Users who need them should fetch the
upstream repository at the pinned revision above.

| Group | Removed top-level paths |
| --- | --- |
| Documentation and text | `README.md`, `README-XPU.md`, `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, `docs/`, `.claude/` (Claude Code skill docs), `acestep/third_parts/nano-vllm/README.md` |
| Images and media | `assets/` (logos, README diagrams, `star.gif`), `acestep/third_parts/nano-vllm/assets/` |
| Demo and server applications | `acestep/ui/` (Gradio and Streamlit UIs), `acestep/acestep_v15_pipeline.py` (Gradio launcher), `acestep/api_server.py`, `acestep/api/`, `acestep/openrouter_adapter.py`, `acestep/openrouter_models.py`, `openrouter/`, `ui/` (`studio.html`), `cli.py`, `profile_inference.py`, `generate_examples.py` |
| Launcher and installer scripts | `start_api_server*.{sh,bat}`, `run_api_server.sh`, `run_openrouter_api_server.sh`, `close_api_server.sh`, `start_gradio_ui*.{sh,bat}`, `install_uv.{sh,bat}`, `setup_xpu.bat`, `merge_config.{sh,bat}`, `check_update.{sh,bat}`, `quick_test.{sh,bat}`, `test_env_detection.{sh,bat}`, `test_git_update.{sh,bat}`, `proxy_config.txt.example`, `.env.example`, `package.json` |
| Tests | every `*_test.py` / `test_*.py` inside `acestep/`, `openrouter/client_test.py`, `openrouter/stress_test.py`, `ui/studio_html_test.py` |
| Datasets and examples | `examples/` (400 sample prompt JSON files) |
| CI, Docker, editor config | `.github/`, `.githooks/`, `Dockerfile.jetson`, `docker-compose.jetson.yml`, `.dockerignore`, `.editorconfig` |
| Developer utilities | `scripts/` (`check_gpu.py`, `profile_vram.py`, `prepare_vae_calibration_data.py`, `lora_data_prepare/`, `new_pr_branch.ps1`, `fetch-awesome.mjs`) |
| Generated output and logs | `gradio_outputs/`, `sidestep.log`, `acestep/ui/gradio/api/.cache/` |

`acestep/gpu_config.py` prints a hint that mentions
`docs/en/ACE-Step1.5-Rocm-Manual-Linux.md`; that document now lives only
upstream. The hint is a diagnostic string, not a file read.

## Arrietty modifications

This distribution adds this notice and the local Apache license copy. The
trimmed layout is listed above; existing copyright and license headers in
the retained source files are preserved.

Selected comments and docstrings in `acestep/gpu_config.py`, `acestep/llm_inference.py`,
`acestep/core/generation/handler/generate_music.py`, the nano-vLLM `engine/model_runner.py`,
and the two preprocessing VAE helpers describe current allocation, offload and decoding
behavior without hardware-specific measurements or alternative-path failure narratives.
These prose edits preserve executable code, configuration values and runtime diagnostics.

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `acestep/core/generation/handler/conditioning_target.py`, `acestep/inference.py`, `acestep/training_v2/configs.py`.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `acestep/llm_inference.py`, `acestep/text_tasks/secure_secret_store.py`.

Arrietty locally modifies `acestep/training_v2/preprocess.py` and `acestep/training_v2/preprocess_vae.py` to support an optional explicit posterior-sampling generator and to report the tile settings selected by the VAE helper. Calls without these options retain the upstream sampling defaults. The snapshot reference revision does not authenticate these modified files.

Additional opt-in boundary hooks in those two files and in `acestep/training/dataset_builder_modules/preprocess_audio.py`, `preprocess_text.py`, and `preprocess_lyrics.py` expose the actual audio, VAE chunk, sampling, and tokenization calls. The two-pass producer also accepts an optional Arrietty cache session and asset observer: the session routes final files to a fresh generation and retains intermediates separately. Calls without the session retain the legacy layout and cleanup behavior. These observations and publication do not attest loaded model state; host-caller reuse is not wired.

`acestep/training_v2/model_loader.py` also accepts an optional duck-typed asset observer at its preprocessing and component loaders. It reports local load boundaries and returned objects without importing Arrietty. Calls without an observer retain their existing behavior. File observations do not attest loaded model state, and these hooks do not make cache decisions.
