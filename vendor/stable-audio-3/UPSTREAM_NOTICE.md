# Upstream notice — stable-audio-3

- **Upstream project:** Stable Audio 3 (Stability AI)
- **Upstream repository:** https://github.com/Stability-AI/stable-audio-3
  (the upstream README also references the related toolkit
  https://github.com/Stability-AI/stable-audio-tools, which is a *different*
  repository, vendored separately as `vendor/stable-audio-tools`.)
- **Pinned revision:**
  [`a9afb78a0f0fa77d5539e94d568f64c61372ae55`](https://github.com/Stability-AI/stable-audio-3/commit/a9afb78a0f0fa77d5539e94d568f64c61372ae55)
  (recorded in `src/arrietty/assets/vendor.py` `VENDOR_SOURCES["stable_audio3"]`)
- **Snapshot date:** 2026-09-05
- **License:** MIT — Copyright (c) 2026 Stability AI. Retained at `LICENSE`.
- **Embedded third-party license copies:** `LICENSES/LICENSE_AEIOU.txt`,
  `LICENSES/LICENSE_NVIDIA.txt`, `LICENSES/LICENSE_XTRANSFORMERS.txt`.

This directory is a trimmed static snapshot of the upstream project's source
code. All code here is the property of its original authors (Stability AI) and
is included in this repository so that the Arrietty `stable_audio3` backend runs
without a separate clone step, and so that users can modify the upstream code in
place. Refer to the upstream repository for the authoritative source, issues and
updates. The MIT license permits redistribution and modification, provided the
copyright notice and license text in `LICENSE` are retained.

## Retained from upstream

| Path | Why it is needed |
| --- | --- |
| `stable_audio_3/` | The upstream Python package. Arrietty puts the snapshot root on `sys.path` (cwd = vendor repo) and runs `python -m stable_audio_3.cli` for generation; `src/arrietty/training/stable_audio3_train.py` imports `stable_audio_3.training.diffusion`, and `scripts/probe_unified_vendors.py` imports `stable_audio_3.models.conditioners`. Kept whole, because the package imports its own submodules. |
| `scripts/train_lora.py` | Executed by the managed LoRA trainer (`src/arrietty/training/stable_audio3_train.py`); also the **presence marker** declared in `src/arrietty/vendor_contracts.py` (`VendorContract("Stable Audio 3", ("scripts/train_lora.py",))`). |
| `scripts/pre_encode_dataset.py` | Executed as a subprocess by `build_stable_audio3_preencode_command()` when `trainer.precompute_vae_latents` is set. |
| `pyproject.toml` | Documents the upstream dependency set that Arrietty's extras track. |
| `.python-version` | Upstream interpreter pin, read together with `pyproject.toml`. |
| `.gitignore` | Keeps run artifacts produced inside the snapshot from being tracked. |
| `LICENSE`, `LICENSES/` | Legally required; see the license map below. |
| `UPSTREAM_NOTICE.md` | This file. |

### License map

| Component | Copied or adapted location | License copy | Source header that requires it |
| --- | --- | --- | --- |
| x-transformers (Phil Wang / lucidrains), MIT | `stable_audio_3/models/transformer.py` | [`LICENSES/LICENSE_XTRANSFORMERS.txt`](LICENSES/LICENSE_XTRANSFORMERS.txt) | line 180: "Copied and modified from `https://github.com/lucidrains/x-transformers/blob/main/x_transformers/attend.py` under MIT License"; line 181 names the license file. |
| aeiou (Scott Hawley), Apache-2.0 | `stable_audio_3/interface/aeiou.py` (whole module) and `stable_audio_3/data/dataset.py` (`get_dbmax`, `is_silence`) | [`LICENSES/LICENSE_AEIOU.txt`](LICENSES/LICENSE_AEIOU.txt) | `aeiou.py` line 2 and `dataset.py` line 479 both name `LICENSES/LICENSE_AEIOU.txt`. |
| NVIDIA BigVGAN (Snake activation), MIT | No file in this snapshot carries an NVIDIA header. The BigVGAN lineage survives only as the `use_snake=True` argument passed to `ResidualUnit` in `stable_audio_3/models/pretransforms.py`; `models/blocks.py` contains no Snake implementation. | [`LICENSES/LICENSE_NVIDIA.txt`](LICENSES/LICENSE_NVIDIA.txt) | The NVIDIA license text is conservatively retained with this snapshot. |

The x-transformers and aeiou headers name upstream `main` branches rather than
pinned commits, so the exact revisions those files were taken from cannot be
recovered from this snapshot; the stable-audio-3 revision recorded above pins
the copies themselves.

## Trimmed from this snapshot

Arrietty never reads any of the following, so they were removed to keep the
vendored tree to what the backend actually runs:

- **Documentation and images:** `README.md`, `docs/` (guides `model-overview.md`,
  `prompting.md`, `workflows/autoencoder.md`, `workflows/inference.md`,
  `workflows/lora.md` and their PNG figures), `stable-audio-3.png`.
- **Demo apps:** `run_gradio.py` (upstream Gradio demo).
- **Alternative platform port:** `optimized/` — the Apple-Silicon MLX port
  (`optimized/mlx/`, its own model definitions, install/benchmark shell scripts,
  Ableton Live helper and `requirements.txt`). Arrietty runs the PyTorch package
  only and never puts `optimized/` on `sys.path`.
- **Upstream tests:** `tests/` (`conftest.py`, `test_autoencoder.py`,
  `test_cli.py`, `test_inference.py`, `test_lora.py`, `tests/utils/`).
- **CI:** `.github/workflows/lint.yml`.
- **Lockfile:** `uv.lock` (746 KB resolver output for upstream's own uv
  environment; the dependency set is documented by the retained
  `pyproject.toml`).

Users who need any of the above should fetch the upstream repository at the
pinned revision recorded at the top of this notice.

No model weights (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`, `*.bin`, `*.onnx`),
checkpoints, sample audio, saved predictions or logs were present in the
snapshot.

## Arrietty modifications

Beyond this notice, the retained dependency-license copies under `LICENSES/`
(added by Arrietty, not present upstream) and the trim recorded above, Arrietty
changes exactly one upstream file:

- `scripts/train_lora.py` — two lines, so the demonstration data loader accepts
  datasets with fewer than four samples and does not discard a final partial
  batch.

`stable_audio_3/model_configs.py` differs from upstream only in CRLF line endings; its text content is unchanged.
The runtime adapter lives outside this snapshot under `src/arrietty/`.

`stable_audio_3/models/transformer.py` describes attention packing and fallback behavior
without measured speed or memory comparisons; executable code is unchanged by these comment edits.

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `stable_audio_3/interface/aeiou.py`.
