# Upstream notice — stable-audio-tools

- **Project:** stable-audio-tools (Stability AI)
- **Upstream URL:** https://github.com/Stability-AI/stable-audio-tools
- **Pinned revision:** `3241adba4fc2a85cf5b29d9eb68d42f40a28e820`
  (recorded in `src/arrietty/assets/vendor.py` `VENDOR_SOURCES["stable_audio_open"]`)
- **Snapshot date:** 2026-09-05
- **Used by Arrietty backend(s):** `stable_audio_open`

## License

MIT License, Copyright (c) 2023 Stability AI — retained at `LICENSE`.

The upstream tree embeds third-party license copies for code it vendors; all of them are retained:

- `LICENSES/LICENSE_ADP.txt`
- `LICENSES/LICENSE_AEIOU.txt`
- `LICENSES/LICENSE_AURALOSS.txt`
- `LICENSES/LICENSE_CLAP.txt`
- `LICENSES/LICENSE_DESCRIPT.txt`
- `LICENSES/LICENSE_META.txt`
- `LICENSES/LICENSE_NVIDIA.txt`
- `LICENSES/LICENSE_OPEN_CLIP.txt`
- `LICENSES/LICENSE_XTRANSFORMERS.txt`
- `stable_audio_tools/inference/k_diffusion/LICENSE` (MIT, k-diffusion)

Model weights are **not** vendored here; the Stable Audio Open 1.0 checkpoint is downloaded at runtime
and carries the separate, gated Stability AI Community License.

## Retained from upstream

| Path | Why it stays |
| --- | --- |
| `LICENSE`, `LICENSES/` | Legally required; never removed. |
| `stable_audio_tools/` | The importable package. Arrietty inserts this directory on `sys.path` (`src/arrietty/training/stable_audio_open_runtime.py::source_context`) and imports `stable_audio_tools.models` (`create_model_from_config`), `stable_audio_tools.models.utils` (`copy_state_dict`, `load_ckpt_state_dict`), `stable_audio_tools.models.lora.loader` (`load_and_apply_loras`), `stable_audio_tools.data.dataset` (`LocalDatasetConfig`, `SampleDataset`, `collation_fn`), `stable_audio_tools.training` (`create_training_wrapper_from_config`) and `stable_audio_tools.inference.generation` (`generate_diffusion_cond`). Kept whole, because upstream packages import their own submodules (e.g. `training/*` imports `..interface.aeiou`). |
| `stable_audio_tools/__init__.py` | Presence marker: checked by `scripts/fetch_vendor_assets.py` (`fetch_stable_audio_tools_source`, status printer) and by `stable_audio_open_runtime.load_base_model`. |
| `stable_audio_tools/configs/` | Reference model/dataset configs (autoencoder, DiT, dance-diffusion JSON) that match the checkpoints and are the schema the runtime's `training_config()` patches. |
| `pyproject.toml` | Documents upstream's dependency set; Arrietty's `stable-audio-tools[train]` extra cites it. |
| `defaults.ini`, `train.py`, `unwrap_model.py`, `pre_encode.py`, `scripts/ds_zero_to_pl_ckpt.py` | Upstream CLI entry points and their defaults file, kept so users can run the official training/checkpoint tooling against this snapshot. |

## Trimmed from this snapshot

- **Docs:** `README.md`, `docs/` (`autoencoders.md`, `conditioning.md`, `datasets.md`, `diffusion.md`, `lora.md`, `optims.md`, `pre_encoding.md`, `pretransforms.md`)
- **Demos:** `run_gradio.py`, `stable_audio_tools/interface/gradio.py`, `stable_audio_tools/interface/interfaces/` (Gradio UI; reachable only from `run_gradio.py`, never from any Arrietty import path). `stable_audio_tools/interface/aeiou.py` was **kept** — the training modules import it.
- **Upstream repo/dev housekeeping:** `.gitignore`, `.python-version`, `uv.lock`
- No upstream tests, notebooks, CI/Docker files, media samples, datasets, checkpoints or saved outputs were present in this snapshot.

Users who need any of the removed material should fetch the upstream repository at the pinned
revision above.

## Arrietty modifications

Selected comments in `stable_audio_tools/models/transformer.py` and
`stable_audio_tools/training/metrics/fad_metrics.py` describe attention packing, fallback
selection and sub-batch decoding without measured resource comparisons or alternative-path
failure narratives. These comment edits preserve executable code and runtime diagnostics.

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `stable_audio_tools/interface/aeiou.py`.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `stable_audio_tools/models/factory.py`.
