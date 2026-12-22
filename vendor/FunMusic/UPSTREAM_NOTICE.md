# Upstream notice - FunMusic (InspireMusic)

- **Upstream project:** FunMusic / InspireMusic (FunAudioLLM, Alibaba Inc.)
- **Upstream URL:** https://github.com/FunAudioLLM/FunMusic
- **Pinned revision:** `0aefb55b58b8df91accdc4aed20c99e44741e0a7`
  (recorded in `src/arrietty/assets/vendor.py` `VENDOR_SOURCES["funmusic"]`)
- **Snapshot date:** 2026-09-05
- **Submodule:** `third_party/Matcha-TTS` (https://github.com/shivammehta25/Matcha-TTS), kept because
  Arrietty and the upstream code both put it on `sys.path` / `PYTHONPATH`.

## License

- Apache License 2.0 - `LICENSE.txt` (FunMusic / InspireMusic source).
- Embedded third-party license copies retained:
  - `third_party/Matcha-TTS/LICENSE` - MIT (Matcha-TTS).
  - `third_party/Matcha-TTS/matcha/hifigan/LICENSE` - MIT (HiFi-GAN, Jungil Kong).

The upstream README limits the published models/content to research use, while the code itself is Apache-2.0.
The retained presence marker is `inspiremusic/__init__.py`.

## Retained from upstream

| Path | Why |
| --- | --- |
| `LICENSE.txt` | Legally required. |
| `inspiremusic/` | The package put on `sys.path` by `arrietty.training.funmusic_train` / `funmusic_infer`; `inspiremusic/bin/train.py` is the required file in `VENDOR_CONTRACTS["funmusic"]` and is executed via `runpy`, and `inspiremusic.bin.inference` / `inspiremusic.cli.model` are imported for generation. Kept whole - upstream imports its own submodules (dataset, llm, flow, hifigan, transformer, wavtokenizer, music_tokenizer, text, utils, metrics). |
| `third_party/Matcha-TTS/matcha/` (+ `configs/`, `.project-root`, `pyproject.toml`, `requirements.txt`, `setup.py`, `.gitignore`) | `inspiremusic.flow.decoder`, `inspiremusic.flow.flow_matching` and `inspiremusic.hifigan.hifigan` import `matcha.*`; the directory is inserted on `sys.path`/`PYTHONPATH` by `arrietty/training/funmusic_infer.py` and `arrietty/acestep_runner.py`. |
| `examples/music_generation/conf/*.yaml`, `conf/ds_stage2.json` | `arrietty.training.funmusic.prepare_funmusic_config` reads `examples/music_generation/conf/inspiremusic*.yaml` and rewrites it into the run directory; the DeepSpeed stage-2 JSON belongs to the same trainer config set. |
| `tools/*.py` | `make_parquet_list.py` is the prepacked-Parquet preprocessing step Arrietty's dataset validation instructs users to run; the sibling token/embedding extractors are part of that pipeline. |
| `requirements.txt`, `setup.py`, `envs/inspiremusic.yaml`, `envs/requirements.py38cu118.txt` | Document the upstream dependency set cited by Arrietty's backend extras and `scripts/bootstrap_backend_env.py`. |
| `.gitmodules`, `.gitignore` | Git metadata describing the retained `third_party/Matcha-TTS` submodule. |

## Trimmed from this snapshot

- **Docs and media:** `asset/` (logos, QR/DingTalk images, architecture PNGs), `envs/logo.png`,
  `third_party/Matcha-TTS/README.md`, `third_party/Matcha-TTS/matcha/hifigan/README.md`.
- **Demos:** `app.py` (Gradio Spaces demo), `third_party/Matcha-TTS/matcha/app.py` (Gradio demo),
  `third_party/Matcha-TTS/synthesis.ipynb`, `third_party/Matcha-TTS/notebooks/`.
- **Recipe shell scripts and sample data:** `examples/music_generation/*.sh`,
  `examples/music_generation/local/`, `examples/music_generation/data/` (dataset example, sample
  `parquet_000000000.tar`), and the `inspiremusic` / `tools` recipe symlink stubs.
- **CI, packaging and lint config:** `Dockerfile`, `docker-compose.yml`,
  `third_party/Matcha-TTS/.github/`, `.pre-commit-config.yaml`, `.pylintrc`, `Makefile`,
  `MANIFEST.in`, `.env.example`, `scripts/schedule.sh`, and the `data` symlink stub.

Nothing here is read by Arrietty. Users who need any of it should fetch the upstream repository at
the pinned revision above.

## Arrietty modifications

`tools/make_parquet_list.py` loads only the NumPy `int16` token-map schema emitted by the retained
semantic and acoustic extraction tools. Its restricted PyTorch loader rejects other pickle globals.
`inspiremusic/transformer/qwen_encoder.py` constructs the Qwen model from local configuration before loading its pinned state. `inspiremusic/music_tokenizer/vqvae.py` selects the adjacent verified 48 kHz configuration when present and checks checkpoint tensor shapes before loading. `tools/extract_acoustic_token.py` uses the selected device. The supplemental codec configuration is provided by Arrietty from the pinned official model repository; upstream source attribution and model terms remain separate.
The exported conda environment omits upstream's machine-local installation prefix;
the installer selects the destination environment.

`third_party/Matcha-TTS/matcha/models/matcha_tts.py` describes optional segment selection
with its Grad-TTS attribution; executable code is unchanged by the comment edit.

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `inspiremusic/transformer/encoder.py`.
