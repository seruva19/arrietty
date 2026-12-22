# SongGen — vendored upstream snapshot

- **Upstream project:** SongGen — <https://github.com/LiuZH-19/SongGen>
- **Pinned revision:** `94d2d20ca882aa55c8e0abc6154a6ac52840c781`
  (recorded in `src/arrietty/assets/vendor.py` → `VENDOR_SOURCES["songgen"]`)
- **Snapshot date:** 2026-09-05
- **Used by Arrietty backend:** `songgen`

## License

- **Apache License 2.0** — `vendor/SongGen/LICENSE.txt`

Embedded third-party code with its own license text:

- **Descript Audio Codec (MIT)** — vendored inside the XCodec wrapper at
  `vendor/SongGen/songgen/xcodec_wrapper/xcodec_infer/descriptaudiocodec/`,
  license retained at
  `vendor/SongGen/songgen/xcodec_wrapper/xcodec_infer/descriptaudiocodec/LICENSE`.

## How Arrietty uses this tree

`src/arrietty/training/songgen_runtime.py` puts the snapshot root on `sys.path` and
imports the top-level `songgen` package (`import_songgen()`); the presence marker
checked before anything runs is `songgen/__init__.py`
(`src/arrietty/vendor_contracts.py`, `prepare_songgen_source()`).

- `songgen/` — the model package. `songgen/__init__.py` pulls in
  `configuration_songgen`, `modeling_songgen_mixed`, `modeling_songgen_dual_track`,
  `processing_songgen`, `xcodec_wrapper`, and
  `lyrics_utils.lyrics_tokenizer.VoiceBpeTokenizer`. Arrietty additionally imports
  `songgen.lyrics_utils.lyrics_encoder` directly.
- `songgen/lyrics_utils/vocab.json` — tokenizer vocabulary loaded by
  `VoiceBpeTokenizer`, used for every lyric encode.
- `songgen/xcodec_wrapper/` — `modeling_xcodec.py` appends `xcodec_infer/` to
  `sys.path` and imports `models.soundstream_semantic`, which in turn imports
  `quantization`, `modules.semantic_module` and `descriptaudiocodec.dac.model.dac`.
  The whole `xcodec_infer` tree is therefore live code.
- `songgen/xcodec_wrapper/xcodec_infer/ckpts/general_more/config_hubert_general.yaml`
  — OmegaConf config read when the XCodec model is built. This directory is also
  where `prepare_songgen_source()` copies the XCodec checkpoint at run time.
- `training/` — placed on `sys.path` as a second root.
  `arrietty.training.songgen` imports `training.data.DataCollatorSongGenWithPadding`,
  and `arrietty.training.songgen_preprocess_entry` executes
  `training/preprocess_data.py` through `runpy.run_path`. `preprocess_data.py`,
  `data.py`, `arguments.py`, `utils.py`, `my_proxy.py` and the two
  `run_songgen_training_*.py` entry points form one import graph and are kept whole.
- `setup.py` — retained because it documents the upstream dependency set that
  Arrietty's environment must satisfy.
- `helpers/` — the upstream JSON config templates and model-init script that define
  the argument schema Arrietty writes when it invokes `preprocess_data.py`.

## Retained from upstream

| Path | Why |
| --- | --- |
| `LICENSE.txt` | Apache-2.0 license text (legally required). |
| `songgen/` | The imported model package, its tokenizer vocabulary, the XCodec wrapper, and the embedded Descript Audio Codec source with its MIT license. |
| `training/` | Imported (`training.data`) and executed (`preprocess_data.py` via `runpy`) by Arrietty. |
| `helpers/` | Upstream training/preprocess config templates and the model-init script that document the config schema. |
| `setup.py` | Declares the upstream dependency set. |
| `.gitignore` | Keeps build/`__pycache__` noise out of the snapshot. |

## Trimmed from this snapshot

- **Docs:** `README.md`, `training/README.md`
- **Media:** `assets/` (`assets/imgs/motivation1.jpg` — the paper figure)
- **CI / packaging for upstream release (inside `descriptaudiocodec/`):**
  `Dockerfile`, `Dockerfile.dev`, `docker-compose.yml`, `.dockerignore`,
  `.gitattributes`, `.gitignore`, `.pre-commit-config.yaml`
- **Upstream tests (inside `descriptaudiocodec/`):** `tests/`
- **Upstream training/evaluation tooling (inside `descriptaudiocodec/`):**
  `scripts/` (`train.py`, `train_no_adv.py`, `evaluate.py`, `compute_entropy.py`,
  `get_samples.py`, `mushra.py`, `organize_daps.py`, `save_test_set.py`)
- **Codec training recipes (inside `descriptaudiocodec/`):** `conf/` (`base.yml`,
  `1gpu.yml`, `ablations/`, `downsampling/`, `final/`, `quantizer/`, `size/`) —
  these configure retraining the audio codec, which Arrietty never does; nothing in
  the kept sources loads them.

Users who need any of the above should fetch the upstream repository at the pinned
revision:

```
git clone https://github.com/LiuZH-19/SongGen
git -C SongGen checkout 94d2d20ca882aa55c8e0abc6154a6ac52840c781
```

## Arrietty modifications

`songgen/xcodec_wrapper/xcodec_infer/descriptaudiocodec/dac/nn/layers.py` describes its
TorchScript Snake activation without a measured speed comparison; executable code is unchanged
by the comment edit.

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `songgen/configuration_songgen.py`, `songgen/modeling_songgen_dual_track.py`, `songgen/modeling_songgen_mixed.py`.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `songgen/modeling_songgen_mixed.py`, `training/data.py`, `training/preprocess_data.py`, `training/run_songgen_training_dual_track.py`, `training/run_songgen_training_mixed.py`.
