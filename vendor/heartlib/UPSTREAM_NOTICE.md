# Upstream notice — heartlib

- **Upstream project:** HeartMuLa / heartlib
- **Upstream repository:** https://github.com/HeartMuLa/heartlib
- **Upstream revision:**
  [`a18c8cb54a55b4c24d48a2842542f81da7dedcd2`](https://github.com/HeartMuLa/heartlib/commit/a18c8cb54a55b4c24d48a2842542f81da7dedcd2)
  (recorded in `src/arrietty/assets/vendor.py` as the pinned `VENDOR_SOURCES` entry for `heartlib`)
- **Snapshot date:** 2026-10-05
- **License:** Apache License 2.0 — retained in full at `LICENSE` in this
  directory. No embedded third-party license copies exist in the retained tree.

This directory is a static snapshot of the upstream project's source code,
trimmed to only what Arrietty needs to run the `heartlib` backend. All code here
is the property of its original authors (HeartMuLa) and is included in this
repository so that the Arrietty training/inference backend works without a
separate clone step, and so users can modify it in place. Refer to the upstream
repository for the authoritative source, issues, and updates.

The Apache 2.0 license permits redistribution and modification, provided the
license, copyright, and NOTICE terms are retained.

This source license is separate from checkpoint terms. The pinned HeartMuLa,
HeartMuLa RL, HeartMuLaGen, HeartCodec decoder, and HeartCodec encoder
repositories declare `apache-2.0` in repository metadata or model-card front
matter. The encoder asset set also ships a full `LICENSE` file, whose exact
bytes are pinned by `src/arrietty/assets/heartlib.py`. The pinned base, RL,
generation, and decoder asset inventories retain their exact model-card files
but do not contain separate full checkpoint license texts.

Git metadata is excluded from the redistributed source snapshot.

## How Arrietty uses this snapshot

`src/arrietty/training/heartlib.py` and `src/arrietty/training/heartlib_generate.py`
insert `<vendor_repo>/src` on `sys.path` and import
`heartlib.heartcodec.modeling_heartcodec.HeartCodec` and
`heartlib.heartmula.modeling_heartmula.HeartMuLa`. `src/arrietty/vendor_contracts.py`
declares the presence markers `src/heartlib/__init__.py` and
`examples/run_music_generation.py`, both of which are retained.

## Retained from upstream

| Path | Why |
| --- | --- |
| `LICENSE` | Apache-2.0 text; legally required. |
| `pyproject.toml` | Declares the upstream dependency set cited by Arrietty's extras. |
| `.gitignore` | Upstream ignore rules; keeps the working tree clean. |
| `src/heartlib/` | The importable package: `heartcodec` (config, modeling, `models/`), `heartmula` (config, modeling), `pipelines/` (imported by `heartlib/__init__.py`). Whole package kept because upstream imports its own submodules. |
| `examples/run_music_generation.py` | Declared presence marker in `vendor_contracts.py`. |
| `examples/run_music_reconstruction.py` | Exercises the released split encoder/decoder API used by training. |
| `assets/lyrics.txt`, `assets/tags.txt` | Default input files read by `examples/run_music_generation.py`. |

## Trimmed from this snapshot

Users who need any of the paths below should fetch the upstream repository at
the pinned revision above.

| Trimmed path | Group | Why |
| --- | --- | --- |
| `README.md`, `examples/README.md` | docs | Upstream documentation; no Arrietty code path reads them. |
| `assets/logo.png`, `assets/badge.svg` | media | README decoration / status badge. |
| `assets/exp.png`, `assets/exp-new.png` | media | README result screenshots (~2.0 MB together). |
| `assets/group_wx.jpeg`, `assets/lead_wx.jpeg` | media | WeChat QR codes for contacting the upstream team. |
| `assets/reference.mp3` | media | Demo audio without fixture-specific redistribution provenance; Arrietty uses rights-cleared input audio. |
| `examples/run_lyrics_transcription.py` | demos | Standalone demo script; not a presence marker, not imported by anything Arrietty loads (the transcription *pipeline module* it wraps is kept under `src/heartlib/pipelines/`). |

Because of these exclusions, images referenced by the upstream README are not
present here.

## Arrietty modifications

The split encoder/decoder loader accepts the released decoder's historical
one-element RVQ initialization buffers when the installed quantizer library
represents those buffers as scalars. All other decoder keys and shapes remain
strictly validated. This keeps the pinned decoder compatible across the
supported HeartLib environment while loading the encoder state strictly.

`src/heartlib/heartcodec/models/sq_codec.py` describes the TorchScript Snake activation
without a measured speed comparison; executable code is unchanged by the comment edit.
